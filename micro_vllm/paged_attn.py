"""PagedAttention: block-based KV cache management and attention helpers.

The KV cache for every layer is a single big tensor of shape
    [num_blocks, num_kv_heads, block_size, head_dim]
Each sequence references a (possibly non-contiguous) list of physical blocks via
its *block table*.  This is the core idea behind vLLM's PagedAttention: memory is
allocated in fixed-size "pages" and there is no per-sequence contiguous buffer.

For simplicity the attention math itself is done with
``torch.nn.functional.scaled_dot_product_attention`` (which dispatches to a fused
flash / memory-efficient kernel on CUDA).  We gather a sequence's pages into a
contiguous view right before attention.  A production vLLM uses dedicated fused
paged-attention kernels instead of gathering; the page *management* here is
identical in spirit.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F


class BlockManager:
    """Allocates/frees fixed-size KV-cache blocks from a single pool."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        num_blocks: int,
        device: str,
        dtype,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        # One pool shared by all layers: [num_layers, num_blocks, kv_heads, block_size, head_dim]
        self.k_cache = torch.empty(
            num_layers, num_blocks, num_kv_heads, block_size, head_dim,
            device=device, dtype=dtype,
        )
        self.v_cache = torch.empty_like(self.k_cache)
        self.free_blocks: List[int] = list(range(num_blocks))

    def allocate(self, n: int) -> List[int]:
        if n > len(self.free_blocks):
            raise RuntimeError(
                f"Out of KV-cache blocks (need {n}, have {len(self.free_blocks)}). "
                "Reduce max_num_seqs / max_model_len or raise gpu_memory_utilization."
            )
        blocks = self.free_blocks[-n:]
        del self.free_blocks[-n:]
        return blocks

    def free(self, blocks: List[int]) -> None:
        self.free_blocks.extend(blocks)

    def per_layer(self):
        """Yield (k, v) tensors for each layer."""
        for l in range(self.num_layers):
            yield self.k_cache[l], self.v_cache[l]


def _pad_block_table(block_tables: List[List[int]], device) -> torch.Tensor:
    max_blocks = max(len(bt) for bt in block_tables)
    out = torch.zeros(len(block_tables), max_blocks, dtype=torch.long, device=device)
    for i, bt in enumerate(block_tables):
        if bt:
            out[i, : len(bt)] = torch.tensor(bt, dtype=torch.long, device=device)
    return out


def store_prefill(k_cache, v_cache, block_table, seq_lens, k, v, block_size):
    """Write prefill KV into paged cache.

    k, v: [batch, num_kv_heads, max_seq_len, head_dim] (padded)
    block_table: [batch, max_blocks]
    seq_lens: [batch] (un-padded prompt lengths)
    """
    b = k.shape[0]
    kv_heads, head_dim = k.shape[1], k.shape[-1]
    for i in range(b):
        n = int(seq_lens[i].item())
        nblocks = (n + block_size - 1) // block_size
        bids = block_table[i, :nblocks]
        pad_n = nblocks * block_size
        kk = k[i, :, :n]                       # [kv_heads, n, head_dim]
        if pad_n != n:
            kk = F.pad(kk, (0, 0, 0, pad_n - n))
        kk = kk.view(kv_heads, nblocks, block_size, head_dim).permute(1, 0, 2, 3)
        k_cache[bids] = kk

        vv = v[i, :, :n]
        if pad_n != n:
            vv = F.pad(vv, (0, 0, 0, pad_n - n))
        vv = vv.view(kv_heads, nblocks, block_size, head_dim).permute(1, 0, 2, 3)
        v_cache[bids] = vv


def store_decode(k_cache, v_cache, block_table, seq_lens, k, v, block_size):
    """Write a single decode token's KV at position ``seq_lens - 1``.

    k, v: [batch, num_kv_heads, 1, head_dim]
    seq_lens: [batch] (full length *including* this token, i.e. after write)
    """
    b = k.shape[0]
    idx = seq_lens - 1                        # 0-based position of the new token
    block = idx // block_size
    off = idx % block_size
    rows = torch.arange(b, device=k.device)
    bids = block_table[rows, block]           # [b]
    k_cache[bids, :, off, :] = k[:, :, 0, :]
    v_cache[bids, :, off, :] = v[:, :, 0, :]


def gather_decode(k_cache, v_cache, block_table, seq_lens, block_size):
    """Gather each sequence's pages into contiguous [batch, kv_heads, seq, dim] tensors.

    block_table: [batch, max_blocks] (unused entries are 0 and masked out later)
    seq_lens: [batch]
    """
    b, max_blocks = block_table.shape
    kv_heads, head_dim = k_cache.shape[1], k_cache.shape[-1]
    k = k_cache[block_table]                                   # [b, max_blocks, kv_heads, block_size, dim]
    k = k.permute(0, 1, 3, 2, 4).reshape(b, max_blocks * block_size, kv_heads, head_dim)
    k = k.transpose(1, 2)                                      # [b, kv_heads, total, dim]
    v = v_cache[block_table]
    v = v.permute(0, 1, 3, 2, 4).reshape(b, max_blocks * block_size, kv_heads, head_dim)
    v = v.transpose(1, 2)
    return k, v


def make_causal_mask(seq_lens: torch.Tensor) -> torch.Tensor:
    """Causal + padding mask for prefill. True = attend. Shape [batch, 1, L, L]."""
    b = seq_lens.shape[0]
    L = int(seq_lens.max().item())
    mask = torch.zeros(b, 1, L, L, dtype=torch.bool, device=seq_lens.device)
    for i in range(b):
        n = int(seq_lens[i].item())
        mask[i, 0, :n, :n] = torch.tril(
            torch.ones(n, n, dtype=torch.bool, device=seq_lens.device)
        )
    return mask


def make_decode_mask(seq_lens: torch.Tensor, total: int) -> torch.Tensor:
    """Padding mask for decode. True = attend. Shape [batch, 1, 1, total]."""
    pos = torch.arange(total, device=seq_lens.device)
    return (pos.unsqueeze(0) < seq_lens.unsqueeze(1))[:, None, None, :]
