"""Minimal Llama/Qwen2/Qwen3-style decoder model with paged attention.

We load the weights straight from a ``model.safetensors`` file and run our own
forward pass so the KV cache can be managed page-by-page (see ``paged_attn``).
Supported architectures: anything with the standard layout
    embed -> [RMSNorm -> attn -> RMSNorm -> SwiGLU MLP] x N -> RMSNorm -> lm_head
which covers Llama-2/3, Qwen2, Qwen2.5, Qwen3, Mistral, etc.
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import paged_attn as pa
from .config import ModelConfig


def _load_state_dict(model_path: str) -> dict:
    from safetensors.torch import load_file

    # Try the direct file first, fall back to the single-shard HF layout.
    candidates = [
        os.path.join(model_path, "model.safetensors"),
    ]
    if os.path.isdir(model_path):
        for f in sorted(os.listdir(model_path)):
            if f.startswith("model-") and f.endswith(".safetensors"):
                candidates.append(os.path.join(model_path, f))
    for path in candidates:
        if os.path.isfile(path):
            return load_file(path)
    raise FileNotFoundError(f"No model.safetensors found in {model_path}")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q, k, cos, sin):
    """Rotary embeddings (interleaved layout, as in HF Llama/Qwen).

    q, k: [batch, heads, seq, head_dim]; cos, sin: [batch, seq, head_dim // 2]
    """
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    cos = torch.cat([cos, cos], dim=-1)
    sin = torch.cat([sin, sin], dim=-1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # normalize in fp32: fp16 accumulation of the mean squares loses too much precision
        xf = x.float()
        return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)) * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        h = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.block_size = cfg.block_size
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)
        # Qwen3 applies per-head RMSNorm to Q and K before RoPE.
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if qk_norm else None

    def forward(self, h, positions, cos, sin, k_cache, v_cache, block_table, seq_lens, prefill):
        bsz, q_len, _ = h.shape
        q = self.q_proj(h).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rotary(q, k, cos, sin)

        if prefill:
            pa.store_prefill(k_cache, v_cache, block_table, seq_lens, k, v, self.block_size)
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
            mask = pa.make_causal_mask(seq_lens)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            # Store the single new token, then gather all pages and attend.
            pa.store_decode(k_cache, v_cache, block_table, seq_lens, k, v, self.block_size)
            k, v = pa.gather_decode(k_cache, v_cache, block_table, seq_lens, self.block_size)
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
            total = k.shape[-2]
            mask = pa.make_decode_mask(seq_lens, total)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, qkv_bias, qk_norm)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, h, positions, cos, sin, k_cache, v_cache, block_table, seq_lens, prefill):
        r = self.self_attn(
            self.input_layernorm(h), positions, cos, sin,
            k_cache, v_cache, block_table, seq_lens, prefill,
        )
        h = h + r
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Qwen2Model(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg, qkv_bias, qk_norm) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, input_ids, positions, cos, sin, k_caches, v_caches, block_table, seq_lens, prefill):
        h = self.embed_tokens(input_ids)
        for layer, kc, vc in zip(self.layers, k_caches, v_caches):
            h = layer(h, positions, cos, sin, kc, vc, block_table, seq_lens, prefill)
        return self.norm(h)


class LlamaQwenForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen2Model(cfg, qkv_bias, qk_norm)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids, positions, cos, sin, k_caches, v_caches, block_table, seq_lens, prefill):
        h = self.model(input_ids, positions, cos, sin, k_caches, v_caches, block_table, seq_lens, prefill)
        return F.linear(h, self.model.embed_tokens.weight)  # tied lm_head


class ModelRunner:
    """Owns the model weights, RoPE cache, and runs prefill/decode forward passes."""

    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        self.device = device
        self.dtype = cfg.resolve_dtype()

        state_dict = _load_state_dict(cfg.model)
        keys = set(state_dict.keys())
        qkv_bias = any(".q_proj.bias" in k for k in keys)
        qk_norm = any(".q_norm.weight" in k for k in keys)
        cfg.qkv_bias = qkv_bias

        self.model = LlamaQwenForCausalLM(cfg, qkv_bias, qk_norm)
        if cfg.tie_word_embeddings and "lm_head.weight" not in keys:
            # Tied embeddings: the lm_head shares the embedding table. The forward
            # pass uses ``embed_tokens.weight`` directly, so this is only here to
            # keep the parameter accounting clean.
            self.model.lm_head.weight = self.model.model.embed_tokens.weight

        state_dict = {k: v.to(self.dtype) for k, v in state_dict.items()}
        self.model.to(device=device, dtype=self.dtype)

        model_keys = set(self.model.state_dict().keys())
        missing = model_keys - keys
        unexpected = keys - model_keys
        if cfg.tie_word_embeddings:
            missing.discard("lm_head.weight")
        if missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

        self._build_rope_cache(cfg)

    def _build_rope_cache(self, cfg: ModelConfig):
        dim = cfg.head_dim
        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        t = torch.arange(cfg.max_model_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)          # [max_len, dim//2]
        self._cos = freqs.cos().to(self.device, self.dtype)
        self._sin = freqs.sin().to(self.device, self.dtype)

    @torch.inference_mode()
    def forward(self, input_ids, positions, block_table, seq_lens, prefill):
        k_caches, v_caches = [], []
        for kc, vc in self._block_manager.per_layer():
            k_caches.append(kc)
            v_caches.append(vc)
        cos = self._cos[positions]
        sin = self._sin[positions]
        return self.model(input_ids, positions, cos, sin, k_caches, v_caches, block_table, seq_lens, prefill)

    def set_block_manager(self, block_manager):
        self._block_manager = block_manager
