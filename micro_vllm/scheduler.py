"""Sequence data structures and the continuous-batching scheduler."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import torch

from .config import ModelConfig
from .paged_attn import BlockManager, _pad_block_table
from .sampler import SamplingParams


class SequenceStatus(Enum):
    WAITING = 0
    RUNNING = 1
    FINISHED = 2


@dataclass
class Sequence:
    seq_id: int
    request_id: str
    tokens: List[int]                 # prompt + generated tokens so far
    prompt_len: int
    sampling_params: SamplingParams
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: List[int] = field(default_factory=list)
    finish_reason: Optional[str] = None

    @property
    def generated_len(self) -> int:
        return len(self.tokens) - self.prompt_len


@dataclass
class Batch:
    seqs: List[Sequence]
    input_ids: torch.Tensor           # [batch, seq_len]
    positions: torch.Tensor           # [batch, seq_len]
    seq_lens: torch.Tensor            # [batch] (prefill: prompt len; decode: full len after write)
    block_table: torch.Tensor         # [batch, max_blocks]


class Scheduler:
    """Admits waiting sequences and builds prefill/decode batches each step."""

    def __init__(self, cfg: ModelConfig, block_manager: BlockManager, max_num_seqs: int, max_num_batched_tokens: int, device: str):
        self.cfg = cfg
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device
        self.waiting: List[Sequence] = []
        self.running: dict[int, Sequence] = {}
        self._next_seq_id = 0

    def add(self, request_id: str, prompt_tokens: List[int], sp: SamplingParams) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            request_id=request_id,
            tokens=list(prompt_tokens),
            prompt_len=len(prompt_tokens),
            sampling_params=sp,
        )
        self._next_seq_id += 1
        self.waiting.append(seq)
        return seq

    def abort(self, request_id: str) -> None:
        for seq in list(self.running.values()):
            if seq.request_id == request_id:
                self.block_manager.free(seq.block_table)
                seq.block_table = []
                del self.running[seq.seq_id]
                seq.status = SequenceStatus.FINISHED
                seq.finish_reason = seq.finish_reason or "abort"
        self.waiting = [s for s in self.waiting if s.request_id != request_id]

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------ prefill

    def build_prefill_batch(self) -> Optional[Batch]:
        admitted: List[Sequence] = []
        num_tokens = 0
        while self.waiting:
            s = self.waiting[0]
            if len(self.running) + len(admitted) >= self.max_num_seqs:
                break
            if admitted and num_tokens + len(s.tokens) > self.max_num_batched_tokens:
                break
            self.waiting.pop(0)
            nblocks = (len(s.tokens) + self.cfg.block_size - 1) // self.cfg.block_size
            s.block_table = self.block_manager.allocate(nblocks)
            s.status = SequenceStatus.RUNNING
            self.running[s.seq_id] = s
            admitted.append(s)
            num_tokens += len(s.tokens)

        if not admitted:
            return None

        b = len(admitted)
        max_len = max(len(s.tokens) for s in admitted)
        seq_lens = torch.tensor([len(s.tokens) for s in admitted], dtype=torch.long, device=self.device)

        input_ids = torch.zeros(b, max_len, dtype=torch.long, device=self.device)
        positions = torch.arange(max_len, device=self.device).unsqueeze(0).expand(b, max_len).clone()
        for i, s in enumerate(admitted):
            input_ids[i, : len(s.tokens)] = torch.tensor(s.tokens, dtype=torch.long, device=self.device)
        positions = positions.masked_fill(positions >= seq_lens.unsqueeze(1), 0)

        block_table = _pad_block_table([s.block_table for s in admitted], self.device)
        return Batch(admitted, input_ids, positions, seq_lens, block_table)

    # ------------------------------------------------------------------- decode

    def build_decode_batch(self) -> Optional[Batch]:
        seqs = list(self.running.values())
        if not seqs:
            return None

        # Ensure a block exists for the incoming token's slot.
        for s in seqs:
            L = len(s.tokens)
            if (L - 1) % self.cfg.block_size == 0:
                s.block_table.extend(self.block_manager.allocate(1))

        b = len(seqs)
        seq_lens = torch.tensor([len(s.tokens) for s in seqs], dtype=torch.long, device=self.device)
        input_ids = torch.tensor([[s.tokens[-1]] for s in seqs], dtype=torch.long, device=self.device)
        positions = (seq_lens - 1).unsqueeze(1)
        block_table = _pad_block_table([s.block_table for s in seqs], self.device)
        return Batch(seqs, input_ids, positions, seq_lens, block_table)

    # ------------------------------------------------------------------- update

    def mark_finished(self, seq: Sequence, reason: str) -> None:
        if seq.status == SequenceStatus.FINISHED:
            return
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = reason
        if seq.seq_id in self.running:
            del self.running[seq.seq_id]
        self.block_manager.free(seq.block_table)
        seq.block_table = []
