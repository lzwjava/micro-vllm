"""Token sampling: temperature, top-k, top-p, repetition penalty."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class SamplingParams:
    """Subset of vLLM's SamplingParams relevant for a mini implementation."""

    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1                      # -1 => disabled
    repetition_penalty: float = 1.0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    seed: Optional[int] = None

    def clone(self) -> "SamplingParams":
        return SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            stop=list(self.stop) if self.stop else None,
            stop_token_ids=list(self.stop_token_ids) if self.stop_token_ids else None,
            seed=self.seed,
        )


def _apply_repetition_penalty(logits: torch.Tensor, token_ids: List[int], penalty: float):
    if penalty == 1.0 or not token_ids:
        return
    for t in set(int(x) for x in token_ids):
        if t < 0 or t >= logits.shape[0]:
            continue
        lt = logits[t]
        logits[t] = torch.where(lt > 0, lt / penalty, lt * penalty)


def _top_k_filter(logits: torch.Tensor, top_k: int):
    if top_k > 0 and top_k < logits.shape[0]:
        threshold = torch.topk(logits, top_k).values[-1]
        logits[logits < threshold] = float("-inf")


def _top_p_filter(logits: torch.Tensor, top_p: float):
    if top_p >= 1.0:
        return
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    remove = cum > top_p
    remove[1:] = remove[:-1].clone()     # keep the first token that crosses the threshold
    remove[0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[sorted_idx[remove]] = True
    logits[mask] = float("-inf")


def sample_one(logits: torch.Tensor, sp: SamplingParams, token_ids: List[int]) -> int:
    logits = logits.float().clone()
    _apply_repetition_penalty(logits, token_ids, sp.repetition_penalty)

    if sp.temperature <= 0:
        return int(torch.argmax(logits).item())

    logits = logits / sp.temperature
    _top_k_filter(logits, sp.top_k)
    _top_p_filter(logits, sp.top_p)

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def sample(logits: torch.Tensor, params: List[SamplingParams], token_ids: List[List[int]]) -> List[int]:
    """Batched sampling. ``logits``: [batch, vocab]. Returns list of token ids."""
    return [
        sample_one(logits[i], params[i], token_ids[i])
        for i in range(logits.shape[0])
    ]
