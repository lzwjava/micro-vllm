"""The LLM engine: ties together model, paged KV cache, and scheduler."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional

import torch

from .config import EngineArgs, ModelConfig, resolve_model_path
from .model import ModelRunner
from .paged_attn import BlockManager
from .sampler import SamplingParams, sample
from .scheduler import Scheduler


@dataclass
class RequestOutput:
    request_id: str
    token_id: Optional[int]
    finish_reason: Optional[str]
    token_text: str = ""


def _compute_num_blocks(cfg: ModelConfig, device: str, gpu_util: float, max_num_seqs: int) -> int:
    if device.startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(device)
        dtype_size = cfg.resolve_dtype().itemsize
        block_bytes = (
            2 * cfg.num_hidden_layers * cfg.num_key_value_heads
            * cfg.block_size * cfg.head_dim * dtype_size
        )
        n = int(free * gpu_util / block_bytes)
    else:
        n = cfg.num_blocks_per_seq * max_num_seqs
    cap = cfg.num_blocks_per_seq * max_num_seqs
    return max(1, min(n, cap))


class LLMEngine:
    """Synchronous engine. One ``step()`` runs prefill for new requests then
    decode for all running sequences (continuous batching)."""

    def __init__(self, args: EngineArgs):
        self.args = args
        self.cfg: ModelConfig = args.to_model_config()
        self.device = args.device if torch.cuda.is_available() else "cpu"
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"

        self.runner = ModelRunner(self.cfg, self.device)
        self.tokenizer = self._load_tokenizer(args.tokenizer or args.model)
        self.eos_ids = self._collect_eos_ids()

        num_blocks = _compute_num_blocks(self.cfg, self.device, args.gpu_memory_utilization, args.max_num_seqs)
        self.block_manager = BlockManager(
            self.cfg.num_hidden_layers, self.cfg.num_key_value_heads, self.cfg.head_dim,
            self.cfg.block_size, num_blocks, self.device, self.runner.dtype,
        )
        self.runner.set_block_manager(self.block_manager)

        self.scheduler = Scheduler(
            self.cfg, self.block_manager, args.max_num_seqs, args.max_num_batched_tokens, self.device
        )
        self.num_blocks = num_blocks

    # ---------------------------------------------------------------- tokenizer

    def _load_tokenizer(self, path: str):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(resolve_model_path(path), trust_remote_code=True)

    def _collect_eos_ids(self) -> set:
        ids = set()
        for attr in ("eos_token_id", "eos_token_ids"):
            v = getattr(self.tokenizer, attr, None)
            if isinstance(v, int):
                ids.add(v)
            elif isinstance(v, (list, tuple)):
                ids.update(v)
        return ids

    # -------------------------------------------------------------- request API

    def add_request(self, request_id: str, prompt_tokens: List[int], sp: SamplingParams) -> None:
        self.scheduler.add(request_id, prompt_tokens, sp)

    def abort_request(self, request_id: str) -> None:
        self.scheduler.abort(request_id)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_work()

    # -------------------------------------------------------------------- step

    @torch.inference_mode()
    def step(self) -> List[RequestOutput]:
        outputs: List[RequestOutput] = []

        # 1) Prefill newly admitted sequences.
        pb = self.scheduler.build_prefill_batch()
        if pb is not None:
            logits = self.runner.forward(pb.input_ids, pb.positions, pb.block_table, pb.seq_lens, prefill=True)
            b = len(pb.seqs)
            last = logits[torch.arange(b, device=self.device), pb.seq_lens - 1]
            tokens = sample(last, [s.sampling_params for s in pb.seqs], [s.tokens for s in pb.seqs])
            for seq, tok in zip(pb.seqs, tokens):
                if seq.sampling_params.max_tokens <= 0:
                    self.scheduler.mark_finished(seq, "length")
                    outputs.append(RequestOutput(seq.request_id, None, "length"))
                else:
                    self._append_token(seq, tok, outputs)

        # 2) Decode all running sequences (newly prefilled + previously running).
        db = self.scheduler.build_decode_batch()
        if db is not None:
            logits = self.runner.forward(db.input_ids, db.positions, db.block_table, db.seq_lens, prefill=False)
            tokens = sample(logits[:, 0], [s.sampling_params for s in db.seqs], [s.tokens for s in db.seqs])
            for seq, tok in zip(db.seqs, tokens):
                self._append_token(seq, tok, outputs)

        return outputs

    def _append_token(self, seq, tok: int, outputs: List[RequestOutput]) -> None:
        seq.tokens.append(tok)
        sp = seq.sampling_params
        reason: Optional[str] = None
        is_special_stop = tok in self.eos_ids or (sp.stop_token_ids and tok in sp.stop_token_ids)

        if is_special_stop:
            reason = "stop"
        elif seq.generated_len >= sp.max_tokens:
            reason = "length"

        if reason is None and sp.stop:
            text = self.tokenizer.decode(seq.tokens[seq.prompt_len :], skip_special_tokens=True)
            if any(st in text for st in sp.stop):
                reason = "stop"

        if reason is not None:
            self.scheduler.mark_finished(seq, reason)

        if is_special_stop:
            # EOS / special stop tokens are not emitted as content.
            outputs.append(RequestOutput(seq.request_id, None, reason))
        else:
            token_text = self.tokenizer.decode([tok], skip_special_tokens=False)
            outputs.append(RequestOutput(seq.request_id, tok, reason, token_text))


class AsyncLLMEngine:
    """Async wrapper that runs ``LLMEngine.step`` in a background loop and
    streams per-request token events to asyncio queues."""

    def __init__(self, args: EngineArgs):
        self.engine = LLMEngine(args)
        self._queues: dict[str, asyncio.Queue] = {}
        self._wakeup = asyncio.Event()
        self._loop_task: Optional[asyncio.Task] = None
        self.model_name = args.served_model_name or args.model

    @property
    def tokenizer(self):
        return self.engine.tokenizer

    def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.get_event_loop().create_task(self._run_loop())

    async def _run_loop(self) -> None:
        while True:
            await self._wakeup.wait()
            self._wakeup.clear()
            while self.engine.has_unfinished():
                outputs = self.engine.step()
                for o in outputs:
                    q = self._queues.get(o.request_id)
                    if q is not None:
                        q.put_nowait(o)
                await asyncio.sleep(0)          # yield to token consumers

    async def generate(self, request_id: str, prompt_tokens: List[int], sp: SamplingParams) -> AsyncIterator[RequestOutput]:
        q: asyncio.Queue = asyncio.Queue()
        self._queues[request_id] = q
        self.engine.add_request(request_id, prompt_tokens, sp)
        self._wakeup.set()
        try:
            while True:
                o = await q.get()
                yield o
                if o.finish_reason is not None:
                    break
        finally:
            self._queues.pop(request_id, None)
