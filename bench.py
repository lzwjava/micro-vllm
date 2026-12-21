"""Speed benchmark for micro-vllm.

Measures engine startup, prefill throughput, decode throughput, TTFT/TPOT,
continuous-batching speedup vs. running requests one at a time, and (optionally)
a HuggingFace ``transformers`` baseline.

Examples
--------
# default: Qwen2.5-0.5B, 32 concurrent requests, 256-token prompts, 128 new tokens
python bench.py --model Qwen/Qwen2.5-0.5B-Instruct

# smaller/larger batches, longer prompts
python bench.py --model Qwen/Qwen3-0.6B --concurrency 8 --prompt-len 512 --max-tokens 128

# also compare against HF transformers generate()
python bench.py --model Qwen/Qwen2.5-1.5B-Instruct --compare-hf

# skip the sequential (1-at-a-time) baseline
python bench.py --no-sequential
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Dict, List, Optional

import torch

from micro_vllm.config import EngineArgs, resolve_model_path
from micro_vllm.engine import LLMEngine
from micro_vllm.sampler import SamplingParams

# A generic English corpus used to build prompts of a target token length.
CORPUS = """
The transformer architecture has become the dominant design for sequence
modeling. Attention lets every position look at every other position, so the
model can mix information across long spans without recurrence. Serving these
models efficiently is a different problem: a naive implementation processes one
request at a time, wasting the GPU whenever the sequence being decoded is short.
Batching helps, but static batches stall as soon as one sequence finishes early.
Continuous batching solves that by admitting new work at every single decoding
step, so the hardware stays busy and per-token latency stays predictable.
Paged attention is the other half of the story: instead of reserving one large
contiguous buffer per sequence, the key and value cache is split into fixed
size pages that are allocated on demand and referenced through a block table.
Memory waste drops from the worst case of an entire sequence down to at most one
partially filled page, and shared prefixes become possible because several
sequences may point at the same physical page. The scheduler then becomes the
real engine of the system: it decides which sequences to prefill, which to
decode, how many pages to hand out, and when to preempt a sequence that has run
out of room. Getting these pieces right is what turns a research checkpoint into
a serving system that can actually keep a modern accelerator busy while many
users talk to it at once.
"""


# --------------------------------------------------------------------------- utils

def pct(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def fmt(v: float, unit: str = "", nd: int = 1) -> str:
    return f"{v:.{nd}f}{unit}"


def human_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TiB"


class TokenStream:
    """Long token-id stream built from CORPUS, used to slice prompts."""

    def __init__(self, tokenizer, min_len: int):
        self.ids = tokenizer.encode(CORPUS, add_special_tokens=False)
        if not self.ids:
            raise RuntimeError("tokenizer produced no ids for the benchmark corpus")
        while len(self.ids) < min_len + 1:
            self.ids = self.ids + self.ids

    def make(self, n_prompts: int, prompt_len: int, stride: int = 37) -> List[List[int]]:
        out = []
        span = len(self.ids) - prompt_len
        for i in range(n_prompts):
            off = (i * stride) % span if span > 0 else 0
            out.append(self.ids[off:off + prompt_len])
        return out


# ------------------------------------------------------------------- engine runs

def run_batched(engine: LLMEngine, prompts: List[List[int]], max_tokens: int,
                sp_kwargs: dict, label: str) -> dict:
    """Add every request up front and step the engine until done."""
    first_tok: Dict[str, float] = {}
    last_tok: Dict[str, float] = {}
    n_tok: Dict[str, int] = {}
    starts: Dict[str, float] = {}
    step_times: List[float] = []

    t0 = time.perf_counter()
    for i, p in enumerate(prompts):
        rid = f"r{i}"
        starts[rid] = t0
        engine.add_request(rid, p, SamplingParams(max_tokens=max_tokens, **sp_kwargs))

    while engine.has_unfinished():
        ts = time.perf_counter()
        outs = engine.step()
        step_times.append(time.perf_counter() - ts)
        now = time.perf_counter()
        for o in outs:
            rid = o.request_id
            if o.token_id is not None:
                if rid not in first_tok:
                    first_tok[rid] = now
                n_tok[rid] = n_tok.get(rid, 0) + 1
                last_tok[rid] = now
    wall = time.perf_counter() - t0

    return summarize(label, prompts, max_tokens, wall, first_tok, last_tok, n_tok,
                     starts, step_times, sequential=False)


def run_sequential(engine: LLMEngine, prompts: List[List[int]], max_tokens: int,
                   sp_kwargs: dict, label: str) -> dict:
    """Run each request to completion before starting the next one."""
    first_tok: Dict[str, float] = {}
    last_tok: Dict[str, float] = {}
    n_tok: Dict[str, int] = {}
    starts: Dict[str, float] = {}
    step_times: List[float] = []

    t0 = time.perf_counter()
    for i, p in enumerate(prompts):
        rid = f"seq{i}"
        starts[rid] = time.perf_counter()
        engine.add_request(rid, p, SamplingParams(max_tokens=max_tokens, **sp_kwargs))
        while engine.has_unfinished():
            ts = time.perf_counter()
            outs = engine.step()
            step_times.append(time.perf_counter() - ts)
            now = time.perf_counter()
            for o in outs:
                if o.token_id is not None:
                    if rid not in first_tok:
                        first_tok[rid] = now
                    n_tok[rid] = n_tok.get(rid, 0) + 1
                    last_tok[rid] = now
    wall = time.perf_counter() - t0

    return summarize(label, prompts, max_tokens, wall, first_tok, last_tok, n_tok,
                     starts, step_times, sequential=True)


def summarize(label: str, prompts, max_tokens, wall, first_tok, last_tok, n_tok,
              starts, step_times, sequential: bool) -> dict:
    ttf = [1000.0 * (first_tok[r] - starts[r]) for r in first_tok]
    # Prefill wall time: for a batch it is the slowest request's TTFT, for a
    # sequential run it is the sum of every prefill.
    if ttf:
        prefill_wall = (sum(ttf) / 1000.0) if sequential else (max(ttf) / 1000.0)
    else:
        prefill_wall = wall
    input_tokens = sum(len(p) for p in prompts)

    tpot = []
    for r, ft in first_tok.items():
        if n_tok.get(r, 0) > 1:
            tpot.append(1000.0 * (last_tok[r] - ft) / (n_tok[r] - 1))
    gen = sum(n_tok.values())
    early_eos = sum(1 for v in n_tok.values() if v < max_tokens)

    return {
        "label": label,
        "requests": len(prompts),
        "input_tokens": input_tokens,
        "output_tokens": gen,
        "wall_s": wall,
        "output_tok_s": gen / wall if wall > 0 else 0.0,
        "total_tok_s": (gen + input_tokens) / wall if wall > 0 else 0.0,
        "prefill_tok_s": input_tokens / prefill_wall if prefill_wall > 0 else 0.0,
        "ttft_ms": ttf,
        "tpot_ms": tpot,
        "step_ms": [1000.0 * t for t in step_times],
        "steps": len(step_times),
        "early_stop_requests": early_eos,
    }


def report(res: dict, concurrency: int) -> None:
    ttft, tpot, step = res["ttft_ms"], res["tpot_ms"], res["step_ms"]
    print(f"\n=== {res['label']} (concurrency={concurrency}) ===")
    print(f"  requests          : {res['requests']}")
    print(f"  input tokens      : {res['input_tokens']}")
    print(f"  output tokens     : {res['output_tokens']}"
          + (f"  ({res['early_stop_requests']} stopped early on EOS)"
             if res["early_stop_requests"] else ""))
    print(f"  wall time         : {fmt(res['wall_s'], ' s', 2)}")
    print(f"  output throughput : {fmt(res['output_tok_s'], ' tok/s')}")
    print(f"  total throughput  : {fmt(res['total_tok_s'], ' tok/s')}")
    print(f"  prefill throughput: {fmt(res['prefill_tok_s'], ' tok/s')}")
    print(f"  TTFT  p50/p95     : {fmt(pct(ttft, 0.5), ' ms')} / {fmt(pct(ttft, 0.95), ' ms')}")
    print(f"  TPOT  p50/p95     : {fmt(pct(tpot, 0.5), ' ms/tok', 2)} / {fmt(pct(tpot, 0.95), ' ms/tok', 2)}")
    print(f"  per-step p50/p95  : {fmt(pct(step, 0.5), ' ms', 2)} / {fmt(pct(step, 0.95), ' ms', 2)}"
          f"  ({res['steps']} steps)")


# -------------------------------------------------------------------- HF baseline

def run_hf(model_path: str, prompts: List[List[int]], max_tokens: int,
           sp_kwargs: dict, dtype: str) -> Optional[dict]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("  [hf] transformers not installed, skipping baseline", file=sys.stderr)
        return None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=getattr(torch, dtype), trust_remote_code=True, device_map="cuda"
    ).eval()
    load_s = time.perf_counter() - t0
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side = "left"

    input_ids = torch.tensor(prompts, dtype=torch.long, device="cuda")
    attention_mask = torch.ones_like(input_ids)
    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        do_sample=sp_kwargs.get("temperature", 1.0) > 0,
        temperature=max(sp_kwargs.get("temperature", 1.0), 1e-5),
        top_p=sp_kwargs.get("top_p", 1.0),
        pad_token_id=pad_id,
        attention_mask=attention_mask,
    )
    # warmup (kernel autotune / cuda graph-free first step)
    with torch.inference_mode():
        model.generate(input_ids[:1, :8], max_new_tokens=2, do_sample=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids, **gen_kwargs)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    new = out[:, input_ids.shape[1]:]
    eos = pad_id if pad_id is not None else -1
    gen_tokens = int((new != eos).sum().item()) if eos >= 0 else new.numel()
    peak = torch.cuda.max_memory_allocated()
    print(f"\n=== HF transformers baseline (batch={len(prompts)}) ===")
    print(f"  load time         : {fmt(load_s, ' s', 2)}")
    print(f"  output tokens     : {gen_tokens}")
    print(f"  wall time         : {fmt(wall, ' s', 2)}")
    print(f"  output throughput : {fmt(gen_tokens / wall, ' tok/s')}")
    print(f"  peak GPU mem      : {human_bytes(int(peak))}")

    del model
    torch.cuda.empty_cache()
    return {"wall_s": wall, "output_tokens": gen_tokens,
            "output_tok_s": gen_tokens / wall if wall else 0.0, "load_s": load_s}


# ------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description="micro-vllm speed benchmark")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="auto",
                   choices=["auto", "bf16", "float16", "bfloat16", "float32"])
    p.add_argument("--prompt-len", type=int, default=256, help="tokens per prompt")
    p.add_argument("--max-tokens", type=int, default=128, help="tokens to generate per request")
    p.add_argument("--concurrency", type=int, default=32, help="requests in the batched run")
    p.add_argument("--max-num-seqs", type=int, default=None,
                   help="engine concurrency cap (default: max(concurrency, 8))")
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.60,
                   help="KV-cache fraction of free GPU memory (lower it if prefill OOMs)")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prefill-only", action="store_true",
                   help="also measure a pure-prefill batch (max_tokens=1)")
    p.add_argument("--no-sequential", action="store_true", help="skip the 1-at-a-time baseline")
    p.add_argument("--compare-hf", action="store_true", help="run a transformers.generate baseline")
    p.add_argument("--json", default=None, help="write raw results to this JSON file")
    args = p.parse_args()

    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if torch.cuda.is_available() else "float32"
    if dtype == "bf16":
        dtype = "bfloat16"

    concurrency = max(1, args.concurrency)
    max_num_seqs = args.max_num_seqs or max(concurrency, 8)

    eargs = EngineArgs(
        model=args.model,
        dtype=dtype,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        block_size=args.block_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print(f"device            : {eargs.device}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"model             : {args.model}")
    print(f"dtype             : {dtype}")
    print(f"prompt/output     : {args.prompt_len} / {args.max_tokens} tokens")
    print(f"concurrency       : {concurrency} (max_num_seqs={max_num_seqs})")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    engine = LLMEngine(eargs)
    load_s = time.perf_counter() - t0
    cfg = engine.cfg
    print(f"engine init       : {fmt(load_s, ' s', 2)}"
          f"  (layers={cfg.num_hidden_layers}, heads={cfg.num_attention_heads},"
          f" kv_heads={cfg.num_key_value_heads}, head_dim={cfg.head_dim})")
    print(f"kv cache          : {engine.num_blocks} blocks x {cfg.block_size} tokens")
    if torch.cuda.is_available():
        print(f"peak GPU mem      : {human_bytes(int(torch.cuda.max_memory_allocated()))}")

    stream = TokenStream(engine.tokenizer, args.prompt_len)
    prompts = stream.make(concurrency, args.prompt_len)
    sp_kwargs = dict(temperature=args.temperature, top_p=args.top_p)

    # warm up kernels (one tiny request through the real step path)
    warm_prompts = stream.make(1, max(8, args.prompt_len // 4))
    run_batched(engine, warm_prompts, 4, sp_kwargs, "warmup")

    results = {}

    # 1) batched / continuous batching
    res = run_batched(engine, prompts, args.max_tokens, sp_kwargs, "continuous batching")
    report(res, concurrency)
    results["batched"] = res

    # 2) sequential baseline
    if not args.no_sequential:
        seq = run_sequential(engine, prompts, args.max_tokens, sp_kwargs, "sequential (1 at a time)")
        report(seq, 1)
        results["sequential"] = seq
        if seq["wall_s"] > 0:
            print(f"\n  continuous batching speedup: {res['wall_s'] and seq['wall_s'] / res['wall_s']:.2f}x"
                  f"  ({seq['output_tok_s']:.1f} -> {res['output_tok_s']:.1f} tok/s)")
            results["speedup"] = seq["wall_s"] / res["wall_s"] if res["wall_s"] else 0.0

    # 3) pure prefill
    if args.prefill_only:
        pre = run_batched(engine, prompts, 1, sp_kwargs, "prefill only (1 new token)")
        report(pre, concurrency)
        results["prefill"] = pre

    if torch.cuda.is_available():
        results["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
        print(f"\npeak GPU memory   : {human_bytes(results['peak_gpu_bytes'])}")

    # 4) HF baseline
    if args.compare_hf:
        del engine
        torch.cuda.empty_cache()
        results["hf"] = run_hf(resolve_model_path(args.model), prompts, args.max_tokens,
                               sp_kwargs, dtype)
        if results.get("hf"):
            hf = results["hf"]
            print(f"\n  micro-vllm vs HF : {res['output_tok_s'] / hf['output_tok_s']:.2f}x"
                  f"  ({hf['output_tok_s']:.1f} -> {res['output_tok_s']:.1f} tok/s)")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
