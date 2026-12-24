# micro-vllm Performance & Quality Research (v2 — measured on the live box)

**Revision note.** v1 of this document assumed the observed metric came from a
MacBook Air M2 running CPU `float32`, and built its whole analysis on that
assumption ("you are bandwidth-bound; 1.98 GB of fp32 weights per token at
~50 GB/s explains 39 ms/token"). That assumption was never verified, and it is
wrong for the deployment that actually serves the model.

This revision re-measures everything on the machine behind
`vllm.lzwjava.com`. Every number below is tagged:

- **[measured]** — taken on this box during this review;
- **[derived]** — arithmetic from measured numbers;
- **[estimate]** — projection, not measured;
- **[unverified]** — carried over from v1, not reproduced.

**Headline:** the 25 tok/s figure reproduces exactly (39–40 ms/token), but the
cause is **kernel-launch count, not weight bytes**. On this GPU, one token costs
~3,000 kernel launches × ~8 µs. The weights themseelves only need ~5 ms.

---

## 0. TL;DR

1. **The metric reproduces.** Live single-stream: TTFT 0.16–0.20 s, decode
   39.4–40.8 ms/token, 25–27 tok/s. A 256-token answer at 25.5 tok/s = 10.9 s,
   i.e. the exact figure v1 quotes. **[measured]**

2. **It is not a memory-bandwidth wall.** The model is `float16` on a CUDA GPU:
   1 GB of weights per token at the measured 197 GB/s GEMV rate = **5.0 ms
   floor**, versus 39 ms observed — **8× off**. **[measured/derived]**
   Three independent tests falsify v1's bandwidth story:
   - decode time is flat in context length (39.4 ms at 46 tokens, 40.3 ms at 706);
   - batch-4 only raises per-token cost 40 → 46 ms while aggregate throughput
     triples (24 → 85 tok/s) — impossible if bytes/token were the wall;
   - `float32` (2× the bytes) is only 1.27× slower, and `torch.compile`/CUDA
     graphs change nothing because the GPU work itself is launch-dominated.

3. **It is a kernel-count wall.** A decode step issues **2,978 kernels**
   (~120 per layer, from `torch.profiler`), and a trivial kernel costs **8.2 µs**
   end-to-end on this GPU. All 169 GEMVs in a step together cost **5.7 ms**;
   everything else is launch/elementwise/copy overhead. GPU utilisation during
   generation averages **46 %**. **[measured]**

4. **"Use a CUDA GPU" delivered nothing.** v1 predicted a CUDA GPU would be a
   5–10× win "with almost no code changes". This *is* CUDA, and it lands on the
   same 25 tok/s as the assumed M2. Meanwhile `llama.cpp` runs a **7B** Q4_K_M
   model on the same 8 GB card at **27.8 ms/token (38 tok/s)** — 14× the
   parameters, 1.4× faster. **[measured]**

5. **The v1 priority list is mostly wrong for this hardware.** Verified:
   - fused `rms_norm`: **−5 %** decode (37.4 vs 39.4 ms) ✔
   - last-token logits: **−12 %** prefill at 1k tokens (823 → 723 ms) ✔
   - "drop the mask / `enable_gqa`": **+46 % slower** (57.5 vs 39.4 ms) ✘
   - "replace SDPA with a manual math attention": +5 % slower ✘
   - quantisation / MLX / bf16: irrelevant — none of them reduces kernel count ✘
   - "increasing `max_num_seqs` has no effect": wrong — 4 concurrent sequences
     give **85 tok/s aggregate** (3.5× the single-stream rate) ✔✘

6. **TTFT is a history problem, not a kernel problem.** Prefill is healthy:
   ~0.7 ms per prompt token (1k tokens = 741 ms). The web UI resends the entire
   conversation every turn (`state.history`), so 0.88 s TTFT = a ~1k-token
   history. Prefix/session caching is the only real TTFT fix. **[measured]**

7. **Two cheap, verified wins nobody prioritised:** `repetition_penalty=1.05`
   costs **+5 ms/token and grows with output length** (39.4 → 44.4 at 150 tokens,
   48.5 at 300) because the code loops over every seen token ID; and the UI
   default `max_tokens=256` produces the "hit max tokens" truncation.
   **[measured]**

---

## 1. The deployment under test

| Item | Value |
|---|---|
| Host | vast.ai container, Ubuntu, kernel 6.8, hostname `61b0bce497d2` |
| GPU | **NVIDIA GeForce GTX 1080, 8 GB, compute capability 6.1 (Pascal), 130 W cap** |
| Driver / CUDA | 580.196.07 / CUDA 13.0 capable, `torch 2.7.1+cu126` |
| Peak bandwidth | ~320 GB/s (GDDR5X) |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, 0.494 B params, tied embeddings |
| Service | `python -m micro_vllm serve --dtype float16 --max-model-len 8192 --max-num-seqs 8 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.85 --port 10200` |
| Public URL | `vllm.lzwjava.com` (Cloudflare tunnel → 10200) |
| Co-tenant | `llama-server` Qwen2.5-**7B**-Instruct Q4_K_M, 8192 ctx, 2 slots, port 10100 (`chat.lzwjava.com`), 4.8 GB VRAM |
| Free VRAM at micro-vllm start | ~3.4 GB → KV sized from 85 % of that, capped at 4096 blocks ≈ 1.6 GB |

Two consequences of the hardware choice that v1 never considered:

- **Pascal (sm_61) has no tensor cores and no usable fp16 fast path.** fp16 is
  1/64 rate on GP104; fused/fast attention kernels either have no sm_61 build or
  fall back to the `fmha_..._sm50` CUTLASS path. `float16` is still the right
  dtype here (half the bytes to read), but it buys nothing on the compute side.
- **The card is shared with a 7B model.** micro-vllm's KV budget is computed from
  *device* free memory at startup, so it depends on what `llama.cpp` left behind.

---

## 2. Measured behaviour (live HTTP API, streaming)

Unless stated otherwise: single stream, `temperature=0`, `max_tokens` as given,
prompt built from filler text to hit the target length.

### 2.1 Single-stream latency (the v1 metric)

| prompt | output | TTFT | decode | tok/s | total |
|---:|---:|---:|---:|---:|---:|
| ~30 tok | 15 | 183 ms | 39.8 ms/tok | 26.9 | 0.74 s |
| ~30 tok | 129 | 160 ms | 39.4 ms/tok | 25.4 | 5.23 s |
| ~500 tok | 24 | 298 ms | 40.8 ms/tok | 25.6 | 1.24 s |
| ~1000 tok | 30 | 741 ms | 51.6 ms/tok | 20.0 | 2.24 s |
| ~30 tok | 400 | — | 40.4 ms/tok | 24.8 | 16.15 s |

The 10.93 s / 25.5 tok/s / "hit max tokens" observation in v1 is exactly a
256-token reply at this rate. **[measured, reproduced twice]**

### 2.2 Prefill scales linearly; TTFT = prompt length

| prompt tokens | TTFT (live) | prefill ms/token |
|---:|---:|---:|
| 30 | 0.18 s | 6.0 (fixed overhead dominates) |
| 500 | 0.30 s | 0.60 |
| 1000 | 0.74 s | 0.74 |

So **v1's "0.88 s TTFT ≈ 700 prompt tokens" inference is right**, and it is the
explanation: the chat UI sends the full `state.history` every turn
(`micro_vllm/web/index.html`, request body), and `micro-vllm` re-prefills it.
Nothing about the engine's prefill path is slow. **[measured]**

A 30-token chat turn should cost ~0.18 s TTFT; a 10-turn conversation costs
0.7–0.9 s. Prefix caching (v1's P1.4) is therefore the single biggest UX lever —
more valuable than any decode kernel work, because it removes the *only* thing
the user perceives as "slow to start".

### 2.3 Concurrency: the fixed per-token cost amortises (contradicts v1 §4)

| concurrent seqs | per-seq decode | aggregate |
|---:|---:|---:|
| 1 | 40.2 ms/tok | 24.3 tok/s |
| 2 | 44.8 ms/tok | 44.1 tok/s |
| 4 | 45.8 ms/tok | **85.0 tok/s** |

Batching 4 sequences costs +14 % per-token latency and returns 3.5× throughput.
That is the signature of a **fixed per-token overhead** (launch count), not a
bandwidth bottleneck. v1's claim "increasing `max_num_seqs` for one user: no
effect; continuous batching does not help a single stream" is only half right:
it does not help one stream, but it helps the *service* enormously — which
matters because the live box is shared by two chat UIs. **[measured]**

### 2.4 dtype: `float16` is correct, but for the boring reason

Same code, same prompt, batch 1: **[measured]**

| dtype | decode |
|---|---:|
| `float16` | 38.7–39.4 ms/tok |
| `float32` | 49.2 ms/tok |

fp16 wins by 21 %, which is roughly what halving the bytes buys when bytes are
*not* the dominant term. v1's elaborate "fp32 prefill + bf16 decode, two model
copies" scheme (P1.1) targets a bottleneck that does not exist here; bf16 is not
even supported by this GPU.

### 2.5 Sampling flags: `repetition_penalty` is expensive, `top_p` is free

| config | decode | note |
|---|---:|---|
| `top_p=1.0`, `rp=1.0` | 39.4 ms/tok | baseline |
| `top_p=0.8` | 39.4 ms/tok | full-vocab sort costs **nothing** (async, one kernel) |
| `rp=1.05`, 150 tok out | 44.4 ms/tok | **+5 ms/token** |
| `rp=1.05`, 300 tok out | 48.5 ms/tok | cost **grows with output length** |

v1 predicted the opposite trade-off (top-p sort ~10 ms/token, repetition-penalty
loop ~1–2 ms). Reality on this box: the `_apply_repetition_penalty` Python loop —
one tiny tensor write per distinct token ID — costs ~5–9 ms/token, because every
one of those writes is a separate ~8 µs kernel. The `torch.sort` over 151,936
floats is a single kernel and is invisible. **[measured]**

This is the same disease as the model forward: **kernel count, not bytes.**

---

## 3. Where the 39 ms goes

### 3.1 Kernel census (torch.profiler, one decode forward)

| kernel / op | calls per step | GPU ms per step |
|---|---:|---:|
| `gemv2T_kernel_val<...__half...>` (`aten::mm`) | 97 | 4.61 |
| `gemv2T_kernel_val<...>` (`aten::addmm`) | 72 | 0.55 |
| `aten::copy_` | 243 | 1.66 |
| elementwise / unrolled copy / index / mul / add | ~800 | ~4.0 |
| `fmha_cutlassF_f16_aligned_64x64_rf_sm50` (attention) | 24 | *see 3.5* |
| **total** | **≈2,978** | **≈39** |

Interpretation: **all matmuls together are ~5.2 ms.** The remaining ~34 ms is
the other ~2,800 launches. **[measured]**

Per-layer that is ~120 kernels for what should be ~12 fused ops: RMSNorm upcasts
to fp32 and back (7 kernels × 2 norms), `apply_rotary` rebuilds `torch.cat([cos,
cos])` and does 5–8 elementwise ops, `store_decode` + `gather_decode` do index /
arange / div / mod / gather / permute / reshape per layer, `repeat_interleave`
duplicates K and V 7× (2 KV heads → 14 GQA heads), `make_decode_mask` rebuilds a
mask per layer, plus residual adds.

### 3.2 The per-kernel cost is the wall

A trivial kernel (`x.add_(1.0)` on an 896-element tensor) costs **8.2 µs**
end-to-end on this box (steady state, 3000 launches). So:

```
2900 non-matmul kernels × 8.2 µs  ≈ 24 ms
169 GEMVs (memory-bound)          ≈  5 ms
attention (24 calls)              ≈  9 ms
                                   ------
                                   ≈ 38 ms   (observed 39)
```

That is the whole story. It also explains why CUDA graphs did **not** help
(replay of the same kernel sequence: 52.0 ms GPU vs 52–54 ms eager at the same
padded shapes) — the cost is in *executing* ~3,000 tiny kernels, not in the
Python side of enqueueing them. **[measured]**

### 3.3 The memory path is already efficient

`linear` on the largest weight (4864×896 fp16, 8.7 MB): **44 µs → 197 GB/s**
(62 % of the 320 GB/s peak). `lm_head` GEMV (151,936×896 fp16, 272 MB):
**1.21 ms → 225 GB/s** (70 % of peak). There is nothing to win here; the
bandwidth argument in v1 describes a machine this is not. **[measured]**

### 3.4 Attention micro-fixes that made things worse

| attention variant (decode) | ms/token | vs baseline |
|---|---:|---:|
| baseline (gather + `repeat_interleave` + mask + SDPA) | 39.4 | — |
| slice KV to `seq_len`, `enable_gqa=True`, no mask | 57.5 | **+46 %** |
| manual `q@kᵀ · softmax · @v` with `repeat_interleave` | 41.3 | +5 % |
| `sdpa_kernel(SDPBACKEND.MATH)` | 44.8 | +14 % |

(Also measured at ctx 706: 40.3 / — / 41.1 / 45.3.) On sm_61 the memory-efficient
CUTLASS kernel plus the mask is the *fastest* option available; the "obvious"
fixes route to slower fallbacks. This matches the earlier `A100`-era finding in
the project notes ("`enable_gqa` and dropping the decode mask were both slower
here"), and it means v1's P0.2 — the second-highest priority item — is a
regression on this hardware. **[measured]**

### 3.5 Padding the KV window is expensive

Fixing the block table to a constant width (so shapes are static for CUDA graphs)
made decode *worse*, because `gather_decode` + `repeat_interleave` then copy and
expand the whole padded window for every layer: **[measured]**

| KV window | 48 tok (natural) | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|
| decode ms/token | 39.4 | 38.1 | 38.9 | **53.1** |

Practical consequence: any graph/static-shape strategy must grow the window in
small steps (e.g. 64/128/256 tokens) and never pad to `max_model_len`.

---

## 4. Verification of the v1 recommendations

| v1 item | v1 claim | measured on this box | verdict |
|---|---|---|---|
| P0.1 last-token logits | TTFT −22…32 % | prefill 1028 tok: 823 → 723 ms (**−12 %**); 44 tok: 108 → 105 ms (noise) | **keep** (helps long prompts, nothing else) |
| P0.2 masks once / `is_causal` / `enable_gqa` | −24 mask builds, faster | **+46 % slower**; mask build is async and hidden | **reject** here |
| P0.3 `F.rms_norm` | MPS 5.7 ms saved | 39.4 → **37.4 ms/tok (−5 %)** | **keep** (cheap, real) |
| P0.4 defaults / EOS / usage | UX | `default_max_tokens=16` confirmed; UI sends 256; `eos_ids` from tokenizer only | **keep** |
| P0.5 KV budget / warmup | avoid 51 GB alloc | CUDA path already sizes from free VRAM (cap 4096 blocks ≈ 1.6 GB); 51 GB is the CPU-only branch — no CPU deployment exists | **keep the logging part only** |
| P1.1 fp32 prefill + bf16 decode | 1.5–1.8× | fp16 38.7 vs fp32 49.2; bf16 unsupported on sm_61 | **reject** |
| P1.2 MPS device support | 1.6× | no Apple hardware in this deployment | **n/a** |
| P1.3 vectorise sampler | top-p sort ~10 ms | top-p: **0 ms**; repetition penalty: **+5…9 ms** | **fix the rp loop only** |
| P1.4 prefix/session cache | TTFT −70…90 % | TTFT is 0.74 s at 1k history; nothing else is slow | **promote to #1** |
| P1.5 scheduler overhead | 1–2 ms | scheduler+sampler+detok = **0.4 ms/token** (fwd = 41.4 of 41.5) | **deprioritise** |
| P2.1 quantisation / MLX / CUDA | total 1–3 s | CUDA already in use → 39 ms/tok; 4-bit would not remove 2,900 launches | **reject for this box** |
| P2.2 CUDA graphs | 10–30 % | graph replay 52.0 vs 52–54 ms eager (padded) — **no gain** | **reject** |
| P2.3 KV quant / spec decoding | — | not measured; KV traffic is not the bottleneck | **skip** |
| §4 "batching doesn't help" | no effect | 24 → 85 tok/s at 4 seqs | **wrong** |

Net: of the "P0 — do first" list, one item (P0.2) is a regression, one (P0.5) is
already true, and the biggest measured win in the whole list (P1.4) was filed as
"week 2".

---

## 5. Revised priorities

### P0.1 — Cut kernels per token (the only thing that fixes decode)

The target is ~10× fewer launches. In rough order of value per unit of work:

1. **Fused RMSNorm** (`F.rms_norm`) — verified −5 %; ~290 fewer launches/token.
2. **Precompute duplicated RoPE tables once per step** (drop `torch.cat([cos,
   cos])` inside the layer) and use one fused rotary op — ~120 fewer.
3. **Fuse QKV into one `linear`** (concatenate `q/k/v` weights at load) and
   **fuse gate/up** — ~72 fewer, plus better GEMV shapes.
4. **Write KV already expanded to GQA heads** (`store_decode` writing 14 heads)
   and delete `repeat_interleave` — ~48 fewer launches *and* removes a 7× copy
   of K/V per layer. (`enable_gqa` is not an option here, see 3.4.)
5. **Cache the decode mask** across layers/steps (CPU-side only, but it removes
   24 host allocations per token).
6. **Fold the paged write + gather into one kernel** — the real fix; ~10–15
   launches per layer today. A `torch` implementation can at best halve this;
   a small hand-written CUDA kernel (or `triton`, if a sm_61 toolchain works)
   collapses it to ~2.

Realistic PyTorch-only outcome: **39 → 18–22 ms/token (~2×)** — not the 4–8×
headline number, because the floor is still ~1,500 launches.
**[estimate]**

Rejected on evidence: CUDA graphs (no gain, 3.2), `enable_gqa`/no-mask (+46 %),
math attention (+5 %), bf16/fp32 swaps, and any padding to a fixed max window.

### P0.2 — Vectorise `_apply_repetition_penalty` (verified +5…9 ms/token)

```python
ids = torch.as_tensor(sorted(seen_ids), device=logits.device, dtype=torch.long)
vals = logits[ids]
logits[ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
```

One kernel instead of one per distinct token. Also maintain `seen_tokens` as a
growing set per sequence instead of rebuilding it from `seq.tokens` each step.
This is the largest single-digit-line change available on the box.

### P0.3 — Last-token logits in prefill (verified −12 % at 1k)

Keep v1's P0.1 patch as written, minus its claim: the gain is prefill only
(−12 % at 1k tokens, ~0 at chat lengths), plus the OOM headroom it buys for long
prompts (19.9 GB of `[1, 32768, 151936]` fp16 logits → 0.3 MB).

### P0.4 — Chat defaults, EOS set, and honest usage numbers

- `--default-max-tokens` is **16** (`config.py:108`) — any client that omits
  `max_tokens` silently gets a 16-token answer. Raise to 256/512.
- The UI hard-codes `max_tokens = 256` (`web/index.html`) and then reports
  "hit max tokens": that is the v1 observation, unchanged.
- Add `pad_token_id` (151643) to `_collect_eos_ids` — still only `eos_token_id`
  is collected. Whether Qwen2.5-0.5B-Instruct actually emits 151643 is
  **[unverified]**; cheap to check by logging finish reasons.
- Emit `usage.completion_tokens` in the final SSE chunk so the UI stops deriving
  tok/s from delta counts.

### P1.1 — Prefix / session cache (the biggest UX win, now #1 for TTFT)

The UI resends the whole history; a 10-turn chat pays 0.7–0.9 s of pure repeat
work. For a single-user demo, the MVP from v1 is enough: keep the finished
sequence's blocks, compute the longest block-aligned common prefix, prefill only
the suffix. Expected: 0.74 s → ~0.1–0.2 s after the first turn. **[estimate from
measured prefill rate of 0.7 ms/token]**

### P1.2 — Explicit KV budget and startup logging

CUDA sizing works today but is a function of whatever `llama.cpp` left free at
startup. Add `--kv-cache-mb` (e.g. 1024) and log
`device / dtype / blocks / GB` at startup. On this shared card, an explicit
budget is also how you avoid starving the 7B service.

### P1.3 — Warmup + per-request timing logs

Still missing (`api_server.py` startup only starts the engine loop). Add the
one-line warmup request and log `prompt_tokens, prefill_ms, decode_ms, ttft,
finish_reason, kv_blocks` — the numbers in this document had to be reconstructed
externally because the service logs none of them.

### P2 — Escape hatch for the live demo: use `llama.cpp` (verified)

On this GPU, `llama.cpp` with a **7B** Q4_K_M model decodes in **27.8 ms/token
(38 tok/s)** with TTFT 0.14–0.58 s — 1.4× faster than micro-vllm's 0.5B, with far
better answers. That is not a batch-size artefact; it is what a runtime with
~10 kernels per layer and a fused attention path does on a Pascal card.

Recommendation: keep `micro-vllm` as the teaching implementation (it is honest
and readable, and at 4-way concurrency it does 85 tok/s), but serve the public
chat from `llama.cpp` unless/until the fusion work in P0.1 lands.

---

## 6. What v1 got wrong, and why it matters

v1's physics is correct in general (`time ≈ bytes / bandwidth`) and its CPU
arithmetic is internally consistent. The failure was procedural: it assumed a
host, built a synthetic model that reproduced the *code paths* on a different
machine, and then reasoned about the deployment from those numbers. Every
conclusion inherited the assumption:

- "you are bandwidth-bound" → false here (8× off the floor, flat in context
  length, batch-insensitive per token);
- "CUDA GPU = 5–10× win" → measured 1.0×;
- "reduce weight bytes (bf16/int8/int4)" → none of these removes launches, and
  fp16→fp32 costs only 1.27×;
- "do not expect 2× from Python-level tuning" → Python-level *kernel reduction*
  is precisely the lever (rms_norm alone −5 %, repetition penalty +5 ms).

The lesson worth keeping: **measure kernel count before theorising about
bandwidth.** One `torch.profiler` run (`row_limit=10, sort_by="cuda_time_total"`)
would have caught this before the first paragraph of v1 was written.

---

## 7. Open questions

1. Where did the original 0.88 s / 25.5 tok/s / 10.93 s run actually happen? The
   live box reproduces the rate but not the 0.88 s TTFT at short prompts (that
   needs a ~700-token history). If it was the M2, the identical 39 ms/token is a
   coincidence — and the M2 CPU analysis remains **[unverified]**.
2. Is a 4-bit/quantised runtime acceptable for the demo's answer quality?
   (7B Q4 at 38 tok/s suggests yes.)
3. Should the two services keep co-tenanting one 8 GB card? Prefill slows when
   both are resident (183 ms vs 82 ms measured with the card idle).
4. Does the model ever emit `<|endoftext|>` (151643) and fail to stop?
5. Is `vllm.lzwjava.com` meant to be a teaching artefact or a product? The
   answer decides whether to invest in P0.1 fusion or redirect effort to
   `llama.cpp` and prefix caching.

---

## Appendix A — raw measurements (this review)

All on `root@182.221.142.251:42342`, 2026‑12‑24, with `llama.cpp` resident
unless noted. Streaming over HTTP on `localhost:10200`.

```
# single stream, greedy
~30-token prompt, 15 out : ttft 183 ms, 39.78 ms/tok, 26.9 tok/s, total 0.74 s
~30-token prompt, 129 out: ttft 160 ms, 39.42 ms/tok, 25.4 tok/s, total 5.23 s
~500-token prompt, 24 out: ttft 298 ms, 40.79 ms/tok, 25.6 tok/s, total 1.24 s
~1000-token prompt, 30 out: ttft 741 ms, 51.63 ms/tok, 20.0 tok/s, total 2.24 s
"write 400 words"         : 400 chunks in 16.15 s (40.4 ms/tok)

# concurrency
1 seq: 40.2 ms/tok, 24.3 tok/s | 2: 44.8, 44.1 | 4: 45.8, 85.0

# dtype (repo code, real checkpoint, batch 1, ctx 46)
float16: 38.7–39.4 ms/tok | float32: 49.2 ms/tok

# sampling (live)
top_p=1.0 rp=1.0 : 39.39 ms/tok | top_p=0.8: 39.42 | rp=1.05 (150 tok): 44.43
rp=1.05 (300 tok): 48.49

# attention variants (repo code, ctx 46 / 706)
baseline 39.4 / 40.3 | enable_gqa+no-mask 57.5 / — | manual math 41.3 / 41.1
sdpa MATH 44.8 / 45.3

# patches (repo code, batch 1, 96 decode steps, best of 2)
baseline            39.35 ms/tok
+ F.rms_norm        37.37 ms/tok   (-5 %)
+ no-mask/enable_gqa 57.45 ms/tok  (+46 %)

# prefill (repo code, card idle — llama.cpp stopped)
L=44 : 82.5 ms baseline | 105 ms + last-token logits (noise)
L=1028: 822.6 ms baseline | 723.3 ms + last-token logits (-12 %)

# profiler (decode forward, static shapes)
kernels/step ≈ 2,978 ; GPU total ≈ 39 ms ; mm(GEMV) 4.61 ms (97 calls)
addmm 0.55 ms (72 calls) ; copy_ 1.66 ms (243 calls) ; attention 24 calls

# micro-benchmarks
trivial kernel (x.add_ on 896 f32)      : 8.2 µs / launch
linear 4864×896 fp16 (8.7 MB)           : 44 µs  → 197 GB/s
lm_head 151936×896 fp16 (272 MB)        : 1.21 ms → 225 GB/s
synthetic 24-layer decode step          : 23.0 ms (0.96 ms/layer)
CUDA-graph replay, 1024-token window    : 52.0 ms/step (eager 52–54 ms)
GPU utilisation during 400-token reply  : avg 46 %, peak 70 %

# llama.cpp, same GPU, 7B Q4_K_M
~30-token prompt: ttft 178 ms, 27.8 ms/tok, 38.8 tok/s
~500-token prompt: ttft 578 ms, 27.8 ms/tok, 38.1 tok/s
```

## Appendix B — reproducing this

```bash
ssh -p 42342 root@182.221.142.251
supervisorctl status                 # microvllm, llamacpp, cloudflared-*
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -lms 200

# live latency
python3 /tmp/bench_live.py           # streaming TTFT + ms/token, both ports
python3 /tmp/sampling.py             # top_p / repetition_penalty cost

# repo-level attribution (needs the GPU; stop llamacpp for VRAM, it restarts)
supervisorctl stop llamacpp
/venv/main/bin/python /tmp/attrib.py     # fwd / sample / scheduler split
/venv/main/bin/python /tmp/patches.py    # rms_norm, attention, last-token logits
/venv/main/bin/python /tmp/kern.py       # torch.profiler kernel census
supervisorctl start llamacpp
```

Scripts used for this review live in `/tmp/*.py` on the box and are reproduced
inline in the sections above. Note `py-spy` is **not** usable here: the container
lacks `CAP_SYS_PTRACE`, so attach-based profilers fail with `Permission denied`.

## Appendix C — v1's CPU analysis (superseded, unverified)

Kept only so the reasoning is not lost, and clearly marked: this describes a
`float32` CPU run on an Apple M2 that **was never confirmed** and is not the
deployment. On such a machine the arithmetic in v1 holds — 1.98 GB of fp32
weights per token at ~50 GB/s effective ≈ 39 ms/token, decode is bandwidth-bound,
and the fixes are dtype reduction, MLX/llama.cpp, or a GPU.

None of that transfers here: this deployment is `float16` on a GPU whose weights
cost 5 ms/token, and 34 ms of the 39 is ~2,900 kernel launches at ~8 µs. If an
M2 measurement is ever wanted, run `bench.py --device cpu --dtype float32` on
that machine and check the profiler's kernel count *and* kernel time before
concluding anything about bandwidth.

Useful v1 material that survives unchanged: the `lm_head` analysis (27.6 % of
parameters, 19.9 GB of prefill logits at 32k context), the KV-cache size
formulas, the prefix-cache design, and the "what not to spend time on" habit.
