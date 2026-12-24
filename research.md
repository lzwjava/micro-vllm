# micro-vllm Performance & Quality Research

**Observed metric**

```
ttft 0.88s · 25.5 tok/s · total 10.93s · hit max tokens
```

Model: Qwen2.5-0.5B-Instruct. Assumed host: MacBook Air M2, 16 GB RAM,
PyTorch 2.11, macOS 27.3, CPU fallback (`--device cuda` silently falls back to
CPU, `dtype=auto` becomes `float32`).

> **Measurement note.** The local HuggingFace cache contains only the tokenizer
> and config for Qwen2.5-0.5B, not the weights. To profile the actual code paths
> I built a synthetic model with the exact Qwen2.5-0.5B dimensions (24 layers,
> hidden 896, 14 heads, 2 KV heads, head_dim 64, vocab 151936, 0.494 B params)
> and random weights, then ran the real `micro-vllm` modules. Numbers marked
> **measured** below are from that harness; they are directional, not a
> replacement for benchmarking the real checkpoint with real prompts.

---

## 0. TL;DR

The current numbers are **exactly what a memory-bandwidth-bound CPU `float32`
decode looks like**:

- 10.93 s total − 0.88 s TTFT = **10.05 s for 256 tokens ≈ 39.3 ms/token**.
- Qwen2.5-0.5B has **0.494 B params × 4 bytes = 1.98 GB of weights read per token**.
- 1.98 GB / 0.0393 s ≈ **50 GB/s effective bandwidth**. The M2 has ~100 GB/s
  peak CPU bandwidth, so ~50 % efficiency is normal for a PyTorch GEMV.

That means the single most important fact is:

> **On CPU `float32`, decode speed is set by weight bytes ÷ memory bandwidth.
> Kernel micro-optimisations cannot fix it. You must reduce weight bytes
> (bf16 / int8 / int4), use the GPU/Metal, or use a different runtime.**

The three highest-leverage directions are:

1. **Stop computing `lm_head` for every prompt token** (prefill/TTFT + OOM fix).
2. **Reduce decode weight bytes** — either phase-specialised bf16 decode on CPU,
   or use MLX / llama.cpp / a CUDA GPU for the live demo.
3. **Add prefix caching** — multi-turn chats currently re-prefill the whole
   history every turn; this is why TTFT is 0.88 s. Reusing KV blocks can cut
   that by 5–10×.

Expected trajectory (single 256-token answer):

| Configuration | TTFT | decode | total | notes |
|---|---:|---:|---:|---|
| Current (CPU fp32) | 0.88 s | 39 ms/tok | 10.9 s | bandwidth-bound |
| + P0 fixes (last-token logits, masks, rms_norm, defaults, warmup) | 0.65–0.75 s | 37–39 ms/tok | 10.0–10.5 s | TTFT win, decode barely moves |
| + CPU fp32 prefill / bf16 decode (two copies) | 0.65–0.75 s | **22–26 ms/tok** | **6.5–7.5 s** | best CPU-only decode |
| + MPS fp16 + kernel fixes | **0.3–0.5 s** | 29–33 ms/tok | 7.8–8.8 s | better prefill, modest decode |
| + prefix caching | **0.1–0.2 s** on later turns | same | same | biggest chat UX win |
| MLX / llama.cpp 4-bit (estimate) | 0.05–0.2 s | 3–10 ms/tok | **1–3 s** | different runtime |
| CUDA GPU bf16 (estimate) | 0.05–0.1 s | 3–8 ms/tok | 1–3 s | easiest big win if available |

**Do not expect 2× from Python-level tuning alone.** The decode step is reading
~1 GB–2 GB of weights per token. That is the wall.

---

## 1. What the metric actually means

### 1.1 Decomposition

```
total 10.93 s
├── TTFT 0.88 s          (prefill + first token + queue/HTTP)
└── decode 10.05 s       (255–256 subsequent tokens)
      ≈ 39.3 ms/token
```

The UI computes `tok/s = chunks / (total − ttft)`, so 25.5 tok/s is consistent
with 256 generated chunks.

### 1.2 Why 39 ms/token is plausible on this machine

| dtype | bytes/param | weight bytes/token | theory @50 GB/s | theory @100 GB/s |
|---|---:|---:|---:|---:|
| fp32 | 4 | 1.98 GB | 39.5 ms | 19.8 ms |
| fp16 / bf16 | 2 | 0.99 GB | 19.8 ms | 9.9 ms |
| int8 | 1 | 0.49 GB | 9.9 ms | 4.9 ms |
| int4 | 0.5 | 0.25 GB | 4.9 ms | 2.5 ms |

Add 20–50 % for attention, sampling, Python, and imperfect bandwidth. The
observed 39.3 ms/token is essentially the fp32 row at ~50 GB/s.

The `lm_head` is **136 M params (27.6 % of the model)** because Qwen2.5-0.5B
ties embeddings. Every decode token reads that 272 MB (bf16) / 544 MB (fp32)
weight matrix. You cannot avoid it without quantisation or vocabulary pruning.

### 1.3 Prefill scaling (measured, CPU fp32)

| prompt tokens | current prefill | last-token-logits only | saving |
|---:|---:|---:|---:|
| 30 | 110–120 ms | 94 ms | ~22 % |
| 128 | 201–210 ms | 162 ms | ~23 % |
| 256 | 316–375 ms | 256 ms | ~32 % |
| 512 | 595–619 ms | 479 ms | ~23 % |
| 1024 | 1188 ms | — | — |

At ~1.2 ms/prompt-token on CPU fp32, **0.88 s TTFT corresponds to roughly
700 prompt tokens**, or to a cold start / memory-pressure effect. A 30-token
chat prompt should prefill in ~100 ms. So before optimising, measure:

- cold vs warm TTFT (first request after server start is often 5–10× slower),
- actual prompt token count (multi-turn history?),
- peak RSS / swap during the request,
- server-side prefill time vs total TTFT.

The web UI only shows client-side wall time, which includes network and any
server blocking.

### 1.4 "hit max tokens" is a product/quality issue, not a speed bug

The UI default is `max_tokens = 256`. The model did not emit EOS before the
limit, so the reply was truncated. Options:

- raise the default to 512 (costs ~2× total time at the same tok/s),
- add a concise system prompt ("Answer concisely, under ~150 words"),
- add a "Continue" button / continuation support,
- check whether the model emits `<|endoftext|>` (151643) but the engine only
  stops on EOS 151645; add `pad_token_id` to the stop set,
- Qwen2.5 recommended sampling (`top_k=20`, `top_p=0.8`,
  `repetition_penalty=1.05`) often reduces rambling.

Also note: `EngineArgs.default_max_tokens = 16`. Any OpenAI client that omits
`max_tokens` gets a 16-token answer and `finish_reason="length"`. That is a bug
for a chat server.

---

## 2. Where the time goes (measured / profiled)

### 2.1 Decode breakdown

Approximate per-token cost on this Mac, CPU fp32:

| component | measured | notes |
|---|---:|---|
| 24 × (QKV + O + MLP) linears + `lm_head` | 26.0 + 9.6 ms | ~36 ms, bandwidth-bound |
| attention SDPA (24 layers) | ~2–3 ms | context ~30–300 tokens |
| `RMSNorm` (48 calls) | ~0.5 ms | cheap on CPU |
| masks (24 × `make_decode_mask`) | ~0.2–0.5 ms | should be built once |
| `gather_decode` + `store_decode` | ~2–3 ms | copies KV pages every layer |
| sampling (temperature + softmax + multinomial) | ~2 ms | per token, per sequence |
| tokenizer / engine / scheduling | <1 ms | small on CPU |
| **total** | **44–48 ms** | current synthetic run |

Key point: **~75–80 % of decode is reading weights.** GQA, masks, and fused
kernels are secondary on CPU. On MPS, per-op overhead is larger, so they matter
more.

### 2.2 Prefill breakdown

For a prompt of length `L`:

- model body: `2 × 0.358 B × L` FLOPs,
- **`lm_head` over all L positions: `2 × 0.136 B × L` FLOPs (27.6 % of total)**,
- then the engine throws away all but `logits[:, seq_lens-1]`.

The current code:

```python
# model.py
h = self.model(...)                       # [b, L, hidden]
return F.linear(h, embed.weight)          # [b, L, vocab]  <-- huge
```

For L = 32768 this is `[1, 32768, 151936]` fp32 ≈ **19.9 GB** of logits. That is
the "prefill OOM" warning in the README. Fixing it is both a speed and a memory
fix.

Also in the current code, `make_causal_mask` / `make_decode_mask` are called
**inside every layer** (24 times per step). For long prompts the causal mask is
`[b, 1, L, L]` bool — at 32k tokens that is 1 GB per mask allocation (freed each
layer, but still expensive). Build it once per step, or skip it entirely for
single-sequence causal prefill (`is_causal=True`) and for single-sequence decode
after slicing K/V to the real sequence length.

### 2.3 KV cache default is dangerously large

Current non-CUDA path in `engine.py`:

```python
n = cfg.num_blocks_per_seq * max_num_seqs     # 2048 × 64 = 131072 blocks
```

With Qwen2.5-0.5B:

| max_model_len | max_num_seqs | blocks | KV fp32 | KV fp16 |
|---:|---:|---:|---:|---:|
| 32768 | 64 | 131072 | **51.5 GB** | **25.8 GB** |
| 8192 | 8 | 4096 | 1.61 GB | 0.81 GB |
| 4096 | 8 | 2048 | 0.81 GB | 0.40 GB |
| 4096 | 16 | 4096 | 1.61 GB | 0.81 GB |

On a 16 GB Mac this is at best virtual-memory overcommit and at worst swap /
memory pressure. Even if it "works", it is a red flag. Log the actual allocation
at startup and budget it.

### 2.4 Cold start / warmup

`create_app` starts the engine loop but never runs a dummy request. The first
real request pays lazy allocation, kernel initialisation, tokenizer warmup, and
possibly MPS/CPU kernel compilation. A tiny warmup at startup is cheap and makes
the first TTFT representative.

---

## 3. Prioritised recommendations

### P0 — low risk, do first

#### P0.1 Compute `lm_head` only for the last prefill token

**Impact:** 22–32 % lower TTFT, 99 % less prefill logits memory, eliminates the
long-prompt OOM. **Effort:** small. **Risk:** low.

```python
# micro_vllm/model.py
class LlamaQwenForCausalLM(nn.Module):
    def forward(self, input_ids, positions, cos, sin,
                k_caches, v_caches, block_table, seq_lens, prefill):
        h = self.model(input_ids, positions, cos, sin,
                       k_caches, v_caches, block_table, seq_lens, prefill)
        if prefill:
            b = h.shape[0]
            # [b, hidden] — only the token that will produce the first new token
            h = h[torch.arange(b, device=h.device), seq_lens - 1]
            return F.linear(h, self.model.embed_tokens.weight)   # [b, vocab]
        return F.linear(h, self.model.embed_tokens.weight)       # [b, 1, vocab]
```

```python
# micro_vllm/engine.py — prefill branch
logits = self.runner.forward(pb.input_ids, pb.positions, pb.block_table,
                             pb.seq_lens, prefill=True)
# logits is now [b, vocab]
tokens = sample(logits, [s.sampling_params for s in pb.seqs],
                [s.tokens for s in pb.seqs])
```

Remove the old `last = logits[arange(b), seq_lens - 1]` indexing.

Measured on CPU fp32: 512-token prefill 619 → 479 ms; 256-token 375 → 256 ms;
30-token 120 → 94 ms.

#### P0.2 Build attention masks once per step, and skip them when possible

**Impact:** removes 24× mask construction, enables fused/flash SDPA on CUDA,
cuts long-prompt memory. **Effort:** medium-small. **Risk:** low.

Two levels:

1. **Quick cache version** — in `paged_attn.py`, memoise masks by
   `(kind, tuple(seq_lens.tolist()), total, device)`. This is a 5-line change and
   removes the 24× recomputation.
2. **Proper version** — compute `mask` once in `ModelRunner.forward`, pass it
   through `Qwen2Model` → `DecoderLayer` → `Attention`. For a single sequence:
   - prefill without padding: `F.scaled_dot_product_attention(q, k, v,
     is_causal=True)` and `mask=None`;
   - decode: after `gather_decode`, slice `k`/`v` to `seq_lens[0]` and call SDPA
     with no mask.

At 32k context, the causal mask is `[1,1,32768,32768]` bool ≈ 1 GB; skipping it
also removes a major OOM source.

#### P0.3 Use `F.rms_norm` instead of the manual fp32 upcast

**Impact:** on MPS, 0.129 ms → 0.011 ms per norm; 48 norms/token ≈ **5.7 ms/token
saved (~15 %)**. On CPU, small but positive. **Effort:** tiny. **Risk:** low.

```python
# micro_vllm/model.py
class RMSNorm(nn.Module):
    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
```

Keep the old path as a fallback for older PyTorch. Check numerically against the
current implementation; `F.rms_norm` is fused and may internally use fp32
accumulation.

#### P0.4 Fix "hit max tokens" and API defaults

**Impact:** UX/quality; avoids accidental 16-token truncation. **Effort:** tiny.

- `EngineArgs.default_max_tokens = 256` (or 512), same in `__main__.py`.
- When `max_tokens` is omitted, use `min(512, max_model_len - len(prompt_ids))`.
- Add `pad_token_id` (151643) to `_collect_eos_ids`; Qwen can emit
  `<|endoftext|>` as well as `<|im_end|>`.
- Add a concise system prompt by default (or a UI toggle):
  `"You are a helpful assistant. Answer concisely and directly."`
- Add `usage` to the final streaming chunk and let the UI compute tok/s from
  exact `completion_tokens` instead of counting SSE deltas.
- Show a clearer message: `hit max tokens — increase max tokens or ask for a
  shorter answer`.

Qwen2.5 recommended sampling for instruct models: `temperature=0.7`,
`top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`. But see P1.3: fix top-p
sampling before using `top_p=0.8`, because the current full-vocab sort costs
~10 ms/token on CPU.

#### P0.5 Warmup and honest KV budgeting

**Impact:** first-request TTFT, memory pressure. **Effort:** small.

```python
# api_server.py — startup
@app.on_event("startup")
async def _startup():
    engine.start()
    # Warm up kernels/allocator/tokenizer; discard output.
    sp = SamplingParams(max_tokens=1, temperature=0)
    warm = engine.tokenizer.encode("Hello", add_special_tokens=False)
    async for _ in engine.generate("__warmup__", warm, sp):
        pass
```

```python
# engine.py — non-CUDA budget instead of max_model_len * max_num_seqs
def _compute_num_blocks(cfg, device, gpu_util, max_num_seqs):
    dtype_bytes = cfg.resolve_dtype().itemsize
    block_bytes = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads
                   * cfg.block_size * cfg.head_dim * dtype_bytes)
    if device.startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(device)
        budget = free * gpu_util
    elif device == "mps":
        budget = torch.mps.recommended_max_memory() * gpu_util
    else:
        import os
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        budget = total * gpu_util          # e.g. 0.15 on a 16 GB Mac
    n = int(budget / block_bytes)
    cap = cfg.num_blocks_per_seq * max_num_seqs
    return max(1, min(n, cap))
```

Better: add an explicit `--kv-cache-mb 2048` flag and use that for CPU/MPS.
Log:

```
[micro-vllm] device=cpu dtype=float32 KV=2048 blocks (0.81 GB)
```

For a 16 GB M2, 1–2 GB of KV is plenty for a chat demo. If you keep 32k context,
reduce `max_num_seqs` or cap context.

---

### P1 — bigger wins, moderate effort

#### P1.1 CPU phase-specialised precision: fp32 prefill + bf16 decode

**Impact:** ~1.5–1.8× decode on CPU, while keeping fp32 prefill speed.
**Effort:** medium. **Risk:** medium (two model copies, dtype plumbing).

Why: CPU `bf16` decode measured **25.5 ms/token vs 44–48 ms/token fp32** — the
weights are half the bytes. But CPU `bf16` prefill is terrible in this code
(1.1 s for 128 tokens vs 0.21 s fp32; 4–5 s for 512 tokens). So:

- keep an **fp32 model copy for prefill** (fast prompt processing),
- keep a **bf16 model copy for decode** (small weight bytes per token),
- store the KV cache in **bf16**; prefill writes casted KV, decode reads/writes
  bf16.

On 16 GB this costs ~2 GB (fp32) + ~1 GB (bf16) + 1–2 GB KV ≈ 4–5 GB. For 0.5B
it fits. For 1.5B it becomes tight; use MLX instead.

Sketch:

```python
class ModelRunner:
    def __init__(...):
        self.prefill_model = build_model(dtype=torch.float32)
        self.decode_model  = build_model(dtype=torch.bfloat16)  # same state_dict
        self.dtype = torch.bfloat16                              # KV cache dtype

    def forward(..., prefill):
        model = self.prefill_model if prefill else self.decode_model
        return model(...)
```

`store_prefill` will cast fp32 K/V into the bf16 cache automatically. The decode
model then gathers bf16 K/V. Sampling casts logits to fp32 as it already does.
This is a pragmatic CPU-only optimisation; it is not “clean” vLLM design, but it
attacks the exact bottleneck.

**Alternative:** if prompts are short and TTFT is less important, simply run
everything in bf16 on CPU: decode 1.7× faster, prefill 4× slower. Measure both.

#### P1.2 Add MPS device support (with kernel fixes, not blindly)

**Impact:** on this Mac, baseline MPS fp16 is only **37.6 ms/token vs 47.9 ms
CPU fp32 (1.27×)**. With fused RMSNorm + GQA + no-mask + fused projections it
reaches **~29.5 ms/token (1.62×)**, and prefill is 2–3× faster. **Effort:**
medium. **Risk:** medium (MPS op coverage, memory budgeting).

Why not blindly: the naive code launches hundreds of tiny kernels per token and
MPS per-op overhead is high. The win comes from combining:

- `device=auto` → `mps` when available,
- `dtype=auto` → `float16` on MPS (not fp32),
- `F.rms_norm`,
- no per-layer masks / `is_causal`,
- optional `enable_gqa=True`,
- MPS memory budget via `torch.mps.recommended_max_memory()`.

Sketch:

```python
def resolve_device(requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return requested

def resolve_dtype(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    if device == "cuda":
        return "bfloat16"
    if device == "mps":
        return "float16"
    return "float32"
```

Also update `bench.py`: it currently forces `device="cpu"` and `dtype="float32"`
on Mac, so it never measures MPS.

Caveat: `torch.compile` on MPS currently fails with
`RuntimeError: float64 is not supported by MPS`; on this Mac CPU compile also
fails at link time (`arm64e.tbd` / CLT toolchain). Do not depend on compile.

#### P1.3 Sampling: vectorise repetition penalty and avoid full-vocab top-p sort

**Impact:** ~1–2 ms/token normally; **~8–10 ms/token** if a user sets
`top_p < 1` (the current code sorts 151,936 floats every token). **Effort:**
small.

Current problems in `sampler.py`:

- `_apply_repetition_penalty` loops over every token ID in Python, one tiny
  tensor op per token. Vectorise:

```python
ids = torch.as_tensor(sorted(seen_ids), device=logits.device, dtype=torch.long)
vals = logits[ids]
logits[ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
```

- `_top_p_filter` does a full `torch.sort` over the vocabulary. Pre-filter to
  the top `max(top_k, 1024)` candidates, then sort only those. The discarded
  probability mass is negligible.
- `logits.float().clone()` is an unnecessary copy when logits are already fp32;
  `logits.float()` returns a new tensor for fp16/bf16. If you mutate it, that is
  fine because logits are not reused.
- Batch the final `.item()` calls: sample all sequences, then `.tolist()` once.
- Maintain a `seen_tokens: set[int]` incrementally per sequence instead of
  rebuilding it from the full token list every step.

#### P1.4 Prefix caching / session cache (the biggest multi-turn win)

**Impact:** later chat turns stop re-prefilling the whole history. If 0.88 s is
mostly a ~700-token history, TTFT can drop to ~0.1–0.2 s. **Effort:** large.
**Risk:** medium (block ref-counting, eviction, correctness).

Why: the web UI sends the full conversation every turn. `micro-vllm` treats each
turn as a brand-new request and recomputes all past tokens. At ~1.2 ms/token on
CPU, a 700-token history costs ~0.84 s of pure repeated work.

Simple MVP (single-user chat):

- add `session_id` to the API/UI; the UI generates a UUID per conversation,
- keep the finished sequence's token list and KV block table after generation
  instead of freeing the blocks,
- on the next request, compute the longest common prefix between the new prompt
  and the cached tokens (block-aligned),
- reuse the cached block table for the prefix, allocate new blocks for the
  suffix, and prefill only the suffix.

Proper prefix caching (multi-user):

- hash each full block of token IDs → physical block ID,
- maintain `ref_count` and LRU eviction,
- only cache full blocks; the last partial block is always private,
- on prefill, find the longest cached block chain; write only the suffix KV,
- for suffix queries, gather the full K/V (cached prefix + new suffix) and use a
  rectangular causal mask `key_pos <= prefix_len + query_pos`.

Expected: for a 700-token history + 30 new tokens, prefill body work drops from
~840 ms to ~100 ms; attention over the cached prefix remains, but it is much
cheaper than recomputing all layers.

#### P1.5 Scheduler / engine overhead

**Impact:** small on CPU (~1–2 ms/token), larger on MPS/CUDA where CPU→device
copies and syncs cost more. **Effort:** small.

- `build_decode_batch` rebuilds `seq_lens`, `input_ids`, `positions`,
  `_pad_block_table` every token. Keep persistent tensors and update in place;
  rebuild the block table only when a new block is allocated (every
  `block_size` tokens).
- Replace `.item()` calls in prefill loops with one `.tolist()`.
- Precompute duplicated RoPE `cos`/`sin` once per step (or precompute the
  duplicated layout at init) instead of `torch.cat([cos, cos])` inside
  `apply_rotary` for every layer.
- Remove the per-token `tokenizer.decode([tok])` in the engine; use an
  incremental detokenizer in the API. The API currently re-decodes the full
  `full_ids` every token (`O(n²)`); measured at only 3.7 ms for 256 tokens, but
  it becomes visible at 4k tokens.
- For concurrent users, consider running `engine.step()` in a worker thread so
  the asyncio event loop is not blocked for 30–40 ms at a time.

#### P1.6 Chunked prefill (for long prompts / concurrency)

Not needed for a single 30-token chat message, but important for 8k–32k prompts
and multiple users. Split a long prompt into chunks bounded by
`max_num_batched_tokens`, mix chunks with decode steps, and cap the prefill
logits (already fixed by P0.1). This keeps inter-token latency predictable and
avoids one giant prefill blocking everyone.

---

### P2 — maximum speed / different runtime

#### P2.1 Quantisation, MLX, llama.cpp, or a CUDA GPU

If the goal is a fast live demo on this 16 GB M2, the honest answer is: **use a
Metal-native runtime with 4-bit weights**, not pure PyTorch CPU.

**MLX (recommended for Mac):**

```bash
pip install mlx-lm
# 0.5B 4-bit
mlx_lm.generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --prompt "Hello" --max-tokens 256
# OpenAI-compatible server
mlx_lm.server --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8080
```

**llama.cpp (Metal):**

```bash
brew install llama.cpp
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8080 -ngl 99
```

Expected on an M2: 0.5B 4-bit can be several times faster than the current
25 tok/s; 1.5B 4-bit often gives better answer quality at similar or better
speed than 0.5B fp32. Measure, don't trust estimates.

**CUDA GPU:** the current engine already uses bf16 on CUDA and sizes KV from
free memory. Running the same micro-vllm on an L4/T4/A10 will be a 5–10× win and
requires almost no code changes. For production, use vLLM/SGLang instead.

**If you want to keep pure PyTorch on CPU:** PyTorch dynamic int8 quantisation
failed on this ARM Mac with `NoQEngine`, and MPS has no quantised matmul path.
So int8/int4 inside micro-vllm is a research project, not a quick win.

#### P2.2 CUDA graphs / `torch.compile`

Only worth it on CUDA. On this Mac:
- MPS compile fails with `float64 is not supported by MPS`,
- CPU compile fails at link time due to the local CLT/SDK toolchain.

The existing `enforce_eager` flag is unused; a future version could capture
decode graphs for fixed batch sizes (the vLLM approach). Expect 10–30 % decode
improvement on CUDA, not a solution to the CPU bandwidth wall.

#### P2.3 KV cache quantisation / speculative decoding

- KV int8/fp8 reduces memory and long-context bandwidth; at 256-token contexts
  the KV is only ~3 MB, so it is not the decode bottleneck.
- Speculative decoding helps on GPU when the draft model is much cheaper; on CPU
  the extra compute usually loses to the memory-bound target model.

---

## 4. What *not* to spend time on (measured)

| Idea | Result |
|---|---|
| Fused QKV + fused gate/up on CPU | **Slower** in this code path: 100 ms/token vs 48 ms, likely due to split views + `repeat_interleave`. Only revisit on CUDA with GQA. |
| Tokenizer `O(n²)` decode | Only 3.7 ms for 256 tokens; not the bottleneck. Fix for 4k outputs, not for this metric. |
| Thread count tuning | 4 threads ≈ 44.6 ms vs 8 threads ≈ 47.2 ms (~5 %). Minor. |
| MPS without kernel fixes | 37.6 ms/token vs 47.9 CPU fp32; only 1.27×. The per-op overhead eats the bandwidth advantage. |
| Buying more RAM | Helps KV capacity, not weight bandwidth. MLX/GPU is a better spend. |
| Increasing `max_num_seqs` for one user | No effect; continuous batching does not help a single stream. |
| `torch.compile` on this Mac | Currently fails (MPS float64, CPU linker). Don't block on it. |

---

## 5. Benchmark plan

### 5.1 Add a single-stream "chat" mode to `bench.py`

The current benchmark uses 32 concurrent requests and measures throughput; the
UI metric is single-stream latency. Add:

```bash
python bench.py --model Qwen/Qwen2.5-0.5B-Instruct \
  --device auto --mode chat --prompt-len 30 --max-tokens 256 --repeat 5
```

Report median/p95 for:

- TTFT (ms),
- TPOT (ms/token),
- total (s),
- output tok/s,
- prefill tok/s,
- KV cache GB,
- peak RSS / MPS memory,
- cold first request vs warm.

Run prompt lengths `30 / 256 / 700 / 1024` to expose the multi-turn prefill
problem and the benefit of prefix caching.

### 5.2 Acceptance criteria

| Change | Target |
|---|---|
| P0.1 last-token logits | TTFT −20–30 %; prefill logits memory −99 %; no OOM at 8k |
| P0.2 masks | no per-layer mask allocations; `is_causal` path for b=1 |
| P0.3 `F.rms_norm` | MPS decode −5 ms/token; no quality regression |
| P0.4 defaults/EOS/usage | no accidental 16-token truncation; accurate UI tok/s |
| P0.5 KV budget/warmup | KV < 2 GB on 16 GB Mac; warm TTFT stable |
| P1.1 CPU bf16 decode | decode 39 → 22–26 ms/token; prefill unchanged |
| P1.2 MPS | decode 29–33 ms/token; TTFT −50 % |
| P1.3 sampling | top-p < 1 no longer costs ~10 ms/token |
| P1.4 prefix cache | later-turn TTFT −70–90 % |
| P2.1 MLX/CUDA | total 1–3 s for 256 tokens |

### 5.3 Instrument first

Before changing code, log per request:

```
prompt_tokens, generated_tokens, prefill_ms, first_decode_ms,
steady_decode_ms, sample_ms, detokenize_ms, ttft_ms, total_ms,
finish_reason, kv_blocks_used, rss_gb
```

That will tell you whether 0.88 s is a 700-token history, a cold start, or
memory pressure. Without this, you may optimise the wrong thing.

---

## 6. Suggested implementation order

**Day 1**

1. Add server-side timing and KV allocation logging; run warm vs cold.
2. P0.1 last-token logits (biggest clear win, fixes OOM).
3. P0.3 `F.rms_norm`.
4. P0.2 mask cache / no-mask fast path.
5. P0.4 defaults, EOS, concise prompt, usage in SSE.
6. P0.5 warmup + KV budget.

**Week 1**

7. P1.1 CPU fp32-prefill / bf16-decode experiment (measure memory and quality).
8. P1.2 MPS auto-device (with kernel fixes).
9. P1.3 sampling vectorisation / top-p prefilter.
10. P1.5 scheduler tensor caching.
11. Add single-stream chat benchmark and compare all variants.

**Week 2**

12. P1.4 prefix/session cache MVP for the chat UI.
13. Compare MLX / llama.cpp / CUDA against the optimised micro-vllm.
14. Decide: keep micro-vllm as the teaching implementation and use MLX/CUDA for
    the live demo, or invest in chunked prefill + CUDA graphs.

---

## 7. Open questions

1. Is the 0.88 s TTFT from a cold start or a ~700-token multi-turn history?
2. Is the live instance on CPU or GPU? The README says fp16; local auto-dtype is
   fp32. These produce very different numbers.
3. Is the default 51 GB KV allocation actually active on the 16 GB Mac? Check
   `vm_stat`, swap, and the startup log.
4. Does the model ever emit `<|endoftext|>` (151643) and fail to stop?
5. What is more important: keeping pure PyTorch for learning, or maximum speed
   for the demo?
6. What answer length is acceptable? 256 tokens at 25 tok/s is already 10 s;
   conciseness is a product decision.

---

## Appendix A — formulas

```
decode_time_lower_bound ≈ params × bytes_per_param / effective_bandwidth
prefill_flops ≈ 2 × params × prompt_len
             + 2 × prompt_len × hidden × vocab        # full lm_head (remove)
kv_bytes ≈ 2 × layers × kv_heads × seq_len × head_dim × dtype_bytes
blocks ≈ ceil(max_model_len / block_size) × max_num_seqs
```

For Qwen2.5-0.5B:

```
params        = 0.494 B
lm_head       = 0.136 B (27.6 %)
fp32 weights  = 1.98 GB
bf16 weights  = 0.99 GB
KV/token      = 12,288 bytes fp16  (24 layers × 2 KV heads × 64 × 2 × 2)
default KV    = 51.5 GB fp32 / 25.8 GB fp16
```

---

## Appendix B — quick patch checklist

```text
[ ] model.py: prefill returns only last-token logits
[ ] engine.py: prefill branch uses [b, vocab] directly
[ ] model.py: RMSNorm -> F.rms_norm
[ ] paged_attn.py / model.py: mask built once per step, is_causal for b=1
[ ] engine.py: KV blocks from a memory budget, not max_model_len × max_num_seqs
[ ] engine.py: log device/dtype/KV GB at startup
[ ] api_server.py: warmup on startup
[ ] api_server.py: default max_tokens 256/512; add pad_token_id to EOS
[ ] api_server.py: usage in final SSE chunk; UI uses completion_tokens
[ ] api_server.py: concise system prompt / max-token warning
[ ] sampler.py: vectorise repetition penalty; prefilter top-p; no clone
[ ] bench.py: --device auto, --mode chat, single-stream prompt lengths
[ ] Optional: CPU fp32-prefill + bf16-decode two-copy experiment
[ ] Optional: MPS auto-device + F.rms_norm + no-mask + GQA
[ ] Optional: session/prefix cache for multi-turn TTFT
[ ] Optional: MLX / llama.cpp / CUDA comparison for the live demo
```
