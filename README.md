# micro-vllm

A minimal, from-scratch re-implementation of the core ideas behind [vLLM](https://github.com/vllm-project/vllm) — small enough to read in one sitting, but functionally a real LLM serving engine.

## What it implements

- **PagedAttention** — the KV cache is a pool of fixed-size blocks ("pages"). Each
  sequence holds a *block table* of non-contiguous physical blocks instead of one
  contiguous buffer, eliminating per-sequence memory fragmentation.
- **Continuous batching** — one engine loop mixes prefill of newly-arrived requests
  with decode of already-running requests every step, so tokens from different
  requests are generated in the same GPU kernel launch.
- **Prefill / decode split** — prefill attends over the full prompt (causal),
  decode attends over a single token (gathered pages).
- **OpenAI-compatible API** — `/v1/chat/completions`, `/v1/completions`,
  `/v1/models`, `/health`, with SSE streaming.
- **Sampling** — temperature, top-k, top-p, repetition penalty, stop strings/tokens.

## Layout

```
micro_vllm/
  config.py       EngineArgs / ModelConfig
  paged_attn.py   BlockManager + paged store/gather kernels (the "paging")
  model.py        Llama/Qwen-style decoder with paged attention, RoPE, GQA
  sampler.py      SamplingParams + sampling kernels
  scheduler.py    Sequence state + continuous-batching scheduler
  engine.py       LLMEngine (sync) + AsyncLLMEngine (streaming loop)
  api_server.py   FastAPI OpenAI-compatible server
  web/index.html  single-file chat UI served at /
  __main__.py     CLI
```

## Run

```bash
# install deps (torch, transformers, safetensors, fastapi, uvicorn, pydantic)
pip install -r requirements.txt

# offline generation
python -m micro_vllm generate --model Qwen/Qwen2.5-0.5B-Instruct \
    --prompt "The capital of France is" --max-tokens 32

# OpenAI-compatible server
python -m micro_vllm serve --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Say hello in three words."}],
    "max_tokens": 32,
    "temperature": 0.7
  }'
```

## Chat UI

The server also serves a tiny single-file chat page (no build step, no deps) at
`/` — open <http://localhost:8000/> once `serve` is running.
Live instance: <https://vllm.lzwjava.com/> (Qwen2.5-0.5B-Instruct, fp16). It streams tokens
over SSE, keeps multi-turn history, and shows TTFT / tok-per-second / total time per reply.

## Benchmark

`bench.py` measures engine startup, prefill/decode throughput, TTFT/TPOT, the
speedup from continuous batching (vs. running requests one at a time), and an
optional HuggingFace `transformers.generate()` baseline.

```bash
# 32 concurrent requests, 256-token prompts, 128 new tokens each
python bench.py --model Qwen/Qwen2.5-0.5B-Instruct --concurrency 32 \
    --prompt-len 256 --max-tokens 128 --prefill-only --compare-hf
```

Useful flags: `--concurrency`, `--prompt-len`, `--max-tokens`,
`--no-sequential`, `--prefill-only`, `--compare-hf`, `--json out.json`,
`--gpu-memory-utilization` (lower it if a large prefill batch OOMs — the prefill
forward materializes logits for every prompt token).

## Scope / simplifications vs. real vLLM

- **Attention kernel**: pages are *gathered* into a contiguous tensor before
  `scaled_dot_product_attention` (which dispatches to a fused flash/mem-efficient
  kernel). Real vLLM uses dedicated fused paged-attention kernels (no gather).
- **No prefix caching / beam search / speculative decoding / quantization / CPU
  offload / CUDA graphs** — the scheduler handles the single-sequence-per-request
  (`n=1`) case.
- **Architectures**: Llama-2/3, Qwen2/Qwen2.5/Qwen3, Mistral-class models (RMSNorm
  + SwiGLU + GQA + RoPE). It does *not* do tensor parallelism or quantization.
- **Chunked prefill** is not implemented; a single prefill batch is admitted per
  step, bounded by `--max-num-batched-tokens`.

## Key knobs

| flag | meaning |
|------|---------|
| `--model` | HF model path or id |
| `--max-num-batched-tokens` | max prompt tokens prefilled per step |
| `--max-num-seqs` | max concurrently running sequences |
| `--block-size` | KV-cache page size in tokens |
| `--gpu-memory-utilization` | fraction of free GPU memory for the KV cache |
| `--max-model-len` | max sequence length |
