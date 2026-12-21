"""CLI entry point: ``python -m micro_vllm serve ...`` or ``... generate ...``."""
from __future__ import annotations

import argparse

from .config import EngineArgs


def _add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-batched-tokens", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--default-max-tokens", type=int, default=16)


def main() -> None:
    parser = argparse.ArgumentParser(description="micro-vllm: a minimal vLLM")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the OpenAI-compatible API server")
    _add_engine_args(serve)
    serve.add_argument("--host", type=str, default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", type=str, default=None)

    gen = sub.add_parser("generate", help="Generate from a prompt (offline)")
    _add_engine_args(gen)
    gen.add_argument("--prompt", type=str, required=True)
    gen.add_argument("--max-tokens", type=int, default=None)
    gen.add_argument("--temperature", type=float, default=0.7)
    gen.add_argument("--top-p", type=float, default=1.0)
    gen.add_argument("--top-k", type=int, default=-1)

    args = parser.parse_args()
    eargs = EngineArgs(**{k: v for k, v in vars(args).items() if k in EngineArgs.__dataclass_fields__})

    if args.command == "serve":
        from .api_server import run_server

        run_server(eargs)
    elif args.command == "generate":
        _offline_generate(eargs, args)


def _offline_generate(eargs: EngineArgs, args) -> None:
    import asyncio

    from .engine import AsyncLLMEngine
    from .sampler import SamplingParams

    async def run():
        engine = AsyncLLMEngine(eargs)
        engine.start()
        ids = [int(x) for x in engine.tokenizer.encode(args.prompt, add_special_tokens=False)]
        sp = SamplingParams(
            max_tokens=args.max_tokens if args.max_tokens is not None else eargs.default_max_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        )
        print(args.prompt, end="", flush=True)
        async for o in engine.generate("offline", ids, sp):
            if o.token_id is not None:
                print(o.token_text, end="", flush=True)
        print()

    asyncio.run(run())


if __name__ == "__main__":
    main()
