"""OpenAI-compatible HTTP API (chat + completions) with SSE streaming."""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import AsyncIterator, List, Optional, Union

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import EngineArgs
from .engine import AsyncLLMEngine, RequestOutput
from .sampler import SamplingParams


# --------------------------------------------------------------------------- pydantic

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = -1
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    stream: Optional[bool] = False
    n: Optional[int] = 1
    seed: Optional[int] = None


class CompletionRequest(BaseModel):
    model: str
    prompt: Union[str, List[int]]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = -1
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    stream: Optional[bool] = False
    echo: Optional[bool] = False
    n: Optional[int] = 1
    seed: Optional[int] = None


def _sampling_params(req, engine: AsyncLLMEngine) -> SamplingParams:
    return SamplingParams(
        max_tokens=req.max_tokens if req.max_tokens is not None else engine.engine.args.default_max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        seed=req.seed,
    )


# --------------------------------------------------------------------------- helpers

def _tokenize_chat(engine: AsyncLLMEngine, messages: List[ChatMessage]) -> List[int]:
    msgs = [{"role": m.role, "content": m.content} for m in messages]
    out = engine.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if isinstance(out, Mapping):
        out = out["input_ids"]
    return [int(x) for x in out]


def _tokenize_prompt(engine: AsyncLLMEngine, prompt: Union[str, List[int]]) -> List[int]:
    if isinstance(prompt, list):
        return [int(x) for x in prompt]
    return [int(x) for x in engine.tokenizer.encode(prompt, add_special_tokens=False)]


def _fmt_reason(r: Optional[str]) -> Optional[str]:
    if r in ("stop", "length"):
        return r
    return "stop" if r is None else "stop"


# --------------------------------------------------------------------------- chat

async def _stream_chat(engine: AsyncLLMEngine, model: str, prompt_ids: List[int], sp: SamplingParams) -> AsyncIterator[str]:
    rid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    full_ids: List[int] = []
    prev_text = ""

    def sse(obj: dict) -> str:
        return f"data: {json.dumps(obj)}\n\n"

    # first chunk: role
    yield sse({
        "id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    })

    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
            new_text = engine.tokenizer.decode(full_ids, skip_special_tokens=True)
            delta = new_text[len(prev_text):]
            prev_text = new_text
            yield sse({
                "id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
            })
        if o.finish_reason is not None:
            yield sse({
                "id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": _fmt_reason(o.finish_reason)}],
            })
    yield "data: [DONE]\n\n"


async def _chat_response(engine: AsyncLLMEngine, model: str, prompt_ids: List[int], sp: SamplingParams) -> dict:
    rid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    full_ids: List[int] = []
    finish = None
    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
        if o.finish_reason is not None:
            finish = o.finish_reason
    text = engine.tokenizer.decode(full_ids, skip_special_tokens=True)
    return {
        "id": rid, "object": "chat.completion", "created": created, "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": _fmt_reason(finish),
        }],
        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(full_ids),
                  "total_tokens": len(prompt_ids) + len(full_ids)},
    }


# --------------------------------------------------------------------------- completions

async def _stream_completion(engine: AsyncLLMEngine, model: str, prompt_ids: List[int], sp: SamplingParams, echo: bool) -> AsyncIterator[str]:
    rid = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    full_ids: List[int] = []
    prompt_text = engine.tokenizer.decode(prompt_ids, skip_special_tokens=True) if echo else ""
    prev_text = prompt_text

    def sse(obj: dict) -> str:
        return f"data: {json.dumps(obj)}\n\n"

    if echo:
        yield sse({
            "id": rid, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": prompt_text, "finish_reason": None}],
        })

    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
            gen_text = engine.tokenizer.decode(full_ids, skip_special_tokens=True)
            full_text = prompt_text + gen_text
            delta = full_text[len(prev_text):]
            prev_text = full_text
            yield sse({
                "id": rid, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": delta, "finish_reason": None}],
            })
        if o.finish_reason is not None:
            yield sse({
                "id": rid, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": _fmt_reason(o.finish_reason)}],
            })
    yield "data: [DONE]\n\n"


async def _completion_response(engine: AsyncLLMEngine, model: str, prompt_ids: List[int], sp: SamplingParams, echo: bool) -> dict:
    rid = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    full_ids: List[int] = []
    finish = None
    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
        if o.finish_reason is not None:
            finish = o.finish_reason
    text = engine.tokenizer.decode(full_ids, skip_special_tokens=True)
    if echo:
        text = engine.tokenizer.decode(prompt_ids, skip_special_tokens=True) + text
    return {
        "id": rid, "object": "text_completion", "created": created, "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": _fmt_reason(finish)}],
        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(full_ids),
                  "total_tokens": len(prompt_ids) + len(full_ids)},
    }


# --------------------------------------------------------------------------- app

_WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(args: EngineArgs) -> FastAPI:
    app = FastAPI(title="micro-vllm", version="0.1.0")
    engine = AsyncLLMEngine(args)
    model = args.served_model_name or args.model

    @app.on_event("startup")
    async def _startup():
        engine.start()

    @app.get("/", include_in_schema=False)
    @app.get("/chat", include_in_schema=False)
    async def chat_ui():
        # Minimal single-file chat page, served from the same origin (no CORS, no deps).
        return FileResponse(_WEB_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": model, "object": "model", "created": int(time.time()),
                      "owned_by": "micro-vllm"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        prompt_ids = _tokenize_chat(engine, req.messages)
        sp = _sampling_params(req, engine)
        if req.stream:
            return StreamingResponse(_stream_chat(engine, model, prompt_ids, sp), media_type="text/event-stream")
        return JSONResponse(await _chat_response(engine, model, prompt_ids, sp))

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_ids = _tokenize_prompt(engine, req.prompt)
        sp = _sampling_params(req, engine)
        if req.stream:
            return StreamingResponse(_stream_completion(engine, model, prompt_ids, sp, req.echo), media_type="text/event-stream")
        return JSONResponse(await _completion_response(engine, model, prompt_ids, sp, req.echo))

    @app.post("/generate")
    async def generate(req: CompletionRequest):
        # Simple non-OpenAI endpoint for quick testing.
        prompt_ids = _tokenize_prompt(engine, req.prompt)
        sp = _sampling_params(req, engine)
        out = await _completion_response(engine, model, prompt_ids, sp, req.echo)
        return JSONResponse({"text": out["choices"][0]["text"]})

    return app


def run_server(args: EngineArgs) -> None:
    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
