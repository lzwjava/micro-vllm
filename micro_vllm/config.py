"""Configuration dataclasses for micro-vllm."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional


def resolve_model_path(model_id: str) -> str:
    """Resolve a model id to a local directory.

    Accepts either a local path (containing ``config.json``) or a HuggingFace
    hub id such as ``Qwen/Qwen2.5-0.5B-Instruct``.  Hub ids are resolved from the
    local cache first (no network), falling back to a download.
    """
    if os.path.isfile(os.path.join(model_id, "config.json")):
        return model_id
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise FileNotFoundError(
            f"'{model_id}' is not a local model directory and huggingface_hub "
            "is not installed to download it. Pass a local path or install "
            "huggingface_hub (pip install huggingface_hub)."
        ) from e
    try:
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return snapshot_download(model_id)


@dataclass
class ModelConfig:
    """Resolved model configuration (architecture + derived sizes)."""

    model: str
    dtype: str = "auto"          # "auto" | "float16" | "bfloat16" | "float32"
    max_model_len: int = 32768
    block_size: int = 16         # tokens per KV-cache block (the "page" size)

    # ---- derived from config.json ----
    hidden_size: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    num_hidden_layers: int = 0
    intermediate_size: int = 0
    vocab_size: int = 0
    head_dim: int = 0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    qkv_bias: bool = False
    model_type: str = ""

    @property
    def num_blocks_per_seq(self) -> int:
        return (self.max_model_len + self.block_size - 1) // self.block_size

    def resolve_dtype(self):
        import torch

        if self.dtype == "auto":
            self.dtype = "bfloat16" if torch.cuda.is_available() else "float32"
        return getattr(torch, self.dtype)

    def load(self) -> "ModelConfig":
        self.model = resolve_model_path(self.model)
        path = os.path.join(self.model, "config.json")
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.hidden_size = int(cfg["hidden_size"])
        self.num_attention_heads = int(cfg["num_attention_heads"])
        self.num_key_value_heads = int(cfg.get("num_key_value_heads", self.num_attention_heads))
        self.num_hidden_layers = int(cfg["num_hidden_layers"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.vocab_size = int(cfg["vocab_size"])
        # Some models (Qwen3) specify head_dim explicitly and it may differ
        # from hidden_size // num_attention_heads.
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
        self.model_type = str(cfg.get("model_type", ""))
        self.max_model_len = min(self.max_model_len, int(cfg.get("max_position_embeddings", self.max_model_len)))
        return self


@dataclass
class EngineArgs:
    """CLI / engine arguments (mirrors a tiny subset of vLLM's EngineArgs)."""

    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer: Optional[str] = None
    dtype: str = "auto"
    max_model_len: int = 32768
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 64
    block_size: int = 16
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = True          # no CUDA graphs / compilation
    device: str = "cuda"
    # server
    host: str = "127.0.0.1"
    port: int = 8000
    served_model_name: Optional[str] = None
    # misc
    default_max_tokens: int = 16

    def to_model_config(self) -> ModelConfig:
        return ModelConfig(
            model=self.model,
            dtype=self.dtype,
            max_model_len=self.max_model_len,
            block_size=self.block_size,
        ).load()
