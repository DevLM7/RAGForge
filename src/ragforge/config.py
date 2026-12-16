"""Validated JSON/YAML configuration and atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import Field, model_validator
from typing_extensions import Self

from .models import Model

Strategy = Literal["fixed", "token", "sliding", "recursive", "semantic"]
Similarity = Literal["cosine", "dot", "euclidean"]


def validate_service_url(url: str, *, authenticated: bool = False) -> None:
    target = urlsplit(url)
    if target.username is not None or target.password is not None:
        raise ValueError("Configure service credentials separately from the URL")
    if authenticated and (target.scheme != "https" or not target.hostname):
        raise ValueError("Provider authentication requires verified HTTPS")


class LoaderConfig(Model):
    max_bytes: int = Field(default=8_388_608, ge=1024, le=33_554_432)
    max_files: int = Field(default=100, ge=1, le=1000)
    max_chars: int = Field(default=500_000, ge=100, le=2_000_000)
    max_pages: int = Field(default=100, ge=1, le=500)
    ocr: bool = False
    allow_urls: bool = False
    url_hosts: tuple[str, ...] = ()


class ChunkConfig(Model):
    strategy: Strategy = "recursive"
    size: int = Field(default=350, ge=1, le=4000)
    overlap: int = Field(default=45, ge=0)
    threshold: float = Field(default=0.2, ge=-1, le=1)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than chunk size")
        return self


class EmbeddingConfig(Model):
    provider: Literal["hash", "sentence-transformers", "openai", "compatible", "ollama"] = "hash"
    model: str = Field(default="", max_length=200)
    dimensions: int = Field(default=384, ge=8, le=8192)
    batch_size: int = Field(default=32, ge=1, le=128)
    cache_size: int = Field(default=256, ge=0, le=2048)


class StoreConfig(Model):
    backend: Literal["numpy", "faiss", "chroma", "qdrant"] = "numpy"
    metric: Similarity = "cosine"
    path: str | None = None


class RetrievalConfig(Model):
    method: Literal["dense", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=4, ge=1, le=50)
    candidates: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    reranker: Literal["none", "overlap", "cross-encoder"] = "none"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    min_dense_score: float = 0.0

    @model_validator(mode="after")
    def check_candidates(self) -> Self:
        if self.candidates < self.top_k:
            raise ValueError("candidate count must be at least top_k")
        return self


class GenerationConfig(Model):
    provider: Literal[
        "mock", "extractive", "ollama", "openai", "gemini", "anthropic", "compatible"
    ] = "mock"
    model: str = Field(default="", max_length=200)
    temperature: float = Field(default=0.1, ge=0, le=1)
    max_tokens: int = Field(default=400, ge=1, le=8192)
    context_tokens: int = Field(default=3000, ge=32, le=32_000)
    timeout: float = Field(default=45.0, gt=0, le=120)
    retries: int = Field(default=1, ge=0, le=3)
    history_turns: int = Field(default=3, ge=0, le=10)
    prompt_style: Literal["concise", "detailed"] = "concise"

    @model_validator(mode="after")
    def require_model(self) -> Self:
        if self.provider not in {"mock", "extractive"} and not self.model.strip():
            raise ValueError("a model is required for a live generation provider")
        return self


class PipelineConfig(Model):
    loader: LoaderConfig = Field(default_factory=LoaderConfig)
    preprocessing: Literal["clean", "identity"] = "clean"
    chunking: ChunkConfig = Field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        path = Path(path)
        with path.open(encoding="utf-8") as stream:
            text = stream.read(65_537)
        if len(text) > 65_536:
            raise ValueError("configuration exceeds 64 KiB")
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        elif path.suffix.lower() in {".yml", ".yaml"}:
            data = yaml.safe_load(text)
        else:
            raise ValueError("configuration must use .yaml, .yml or .json")
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix.lower() not in {".json", ".yaml", ".yml"}:
            raise ValueError("configuration must use .yaml, .yml or .json")
        atomic_text(
            path,
            self.model_dump_json(indent=2) if path.suffix.lower() == ".json" else self.to_yaml(),
        )


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".ragforge-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
