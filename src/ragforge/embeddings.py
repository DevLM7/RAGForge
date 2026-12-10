"""Deterministic lexical features and optional neural/HTTP embedding providers."""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from collections.abc import Sequence
from hashlib import blake2b
from threading import RLock
from typing import Any

import httpx
import numpy as np

from .config import EmbeddingConfig, validate_service_url
from .interfaces import Embedder, Matrix

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


class HashEmbedder:
    """Signed feature hashing with token and adjacent-token features."""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions
        self.identity = f"hash:unigram-bigram-v1:{dimensions}"

    def encode(self, texts: Sequence[str]) -> Matrix:
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            words = tokens(text)
            features = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
            for feature in features:
                key = int.from_bytes(blake2b(feature.encode(), digest_size=8).digest(), "big")
                vectors[row, (key >> 1) % self.dimensions] += 1 if key & 1 else -1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=vectors, where=norms != 0)


class SentenceEmbedder:
    def __init__(self, model: str, batch_size: int = 32):
        self.model_name = model
        self.batch_size = batch_size
        self.identity = f"sentence-transformers:{model}"
        self._model: Any = None

    def encode(self, texts: Sequence[str]) -> Matrix:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ValueError("install ragforge-toolkit[ml] for neural embeddings") from error
            self._model = SentenceTransformer(self.model_name, trust_remote_code=False)
        return np.asarray(
            self._model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True),
            dtype=np.float32,
        )


class HTTPEmbedder:
    def __init__(self, cfg: EmbeddingConfig):
        self.ollama = cfg.provider == "ollama"
        self.model = cfg.model or ("nomic-embed-text" if self.ollama else "text-embedding-3-small")
        if cfg.provider == "compatible":
            self.base = os.environ.get("RAGFORGE_OPENAI_BASE_URL", "").rstrip("/")
            if not self.base:
                raise ValueError("set RAGFORGE_OPENAI_BASE_URL for a compatible endpoint")
            self.key = os.environ.get("RAGFORGE_OPENAI_API_KEY", "")
        elif self.ollama:
            self.base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            self.key = os.environ.get("OLLAMA_API_KEY", "")
        else:
            self.base = "https://api.openai.com/v1"
            self.key = os.environ.get("OPENAI_API_KEY", "")
            if not self.key:
                raise ValueError("set OPENAI_API_KEY for OpenAI embeddings")
        validate_service_url(self.base, authenticated=bool(self.key))
        self.identity = f"{cfg.provider}:{self.base}:{self.model}"

    def encode(self, texts: Sequence[str]) -> Matrix:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            response = httpx.post(
                self.base + ("/api/embed" if self.ollama else "/embeddings"),
                headers=headers,
                json={"model": self.model, "input": list(texts)},
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()
            rows = (
                data["embeddings"]
                if self.ollama
                else [
                    item["embedding"]
                    for item in sorted(data["data"], key=lambda item: item["index"])
                ]
            )
            return np.asarray(rows, dtype=np.float32)
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
            raise ValueError("embedding provider request failed") from error


class CachedEmbedder:
    def __init__(self, embedder: Embedder, size: int, batch_size: int):
        self.embedder = embedder
        self.identity = embedder.identity
        self.size = size
        self.batch_size = batch_size
        self.cache: OrderedDict[str, Matrix] = OrderedDict()
        self.dimension: int | None = None
        self._lock = RLock()

    def encode(self, texts: Sequence[str]) -> Matrix:
        with self._lock:
            if not texts:
                return np.empty((0, self.dimension or 0), dtype=np.float32)
            found = {}
            for text in dict.fromkeys(texts):
                if text in self.cache:
                    self.cache.move_to_end(text)
                    found[text] = self.cache[text]
            missing = [text for text in dict.fromkeys(texts) if text not in found]
            for start in range(0, len(missing), self.batch_size):
                batch = missing[start : start + self.batch_size]
                vectors = np.asarray(self.embedder.encode(batch), dtype=np.float32)
                if (
                    vectors.ndim != 2
                    or vectors.shape[0] != len(batch)
                    or not vectors.shape[1]
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError("embedding provider returned an invalid matrix")
                if self.dimension not in (None, vectors.shape[1]):
                    raise ValueError("embedding dimensions changed")
                self.dimension = vectors.shape[1]
                for text, vector in zip(batch, vectors, strict=True):
                    found[text] = vector.copy()
                    if self.size:
                        self.cache[text] = found[text]
                        if len(self.cache) > self.size:
                            self.cache.popitem(last=False)
            return np.stack([found[text] for text in texts])


def make_embedder(cfg: EmbeddingConfig) -> Embedder:
    implementation: Embedder
    if cfg.provider == "hash":
        implementation = HashEmbedder(cfg.dimensions)
    elif cfg.provider == "sentence-transformers":
        implementation = SentenceEmbedder(
            cfg.model or "sentence-transformers/all-MiniLM-L6-v2", cfg.batch_size
        )
    else:
        implementation = HTTPEmbedder(cfg)
    return CachedEmbedder(implementation, cfg.cache_size, cfg.batch_size)
