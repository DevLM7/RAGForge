"""Exact NumPy search, sparse BM25, rank fusion and reranking."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import islice
from math import log1p
from typing import Any

import numpy as np

from .config import RetrievalConfig, Similarity
from .embeddings import TOKEN, tokens
from .interfaces import Embedder, Matrix, Reranker, VectorStore
from .models import Chunk, Document, Metadata, Retrieved

MAX_SPARSE_TOKENS = 2_000_000


def similarity(matrix: Matrix, vector: Matrix, metric: Similarity = "cosine") -> Matrix:
    vector = np.asarray(vector, dtype=np.float32)
    if (
        matrix.ndim != 2
        or vector.ndim != 1
        or matrix.shape[1] != vector.shape[0]
        or not np.isfinite(matrix).all()
        or not np.isfinite(vector).all()
    ):
        raise ValueError("incompatible or non-finite vectors")
    if metric == "euclidean":
        return -np.linalg.norm(matrix - vector, axis=1)
    dot = matrix @ vector
    if metric == "dot":
        return dot
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    return np.divide(dot, denom, out=np.zeros_like(dot), where=denom != 0)


def matches(chunk: Chunk | Document, metadata: Metadata | None) -> bool:
    return not metadata or all(
        key in chunk.metadata and chunk.metadata[key] == value for key, value in metadata.items()
    )


def ranked(rows: Sequence[Retrieved]) -> list[Retrieved]:
    ordered = sorted(rows, key=lambda row: (-row.score, row.chunk.id))
    return [row.model_copy(update={"rank": rank}) for rank, row in enumerate(ordered, 1)]


class NumpyStore:
    def __init__(self, metric: Similarity = "cosine"):
        self.metric = metric
        self.chunks: list[Chunk] = []
        self.vectors: Matrix = np.empty((0, 0), dtype=np.float32)

    def replace(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        if (
            vectors.ndim != 2
            or len(vectors) != len(chunks)
            or len({chunk.id for chunk in chunks}) != len(chunks)
            or not np.isfinite(vectors).all()
            or (len(chunks) and not vectors.shape[1])
        ):
            raise ValueError("invalid index data")
        if self.chunks and chunks and self.vectors.shape[1] != vectors.shape[1]:
            raise ValueError("index embedding dimension mismatch")
        self.chunks = list(chunks)
        self.vectors = vectors.copy()

    def search(self, vector: Matrix, k: int, metadata: Metadata | None = None) -> list[Retrieved]:
        if not self.chunks or k < 1:
            return []
        selected = [i for i, chunk in enumerate(self.chunks) if matches(chunk, metadata)]
        scores = similarity(self.vectors[selected], vector, self.metric)
        return ranked(
            [
                Retrieved(
                    chunk=self.chunks[i], score=float(score), scores={self.metric: float(score)}
                )
                for i, score in zip(selected, scores, strict=True)
            ]
        )[:k]


class BM25:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        max_tokens: int | None = MAX_SPARSE_TOKENS,
    ):
        self.chunks = list(chunks)
        self.counts: list[Counter[str]] = []
        self.lengths: list[int] = []
        remaining = max_tokens
        for chunk in self.chunks:
            matches = TOKEN.finditer(chunk.text.casefold())
            limited = matches if remaining is None else islice(matches, remaining + 1)
            counts = Counter(match.group() for match in limited)
            length = counts.total()
            if remaining is not None:
                if length > remaining:
                    raise ValueError("sparse index token budget exceeded; reduce chunk overlap")
                remaining -= length
            self.counts.append(counts)
            self.lengths.append(length)
        self.average = (sum(self.lengths) / len(chunks) if chunks else 0) or 1
        self.df: Counter[str] = Counter(term for row in self.counts for term in row)
        self.k1, self.b = k1, b

    def search(self, query: str, k: int, metadata: Metadata | None = None) -> list[Retrieved]:
        terms = set(tokens(query))
        idfs = {
            term: log1p((len(self.chunks) - self.df[term] + 0.5) / (self.df[term] + 0.5))
            for term in sorted(terms)
            if term in self.df
        }
        results = []
        for chunk, counts, length in zip(self.chunks, self.counts, self.lengths, strict=True):
            if not matches(chunk, metadata):
                continue
            normalization = self.k1 * (1 - self.b + self.b * length / self.average)
            score = sum(
                idf * counts[term] * (self.k1 + 1) / (counts[term] + normalization)
                for term, idf in idfs.items()
                if counts[term]
            )
            if score:
                results.append(Retrieved(chunk=chunk, score=score, scores={"bm25": score}))
        return ranked(results)[:k]


def reciprocal_rank_fusion(*lists: Sequence[Retrieved], constant: int = 60) -> list[Retrieved]:
    if constant < 1:
        raise ValueError("fusion constant must be positive")
    fused: dict[str, Retrieved] = {}
    for results in lists:
        seen: set[str] = set()
        for rank, row in enumerate(results, 1):
            if row.chunk.id in seen:
                continue
            seen.add(row.chunk.id)
            previous = fused.get(row.chunk.id)
            score = 1 / (constant + rank) + (previous.score if previous else 0)
            scores = {**(previous.scores if previous else {}), **row.scores, "rrf": score}
            fused[row.chunk.id] = Retrieved(chunk=row.chunk, score=score, scores=scores)
    return ranked(list(fused.values()))


class HybridRetriever:
    def __init__(
        self, store: VectorStore, embedder: Embedder, sparse: BM25, config: RetrievalConfig
    ):
        self.store, self.embedder, self.sparse, self.config = store, embedder, sparse, config

    def retrieve(self, query: str, k: int, metadata: Metadata | None = None) -> list[Retrieved]:
        dense = []
        sparse = []
        if self.config.method != "bm25" and self.sparse.chunks:
            dense = self.store.search(self.embedder.encode([query])[0], k, metadata)
            dense = [
                r for r in dense if "euclidean" in r.scores or r.score > self.config.min_dense_score
            ]
        if self.config.method != "dense":
            sparse = self.sparse.search(query, k, metadata)
        if self.config.method == "hybrid":
            return reciprocal_rank_fusion(dense, sparse, constant=self.config.rrf_k)[:k]
        return dense or sparse


class OverlapReranker:
    def rank(self, query: str, results: Sequence[Retrieved]) -> list[Retrieved]:
        terms = set(tokens(query))
        rows = []
        for row in results:
            score = len(terms.intersection(tokens(row.chunk.text))) / max(1, len(terms))
            rows.append(
                row.model_copy(update={"score": score, "scores": {**row.scores, "overlap": score}})
            )
        return ranked(rows)


class CrossEncoderReranker:
    def __init__(self, model: str):
        self.model_name = model
        self._model: Any = None

    def rank(self, query: str, results: Sequence[Retrieved]) -> list[Retrieved]:
        if not results:
            return []
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise ValueError(
                    "install ragforge-toolkit[ml] for cross-encoder reranking"
                ) from error
            self._model = CrossEncoder(self.model_name, trust_remote_code=False)
        scores = self._model.predict([(query, result.chunk.text) for result in results])
        return ranked(
            [
                Retrieved(
                    chunk=row.chunk,
                    score=float(score),
                    scores={**row.scores, "cross_encoder": float(score)},
                )
                for row, score in zip(results, scores, strict=True)
            ]
        )


def make_reranker(config: RetrievalConfig) -> Reranker | None:
    if config.reranker == "overlap":
        return OverlapReranker()
    if config.reranker == "cross-encoder":
        return CrossEncoderReranker(config.reranker_model)
    return None
