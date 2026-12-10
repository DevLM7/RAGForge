"""Structural contracts for SDK components."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .models import Chunk, Citation, Document, Generated, Metadata, Response, Retrieved, Turn

Matrix = NDArray[np.float32]


class DocumentLoader(Protocol):
    def load(self, source: str) -> Iterable[Document]: ...


class Preprocessor(Protocol):
    def __call__(self, document: Document) -> Document: ...


class Chunker(Protocol):
    def split(self, document: Document) -> list[Chunk]: ...


class Embedder(Protocol):
    @property
    def identity(self) -> str: ...
    def encode(self, texts: Sequence[str]) -> Matrix: ...


class VectorStore(Protocol):
    def replace(self, chunks: Sequence[Chunk], vectors: Matrix) -> None: ...
    def search(
        self, vector: Matrix, k: int, metadata: Metadata | None = None
    ) -> list[Retrieved]: ...


class Retriever(Protocol):
    def retrieve(self, query: str, k: int, metadata: Metadata | None = None) -> list[Retrieved]: ...


class Reranker(Protocol):
    def rank(self, query: str, results: Sequence[Retrieved]) -> list[Retrieved]: ...


class PromptBuilder(Protocol):
    def build(
        self, question: str, results: Sequence[Retrieved], history: Sequence[Turn]
    ) -> tuple[str, str, list[Citation]]: ...


class Generator(Protocol):
    @property
    def name(self) -> str: ...
    def generate(self, system: str, prompt: str, sources: Sequence[Citation]) -> Generated: ...


class StreamingGenerator(Generator, Protocol):
    def stream(self, system: str, prompt: str, sources: Sequence[Citation]) -> Iterator[str]: ...


class Pipeline(Protocol):
    def query(
        self, question: str, *, metadata: Metadata | None = None, history: Sequence[Turn] = ()
    ) -> Response: ...


class EvaluationMetric(Protocol):
    def __call__(self, ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float: ...
