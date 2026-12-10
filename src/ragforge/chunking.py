"""Chunk span algorithms. Offsets are relative to the preprocessed document."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

import numpy as np

from .config import ChunkConfig
from .embeddings import TOKEN
from .interfaces import Embedder, Matrix
from .models import Chunk, Document

SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")
MAX_CHUNKS = 12_000
MAX_CHUNK_CHARS = MAX_CHUNKS * 4_000
MAX_SEMANTIC_SEGMENTS = 50_000
SEMANTIC_BATCH_SIZE = 64


def clean(document: Document) -> Document:
    text = document.text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    text = re.sub(r"[ \t]+", " ", text)
    return document.model_copy(update={"text": text.strip()})


def identity(document: Document) -> Document:
    return document


@dataclass
class ChunkBudget:
    chunks: int = MAX_CHUNKS
    chars: int = MAX_CHUNK_CHARS
    sentences: int = MAX_SEMANTIC_SEGMENTS

    def consume_chunk(self) -> None:
        if self.chunks <= 0:
            raise ValueError("index chunk limit reached; increase chunk size")
        self.chunks -= 1

    def consume_text(self, length: int) -> None:
        if length > self.chars:
            raise ValueError("index chunk text budget exceeded; reduce chunk overlap")
        self.chars -= length


class TextChunker:
    def __init__(self, config: ChunkConfig, embedder: Embedder | None = None):
        self.config = config
        self.embedder = embedder
        if config.strategy == "semantic" and embedder is None:
            raise ValueError("semantic chunking requires an embedder")

    def split(self, document: Document) -> list[Chunk]:
        return list(self.iter_chunks(document))

    def iter_chunks(
        self,
        document: Document,
        *,
        budget: ChunkBudget | None = None,
    ) -> Iterator[Chunk]:
        work = budget if budget is not None else ChunkBudget()
        if not document.text.strip():
            return
        if work.chunks <= 0:
            raise ValueError("index chunk limit reached; increase chunk size")
        if len(document.text) > work.chars:
            raise ValueError("index chunk text budget exceeded; reduce chunk overlap")
        fingerprint = document.fingerprint
        spans = self.spans(document.text) if budget is None else self._spans(document.text, work)
        for start, end in spans:
            work.consume_text(end - start)
            if not document.text[start:end].strip():
                continue
            work.consume_chunk()
            yield Chunk.span(document, start, end, fingerprint=fingerprint)

    def spans(self, text: str) -> Iterator[tuple[int, int]]:
        return self._spans(text, ChunkBudget())

    def _spans(self, text: str, budget: ChunkBudget) -> Iterator[tuple[int, int]]:
        cfg = self.config
        if not text.strip():
            return
        if cfg.strategy == "token":
            yield from self._token_windows(text)
        elif cfg.strategy == "semantic":
            yield from self._windows(text, self._semantic_boundaries(text, budget))
        else:
            yield from self._windows(text, [])

    def _token_windows(self, text: str) -> Iterator[tuple[int, int]]:
        cfg = self.config
        starts = (match.start() for match in TOKEN.finditer(text))
        window = deque(islice(starts, cfg.size + 1))
        if not window:
            yield from self._windows(text, [])
            return
        start = 0
        while len(window) > cfg.size:
            yield start, window[-1]
            for _ in range(cfg.size - cfg.overlap):
                window.popleft()
            start = window[0]
            window.extend(islice(starts, cfg.size + 1 - len(window)))
        yield start, len(text)

    def _windows(self, text: str, boundaries: list[int]) -> Iterator[tuple[int, int]]:
        cfg = self.config
        start = 0
        while start < len(text):
            end = min(start + cfg.size, len(text))
            if end < len(text):
                minimum = start + max(cfg.overlap + 1, cfg.size // 2)
                if cfg.strategy == "recursive":
                    for separator in ("\n\n", "\n", ". ", " "):
                        choice = text.rfind(separator, minimum, end)
                        if choice >= 0:
                            end = choice + len(separator)
                            break
                elif boundaries:
                    position = bisect_right(boundaries, end)
                    if position and boundaries[position - 1] >= minimum:
                        end = boundaries[position - 1]
            yield start, end
            if end == len(text):
                break
            start = end - (cfg.overlap if cfg.strategy != "fixed" else 0)

    def _semantic_boundaries(self, text: str, budget: ChunkBudget) -> list[int]:
        endings = (match.end() for match in SENTENCE_END.finditer(text))
        offsets = [0, *islice(endings, max(2, budget.sentences))]
        offsets.append(len(text))
        if len(offsets) <= 3:
            return []
        count = len(offsets) - 1
        if count > budget.sentences:
            raise ValueError("semantic chunking sentence limit exceeded; use fewer sentences")
        budget.sentences -= count
        assert self.embedder is not None
        boundaries: list[int] = []
        previous: Matrix | None = None
        for start in range(0, len(offsets) - 1, SEMANTIC_BATCH_SIZE):
            end = min(start + SEMANTIC_BATCH_SIZE, len(offsets) - 1)
            segments = [
                text[a : min(b, a + self.config.size)]
                for a, b in zip(offsets[start:end], offsets[start + 1 : end + 1], strict=True)
            ]
            vectors = self.embedder.encode(segments)
            if previous is not None:
                vectors = np.concatenate((previous, vectors))
            norms = np.linalg.norm(vectors, axis=1)
            similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)
            denominators = norms[:-1] * norms[1:]
            np.divide(similarity, denominators, out=similarity, where=denominators != 0)
            boundaries.extend(
                point
                for point, score in zip(offsets[max(start, 1) : end], similarity, strict=True)
                if score < self.config.threshold
            )
            previous = vectors[-1:].copy()
        return boundaries
