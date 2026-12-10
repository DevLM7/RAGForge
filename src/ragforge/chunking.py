"""Chunk span algorithms. Offsets are relative to the preprocessed document."""

from __future__ import annotations

import re
from collections.abc import Iterator

import numpy as np

from .config import ChunkConfig
from .embeddings import TOKEN
from .interfaces import Embedder
from .models import Chunk, Document

SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def clean(document: Document) -> Document:
    text = document.text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    text = re.sub(r"[ \t]+", " ", text)
    return document.model_copy(update={"text": text.strip()})


def identity(document: Document) -> Document:
    return document


class TextChunker:
    def __init__(self, config: ChunkConfig, embedder: Embedder | None = None):
        self.config = config
        self.embedder = embedder
        if config.strategy == "semantic" and embedder is None:
            raise ValueError("semantic chunking requires an embedder")

    def split(self, document: Document) -> list[Chunk]:
        return [
            Chunk.span(document, start, end)
            for start, end in self.spans(document.text)
            if document.text[start:end].strip()
        ]

    def spans(self, text: str) -> Iterator[tuple[int, int]]:
        cfg = self.config
        if not text.strip():
            return
        if cfg.strategy == "token":
            words = list(TOKEN.finditer(text))
            for start in range(0, len(words), cfg.size - cfg.overlap):
                end = min(len(words), start + cfg.size)
                yield (
                    words[start].start() if start else 0,
                    (len(text) if end == len(words) else words[end].start()),
                )
                if end == len(words):
                    break
            if not words:
                yield from self._windows(text, set())
            return
        if cfg.strategy == "semantic":
            yield from self._windows(text, self._semantic_boundaries(text))
        else:
            yield from self._windows(text, set())

    def _windows(self, text: str, boundaries: set[int]) -> Iterator[tuple[int, int]]:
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
                    end = max(
                        (point for point in range(minimum, end + 1) if point in boundaries),
                        default=end,
                    )
            yield start, end
            if end == len(text):
                break
            start = end - (cfg.overlap if cfg.strategy != "fixed" else 0)

    def _semantic_boundaries(self, text: str) -> set[int]:
        offsets = [0, *(match.end() for match in SENTENCE_END.finditer(text)), len(text)]
        if len(offsets) <= 3:
            return set()
        assert self.embedder is not None
        segments = [text[a : min(b, a + self.config.size)] for a, b in zip(offsets, offsets[1:])]
        vectors = self.embedder.encode(segments)
        norms = np.linalg.norm(vectors, axis=1)
        similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)
        denominators = norms[:-1] * norms[1:]
        np.divide(similarity, denominators, out=similarity, where=denominators != 0)
        return {
            point
            for point, score in zip(offsets[1:-1], similarity, strict=True)
            if score < self.config.threshold
        }
