"""Optional adapters. The portable SDK snapshot owns durable corpus state."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any
from uuid import uuid4
from weakref import finalize

import numpy as np

from .config import StoreConfig, validate_service_url
from .interfaces import Matrix, VectorStore
from .models import Chunk, Metadata, Retrieved
from .retrieval import NumpyStore, matches, ranked


def normalized(vectors: Matrix) -> Matrix:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.ascontiguousarray(
        np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
    )


class IndexedStore(NumpyStore):
    def __init__(self, config: StoreConfig):
        super().__init__(config.metric)
        self.backend = config.backend
        self.driver: Any
        self.index: Any = None
        self.chroma_cleanup: finalize | None = None
        try:
            if self.backend == "faiss":
                import faiss

                self.driver = faiss
            elif self.backend == "chroma":
                import chromadb
                from chromadb.config import Settings

                settings = Settings(anonymized_telemetry=False)
                host = os.environ.get("RAGFORGE_CHROMA_HOST", "").strip()
                if host:
                    validate_service_url(host if "://" in host else f"//{host}")
                    token = os.environ.get("RAGFORGE_CHROMA_TOKEN", "")
                    authenticated = bool(token or settings.chroma_client_auth_provider)
                    tls = (
                        host.startswith("https://") or os.environ.get("RAGFORGE_CHROMA_TLS") == "1"
                    )
                    if authenticated and (not tls or host.lower().startswith("http://")):
                        raise ValueError("Chroma authentication requires verified HTTPS")
                    if authenticated:
                        verify = settings.chroma_server_ssl_verify
                        # Chroma accepts both a boolean and a CA bundle path.
                        if not isinstance(verify, str) or verify.strip().lower() in {
                            "",
                            "0",
                            "1",
                            "false",
                            "true",
                            "no",
                            "yes",
                            "off",
                            "on",
                        }:
                            settings.chroma_server_ssl_verify = True
                    self.driver = chromadb.HttpClient(
                        host=host,
                        port=int(os.environ.get("RAGFORGE_CHROMA_PORT", "8000")),
                        ssl=tls,
                        headers={"Authorization": f"Bearer {token}"} if token else None,
                        settings=settings,
                    )
                elif settings.chroma_api_impl not in {
                    "chromadb.api.rust.RustBindingsAPI",
                    "chromadb.api.segment.SegmentAPI",
                }:
                    raise ValueError("set RAGFORGE_CHROMA_HOST for a remote Chroma server")
                elif sys.platform == "win32":
                    # Chroma native indexing can terminate the Python process on Windows.
                    raise ValueError("set RAGFORGE_CHROMA_HOST for Chroma on Windows")
                else:
                    self.driver = chromadb.EphemeralClient(settings=settings)
            elif self.backend == "qdrant":
                from qdrant_client import QdrantClient

                self.driver = QdrantClient(location=":memory:")
        except ImportError as error:
            raise ValueError(
                f"install ragforge-toolkit[{self.backend}] to use this store"
            ) from error

    def replace(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        validator = NumpyStore(self.metric)
        validator.chunks, validator.vectors = self.chunks, self.vectors
        validator.replace(chunks, vectors)
        previous = self.index
        index: Any = None
        name = f"ragforge-{uuid4().hex}"
        try:
            if chunks and self.backend == "faiss":
                index = (
                    self.driver.IndexFlatL2(vectors.shape[1])
                    if self.metric == "euclidean"
                    else self.driver.IndexFlatIP(vectors.shape[1])
                )
                index.add(normalized(vectors) if self.metric == "cosine" else vectors)
            elif chunks and self.backend == "chroma":
                space = {"euclidean": "l2", "cosine": "cosine", "dot": "ip"}[self.metric]
                collection = self.driver.create_collection(
                    name, configuration={"hnsw": {"space": space}}, embedding_function=None
                )
                for start in range(0, len(chunks), 1000):
                    collection.add(
                        ids=[c.id for c in chunks[start : start + 1000]],
                        embeddings=vectors[start : start + 1000].tolist(),
                    )
                index = collection
            elif chunks and self.backend == "qdrant":
                from qdrant_client import models

                distance = {
                    "euclidean": models.Distance.EUCLID,
                    "dot": models.Distance.DOT,
                    "cosine": models.Distance.COSINE,
                }[self.metric]
                self.driver.create_collection(
                    name,
                    vectors_config=models.VectorParams(size=vectors.shape[1], distance=distance),
                )
                for start in range(0, len(chunks), 1000):
                    self.driver.upsert(
                        name,
                        points=[
                            models.PointStruct(id=i, vector=vectors[i].tolist())
                            for i in range(start, min(start + 1000, len(chunks)))
                        ],
                    )
                index = name
        except Exception:
            self._discard(name)
            raise
        self.chunks, self.vectors, self.index = validator.chunks, validator.vectors, index
        if previous is not None and self.backend != "faiss":
            self._discard(previous.name if self.backend == "chroma" else previous)
        if self.chroma_cleanup is not None:
            self.chroma_cleanup.detach()
            self.chroma_cleanup = None
        if self.backend == "chroma" and index is not None:
            self.chroma_cleanup = finalize(self, discard_chroma, self.driver, name)

    def _discard(self, name: str) -> None:
        if self.backend == "chroma":
            discard_chroma(self.driver, name)
        elif self.backend == "qdrant":
            try:
                self.driver.delete_collection(name)
            except Exception:
                # The abandoned collection is process-local and never queried again.
                pass

    def search(self, vector: Matrix, k: int, metadata: Metadata | None = None) -> list[Retrieved]:
        if self.index is None or k < 1:
            return []
        if vector.shape != (self.vectors.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("incompatible or non-finite query vector")
        indexes = [i for i, chunk in enumerate(self.chunks) if matches(chunk, metadata)]
        if not indexes:
            return []
        count = min(k, len(indexes))
        pairs = []
        if self.backend == "faiss":
            if metadata:
                # Flat search supports exact prefiltering by building the filtered subindex.
                index = (
                    self.driver.IndexFlatL2(vector.size)
                    if self.metric == "euclidean"
                    else self.driver.IndexFlatIP(vector.size)
                )
                matrix = self.vectors[indexes]
                index.add(normalized(matrix) if self.metric == "cosine" else matrix)
            else:
                index = self.index
            query = normalized(vector[None, :]) if self.metric == "cosine" else vector[None, :]
            scores, locations = index.search(query, count)
            pairs = [
                (
                    self.chunks[indexes[i]],
                    -float(np.sqrt(max(score, 0))) if self.metric == "euclidean" else float(score),
                )
                for i, score in zip(locations[0], scores[0], strict=True)
                if i >= 0
            ]
        elif self.backend == "chroma":
            available = {self.chunks[i].id: self.chunks[i] for i in indexes}
            data = self.index.query(
                query_embeddings=[vector.tolist()],
                n_results=count,
                ids=list(available) if metadata else None,
                include=["distances"],
            )
            pairs = [
                (
                    available[identifier],
                    -float(np.sqrt(max(score, 0)))
                    if self.metric == "euclidean"
                    else 1 - float(score),
                )
                for identifier, score in zip(data["ids"][0], data["distances"][0], strict=True)
            ]
        else:
            from qdrant_client import models

            condition = (
                models.Filter(must=[models.HasIdCondition(has_id=list(indexes))])
                if metadata
                else None
            )
            result = self.driver.query_points(
                self.index,
                query=vector.tolist(),
                limit=count,
                query_filter=condition,
                with_payload=False,
            )
            pairs = [
                (
                    self.chunks[int(row.id)],
                    -float(row.score) if self.metric == "euclidean" else float(row.score),
                )
                for row in result.points
            ]
        return ranked(
            [
                Retrieved(chunk=chunk, score=score, scores={self.metric: score})
                for chunk, score in pairs
            ]
        )


def make_store(config: StoreConfig) -> VectorStore:
    return NumpyStore(config.metric) if config.backend == "numpy" else IndexedStore(config)


def discard_chroma(client: Any, name: str) -> None:
    try:
        client.delete_collection(name)
    except Exception:
        # Remote unavailability during cleanup cannot invalidate an already completed query.
        pass
