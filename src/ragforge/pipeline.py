"""Composable RAG pipeline with one-writer, portable snapshots."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np

from .chunking import (
    MAX_CHUNK_CHARS,
    MAX_CHUNKS,
    MAX_SEMANTIC_SEGMENTS,
    ChunkBudget,
    TextChunker,
    clean,
    identity,
)
from .config import PipelineConfig, atomic_text
from .embeddings import make_embedder, tokens
from .generation import (
    INSUFFICIENT,
    STOP,
    EvidencePrompt,
    count_evidence,
    estimated_tokens,
    ground,
    has_supported_count,
    make_generator,
)
from .ingestion import FORMATS, FileLoader
from .interfaces import (
    Chunker,
    DocumentLoader,
    Embedder,
    Generator,
    Matrix,
    Preprocessor,
    PromptBuilder,
    Reranker,
    Retriever,
    StreamingGenerator,
    VectorStore,
)
from .models import (
    Chunk,
    Citation,
    Document,
    Generated,
    IngestReport,
    Metadata,
    Response,
    Retrieved,
    Turn,
)
from .retrieval import (
    BM25,
    MAX_SPARSE_TOKENS,
    HybridRetriever,
    make_reranker,
    matches,
    reciprocal_rank_fusion,
)
from .stores import make_store
from .table_evidence import find_table_evidence, metric_lookup

MAX_CORPUS_CHARS = 3_000_000
MAX_VECTOR_VALUES = 6_000_000


class RAGPipeline:
    """Customize stages with constructor arguments or a validated configuration."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        loader: DocumentLoader | None = None,
        preprocessor: Preprocessor | None = None,
        chunker: Chunker | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        retriever: Retriever | None = None,
        reranker: Reranker | None = None,
        prompt_builder: PromptBuilder | None = None,
        generator: Generator | None = None,
    ):
        self.config = config or PipelineConfig()
        cfg = self.config
        self.loader = loader or FileLoader(cfg.loader)
        self.preprocessor = preprocessor or (clean if cfg.preprocessing == "clean" else identity)
        self.embedder = embedder or make_embedder(cfg.embedding)
        self.chunker = chunker or TextChunker(cfg.chunking, self.embedder)
        self.store = store or make_store(cfg.store)
        self.custom_retriever = retriever
        self.reranker = reranker or make_reranker(cfg.retrieval)
        self.prompt_builder = prompt_builder or EvidencePrompt(cfg.generation)
        self.generator = generator or make_generator(cfg.generation)
        self._lock = RLock()
        self._path = Path(cfg.store.path) if cfg.store.path else None
        self._documents: dict[str, Document] = {}
        self._chunks: list[Chunk] = []
        self._vectors: Matrix = np.empty((0, 0), dtype=np.float32)
        self._sparse = BM25([])
        if self._path and self._path.exists():
            self._restore(self._path)

    @classmethod
    def from_config(cls, config: str | Path | PipelineConfig) -> RAGPipeline:
        if isinstance(config, PipelineConfig):
            return cls(config)
        path = Path(config)
        cfg = PipelineConfig.load(path)
        if cfg.store.path and not Path(cfg.store.path).is_absolute():
            cfg = cfg.model_copy(
                update={
                    "store": cfg.store.model_copy(
                        update={"path": str(path.resolve().parent / cfg.store.path)}
                    )
                }
            )
        return cls(cfg)

    @property
    def documents(self) -> list[Document]:
        with self._lock:
            return list(self._documents.values())

    @property
    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def _signature(self) -> dict[str, object]:
        return {
            "embedder": self.embedder.identity,
            "chunking": self.config.chunking.model_dump(),
            "preprocessing": self.config.preprocessing,
        }

    def _restore(self, path: Path) -> None:
        with path.open(encoding="utf-8") as stream:
            snapshot = json.load(stream)
        if snapshot.get("version") != 1 or snapshot.get("signature") != self._signature():
            raise ValueError("index configuration differs; choose a new index path and re-ingest")
        documents = [Document.model_validate(row) for row in snapshot["documents"]]
        chunks = [Chunk.model_validate(row) for row in snapshot["chunks"]]
        vectors = (
            np.asarray(snapshot["vectors"], dtype=np.float32)
            if chunks
            else np.empty((0, 0), dtype=np.float32)
        )
        self._install(
            {doc.id: doc for doc in documents},
            chunks,
            vectors,
            BM25(chunks, max_tokens=None),
            persist=False,
        )

    def _install(
        self,
        documents: dict[str, Document],
        chunks: list[Chunk],
        vectors: Matrix,
        sparse: BM25,
        *,
        persist: bool = True,
    ) -> None:
        self.store.replace(chunks, vectors)
        try:
            if persist and self._path:
                content = {
                    "version": 1,
                    "signature": self._signature(),
                    "documents": [doc.model_dump() for doc in documents.values()],
                    "chunks": [chunk.model_dump() for chunk in chunks],
                    "vectors": vectors.tolist(),
                }
                atomic_text(self._path, json.dumps(content, ensure_ascii=False, allow_nan=False))
        except (OSError, ValueError):
            self.store.replace(self._chunks, self._vectors)
            raise
        self._documents, self._chunks, self._vectors = documents, chunks, vectors
        self._sparse = sparse

    def _files(self, root: Path) -> Iterator[Path]:
        for path in root.iterdir():
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                continue
            if path.is_dir():
                yield from self._files(path)
            elif path.is_file() and path.suffix.lower() in FORMATS:
                yield path

    def ingest(self, source: str | Path) -> IngestReport:
        started = perf_counter()
        path = Path(source)
        warnings = []
        if not str(source).lower().startswith(("https://", "http://")) and path.is_dir():
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError("directory must not be a link")
            documents: list[Document] = []
            for index, file in enumerate(self._files(path)):
                if index >= self.config.loader.max_files:
                    warnings.append("directory file limit reached")
                    break
                try:
                    documents.extend(self.loader.load(str(file)))
                    if sum(len(doc.text) for doc in documents) > MAX_CORPUS_CHARS:
                        raise ValueError("directory exceeds the corpus text limit")
                except ValueError as error:
                    warnings.append(f"{file.name}: {error}")
                    if sum(len(doc.text) for doc in documents) > MAX_CORPUS_CHARS:
                        break
            if not documents and not warnings:
                warnings.append("no supported files in the directory")
        else:
            documents = list(self.loader.load(str(source)))
        report = self.ingest_documents(documents)
        return report.model_copy(
            update={"warnings": warnings, "indexing_ms": (perf_counter() - started) * 1000}
        )

    def ingest_documents(
        self,
        documents: Iterable[Document],
        *,
        replace_sources: bool = True,
        _restoring_workspace: bool = False,
    ) -> IngestReport:
        started = perf_counter()
        incoming = [self.preprocessor(document) for document in documents]
        with self._lock:
            next_docs = dict(self._documents)
            if replace_sources:
                sources = {doc.source for doc in incoming}
                incoming_ids = {doc.id for doc in incoming}
                next_docs = {
                    key: doc
                    for key, doc in next_docs.items()
                    if doc.source not in sources or key in incoming_ids
                }
            fingerprints = {doc.fingerprint: doc.id for doc in next_docs.values()}
            added = skipped = 0
            for doc in incoming:
                key, fingerprint = doc.id, doc.fingerprint
                old = next_docs.get(key)
                if not doc.text.strip() or doc == old or fingerprints.get(fingerprint, key) != key:
                    skipped += 1
                    if old is not None and doc != old and replace_sources:
                        del next_docs[key]
                        fingerprints.pop(old.fingerprint, None)
                    continue
                if old:
                    fingerprints.pop(old.fingerprint, None)
                next_docs[key] = doc
                fingerprints[fingerprint] = key
                added += 1
            if sum(len(doc.text) for doc in next_docs.values()) > MAX_CORPUS_CHARS:
                raise ValueError("index corpus text limit reached")
            if next_docs != self._documents:
                self._rebuild(next_docs, restoring_workspace=_restoring_workspace)
            return IngestReport(
                added=added,
                skipped=skipped,
                documents=len(self._documents),
                chunks=len(self._chunks),
                indexing_ms=(perf_counter() - started) * 1000,
            )

    def _rebuild(
        self, documents: dict[str, Document], *, restoring_workspace: bool = False
    ) -> None:
        old_vectors = {
            chunk.id: vec for chunk, vec in zip(self._chunks, self._vectors, strict=True)
        }
        old_chunks: dict[str, list[Chunk]] = {}
        for chunk in self._chunks:
            old_chunks.setdefault(chunk.document_id, []).append(chunk)
        chunks: list[Chunk] = []
        chunk_chars = max(MAX_CHUNK_CHARS, sum(len(chunk.text) for chunk in self._chunks))
        chunk_config = self.config.chunking
        if restoring_workspace and chunk_config.strategy == "token":
            # Previously accepted token windows can include more than 4,000 characters.
            step = chunk_config.size - chunk_config.overlap
            copies = (chunk_config.size + step - 1) // step
            chunk_chars = max(
                chunk_chars, copies * sum(len(doc.text) for doc in documents.values())
            )
        budget = ChunkBudget(
            chunks=MAX_CHUNKS,
            chars=chunk_chars,
            # Previously accepted workspace data can be rebuilt with bounded batches.
            # Apply the lower sentence work cap to new indexing requests.
            sentences=(
                sum(len(doc.text) + 1 for doc in documents.values())
                if restoring_workspace
                else MAX_SEMANTIC_SEGMENTS
            ),
        )
        for key, document in documents.items():
            if document == self._documents.get(key):
                part = old_chunks.get(key, [])
            elif type(self.chunker) is TextChunker:
                chunks.extend(self.chunker.iter_chunks(document, budget=budget))
                continue
            else:
                part = self.chunker.split(document)
            if len(part) > budget.chunks:
                raise ValueError("index chunk limit reached; increase chunk size")
            budget.chunks -= len(part)
            budget.consume_text(sum(len(chunk.text) for chunk in part))
            chunks.extend(part)
        max_tokens = max(MAX_SPARSE_TOKENS, sum(self._sparse.lengths))
        sparse = BM25(chunks, max_tokens=None if restoring_workspace else max_tokens)
        missing = [chunk for chunk in chunks if chunk.id not in old_vectors]
        if missing:
            first = self.embedder.encode([missing[0].text])
            if first.ndim != 2 or first.shape[0] != 1 or not first.shape[1]:
                raise ValueError("invalid embedding dimensions")
            if first.shape[1] * len(chunks) > MAX_VECTOR_VALUES:
                raise ValueError("index vector budget exceeded; reduce dimensions or chunk count")
            old_vectors[missing[0].id] = first[0]
            for start in range(1, len(missing), self.config.embedding.batch_size):
                group = missing[start : start + self.config.embedding.batch_size]
                vectors = self.embedder.encode([chunk.text for chunk in group])
                if vectors.shape != (len(group), first.shape[1]):
                    raise ValueError("embedding provider returned inconsistent dimensions")
                old_vectors.update(
                    (chunk.id, vec) for chunk, vec in zip(group, vectors, strict=True)
                )
        vectors = (
            np.stack([old_vectors[chunk.id] for chunk in chunks]).astype(np.float32)
            if chunks
            else np.empty((0, 0), dtype=np.float32)
        )
        self._install(documents, chunks, vectors, sparse)

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            if document_id not in self._documents:
                return False
            updated = dict(self._documents)
            del updated[document_id]
            self._rebuild(updated)
            return True

    def delete_source(self, source: str) -> int:
        with self._lock:
            remaining = {key: doc for key, doc in self._documents.items() if doc.source != source}
            count = len(self._documents) - len(remaining)
            if count:
                self._rebuild(remaining)
            return count

    def retrieve(
        self, query: str, *, metadata: Metadata | None = None, limit: int | None = None
    ) -> list[Retrieved]:
        if not query.strip() or len(query) > 8000:
            raise ValueError("retrieval query must contain 1 to 8000 characters")
        with self._lock:
            cfg = self.config.retrieval
            top_k = cfg.top_k if limit is None else max(1, min(50, limit))
            retriever = self.custom_retriever or HybridRetriever(
                self.store, self.embedder, self._sparse, cfg
            )
            results = retriever.retrieve(
                query, max(cfg.candidates, top_k) if self.reranker else top_k, metadata
            )
            if self.reranker:
                results = self.reranker.rank(query, results)
            return results[:top_k]

    def reader_context(
        self, question: str, *, metadata: Metadata | None = None, history: Sequence[Turn] = ()
    ) -> dict:
        """Provide cited passages to the browser's local question-answering model."""
        started = perf_counter()
        question = question.strip()
        if not question or len(question) > 2000:
            raise ValueError("question must contain 1 to 2000 characters")
        prior = (
            history[-self.config.generation.history_turns :]
            if self.config.generation.history_turns
            else ()
        )
        lookup = metric_lookup(question, (turn.question for turn in reversed(prior)))
        search = (
            f"{prior[-1].question} {question}"
            if prior and re.match(r"^(?:and\b|(?:what|how) about\b)", question, re.I)
            else question
        )
        terms = " ".join(term for term in tokens(search) if term not in STOP and term != "s")
        terms = re.sub(r"\bfinancial year\b", "financial fiscal year", terms)
        terms = re.sub(r"\byear end\b", "year end ended", terms)
        focus = {term for term in tokens(terms) if not term.isdigit()}
        count = count_evidence(" ".join(question.split()))
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
        passages: list[Citation] = []
        verified = None
        with self._lock:
            limit = max(20, self.config.retrieval.top_k)
            results = self.retrieve(search, metadata=metadata, limit=limit)
            if terms and self.config.retrieval.method != "dense":
                results = reciprocal_rank_fusion(
                    results, self._sparse.search(terms, limit, metadata)
                )[:limit]
            table = (
                find_table_evidence(
                    lookup, (doc for doc in self._documents.values() if matches(doc, metadata))
                )
                if lookup
                else None
            )
            if table:
                answer, chunk = table
                verified = f"{answer} [S1]"
                passages.append(
                    Citation(
                        label="S1",
                        source=chunk.source,
                        page=chunk.page,
                        chunk_id=chunk.id,
                        excerpt=chunk.text,
                    )
                )
            else:
                windows: dict[str, list[tuple[int, int]]] = {}
                for item in results:
                    chunk = item.chunk
                    doc = self._documents[chunk.document_id]
                    start = max(0, chunk.start - 220)
                    end = min(len(doc.text), chunk.end + 240, start + 1500)
                    if any(
                        min(end, other_end) - max(start, other_start) > (end - start) * 0.65
                        for other_start, other_end in windows.get(doc.id, ())
                    ):
                        continue
                    excerpt = doc.text[start:end].strip()
                    if count:
                        excerpt = next(
                            (
                                line.strip()
                                for line in re.split(r"(?<=[.!?])\s+|\n+", excerpt)
                                if has_supported_count(line, count, years)
                            ),
                            "",
                        )
                    if not excerpt:
                        continue
                    windows.setdefault(doc.id, []).append((start, end))
                    passages_to_read = [excerpt]
                    if not count and len(passages) < 12:
                        sentences = re.split(r"(?<=[.!?])\s+|\n(?=[A-Z])", excerpt)
                        focused = max(
                            (line.strip() for line in sentences if 25 <= len(line.strip()) <= 330),
                            key=lambda line: sum(
                                1 / (1 + self._sparse.df[term])
                                for term in focus.intersection(tokens(line))
                            ),
                            default="",
                        )
                        if focused and focused != excerpt and focus.intersection(tokens(focused)):
                            passages_to_read.insert(0, focused)
                    for evidence in passages_to_read:
                        passages.append(
                            Citation(
                                label=f"S{len(passages) + 1}",
                                source=chunk.source,
                                page=chunk.page,
                                chunk_id=chunk.id,
                                excerpt=evidence,
                            )
                        )
        return {
            "retrieved": results,
            "passages": passages,
            "verified": verified,
            "retrieval_ms": (perf_counter() - started) * 1000,
        }

    def _prepare(
        self, question: str, metadata: Metadata | None, history: Sequence[Turn]
    ) -> tuple[list[Retrieved], str, str, list[Citation], float, str | None]:
        question = question.strip()
        if not question or len(question) > 2000:
            raise ValueError("question must contain 1 to 2000 characters")
        start = perf_counter()
        # Include at most one preceding question for short follow-ups. Answers stay out of search.
        search = question
        if history and self.config.generation.history_turns and len(question.split()) <= 6:
            search = f"{history[-1].question} {question}"
        history_turns = self.config.generation.history_turns
        prior_questions = (
            (turn.question for turn in reversed(history[-history_turns:])) if history_turns else ()
        )
        lookup = (
            metric_lookup(question, prior_questions)
            if self.generator.name == "extractive"
            else None
        )
        with self._lock:
            results = self.retrieve(search, metadata=metadata)
            table = (
                find_table_evidence(
                    lookup, (doc for doc in self._documents.values() if matches(doc, metadata))
                )
                if lookup
                else None
            )
        if table:
            answer, snippet = table
            results = [
                Retrieved(chunk=snippet, score=1, scores={"table": 1}, rank=1),
                *(row for row in results if row.chunk.id != snippet.id),
            ][: self.config.retrieval.top_k]
            results = [row.model_copy(update={"rank": rank}) for rank, row in enumerate(results, 1)]
        elapsed = (perf_counter() - start) * 1000
        system, prompt, sources = self.prompt_builder.build(question, results, history)
        extracted = INSUFFICIENT if lookup else None
        if table and sources and sources[0].excerpt == snippet.text.strip():
            extracted = f"{answer} [{sources[0].label}]"
        return results, system, prompt, sources, elapsed, extracted

    def query(
        self, question: str, *, metadata: Metadata | None = None, history: Sequence[Turn] = ()
    ) -> Response:
        return self._query(question, metadata, history)

    def _query(
        self,
        question: str,
        metadata: Metadata | None,
        history: Sequence[Turn],
        streamer: StreamingGenerator | None = None,
    ) -> Response:
        started = perf_counter()
        results, system, prompt, offered, retrieval_ms, extracted = self._prepare(
            question, metadata, history
        )
        generation_start = perf_counter()
        generated = Generated(text=INSUFFICIENT)
        if extracted is not None:
            generated = Generated(text=extracted)
        elif offered:
            generated = (
                Generated(text="".join(streamer.stream(system, prompt, offered)))
                if streamer
                else self.generator.generate(system, prompt, offered)
            )
        generation_ms = (perf_counter() - generation_start) * 1000 if offered else 0
        answer, sources, insufficient = ground(generated.text, offered)
        return Response(
            answer=answer,
            sources=sources,
            retrieved=results,
            provider=self.generator.name,
            insufficient=insufficient,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=(perf_counter() - started) * 1000,
            estimated_input_tokens=estimated_tokens(system) + estimated_tokens(prompt) + 16,
            usage=generated.usage,
        )

    def query_stream(
        self, question: str, *, metadata: Metadata | None = None, history: Sequence[Turn] = ()
    ) -> Iterator[Response]:
        # Buffer raw provider deltas until citation validation can cover the entire answer.
        from typing import cast

        streamer = (
            cast(StreamingGenerator, self.generator)
            if callable(getattr(self.generator, "stream", None))
            else None
        )
        yield self._query(question, metadata, history, streamer)
