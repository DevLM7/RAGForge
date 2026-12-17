"""Single-user FastAPI playground. Reverse proxies should enforce authentication."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import TypeVar

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .chunking import TextChunker
from .config import GenerationConfig, LoaderConfig, PipelineConfig, atomic_text
from .evaluation import evaluate, load_dataset
from .ingestion import FileLoader
from .models import Document, IngestReport, Metadata, Model, Turn
from .pipeline import RAGPipeline

LEARN = Path(__file__).resolve().parents[2] / "docs" / "learn"
SAFE_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
)
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,199}\Z")
Result = TypeVar("Result")


class Question(Model):
    question: str = Field(min_length=1, max_length=2000)
    metadata: Metadata | None = Field(default=None, max_length=12)
    history: list[Turn] = Field(default_factory=list, max_length=10)


class Preview(Model):
    text: str = Field(min_length=1, max_length=12000)


class URLInput(Model):
    url: str = Field(min_length=8, max_length=2048)


class Compare(Model):
    configs: list[PipelineConfig] = Field(min_length=2, max_length=4)
    questions: list[str] = Field(default_factory=list, max_length=12)


class Workspace:
    def __init__(
        self, path: Path | None, *, public_demo: bool = False, browser_workspace: bool = False
    ):
        self.path = None if public_demo else path
        self.browser_workspace = browser_workspace
        self.lock = RLock()
        self.dataset = load_dataset()
        self.default = PipelineConfig()
        if browser_workspace:
            self.default = PipelineConfig(
                loader=LoaderConfig(max_pages=200),
                generation=GenerationConfig(provider="extractive"),
            )
        elif not public_demo:
            self.default = PipelineConfig.model_validate(
                {
                    "loader": {
                        "allow_urls": os.getenv("RAGFORGE_ALLOW_URLS", "") == "1",
                        "url_hosts": tuple(
                            host.strip()
                            for host in os.getenv("RAGFORGE_URL_HOSTS", "").split(",")
                            if host.strip()
                        ),
                    }
                }
            )
        if self.path and self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            config = self.safe_config(PipelineConfig.model_validate(state["config"]))
            self.pipeline = RAGPipeline(config)
            self.pipeline.ingest_documents(
                (Document.model_validate(row) for row in state["documents"]),
                _restoring_workspace=True,
            )
        else:
            self.pipeline = RAGPipeline(self.default)
        if public_demo:
            self.pipeline.ingest_documents(self.dataset.documents)

    def safe_config(self, cfg: PipelineConfig) -> PipelineConfig:
        if cfg.store.path:
            raise ValueError("the web playground manages its own persistence path")
        if self.browser_workspace:
            if (
                cfg.embedding.provider != "hash"
                or cfg.store.backend != "numpy"
                or cfg.retrieval.reranker == "cross-encoder"
                or cfg.generation.provider not in {"mock", "extractive"}
            ):
                raise ValueError("Choose providers that run entirely in the browser")
            return cfg.model_copy(
                update={
                    "generation": cfg.generation.model_copy(update={"provider": "extractive"}),
                    "loader": cfg.loader.model_copy(
                        update={"allow_urls": False, "url_hosts": (), "ocr": False}
                    ),
                }
            )
        allowed = (
            *SAFE_MODELS,
            *(
                value.strip()
                for value in os.getenv("RAGFORGE_ALLOWED_NEURAL_MODELS", "").split(",")
                if value.strip()
            ),
        )
        if (
            cfg.embedding.provider == "sentence-transformers"
            and cfg.embedding.model
            and cfg.embedding.model not in allowed
        ):
            raise ValueError("embedding model must be approved by the server operator")
        if (
            cfg.retrieval.reranker == "cross-encoder"
            and cfg.retrieval.reranker_model not in allowed
        ):
            raise ValueError("reranker model must be approved by the server operator")
        for model in (cfg.embedding.model, cfg.generation.model):
            if model and (not MODEL_NAME.fullmatch(model) or ".." in model):
                raise ValueError("use a provider model identifier")
        return cfg.model_copy(
            update={
                "loader": cfg.loader.model_copy(
                    update={
                        "allow_urls": self.default.loader.allow_urls,
                        "url_hosts": self.default.loader.url_hosts,
                        "ocr": cfg.loader.ocr and os.getenv("RAGFORGE_ALLOW_OCR", "") == "1",
                    }
                )
            }
        )

    def save(self, pipeline: RAGPipeline) -> None:
        if self.path:
            atomic_text(
                self.path,
                json.dumps(
                    {
                        "config": pipeline.config.model_dump(mode="json"),
                        "documents": [doc.model_dump() for doc in pipeline.documents],
                    },
                    ensure_ascii=False,
                ),
            )

    def mutate(self, operation: Callable[[RAGPipeline], Result]) -> Result:
        with self.lock:
            pipeline = self.pipeline
            previous = pipeline.documents
            result = operation(pipeline)
            try:
                self.save(pipeline)
            except OSError:
                restored = RAGPipeline(pipeline.config)
                restored.ingest_documents(previous, _restoring_workspace=True)
                self.pipeline = restored
                raise
            return result

    def ingest_parsed(
        self, documents: list[Document], config: LoaderConfig, *, started: float | None = None
    ) -> IngestReport:
        def apply(pipe: RAGPipeline) -> IngestReport:
            if pipe.config.loader != config:
                raise HTTPException(409, "Import settings changed; retry the import")
            result = pipe.ingest_documents(documents)
            if started is not None:
                result = result.model_copy(
                    update={"indexing_ms": (perf_counter() - started) * 1000}
                )
            return result

        return self.mutate(apply)

    def configure(self, cfg: PipelineConfig) -> PipelineConfig:
        cfg = self.safe_config(cfg)
        with self.lock:
            current = self.pipeline
            same_index_settings = (
                cfg.chunking == current.config.chunking
                and cfg.preprocessing == current.config.preprocessing
                and cfg.embedding == current.config.embedding
            )
            candidate = RAGPipeline(
                cfg,
                embedder=current.embedder if cfg.embedding == current.config.embedding else None,
            )
            candidate.ingest_documents(current.documents, _restoring_workspace=same_index_settings)
            self.save(candidate)
            self.pipeline = candidate
        return cfg


def local_intent(request: Request) -> None:
    if request.headers.get("X-RAGForge-Client") != "playground":
        raise HTTPException(403, "Playground request header is required")


def safe_filename(name: str) -> str:
    if (
        not name
        or name in {".", ".."}
        or name != name.strip()
        or any(char in name for char in '/\\:<>|?*"')
        or not all(ch.isprintable() for ch in name)
    ):
        raise HTTPException(400, "Use a plain filename without path components")
    return name


async def bounded_body(request: Request, limit: int) -> bytes:
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > limit:
            raise HTTPException(413, "Request exceeds the byte limit")
        data.extend(block)
    return bytes(data)


def create_app(
    state_path: str | Path | None = None,
    docs_root: Path | None = None,
    *,
    public_demo: bool = False,
    browser_workspace: bool = False,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    state = Workspace(
        Path(state_path) if state_path else None,
        public_demo=public_demo,
        browser_workspace=browser_workspace,
    )
    lessons = docs_root or Path(os.getenv("RAGFORGE_LEARN_DIR", str(LEARN)))
    app = FastAPI(
        title="RAGForge",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    hosts = (
        allowed_hosts
        if allowed_hosts is not None
        else [
            host.strip()
            for host in os.getenv(
                "RAGFORGE_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1],testserver,backend"
            ).split(",")
        ]
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    def editable_workspace() -> None:
        if public_demo:
            raise HTTPException(403, "The public Atlas demo is read-only")

    editable = [Depends(local_intent), Depends(editable_workspace)]

    @app.middleware("http")
    async def limits(request: Request, call_next):
        content_type = request.headers.get("content-type", "").split(";", 1)[0]
        is_upload = (
            request.method == "POST"
            and request.url.path == "/api/documents"
            and content_type == "application/octet-stream"
        )
        if request.method in {"POST", "PUT", "PATCH"} and not is_upload:
            try:
                # Starlette's cached request replays this bounded body to the route.
                request._body = await bounded_body(request, 130_000)
            except HTTPException as error:
                return JSONResponse({"detail": error.detail}, status_code=error.status_code)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        return JSONResponse(
            {"detail": [{"loc": item["loc"], "message": item["msg"]} for item in error.errors()]},
            status_code=422,
        )

    @app.exception_handler(ValueError)
    async def invalid_data(request: Request, error: ValueError):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(OSError)
    async def storage_error(request: Request, error: OSError):
        return JSONResponse({"detail": "Local storage is unavailable"}, status_code=503)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "workspace": "local", "persistent": state.path is not None}

    @app.get("/api/workspace", dependencies=[Depends(local_intent)])
    def workspace():
        with state.lock:
            pipe = state.pipeline
            counts: dict[str, int] = {}
            for chunk in pipe.chunks:
                counts[chunk.document_id] = counts.get(chunk.document_id, 0) + 1
            return {
                "documents": [
                    {
                        "id": doc.id,
                        "source": doc.source,
                        "page": doc.page,
                        "characters": len(doc.text),
                        "metadata": doc.metadata,
                        "chunks": counts.get(doc.id, 0),
                    }
                    for doc in pipe.documents
                ],
                "chunks": len(pipe.chunks),
                "config": pipe.config,
                "public_demo": public_demo,
                "demo": any(doc.metadata.get("demo") is True for doc in pipe.documents),
            }

    @app.post("/api/demo", dependencies=editable)
    def demo():
        return state.mutate(lambda pipe: pipe.ingest_documents(state.dataset.documents))

    @app.post("/api/documents", dependencies=editable)
    async def upload(
        request: Request,
        name: str = Query(min_length=1, max_length=180),
        topic: str = Query(default="", max_length=80),
    ):
        safe_filename(name)
        if request.headers.get("content-type", "").split(";", 1)[0] != "application/octet-stream":
            raise HTTPException(415, "Use application/octet-stream for file bytes")
        config = state.pipeline.config.loader
        body = await bounded_body(request, config.max_bytes)

        def ingest() -> IngestReport:
            metadata: Metadata = {"filename": name, **({"topic": topic} if topic else {})}
            documents = FileLoader(config).parse(name, body, metadata=metadata)
            return state.ingest_parsed(documents, config)

        return await run_in_threadpool(ingest)

    @app.post("/api/url", dependencies=editable)
    def url(data: URLInput):
        started = perf_counter()
        with state.lock:
            config = state.pipeline.config.loader
        documents = FileLoader(config).load_url(data.url)
        return state.ingest_parsed(documents, config, started=started)

    @app.delete("/api/documents/{document_id}", dependencies=editable)
    def delete(document_id: str):
        if not state.mutate(lambda pipe: pipe.delete_document(document_id)):
            raise HTTPException(404, "Document not found")
        return {"deleted": document_id}

    @app.put("/api/config", dependencies=editable)
    def configure(cfg: PipelineConfig):
        return state.configure(cfg)

    @app.post("/api/query", dependencies=[Depends(local_intent)])
    def ask(data: Question):
        with state.lock:
            return state.pipeline.query(data.question, metadata=data.metadata, history=data.history)

    if browser_workspace:

        @app.post("/api/reader-context", dependencies=[Depends(local_intent)])
        def reader_context(data: Question):
            with state.lock:
                return state.pipeline.reader_context(
                    data.question, metadata=data.metadata, history=data.history
                )

    @app.post("/api/retrieve", dependencies=[Depends(local_intent)])
    def retrieve(data: Question):
        with state.lock:
            return state.pipeline.retrieve(data.question, metadata=data.metadata)

    @app.post("/api/chunks", dependencies=[Depends(local_intent)])
    def chunks(data: Preview):
        with state.lock:
            pipe = state.pipeline
            doc = pipe.preprocessor(Document(source="preview", text=data.text))
            chunker = TextChunker(pipe.config.chunking, pipe.embedder)
            return list(islice(chunker.iter_chunks(doc), 500))

    @app.post("/api/embeddings", dependencies=[Depends(local_intent)])
    def embeddings(data: Preview):
        lines = [line.strip() for line in data.text.splitlines() if line.strip()]
        if not 1 <= len(lines) <= 40 or any(len(line) > 500 for line in lines):
            raise ValueError("use 1 to 40 lines with at most 500 characters each")
        with state.lock:
            pipe = state.pipeline
            matrix = pipe.embedder.encode(lines)
        centered = matrix - matrix.mean(axis=0)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        projection = np.pad((u * s)[:, :2], ((0, 0), (0, max(0, 2 - len(s)))))
        variance = s**2
        total = float(variance.sum())
        return {
            "provider": pipe.config.embedding.provider,
            "dimension": matrix.shape[1],
            "variance": float(variance[:2].sum() / total) if total else 0,
            "points": [
                {"label": text, "x": float(x), "y": float(y)}
                for text, (x, y) in zip(lines, projection, strict=True)
            ],
        }

    @app.post("/api/evaluate", dependencies=[Depends(local_intent)])
    def evaluation():
        with state.lock:
            pipe = RAGPipeline(state.pipeline.config)
            report = pipe.ingest_documents(state.dataset.documents)
            return {**evaluate(pipe, state.dataset.cases), "indexing_ms": report.indexing_ms}

    @app.post("/api/compare", dependencies=[Depends(local_intent)])
    def compare(data: Compare):
        if any(not question.strip() or len(question) > 2000 for question in data.questions):
            raise ValueError("comparison questions must contain 1 to 2000 characters")
        if public_demo and any(
            config
            != state.default.model_copy(
                update={
                    "retrieval": state.default.retrieval.model_copy(
                        update={"method": config.retrieval.method}
                    )
                }
            )
            for config in data.configs
        ):
            raise ValueError("Public comparisons can change only the retrieval method")
        with state.lock:
            documents = state.pipeline.documents if data.questions else state.dataset.documents
            if not documents:
                raise ValueError("index documents before comparing custom queries")
            rows = []
            for idx, config in enumerate(data.configs, 1):
                pipe = RAGPipeline(state.safe_config(config))
                report = pipe.ingest_documents(documents)
                result = (
                    {"answers": [pipe.query(q) for q in data.questions]}
                    if data.questions
                    else evaluate(pipe, state.dataset.cases)
                )
                rows.append(
                    {
                        "pipeline": idx,
                        "chunks": report.chunks,
                        "indexing_ms": report.indexing_ms,
                        **result,
                    }
                )
            return rows

    @app.get("/api/export/{kind}", dependencies=[Depends(local_intent)])
    def export(kind: str):
        with state.lock:
            config = state.pipeline.config
        if kind == "yaml":
            return PlainTextResponse(config.to_yaml(), media_type="application/yaml")
        if kind == "python":
            embedded_config = repr(config.model_dump_json())
            code = (
                "import argparse\nimport json\n"
                "from ragforge import PipelineConfig, RAGPipeline\n\n"
                f"CONFIG = PipelineConfig.model_validate_json({embedded_config})\n\n"
                "def main():\n"
                "    parser = argparse.ArgumentParser()\n"
                "    parser.add_argument('documents')\n"
                "    parser.add_argument('question')\n"
                "    args = parser.parse_args()\n"
                "    pipeline = RAGPipeline(CONFIG)\n"
                "    pipeline.ingest(args.documents)\n"
                '    result = pipeline.query(args.question).model_dump(mode="json")\n'
                "    print(json.dumps(result, indent=2))\n\n"
                "if __name__ == '__main__':\n"
                "    try:\n"
                "        main()\n"
                "    except Exception as error:\n"
                "        raise SystemExit(json.dumps(str(error))) from None\n"
            )
            return PlainTextResponse(code, media_type="text/x-python")
        raise HTTPException(404, "Unknown export format")

    @app.get("/api/learn")
    def learn():
        return [
            {
                "slug": directory.name,
                "title": (
                    (directory / "README.md")
                    .read_text(encoding="utf-8")
                    .splitlines()[0]
                    .lstrip("# ")
                ),
            }
            for directory in sorted(lessons.glob("[0-9][0-9]-*"))
            if (directory / "README.md").is_file()
        ]

    @app.get("/api/learn/{slug}/{asset}")
    def learn_asset(slug: str, asset: str):
        whitelist = {"README.md", "example.py", "lesson.ipynb", "solutions.md"}
        if asset not in whitelist or not re.fullmatch(r"\d{2}-[a-z0-9-]+", slug):
            raise HTTPException(404, "Lesson asset not found")
        path = lessons / slug / asset
        if not path.is_file():
            raise HTTPException(404, "Lesson asset not found")
        return PlainTextResponse(path.read_text(encoding="utf-8"))

    return app


def from_environment() -> FastAPI:
    return create_app(os.environ.get("RAGFORGE_WORKSPACE", ".ragforge/workspace.json"))
