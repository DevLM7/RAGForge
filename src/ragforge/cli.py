"""Cross-platform command-line entry point."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from .config import PipelineConfig, atomic_text
from .evaluation import (
    benchmark,
    benchmark_chart,
    benchmark_configs,
    evaluate,
    export_results,
    load_dataset,
)
from .pipeline import RAGPipeline


def terminal_text(value: str, *, multiline: bool = False) -> str:
    return "".join(
        char if char.isprintable() or (multiline and char in "\n\t") else ascii(char)[1:-1]
        for char in value
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="ragforge")
    root.add_argument("--config", type=Path, default=Path("ragforge.yaml"))
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="write an offline starter config")
    commands.add_parser("doctor", help="report local capabilities without exposing credentials")
    ingest = commands.add_parser("ingest", help="index a file, directory or approved HTTPS URL")
    ingest.add_argument("source")
    query = commands.add_parser("query", help="query the configured on-disk index")
    query.add_argument("question")
    query.add_argument("--filter", type=json.loads, default=None)
    query.add_argument("--json", action="store_true")
    commands.add_parser("documents", help="list indexed sources")
    delete = commands.add_parser("delete", help="remove a document by ID")
    delete.add_argument("id")
    for name in ("evaluate", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", type=Path)
        command.add_argument("--output", type=Path, action="append", default=[])
        if name == "benchmark":
            command.add_argument("--repeats", type=int, default=3)
            command.add_argument("--chart", type=Path)
            command.add_argument("--neural", action="store_true")
    serve = commands.add_parser("serve", help="start the local API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    command = args.command
    try:
        if command == "init":
            if args.config.exists():
                raise ValueError(f"configuration already exists: {args.config}")
            PipelineConfig.model_validate({"store": {"path": "ragforge-index.json"}}).save(
                args.config
            )
            print(
                f"Created {terminal_text(str(args.config))}. Index a document with ragforge ingest PATH."
            )
        elif command == "doctor":
            config = PipelineConfig.load(args.config) if args.config.exists() else PipelineConfig()
            modules = (
                "fastapi",
                "pypdf",
                "docx",
                "sentence_transformers",
                "faiss",
                "chromadb",
                "qdrant_client",
                "pytesseract",
            )
            print(
                json.dumps(
                    {
                        "python": sys.version.split()[0],
                        "config": str(args.config),
                        "config_exists": args.config.exists(),
                        "embedding": config.embedding.provider,
                        "generation": config.generation.provider,
                        "optional_modules": {
                            name: importlib.util.find_spec(name) is not None for name in modules
                        },
                    },
                    indent=2,
                )
            )
        elif command == "serve":
            try:
                import uvicorn

                from .api import from_environment
            except ImportError as error:
                raise ValueError("install ragforge-toolkit[api] to start the server") from error
            uvicorn.run(from_environment(), host=args.host, port=args.port, access_log=False)
        elif command in {"evaluate", "benchmark"}:
            dataset = load_dataset(args.dataset)
            result: dict | list[dict]
            if command == "evaluate":
                config = (
                    PipelineConfig.load(args.config) if args.config.exists() else PipelineConfig()
                )
                config = config.model_copy(
                    update={"store": config.store.model_copy(update={"path": None})}
                )
                pipe = RAGPipeline(config)
                indexing = pipe.ingest_documents(dataset.documents).indexing_ms
                result = evaluate(pipe, dataset.cases)
                result["indexing_ms"] = indexing
            else:
                result = benchmark(benchmark_configs(args.neural), dataset, args.repeats)
                if args.chart:
                    atomic_text(args.chart, benchmark_chart(result))
            for path in args.output:
                export_results(path, result)
            print(json.dumps(result, indent=2, ensure_ascii=True))
        else:
            pipe = RAGPipeline.from_config(args.config)
            if command == "ingest":
                print(json.dumps(pipe.ingest(args.source).model_dump(mode="json"), indent=2))
            elif command == "query":
                if args.filter is not None and not isinstance(args.filter, dict):
                    raise ValueError("metadata filter must be a JSON object")
                response = pipe.query(args.question, metadata=args.filter)
                if args.json:
                    print(json.dumps(response.model_dump(mode="json"), indent=2))
                else:
                    if response.provider == "mock":
                        print("Offline mock")
                    print(terminal_text(response.answer, multiline=True))
                    for source in response.sources:
                        page = f" page {source.page}" if source.page else ""
                        print(terminal_text(f"[{source.label}] {source.source}{page}"))
            elif command == "documents":
                print(
                    json.dumps(
                        [{"id": d.id, "source": d.source, "page": d.page} for d in pipe.documents],
                        indent=2,
                    )
                )
            elif command == "delete":
                if not pipe.delete_document(args.id):
                    raise ValueError("document not found")
                print("Document deleted.")
    except Exception as error:
        print(f"ragforge: {terminal_text(str(error))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
