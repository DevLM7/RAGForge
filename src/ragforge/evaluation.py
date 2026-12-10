"""Deterministic ranking and evidence proxies, optional answer judgment, real timings."""

from __future__ import annotations

import csv
import gc
import html
import io
import json
import re
import tracemalloc
from collections.abc import Mapping, Sequence
from importlib.resources import files
from math import log2
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Protocol

from pydantic import Field

from .config import PipelineConfig, atomic_text
from .embeddings import tokens
from .generation import CITATION, STOP
from .models import Document, Model, Response
from .pipeline import RAGPipeline


class EvaluationCase(Model):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1)
    relevance: dict[str, int]


class Dataset(Model):
    documents: list[Document]
    cases: list[EvaluationCase]


class AnswerJudge(Protocol):
    def score(self, case: EvaluationCase, response: Response) -> Mapping[str, float]: ...


def load_dataset(path: Path | None = None) -> Dataset:
    text = (
        path.read_text(encoding="utf-8")
        if path
        else (files("ragforge").joinpath("data").joinpath("atlas.json").read_text(encoding="utf-8"))
    )
    return Dataset.model_validate_json(text)


def precision_at_k(ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    return sum(relevance.get(doc, 0) > 0 for doc in dict.fromkeys(ranking[:k])) / k if k > 0 else 0


def recall_at_k(ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    total = sum(grade > 0 for grade in relevance.values())
    return (
        sum(relevance.get(doc, 0) > 0 for doc in dict.fromkeys(ranking[:k])) / total
        if k > 0 and total
        else 0
    )


def reciprocal_rank(ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    return next(
        (1 / rank for rank, doc in enumerate(ranking[: max(k, 0)], 1) if relevance.get(doc, 0) > 0),
        0.0,
    )


def ndcg(ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    if k < 1:
        return 0.0
    seen = set()
    dcg = 0.0
    for rank, doc in enumerate(ranking[:k], 2):
        if doc not in seen:
            dcg += (2 ** max(0, relevance.get(doc, 0)) - 1) / log2(rank)
            seen.add(doc)
    ideal = sorted((max(0, grade) for grade in relevance.values()), reverse=True)
    denominator = sum((2**grade - 1) / log2(rank) for rank, grade in enumerate(ideal[:k], 2))
    return dcg / denominator if denominator else 0


def coverage(answer: str, reference: str) -> float:
    terms = set(tokens(reference)) - STOP
    return len(terms.intersection(tokens(answer))) / len(terms) if terms else 0.0


def evaluate(
    pipeline: RAGPipeline, cases: Sequence[EvaluationCase], judge: AnswerJudge | None = None
) -> dict:
    k = pipeline.config.retrieval.top_k
    rows: list[dict[str, str | float]] = []
    for case in cases:
        response = pipeline.query(case.question)
        ranked_sources = list(dict.fromkeys(row.chunk.source for row in response.retrieved))
        labels = set(CITATION.findall(response.answer))
        used = {source.label for source in response.sources}
        answer = CITATION.sub("", response.answer) if not response.insufficient else ""
        answer_words = set(tokens(answer)) - STOP
        evidence = " ".join(source.excerpt for source in response.sources)
        correctness = (
            sum(case.relevance.get(source.source, 0) > 0 for source in response.sources)
            / len(response.sources)
            if response.sources
            else 0.0
        )
        row: dict[str, str | float] = {
            "question": case.question,
            "answer": response.answer,
            "reference": case.answer,
            "precision": precision_at_k(ranked_sources, case.relevance, k),
            "recall": recall_at_k(ranked_sources, case.relevance, k),
            "hit_rate": float(bool(reciprocal_rank(ranked_sources, case.relevance, k))),
            "mrr": reciprocal_rank(ranked_sources, case.relevance, k),
            "ndcg": ndcg(ranked_sources, case.relevance, k),
            "retrieval_ms": response.retrieval_ms,
            "generation_ms": response.generation_ms,
            "total_ms": response.total_ms,
            "reference_term_coverage": coverage(answer, case.answer),
            "faithfulness_term_overlap": coverage(evidence, " ".join(answer_words)),
            "citation_label_integrity": float(bool(labels) and labels == used),
            "citation_correctness": correctness,
        }
        if judge:
            row.update(
                {f"judge_{name}": value for name, value in judge.score(case, response).items()}
            )
        rows.append(row)
    metrics = (
        {
            key: mean(float(row[key]) for row in rows)
            for key in rows[0]
            if isinstance(rows[0][key], (int, float))
        }
        if rows
        else {}
    )
    return {"top_k": k, "questions": len(rows), "summary": metrics, "rows": rows}


def benchmark(
    configs: Mapping[str, PipelineConfig], dataset: Dataset, repeats: int = 3
) -> list[dict]:
    if repeats < 1 or repeats > 30:
        raise ValueError("benchmark repeats must be between 1 and 30")
    rows = []
    for name, cfg in configs.items():
        cfg = cfg.model_copy(update={"store": cfg.store.model_copy(update={"path": None})})
        times = []
        peaks = []
        measurements = []
        for _ in range(repeats):
            gc.collect()
            start = perf_counter()
            pipeline = RAGPipeline(cfg)
            report = pipeline.ingest_documents(dataset.documents)
            indexing_ms = (perf_counter() - start) * 1000
            result = evaluate(pipeline, dataset.cases)
            times.append(indexing_ms)
            measurements.append(result["summary"])
            chunk_count = report.chunks
            del pipeline

            # Measure allocations in a separate pass so tracing doesn't inflate latency results.
            tracemalloc.start()
            try:
                traced = RAGPipeline(cfg)
                traced.ingest_documents(dataset.documents)
                evaluate(traced, dataset.cases)
                peaks.append(tracemalloc.get_traced_memory()[1] / 1024)
                del traced
            finally:
                tracemalloc.stop()
        observed = {key: median(run[key] for run in measurements) for key in measurements[0]}
        rows.append(
            {
                "name": name,
                "chunks": chunk_count,
                "repeats": repeats,
                "indexing_ms": median(times),
                "python_peak_kib": median(peaks),
                **observed,
            }
        )
    return rows


def benchmark_configs(include_neural: bool = False) -> dict[str, PipelineConfig]:
    configs = {}
    for strategy, size, overlap in (("fixed", 105, 0), ("recursive", 145, 18), ("token", 24, 4)):
        for method in ("dense", "bm25", "hybrid"):
            label = f"{strategy}/{method}/hash384"
            configs[label] = PipelineConfig.model_validate(
                {
                    "chunking": {"strategy": strategy, "size": size, "overlap": overlap},
                    "retrieval": {"method": method, "top_k": 3},
                }
            )
    configs["recursive/hybrid/hash128"] = PipelineConfig.model_validate(
        {
            "chunking": {"size": 145, "overlap": 18},
            "retrieval": {"top_k": 3},
            "embedding": {"dimensions": 128},
        }
    )
    if include_neural:
        configs["recursive/hybrid/MiniLM"] = PipelineConfig.model_validate(
            {
                "chunking": {"size": 145, "overlap": 18},
                "retrieval": {"top_k": 3},
                "embedding": {"provider": "sentence-transformers"},
            }
        )
    return configs


def csv_text(rows: Sequence[dict]) -> str:
    stream = io.StringIO(newline="")
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: "'" + value
                    if isinstance(value, str) and re.match(r"^\s*[=+@-]", value)
                    else value
                    for key, value in row.items()
                }
            )
    return stream.getvalue()


def export_results(path: Path, result: dict | list[dict]) -> None:
    if path.suffix == ".csv":
        rows = result if isinstance(result, list) else result["rows"]
        atomic_text(path, csv_text(rows))
    elif path.suffix == ".json":
        atomic_text(path, json.dumps(result, ensure_ascii=False, indent=2))
    else:
        raise ValueError("choose a .json or .csv output file")


def benchmark_chart(rows: Sequence[dict]) -> str:
    height = 85 + 31 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" role="img" '
        'aria-label="Measured nDCG at three for Atlas benchmark configurations">',
        f'<rect width="720" height="{height}" rx="12" fill="#f5f7ff"/>',
        '<g font-family="system-ui,sans-serif" fill="#202842" font-size="14">',
        '<text x="22" y="30" font-weight="700">Atlas benchmark · nDCG@3</text>',
    ]
    for i, row in enumerate(rows):
        y = 58 + 31 * i
        score = row["ndcg"]
        label = html.escape(row["name"])
        parts.extend(
            [
                f'<text x="22" y="{y + 5}">{label}</text>',
                f'<rect x="285" y="{y - 9}" width="340" height="15" rx="4" fill="#e3e7f6"/>',
                f'<rect x="285" y="{y - 9}" width="{340 * score:.2f}" height="15" rx="4" fill="#544de8"/>',
                f'<text x="638" y="{y + 5}">{score:.3f}</text>',
            ]
        )
    return "\n".join([*parts, "</g></svg>"])
