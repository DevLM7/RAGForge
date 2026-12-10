import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from ragforge import Document, PipelineConfig, RAGPipeline, Turn, chunking, pipeline
from ragforge.chunking import ChunkBudget, TextChunker
from ragforge.config import ChunkConfig, EmbeddingConfig, GenerationConfig
from ragforge.embeddings import CachedEmbedder, HashEmbedder, make_embedder
from ragforge.evaluation import (
    benchmark,
    csv_text,
    evaluate,
    load_dataset,
    ndcg,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from ragforge.generation import EvidencePrompt, ground
from ragforge.retrieval import similarity


@pytest.mark.parametrize("strategy", ["fixed", "token", "sliding", "semantic", "recursive"])
def test_chunk_spans_and_progress(strategy):
    text = "One sentence. Two sentences.\n\nThird example has a long word: antidisestablishment."
    doc = Document(source="source", text=text, page=2, metadata={"topic": "test"})
    setting = ChunkConfig(strategy=strategy, size=5 if strategy == "token" else 20, overlap=3)
    chunks = TextChunker(setting, HashEmbedder()).split(doc)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    assert all(
        c.text == text[c.start : c.end] and c.page == 2 and c.metadata == doc.metadata
        for c in chunks
    )
    assert all(a.start < b.start <= a.end for a, b in zip(chunks, chunks[1:]))
    if strategy != "token":
        assert max(len(chunk.text) for chunk in chunks) <= setting.size


def test_pipeline_rejects_chunk_work_before_replacing_index(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_CHUNKS", 2)
    config = PipelineConfig(chunking=ChunkConfig(strategy="sliding", size=12, overlap=4))
    pipe = RAGPipeline(config)
    first = Document(source="brief.txt", text="Solar tide")
    pipe.ingest_documents([first])
    with pytest.raises(ValueError, match="chunk limit"):
        pipe.ingest_documents([Document(source="atlas.txt", text="A typical harbor report.")])
    assert pipe.documents == [first]
    assert [chunk.text for chunk in pipe.chunks] == [first.text]


def test_sparse_budget_rejects_work_before_embedding(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_SPARSE_TOKENS", 3)
    pipe = RAGPipeline()

    def unexpected_encode(texts):
        pytest.fail("Budget rejection should precede embedding new chunks")

    monkeypatch.setattr(pipe.embedder, "encode", unexpected_encode)
    with pytest.raises(ValueError, match="sparse index token budget"):
        pipe.ingest_documents([Document(source="atlas", text="Harbor lights use reserve power.")])
    assert pipe.documents == []


def test_evaluation_csv_preserves_carriage_returns_inside_cells():
    rows = [{"reference": "Harbor forecast\rClear skies"}]
    output = csv_text(rows)
    assert list(csv.DictReader(io.StringIO(output, newline=""))) == rows


def test_restored_index_above_new_budget_can_be_reduced(tmp_path, monkeypatch):
    config = PipelineConfig.model_validate({"store": {"path": str(tmp_path / "index.json")}})
    docs = [
        Document(source="one", text="Harbor battery"),
        Document(source="two", text="Tide forecasts"),
        Document(source="three", text="Ferry schedules"),
    ]
    RAGPipeline(config).ingest_documents(docs)
    monkeypatch.setattr(pipeline, "MAX_CHUNK_CHARS", 5)
    restored = RAGPipeline(config)
    assert restored.delete_document(docs[0].id)
    assert RAGPipeline(config).documents == docs[1:]


def test_semantic_chunker_batches_without_losing_boundary_scores(monkeypatch):
    doc = Document(source="atlas", text="Harbor. Anchor. Battery. Ferry. Radio. Switch.")
    settings = ChunkConfig(strategy="semantic", size=17, overlap=1, threshold=0.8)
    expected = TextChunker(settings, HashEmbedder()).split(doc)
    monkeypatch.setattr(chunking, "SEMANTIC_BATCH_SIZE", 2)

    class BatchedEmbedder(HashEmbedder):
        def encode(self, texts):
            assert len(texts) <= 2
            return super().encode(texts)

    chunker = TextChunker(settings, BatchedEmbedder())
    assert chunker.split(doc) == expected
    budget = ChunkBudget(sentences=7)
    assert list(chunker.iter_chunks(doc, budget=budget)) == expected
    with pytest.raises(ValueError, match="sentence limit"):
        list(chunker.iter_chunks(doc, budget=budget))


def test_similarity_and_validation():
    matrix = np.array([[1, 0], [2, 0], [0, 0]], dtype=np.float32)
    q = np.array([1, 0], dtype=np.float32)
    assert similarity(matrix, q).tolist() == [1, 1, 0]
    assert similarity(matrix, q, "dot").tolist() == [1, 2, 0]
    assert similarity(matrix, q, "euclidean").tolist() == [0, -1, -1]
    with pytest.raises(ValueError):
        similarity(matrix, np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError):
        ChunkConfig(size=5, overlap=5)


def test_cache_shape_and_reuses_vectors():
    class Counter:
        identity = "counter"
        batches = []

        def encode(self, texts):
            self.batches.append(list(texts))
            return np.ones((len(texts), 2), dtype=np.float32)

    counter = Counter()
    cache = CachedEmbedder(counter, size=2, batch_size=2)
    assert cache.encode(["a", "a", "b"]).shape == (3, 2)
    cache.encode(["a", "c"])
    assert counter.batches == [["a", "b"], ["c"]]
    assert make_embedder(EmbeddingConfig()).encode(["word"]).shape == (1, 384)


def test_snapshot_incremental_replace_filter_delete(tmp_path):
    path = tmp_path / "pipeline.yaml"
    config = PipelineConfig.model_validate(
        {"store": {"path": "index.json"}, "retrieval": {"reranker": "overlap"}}
    )
    config.save(path)
    pipe = RAGPipeline.from_config(path)
    docs = [
        Document(
            source="manual",
            page=1,
            text="The test battery has 30 kWh.",
            metadata={"topic": "energy"},
        ),
        Document(source="manual", page=2, text="Use battery port B."),
        Document(source="archive", text="The test battery has 30 kWh."),
    ]
    report = pipe.ingest_documents(docs)
    assert (report.added, report.skipped) == (2, 1)
    response = pipe.query(
        "What capacity in kWh does the test battery have?", metadata={"topic": "energy"}
    )
    assert response.sources[0].page == 1
    assert response.retrieved[0].scores["overlap"] > 0
    assert pipe.ingest_documents(docs[:2]).skipped == 2
    reopened = RAGPipeline.from_config(path)
    assert reopened.documents == pipe.documents
    replacement = docs[0].model_copy(update={"text": "The test battery has 60 kWh."})
    assert reopened.ingest_documents([replacement]).documents == 1
    assert "60 kWh" in reopened.query("battery capacity kWh").answer
    assert reopened.delete_document(replacement.id)
    assert RAGPipeline.from_config(path).query("battery").insufficient
    config.save(tmp_path / "config.json")
    assert PipelineConfig.load(tmp_path / "config.json") == config


def test_reject_mismatched_snapshot(tmp_path):
    path = tmp_path / "index.json"
    config = PipelineConfig.model_validate({"store": {"path": str(path)}})
    pipe = RAGPipeline(config)
    pipe.ingest_documents([Document(text="hello", source="greeting")])
    incompatible = config.model_copy(
        update={
            "embedding": EmbeddingConfig(dimensions=64),
        }
    )
    with pytest.raises(ValueError, match="configuration differs"):
        RAGPipeline(incompatible)


def test_citations_untrusted_context_and_history():
    pipe = RAGPipeline()
    pipe.ingest_documents([Document(text="The ferry has room for six bicycles.", source="rules")])
    answer = pipe.query(
        "How many bicycles?", history=[Turn(question="Tell me about the ferry", answer="")]
    )
    source = answer.sources[0]
    assert not answer.insufficient
    assert ground("Claim [S1] [S777]", [source])[2]
    assert ground("Claim [S1] [S777, S45]", [source])[2]
    assert ground("Claim", [source])[2]
    assert not ground("Claim [S1]", [source])[2]
    assert next(pipe.query_stream("How many bicycles?")).sources
    system, prompt, sources = EvidencePrompt(GenerationConfig(context_tokens=32)).build(
        "What is the bicycle limit?", answer.retrieved, []
    )
    assert not sources and prompt and "untrusted" in system


def test_rank_metrics_and_measured_benchmark():
    keys = ["wrong", "a", "b"]
    truth = {"a": 2, "b": 1}
    assert precision_at_k(keys, truth, 3) == pytest.approx(2 / 3)
    assert recall_at_k(keys, truth, 2) == 0.5
    assert reciprocal_rank(keys, truth, 3) == 0.5
    assert 0 < ndcg(keys, truth, 3) < 1
    assert ndcg(["a", "b"], truth, 3) == 1.0
    assert recall_at_k(["a", "a"], truth, 2) == 0.5
    ds = load_dataset()
    pipe = RAGPipeline()
    pipe.ingest_documents(ds.documents)
    result = evaluate(pipe, ds.cases)
    assert result["questions"] == 12 and result["summary"]["hit_rate"] > 0.5
    [row] = benchmark({"default": PipelineConfig()}, ds, repeats=1)
    assert row["indexing_ms"] > 0 and row["python_peak_kib"] > 0


def test_cli_quickstart(tmp_path, capsys):
    from ragforge.cli import main

    config = ["--config", str(tmp_path / "ragforge.yaml")]
    document = tmp_path / "sample.txt"
    document.write_text("Lichen grows on the north wall.", encoding="utf-8")
    assert main([*config, "init"]) == 0
    assert main([*config, "ingest", str(document)]) == 0
    assert main([*config, "query", "Where does lichen grow?"]) == 0
    assert "north wall" in capsys.readouterr().out
    assert main([*config, "evaluate", "--output", str(tmp_path / "eval.csv")]) == 0
    assert "reference_term_coverage" in (tmp_path / "eval.csv").read_text(encoding="utf-8")
    assert Path(tmp_path / "ragforge-index.json").is_file()


def test_cli_prints_source_controls_as_text(tmp_path, capsys):
    from ragforge.cli import main, terminal_text

    path = tmp_path / "ragforge.yaml"
    config = ["--config", str(path)]
    source = "dock\rnotes\x9b.txt"
    assert main([*config, "init"]) == 0
    pipe = RAGPipeline.from_config(path)
    pipe.ingest_documents([Document(source=source, text="The dock stores a solar battery.")])
    capsys.readouterr()

    query = [*config, "query", "What does the dock store?"]
    assert main(query) == 0
    displayed = capsys.readouterr().out
    assert "solar battery" in displayed
    assert r"dock\rnotes\x9b.txt" in displayed
    assert "\r" not in displayed and "\x9b" not in displayed
    assert terminal_text("First\nSecond\x07", multiline=True) == "First\nSecond\\x07"
    assert main([*query, "--json"]) == 0
    structured = capsys.readouterr().out
    assert json.loads(structured)["sources"][0]["source"] == source
    assert "\x9b" not in structured


def test_cli_escapes_unexpected_query_error(monkeypatch, capsys):
    from ragforge.cli import main

    def unavailable(path):
        raise RuntimeError("Provider unavailable\nTry again")

    monkeypatch.setattr(RAGPipeline, "from_config", unavailable)
    assert main(["query", "What is the reserve?"]) == 2
    assert capsys.readouterr().err == r"ragforge: Provider unavailable\nTry again" + "\n"
