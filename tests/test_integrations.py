import json

import httpx
import pytest

from ragforge import Document, PipelineConfig, RAGPipeline
from ragforge.config import GenerationConfig
from ragforge.generation import HTTPGenerator


@pytest.mark.parametrize(
    "provider,key,completion",
    [
        (
            "openai",
            "OPENAI_API_KEY",
            {
                "choices": [{"message": {"content": "The reserve is 30 percent [S1]."}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 8},
            },
        ),
        (
            "compatible",
            "RAGFORGE_OPENAI_API_KEY",
            {
                "choices": [{"message": {"content": "The reserve is 30 percent [S1]."}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 8},
            },
        ),
        (
            "gemini",
            "GEMINI_API_KEY",
            {
                "choices": [{"message": {"content": "The reserve is 30 percent [S1]."}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 8},
            },
        ),
        (
            "anthropic",
            "ANTHROPIC_API_KEY",
            {
                "content": [{"type": "text", "text": "The reserve is 30 percent [S1]."}],
                "usage": {"input_tokens": 32, "output_tokens": 8},
            },
        ),
        (
            "ollama",
            "OLLAMA_API_KEY",
            {
                "message": {"content": "The reserve is 30 percent [S1]."},
                "prompt_eval_count": 32,
                "eval_count": 8,
            },
        ),
    ],
)
def test_generation_provider_contracts(monkeypatch, provider, key, completion):
    monkeypatch.setenv(key, "unit-test")
    monkeypatch.setenv("RAGFORGE_OPENAI_BASE_URL", "https://provider.invalid/v1")
    observed = []

    def post(url, **kwargs):
        observed.append((url, kwargs["json"]))
        request = httpx.Request("POST", url)
        if len(observed) == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, request=request, json=completion)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("ragforge.generation.time.sleep", lambda _: None)
    cfg = PipelineConfig(generation=GenerationConfig(provider=provider, model="example-model"))
    pipeline = RAGPipeline(cfg)
    pipeline.ingest_documents([Document(source="handbook", text="The reserve is 30 percent.")])
    result = pipeline.query("What is the percent reserve?")
    assert len(observed) == 2 and result.sources[0].source == "handbook"
    assert result.usage.input_tokens == 32 and result.usage.output_tokens == 8
    url, body = observed[0]
    assert body["model"] == "example-model" and body["stream"] is False
    if provider == "anthropic":
        assert url.endswith("/messages") and body["messages"][0]["role"] == "user"
    elif provider == "ollama":
        assert url.endswith("/api/chat") and "num_predict" in body["options"]
    else:
        assert url.endswith("/chat/completions") and body["messages"][0]["role"] == "system"


def test_provider_stream_keeps_raw_and_validated_paths(monkeypatch):
    monkeypatch.setenv("RAGFORGE_OPENAI_BASE_URL", "https://provider.invalid/v1")
    generator = HTTPGenerator(GenerationConfig(provider="compatible", model="stream-model"))
    deltas = [
        "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})
        for text in ("The reserve is ", "30 percent [S1].")
    ]
    wire = "\n\n".join([*deltas, "data: [DONE]"]) + "\n\n"

    class Session:
        def __enter__(self):
            return httpx.Response(
                200,
                text=wire,
                request=httpx.Request("POST", "https://provider.invalid/v1/chat/completions"),
            )

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: Session())
    assert len(list(generator.stream("system", "question", []))) == 2
    pipe = RAGPipeline(generator=generator)
    pipe.ingest_documents([Document(source="manual", text="The reserve is 30 percent.")])
    result = next(pipe.query_stream("What is the percent reserve?"))
    assert result.sources[0].source == "manual"


@pytest.mark.parametrize(
    ("adapter", "module"),
    [
        ("faiss", "faiss"),
        ("chroma", "chromadb"),
        ("qdrant", "qdrant_client"),
    ],
)
def test_optional_stores(adapter, module, tmp_path):
    pytest.importorskip(module)
    cfg = PipelineConfig.model_validate(
        {
            "store": {"backend": adapter, "path": str(tmp_path / "index.json")},
            "retrieval": {"method": "dense"},
        }
    )
    pipe = RAGPipeline(cfg)
    docs = [
        Document(source="solar", text="Solar battery storage.", metadata={"topic": "energy"}),
        Document(source="rail", text="Rail tracks and station.", metadata={"topic": "travel"}),
    ]
    pipe.ingest_documents(docs)
    reopened = RAGPipeline(cfg)
    assert (
        reopened.retrieve("solar battery storage", metadata={"topic": "energy"})[0].chunk.source
        == "solar"
    )
    assert reopened.delete_document(docs[0].id)
    assert reopened.retrieve("solar battery storage", metadata={"topic": "energy"}) == []
