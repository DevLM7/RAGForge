import json
import sys

import httpx
import pytest

from ragforge import Document, PipelineConfig, RAGPipeline
from ragforge.config import EmbeddingConfig, GenerationConfig
from ragforge.embeddings import HTTPEmbedder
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
    monkeypatch.setenv("OLLAMA_HOST", "https://provider.invalid")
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


@pytest.mark.parametrize(
    "provider,endpoint,key",
    [
        ("ollama", "OLLAMA_HOST", "OLLAMA_API_KEY"),
        ("compatible", "RAGFORGE_OPENAI_BASE_URL", "RAGFORGE_OPENAI_API_KEY"),
    ],
)
def test_model_provider_keys_require_verified_https(monkeypatch, provider, endpoint, key):
    monkeypatch.setenv(endpoint, "http://provider.invalid")
    monkeypatch.delenv(key, raising=False)
    generation = GenerationConfig(provider=provider, model="example")
    embedding = EmbeddingConfig(provider=provider)
    assert not HTTPGenerator(generation).headers
    assert not HTTPEmbedder(embedding).key

    monkeypatch.setenv(key, "unit-test")
    with pytest.raises(ValueError, match="requires verified HTTPS"):
        HTTPGenerator(generation)
    with pytest.raises(ValueError, match="requires verified HTTPS"):
        HTTPEmbedder(embedding)
    monkeypatch.setenv(endpoint, "https://provider.invalid")
    assert HTTPGenerator(generation).headers["Authorization"] == "Bearer unit-test"
    assert HTTPEmbedder(embedding).key == "unit-test"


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
def test_optional_stores(adapter, module, tmp_path, monkeypatch):
    pytest.importorskip(module)
    cfg = PipelineConfig.model_validate(
        {
            "store": {"backend": adapter, "path": str(tmp_path / "index.json")},
            "retrieval": {"method": "dense"},
        }
    )
    if adapter == "chroma" and sys.platform == "win32":
        monkeypatch.delenv("RAGFORGE_CHROMA_HOST", raising=False)
        with pytest.raises(ValueError, match="RAGFORGE_CHROMA_HOST"):
            RAGPipeline(cfg)
        return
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


@pytest.mark.parametrize("host,tls", [("chroma.invalid", "1"), ("https://chroma.invalid", "0")])
def test_chroma_http_adapter(monkeypatch, host, tls):
    chromadb = pytest.importorskip("chromadb")
    monkeypatch.setenv("RAGFORGE_CHROMA_HOST", host)
    monkeypatch.setenv("RAGFORGE_CHROMA_PORT", "8443")
    monkeypatch.setenv("RAGFORGE_CHROMA_TLS", tls)
    monkeypatch.setenv("CHROMA_SERVER_SSL_VERIFY", "false")
    monkeypatch.setenv("RAGFORGE_CHROMA_TOKEN", "unit-test")
    observed = {}

    class Collection:
        def __init__(self, name):
            self.name = name

        def add(self, ids, embeddings):
            observed["ids"] = ids
            assert len(ids) == len(embeddings)

        def query(self, *, ids, **kwargs):
            assert ids is not None and len(ids) == 1 and ids[0] in observed["ids"]
            return {"ids": [ids], "distances": [[0.2]]}

    class Client:
        def create_collection(self, name, **kwargs):
            return Collection(name)

        def delete_collection(self, name):
            observed["deleted"] = name

    def connect(**kwargs):
        observed["connection"] = kwargs
        return Client()

    monkeypatch.setattr(chromadb, "HttpClient", connect)
    pipe = RAGPipeline(
        PipelineConfig.model_validate(
            {
                "store": {"backend": "chroma"},
                "retrieval": {"method": "dense"},
            }
        )
    )
    doc = Document(source="solar", text="Solar battery storage.", metadata={"topic": "energy"})
    pipe.ingest_documents([doc])
    assert observed["connection"]["host"] == host
    assert observed["connection"]["ssl"] and observed["connection"]["port"] == 8443
    assert observed["connection"]["settings"].chroma_server_ssl_verify is True
    assert observed["connection"]["headers"] == {"Authorization": "Bearer unit-test"}
    assert pipe.retrieve("battery", metadata={"topic": "energy"})[0].score == pytest.approx(0.8)
    assert pipe.delete_document(doc.id) and observed["deleted"].startswith("ragforge-")


@pytest.mark.parametrize("host,tls", [("chroma.invalid", "0"), ("http://chroma.invalid", "1")])
@pytest.mark.parametrize("native", [False, True])
def test_chroma_rejects_authentication_without_https(monkeypatch, host, tls, native):
    chromadb = pytest.importorskip("chromadb")
    monkeypatch.setenv("RAGFORGE_CHROMA_HOST", host)
    monkeypatch.setenv("RAGFORGE_CHROMA_TLS", tls)
    if native:
        monkeypatch.delenv("RAGFORGE_CHROMA_TOKEN", raising=False)
        monkeypatch.setenv(
            "CHROMA_CLIENT_AUTH_PROVIDER", "chromadb.auth.token_authn.TokenAuthClientProvider"
        )
        monkeypatch.setenv("CHROMA_CLIENT_AUTH_CREDENTIALS", "unit-test")
    else:
        monkeypatch.setenv("RAGFORGE_CHROMA_TOKEN", "unit-test")

    def unexpected_connection(**kwargs):
        pytest.fail("A connection must not receive a token unless it uses verified HTTPS")

    monkeypatch.setattr(chromadb, "HttpClient", unexpected_connection)
    with pytest.raises(ValueError, match="requires verified HTTPS"):
        RAGPipeline(PipelineConfig.model_validate({"store": {"backend": "chroma"}}))


def test_chroma_ephemeral_mode_cannot_select_remote_api(monkeypatch):
    chromadb = pytest.importorskip("chromadb")
    monkeypatch.delenv("RAGFORGE_CHROMA_HOST", raising=False)
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.fastapi.FastAPI")

    def unexpected_client(**kwargs):
        pytest.fail("Only an in-process API can use the ephemeral client")

    monkeypatch.setattr(chromadb, "EphemeralClient", unexpected_client)
    with pytest.raises(ValueError, match="set RAGFORGE_CHROMA_HOST"):
        RAGPipeline(PipelineConfig.model_validate({"store": {"backend": "chroma"}}))
