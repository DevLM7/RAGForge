import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from ragforge import ingestion, pipeline
from ragforge.api import create_app

HEADERS = {"X-RAGForge-Client": "playground"}


def test_api_complete_workflow(tmp_path):
    state = tmp_path / "state.json"
    client = TestClient(create_app(state), headers=HEADERS)
    assert client.get("/api/health").json()["persistent"]
    assert client.get("/api/workspace").json()["documents"] == []
    assert client.post("/api/demo", json={}).json()["added"] == 6
    upload = client.post(
        "/api/documents",
        params={"name": "tides.txt", "topic": "tides"},
        headers={"Content-Type": "application/octet-stream"},
        content=b"The flood tide arrived at exactly one o'clock.",
    )
    assert upload.status_code == 200, upload.text
    response = client.post(
        "/api/query",
        json={"question": "When did the flood tide arrive?", "metadata": {"topic": "tides"}},
    )
    assert response.status_code == 200, response.text
    assert response.json()["sources"][0]["source"] == "tides.txt"
    assert client.post("/api/retrieve", json={"question": "flood tide"}).json()[0]["scores"]
    cfg = client.get("/api/workspace").json()["config"]
    cfg["retrieval"]["method"] = "bm25"
    updated = client.put("/api/config", json=cfg)
    assert updated.status_code == 200, updated.text
    python = client.get("/api/export/python").text
    namespace = {}
    exec(compile(python, "export.py", "exec"), namespace)
    assert namespace["CONFIG"].retrieval.method == "bm25"
    exported = tmp_path / "pipeline.py"
    exported.write_text(python, encoding="utf-8")
    example = tmp_path / "example.txt"
    example.write_text("The café battery reserve is 30 percent.", encoding="utf-8")
    execution = subprocess.run(
        [sys.executable, str(exported), str(example), "What is the battery reserve?"],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    exported_result = json.loads(execution.stdout)
    assert "café" in exported_result["answer"]
    assert execution.stdout.isascii()
    assert exported_result["sources"]
    assert client.get("/api/export/yaml").text.startswith("loader:")
    assert client.post("/api/chunks", json={"text": "One. Two."}).json()[0]["start"] == 0
    projection = client.post("/api/embeddings", json={"text": "a\nb\nc"}).json()
    assert len(projection["points"]) == 3 and projection["dimension"] == 384
    assert client.post("/api/evaluate", json={}).json()["questions"] == 12
    compared = client.post("/api/compare", json={"configs": [cfg, cfg]}).json()
    assert len(compared) == 2 and "summary" in compared[0]
    reopened = TestClient(create_app(state), headers=HEADERS)
    documents = reopened.get("/api/workspace").json()["documents"]
    entry = next(doc for doc in documents if doc["source"] == "tides.txt")
    assert reopened.delete("/api/documents/" + entry["id"]).status_code == 200
    assert reopened.delete("/api/documents/" + entry["id"]).status_code == 404


def test_api_rejects_invalid_requests():
    client = TestClient(create_app())
    assert client.post("/api/demo", json={}).status_code == 403
    assert client.get("/api/health", headers={"Host": "unknown.example"}).status_code == 400
    assert (
        client.post(
            "/api/documents?name=../bad.txt",
            content=b"x",
            headers={**HEADERS, "Content-Type": "application/octet-stream"},
        ).status_code
        == 400
    )
    invalid = client.post("/api/query", json={"question": "", "key": "private"}, headers=HEADERS)
    assert invalid.status_code == 422
    assert "private" not in invalid.text
    huge = json.dumps({"question": "x" * 140000})
    assert client.post("/api/query", content=huge, headers=HEADERS).status_code == 413
    assert (
        client.post("/api/url", json={"url": "https://example.org"}, headers=HEADERS).status_code
        == 400
    )


def test_public_demo_uses_only_atlas_and_blocks_workspace_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGFORGE_ALLOW_URLS", "1")
    state_path = tmp_path / "workspace.json"
    state_path.write_text("private workspace sentinel", encoding="utf-8")
    client = TestClient(create_app(state_path, public_demo=True), headers=HEADERS)
    assert client.get("/api/health").json()["persistent"] is False
    workspace = client.get("/api/workspace").json()
    assert workspace["public_demo"] and workspace["demo"]
    assert len(workspace["documents"]) == 6
    assert workspace["config"]["loader"]["allow_urls"] is False

    result = client.post(
        "/api/query",
        json={"question": "What percentage charge is reserved for emergency lighting?"},
    )
    assert result.status_code == 200
    assert "30 percent" in result.json()["answer"]
    assert result.json()["sources"][0]["source"] == "atlas/microgrid.md"

    denied = [
        client.post("/api/demo", json={}),
        client.post("/api/documents?name=note.txt", content=b"hello"),
        client.post("/api/url", json={"url": "https://example.org"}),
        client.delete("/api/documents/" + workspace["documents"][0]["id"]),
        client.put("/api/config", json=workspace["config"]),
    ]
    assert all(response.status_code == 403 for response in denied)
    assert state_path.read_text(encoding="utf-8") == "private workspace sentinel"

    baseline = workspace["config"]
    bm25 = {**baseline, "retrieval": {**baseline["retrieval"], "method": "bm25"}}
    assert client.post("/api/compare", json={"configs": [baseline, bm25]}).status_code == 200
    remote = {**baseline, "embedding": {**baseline["embedding"], "provider": "openai"}}
    assert client.post("/api/compare", json={"configs": [baseline, remote]}).status_code == 400


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("source", ["atlas-notes.json", "file:///atlas-notes.json"])
def test_url_import_requires_https(monkeypatch, enabled, source):
    monkeypatch.setenv("RAGFORGE_ALLOW_URLS", enabled)
    client = TestClient(create_app(), headers=HEADERS)
    response = client.post("/api/url", json={"url": source})
    assert response.status_code == 400
    message = "disabled" if enabled == "0" else "public HTTPS"
    assert message in response.json()["detail"]
    assert client.get("/api/workspace").json()["documents"] == []


def test_browser_workspace_uses_saved_documents_and_offline_providers(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGFORGE_ALLOW_URLS", "1")
    monkeypatch.setenv("RAGFORGE_ALLOW_OCR", "1")
    path = tmp_path / "workspace.json"
    client = TestClient(create_app(path, browser_workspace=True), headers=HEADERS)
    workspace = client.get("/api/workspace").json()
    assert workspace["documents"] == []
    config = workspace["config"]
    assert config["loader"]["max_pages"] == 200
    assert config["generation"]["provider"] == "extractive"
    config["loader"].update(allow_urls=True, ocr=True, max_pages=150)
    config["retrieval"]["method"] = "bm25"
    response = client.put("/api/config", json=config)
    assert response.status_code == 200
    assert response.json()["loader"]["allow_urls"] is False
    assert response.json()["loader"]["ocr"] is False
    assert client.post("/api/url", json={"url": "https://example.org"}).status_code == 400
    uploaded = client.post(
        "/api/documents?name=trail.txt",
        content=b"The Meadow Trail opens at sunrise.",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert uploaded.status_code == 200

    reopened = TestClient(create_app(path, browser_workspace=True), headers=HEADERS)
    result = reopened.post("/api/query", json={"question": "When does Meadow Trail open?"})
    assert result.json()["sources"][0]["source"] == "trail.txt"
    restored = reopened.get("/api/workspace").json()["config"]
    assert restored["loader"]["max_pages"] == 150
    assert restored["retrieval"]["method"] == "bm25"
    remote = {**config, "embedding": {**config["embedding"], "provider": "openai"}}
    assert reopened.put("/api/config", json=remote).status_code == 400
    assert reopened.post("/api/compare", json={"configs": [config, remote]}).status_code == 400


def test_saved_browser_workspace_upgrades_extractively_without_reuploading(tmp_path):
    path = tmp_path / "workspace.json"
    original = TestClient(create_app(path), headers=HEADERS)
    assert (
        original.post(
            "/api/documents?name=annual.txt",
            headers={"Content-Type": "application/octet-stream"},
            content=b"(In thousands)\n2026 2025\nNet income $ 720 $ 690",
        ).status_code
        == 200
    )
    reopened = TestClient(create_app(path, browser_workspace=True), headers=HEADERS)
    response = reopened.post("/api/query", json={"question": "What was net income in 2026?"})
    assert response.json()["provider"] == "extractive"
    assert response.json()["answer"] == "Net income in 2026 was $720 thousand. [S1]"


@pytest.mark.parametrize("change_limits", [False, True])
def test_url_import_fetch_does_not_lock_workspace(monkeypatch, change_limits):
    monkeypatch.setenv("RAGFORGE_ALLOW_URLS", "1")
    fetching = Event()
    release = Event()

    def fetch(url, config):
        assert config.allow_urls
        fetching.set()
        assert release.wait(10)
        return b"<article>Atlas tide readers use a solar battery.</article>"

    monkeypatch.setattr(ingestion, "public_html", fetch)
    client = TestClient(create_app(), headers=HEADERS)
    with ThreadPoolExecutor(max_workers=2) as workers:
        request = workers.submit(
            client.post, "/api/url", json={"url": "https://example.org/atlas?view=full"}
        )
        try:
            assert fetching.wait(5)
            workspace = workers.submit(client.get, "/api/workspace").result(timeout=5).json()
            assert workspace["documents"] == []
            if change_limits:
                config = workspace["config"]
                config["loader"]["max_chars"] -= 1
                updated = workers.submit(client.put, "/api/config", json=config)
                assert updated.result(timeout=5).status_code == 200
        finally:
            release.set()
        result = request.result(timeout=5)

    if change_limits:
        assert result.status_code == 409
        assert client.get("/api/workspace").json()["documents"] == []
    else:
        assert result.status_code == 200, result.text
        assert result.json()["added"] == 1
        chunks = client.post("/api/retrieve", json={"question": "solar battery"}).json()
        assert chunks[0]["chunk"]["source"] == "https://example.org/atlas"


def test_saved_semantic_workspace_reopens_after_work_budget_changes(monkeypatch, tmp_path):
    state = tmp_path / "workspace.json"
    client = TestClient(create_app(state), headers=HEADERS)
    config = client.get("/api/workspace").json()["config"]
    config["chunking"]["strategy"] = "semantic"
    assert client.put("/api/config", json=config).status_code == 200
    kwargs = {
        "headers": {"Content-Type": "application/octet-stream"},
        "content": b"Atlas forecast. Harbor weather. Ferry schedules.",
    }
    assert client.post("/api/documents", params={"name": "atlas.txt"}, **kwargs).status_code == 200
    monkeypatch.setattr(pipeline, "MAX_SEMANTIC_SEGMENTS", 2)

    reopened = TestClient(create_app(state), headers=HEADERS)
    workspace = reopened.get("/api/workspace").json()
    assert [document["source"] for document in workspace["documents"]] == ["atlas.txt"]
    result = reopened.post("/api/documents", params={"name": "other.txt"}, **kwargs)
    assert result.status_code == 200 and result.json()["skipped"] == 1
    kwargs["content"] = b"Two new clouds. A brief shower. A warm afternoon."
    result = reopened.post("/api/documents", params={"name": "other.txt"}, **kwargs)
    assert result.status_code == 400
    assert "sentence limit" in result.json()["detail"]


def test_preexisting_token_workspace_reopens_with_stricter_import_limits(monkeypatch, tmp_path):
    state = tmp_path / "workspace.json"
    client = TestClient(create_app(state), headers=HEADERS)
    config = client.get("/api/workspace").json()["config"]
    config["chunking"].update(strategy="token", size=3, overlap=2)
    assert client.put("/api/config", json=config).status_code == 200
    response = client.post(
        "/api/documents",
        params={"name": "atlas.txt"},
        content=b"Harbor lights switch to the reserve battery.",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 200
    monkeypatch.setattr(pipeline, "MAX_CHUNK_CHARS", 10)
    monkeypatch.setattr(pipeline, "MAX_SPARSE_TOKENS", 3)
    reopened = TestClient(create_app(state), headers=HEADERS)
    result = reopened.post("/api/retrieve", json={"question": "reserve battery"})
    assert result.status_code == 200 and result.json()
    config["retrieval"]["method"] = "bm25"
    assert reopened.put("/api/config", json=config).status_code == 200
