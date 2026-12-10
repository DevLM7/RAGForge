import json
import os
import subprocess
import sys

from fastapi.testclient import TestClient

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
    example.write_text("The battery reserve is 30 percent.", encoding="utf-8")
    execution = subprocess.run(
        [sys.executable, str(exported), str(example), "What is the battery reserve?"],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    assert json.loads(execution.stdout)["sources"]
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
