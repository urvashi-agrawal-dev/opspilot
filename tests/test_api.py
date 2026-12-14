import pytest
from fastapi.testclient import TestClient

from app.api import main


@pytest.fixture
def client(app, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "build_app", lambda settings: app)
    monkeypatch.setattr(app.settings, "docs_dir", str(tmp_path / "docs"))  # outbox goes to tmp
    (tmp_path / "docs").mkdir()
    with TestClient(main.api) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm"] == "offline" and body["chunks"] > 0


def test_chat_returns_answer_trace_and_session(client):
    body = client.post("/chat", json={"message": "Is there a fee for cash on delivery?"}).json()
    assert "₹50" in body["answer"]
    assert body["steps"][0]["tool"] == "search_knowledge_base"
    assert body["session_id"]


def test_chat_validates_input(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_search_endpoint(client):
    body = client.post("/search", json={"query": "eternity band resizing", "mode": "bm25"}).json()
    assert body["hits"] and "confidence" in body


def test_approval_flow_sends_only_after_approval(client, tmp_path):
    client.post("/chat", json={"message": "I'm Ravi Shah, interested in corporate gifting for 40 people. "
                                          "Email ravi@example.com"})
    pending = client.get("/approvals").json()
    assert len(pending) == 1
    outbox = tmp_path / "outbox.jsonl"
    assert not outbox.exists()  # nothing sent yet
    approved = client.post(f"/approvals/{pending[0]['id']}/approve", json={"reviewer": "priya"}).json()
    assert approved["status"] == "approved" and approved["decided_by"] == "priya"
    assert "ravi@example.com" in outbox.read_text()
    assert client.post(f"/approvals/{pending[0]['id']}/reject").status_code == 409  # already decided
    assert client.get("/leads").json()[0]["email"] == "ravi@example.com"
