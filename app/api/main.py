"""HTTP API and chat UI."""

import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..agent.store import Approval, Lead, Ticket
from ..config import get_settings
from ..factory import App, build_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
STATIC = Path(__file__).resolve().parent.parent / "static"
state: dict[str, App] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["app"] = build_app(get_settings())
    yield
    state["app"].retriever.client.close()


api = FastAPI(title="OpsPilot", version="1.0.0", lifespan=lifespan,
              description="RAG + tool-calling operations agent for a jewellery brand.")


def app_state() -> App:
    return state["app"]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(None, max_length=64)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(4, ge=1, le=10)
    mode: str | None = Field(None, pattern="^(hybrid|dense|bm25)$")


class Decision(BaseModel):
    reviewer: str = Field("team", max_length=80)


@api.get("/")
def ui():
    return FileResponse(STATIC / "index.html")


@api.get("/health")
def health():
    a = app_state()
    return {"status": "ok", "llm": a.agent.llm.name, "embedder": a.retriever.embedder.name,
            "chunks": len(a.retriever.chunks), "retrieval_mode": a.retriever.mode}


@api.post("/chat")
def chat(req: ChatRequest):
    result = app_state().agent.run(req.message, req.session_id)
    return asdict(result)


@api.post("/search")
def search(req: SearchRequest):
    """Raw retrieval, for debugging the knowledge base."""
    a = app_state()
    hits = a.retriever.search(req.query, k=req.top_k, mode=req.mode)
    return {"confidence": a.retriever.confidence(req.query, hits, a.settings.min_similarity,
                                                 a.settings.min_term_coverage),
            "hits": [{"citation": h.chunk.citation, "score": round(h.score, 3), "similarity": h.similarity,
                      "dense_rank": h.dense_rank, "bm25_rank": h.bm25_rank, "text": h.chunk.text} for h in hits]}


@api.get("/approvals")
def list_approvals(status: str = "pending"):
    a = app_state()
    with a.store.session() as s:
        rows = s.scalars(select(Approval).where(Approval.status == status).order_by(Approval.id.desc()))
        return [a.store.as_dict(r) for r in rows]


def _decide(approval_id: int, decision: str, reviewer: str) -> dict:
    a = app_state()
    with a.store.session() as s:
        approval = s.get(Approval, approval_id)
        if approval is None:
            raise HTTPException(404, "Approval not found")
        if approval.status != "pending":
            raise HTTPException(409, f"Already {approval.status}")
        approval.status, approval.decided_by = decision, reviewer
        approval.decided_at = datetime.now(timezone.utc)
        s.commit()
        if decision == "approved":
            # Demo "send": append to an outbox file. Swap in an email provider here.
            outbox = Path(a.settings.docs_dir).parent / "outbox.jsonl"
            with outbox.open("a", encoding="utf-8") as f:
                f.write(a.store.outbox_line(approval) + "\n")
        return a.store.as_dict(approval)


@api.post("/approvals/{approval_id}/approve")
def approve(approval_id: int, body: Decision | None = None):
    return _decide(approval_id, "approved", (body or Decision()).reviewer)


@api.post("/approvals/{approval_id}/reject")
def reject(approval_id: int, body: Decision | None = None):
    return _decide(approval_id, "rejected", (body or Decision()).reviewer)


@api.get("/tickets")
def tickets():
    a = app_state()
    with a.store.session() as s:
        return [a.store.as_dict(t) for t in s.scalars(select(Ticket).order_by(Ticket.id.desc()))]


@api.get("/leads")
def leads():
    a = app_state()
    with a.store.session() as s:
        return [a.store.as_dict(lead) for lead in s.scalars(select(Lead).order_by(Lead.id.desc()))]


@api.post("/ingest")
def ingest():
    """Re-read the documents folder and rebuild the index (after adding or editing documents)."""
    old = state.pop("app", None)
    if old is not None:
        old.retriever.client.close()  # embedded Qdrant allows one open client per folder
    state["app"] = build_app(get_settings())
    return health()
