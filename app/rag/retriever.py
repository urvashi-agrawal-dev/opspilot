"""Hybrid retrieval: Qdrant vector search + BM25 keyword search, merged with Reciprocal Rank Fusion."""

import re
import uuid
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .embeddings import Embedder

_STOP = set("a an and are as at be by can do does for from has have how i if in is it its me my "
            "of on or our so the their this to was we what when where which who why will with you your".split())


def _stem(t: str) -> str:
    # Light suffix stripping so "returned"/"returns"/"returning" match "return".
    for suffix in ("ing", "ed", "es", "s"):
        if len(t) > len(suffix) + 3 and t.endswith(suffix):
            return t[: -len(suffix)]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9₹]+", text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused score, normalised so the best possible result is 1.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    similarity: float | None = None  # cosine similarity from vector search (confidence signal)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, client: QdrantClient,
                 collection: str, mode: str = "hybrid", rrf_k: int = 60):
        if not chunks:
            raise ValueError("Cannot build a retriever with no chunks")
        self.chunks, self.embedder, self.client = chunks, embedder, client
        self.collection, self.mode, self.rrf_k = collection, mode, rrf_k
        self._by_id = {c.id: c for c in chunks}
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self._index()

    def _index(self) -> None:
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        vectors = self.embedder.embed_documents(texts)
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
        self.client.upsert(self.collection, points=[
            PointStruct(id=str(uuid.UUID(c.id)), vector=v.tolist(),
                        payload={"chunk_id": c.id, "source": c.source, "section": c.section})
            for c, v in zip(self.chunks, vectors)
        ])

    def _dense(self, query: str, n: int) -> list[tuple[str, float]]:
        vector = self.embedder.embed_query(query)
        result = self.client.query_points(self.collection, query=vector.tolist(), limit=n)
        return [(p.payload["chunk_id"], float(p.score)) for p in result.points]

    def _keyword(self, query: str, n: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:n]
        return [self.chunks[i].id for i in order if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str | None = None) -> list[Hit]:
        mode = mode or self.mode
        pool = max(k * 5, 20)
        dense_scored = self._dense(query, pool) if mode in ("dense", "hybrid") else []
        dense = [cid for cid, _ in dense_scored]
        similarity = dict(dense_scored)
        keyword = self._keyword(query, pool) if mode in ("bm25", "hybrid") else []
        lists = [lst for lst in (dense, keyword) if lst]
        if not lists:
            return []
        fused: dict[str, float] = {}
        for lst in lists:
            for rank, cid in enumerate(lst):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        best_possible = len(lists) / (self.rrf_k + 1)
        dense_pos = {cid: i + 1 for i, cid in enumerate(dense)}
        bm25_pos = {cid: i + 1 for i, cid in enumerate(keyword)}
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(self._by_id[cid], score / best_possible, dense_pos.get(cid), bm25_pos.get(cid),
                    similarity.get(cid))
                for cid, score in ranked]

    def confidence(self, query: str, hits: list[Hit], min_similarity: float = 0.0,
                   min_coverage: float = 0.5) -> dict:
        """Signals for whether the knowledge base actually answers the query.

        term_coverage: share of the query's content words that appear in the retrieved text.
        similarity:    best cosine similarity from vector search (meaningful with a
                       pre-trained embedder; calibrate min_similarity with the eval script).
        """
        terms = set(tokenize(query))
        found = set(tokenize(" ".join(h.chunk.text for h in hits)))
        coverage = len(terms & found) / len(terms) if terms else 0.0
        sims = [h.similarity for h in hits if h.similarity is not None]
        similarity = max(sims) if sims else None
        low = (not hits or coverage < min_coverage
               or (similarity is not None and similarity < min_similarity))
        return {"term_coverage": round(coverage, 2),
                "similarity": None if similarity is None else round(similarity, 3),
                "low_confidence": low}
