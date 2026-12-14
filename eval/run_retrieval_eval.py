"""Retrieval evaluation: chunking strategy x retrieval mode.

For each answerable question, a retrieved chunk counts as relevant if it comes from the gold
source document AND contains the gold answer text. Reports Hit@1/3/5, MRR@5 and Recall@5.
Unanswerable questions measure whether the low-confidence flag fires (abstention).

Usage:
    python -m eval.run_retrieval_eval --embedder lsa          # offline, no API key
    python -m eval.run_retrieval_eval --embedder gemini       # needs GEMINI_API_KEY
"""

import argparse
import json
import time
from pathlib import Path

from qdrant_client import QdrantClient

from app.config import Settings
from app.rag.chunking import chunk_documents
from app.rag.embeddings import make_embedder
from app.rag.loaders import load_documents
from app.rag.retriever import HybridRetriever

HERE = Path(__file__).resolve().parent


def norm(text: str) -> str:
    return " ".join(text.split()).lower()


def evaluate(retriever: HybridRetriever, questions: list[dict], mode: str, settings: Settings, k: int = 5) -> dict:
    answerable = [q for q in questions if q["source"]]
    unanswerable = [q for q in questions if not q["source"]]
    hits1 = hits3 = hits5 = 0
    rr_total = 0.0
    false_abstain = 0
    misses = []
    for q in answerable:
        hits = retriever.search(q["question"], k=k, mode=mode)
        relevant = [i for i, h in enumerate(hits)
                    if h.chunk.source == q["source"] and norm(q["answer"]) in norm(h.chunk.text)]
        first = relevant[0] + 1 if relevant else None
        hits1 += first == 1
        hits3 += bool(first and first <= 3)
        hits5 += bool(first)
        rr_total += 1 / first if first else 0
        if not first:
            misses.append(q["id"])
        conf = retriever.confidence(q["question"], hits[:settings.top_k], settings.min_similarity,
                                    settings.min_term_coverage)
        false_abstain += conf["low_confidence"]
    correct_abstain = 0
    for q in unanswerable:
        hits = retriever.search(q["question"], k=settings.top_k, mode=mode)
        conf = retriever.confidence(q["question"], hits, settings.min_similarity, settings.min_term_coverage)
        correct_abstain += conf["low_confidence"]
    n = len(answerable)
    return {
        "hit@1": hits1 / n, "hit@3": hits3 / n, "hit@5": hits5 / n, "mrr@5": rr_total / n,
        "abstain_correct": correct_abstain / max(len(unanswerable), 1),
        "abstain_false": false_abstain / n,
        "misses": misses, "n_answerable": n, "n_unanswerable": len(unanswerable),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default=None, help="lsa | gemini | sentence-transformers")
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()

    overrides = {"qdrant_path": ":memory:", "qdrant_url": ""}
    if args.embedder:
        overrides["embedder"] = args.embedder
    settings = Settings(**overrides)
    questions = [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    docs = load_documents(settings.docs_dir)
    client = QdrantClient(location=":memory:")

    rows = []
    for chunking in ("fixed", "heading", "packed"):
        chunks = chunk_documents(docs, chunking, settings.chunk_size, settings.chunk_overlap)
        embedder = make_embedder(settings)
        t0 = time.perf_counter()
        retriever = HybridRetriever(chunks, embedder, client, f"eval_{chunking}")
        index_s = time.perf_counter() - t0
        for mode in ("bm25", "dense", "hybrid"):
            t0 = time.perf_counter()
            metrics = evaluate(retriever, questions, mode, settings)
            per_query_ms = (time.perf_counter() - t0) * 1000 / len(questions)
            rows.append({"chunking": chunking, "mode": mode, "chunks": len(chunks),
                         "embedder": embedder.name, "index_s": round(index_s, 2),
                         "ms_per_query": round(per_query_ms, 1), **metrics})
            print(f"{chunking:8} {mode:7} hit@1={metrics['hit@1']:.2f} hit@3={metrics['hit@3']:.2f} "
                  f"hit@5={metrics['hit@5']:.2f} mrr={metrics['mrr@5']:.3f} "
                  f"abstain={metrics['abstain_correct']:.2f}/{metrics['abstain_false']:.2f} misses={metrics['misses']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = rows[0]["embedder"].split(":")[0]
    (out / f"retrieval_{tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = [
        f"Embedder: `{rows[0]['embedder']}` · {rows[0]['n_answerable']} answerable + "
        f"{rows[0]['n_unanswerable']} unanswerable questions · top-k = 5",
        "",
        "| Chunking | Retrieval | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Abstains on unanswerable | False abstains |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['chunking']} | {r['mode']} | {r['chunks']} | {r['hit@1']:.0%} | {r['hit@3']:.0%} | "
                     f"{r['hit@5']:.0%} | {r['mrr@5']:.3f} | {r['abstain_correct']:.0%} | {r['abstain_false']:.0%} |")
    (out / f"retrieval_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out / f'retrieval_{tag}.md'}")


if __name__ == "__main__":
    main()
