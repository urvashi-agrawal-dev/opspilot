"""End-to-end answer evaluation: runs the full agent on every question in questions.jsonl.

Metrics
- source_cited:   the answer cites the gold source document (answerable questions)
- fact_match:     the gold fact string appears in the answer (strict; suits extractive answers)
- judge_correct / judge_faithful: an LLM judge (Gemini) grades correctness against the gold fact
                  and faithfulness to the retrieved passages. Only with LLM_PROVIDER=gemini.
- escalated:      unanswerable questions that ended in a support ticket instead of a guess

Usage:
    python -m eval.run_agent_eval                    # uses LLM_PROVIDER from .env
    LLM_PROVIDER=offline EMBEDDER=lsa python -m eval.run_agent_eval
"""

import json
import os
from pathlib import Path

from app.config import Settings
from app.factory import build_app

HERE = Path(__file__).resolve().parent

JUDGE_PROMPT = """You grade a customer-support answer.
Question: {question}
Gold fact (from the policy): {gold}
Retrieved passages the assistant saw:
{passages}
Assistant answer: {answer}

Return JSON only: {{"correct": true/false, "faithful": true/false}}
correct  = the answer states the gold fact (paraphrase is fine) and does not contradict it.
faithful = every factual claim in the answer is supported by the retrieved passages."""


def norm(text: str) -> str:
    return " ".join(text.split()).lower()


def judge(settings: Settings, question: str, gold: str, answer: str, passages: list[str]) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=JUDGE_PROMPT.format(question=question, gold=gold, answer=answer,
                                     passages="\n---\n".join(passages)[:6000]),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    try:
        return json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        return {"correct": False, "faithful": False, "judge_error": True}


def main() -> None:
    overrides = {"qdrant_path": ":memory:", "qdrant_url": "", "database_url": "sqlite://"}
    for key in ("LLM_PROVIDER", "EMBEDDER"):
        if os.getenv(key):
            overrides[key.lower()] = os.environ[key]
    settings = Settings(**overrides)
    app = build_app(settings, today="2026-12-14")
    use_judge = settings.llm_provider == "gemini"
    questions = [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]

    rows = []
    for q in questions:
        result = app.agent.run(q["question"])  # fresh session per question
        tools = [s.tool for s in result.steps]
        passages = [r["text"] for s in result.steps if s.tool == "search_knowledge_base" and s.ok
                    for r in s.result["data"]["results"]]
        row = {"id": q["id"], "question": q["question"], "answer": result.answer, "tools": tools,
               "latency_ms": result.latency_ms, "stopped": result.stopped}
        if q["source"]:
            row["source_cited"] = any(c.startswith(q["source"]) for c in result.citations) and \
                q["source"].split("#")[0] in result.answer
            row["fact_match"] = norm(q["answer"]) in norm(result.answer)
            if use_judge:
                row.update(judge(settings, q["question"], q["answer"], result.answer, passages))
        else:
            row["escalated"] = "create_support_ticket" in tools
        rows.append(row)
        print(f"{q['id']} {'OK ' if row.get('fact_match', row.get('escalated')) else '-- '} {tools}")

    answerable = [r for r in rows if "fact_match" in r]
    unanswerable = [r for r in rows if "escalated" in r]
    summary = {
        "llm": app.agent.llm.name, "embedder": app.retriever.embedder.name,
        "n_answerable": len(answerable), "n_unanswerable": len(unanswerable),
        "source_cited": sum(r["source_cited"] for r in answerable) / len(answerable),
        "fact_match": sum(r["fact_match"] for r in answerable) / len(answerable),
        "escalated_unanswerable": sum(r["escalated"] for r in unanswerable) / len(unanswerable),
        "median_latency_ms": sorted(r["latency_ms"] for r in rows)[len(rows) // 2],
    }
    if use_judge:
        summary["judge_correct"] = sum(bool(r.get("correct")) for r in answerable) / len(answerable)
        summary["judge_faithful"] = sum(bool(r.get("faithful")) for r in answerable) / len(answerable)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    tag = app.agent.llm.name.split(":")[0]
    (out / f"agent_{tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2,
                                                      ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
