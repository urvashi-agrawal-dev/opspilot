# OpsPilot: RAG and tool-calling agent for business operations

OpsPilot is a customer and operations assistant for **Noorika Jewels**, a fictional Indian D2C jewellery brand. It answers policy and product questions from the brand's documents with citations, looks up orders and stock, escalates what it can't answer to a support ticket, and turns buying intent into CRM leads with follow-up emails that a person must approve before they are sent.

![OpsPilot chat UI with agent trace and approvals queue](docs/screenshot.png)

**Stack:** Python, FastAPI, Gemini (function calling + `gemini-embedding-001`), Qdrant, BM25, SQLAlchemy, Docker, pytest, GitHub Actions.

## What it does

| Capability | How |
|---|---|
| **RAG over business documents** | Markdown policies, a PDF warranty and a CSV product catalog are chunked, embedded and indexed in Qdrant. Hybrid retrieval merges vector search and BM25 with Reciprocal Rank Fusion. Every answer cites `document › section`. |
| **Chunking strategies, measured** | `fixed` (sliding window), `heading` (one chunk per section) and `packed` (heading-aware, small sections packed together). Compared in the evaluation below. |
| **Retrieval evaluation** | 44 answerable questions written in customer language (not copied from the docs), each with a gold document and gold fact, plus 8 out-of-scope questions. Hit@1/3/5, MRR@5, and abstention rates. |
| **Agent with tool calling** | Gemini native function calling over six tools: `search_knowledge_base`, `get_order_status`, `check_inventory`, `create_support_ticket`, `capture_lead`, `draft_outreach_email`. Handles multi-step requests such as *"Where is order 1042 and can I return it?"* (order lookup, then the return policy). |
| **Human in the loop** | The agent never sends email. Drafts go to an approvals queue; a person approves or rejects them in the UI or via the API. |
| **Error handling** | See [Reliability](#reliability). |

## Architecture

```mermaid
flowchart LR
    U[Customer / UI] -->|POST /chat| A[Agent loop]
    A <-->|function calling| G[Gemini]
    A --> T{Tool registry<br/>validation · timeout · retries}
    T --> KB[search_knowledge_base]
    T --> DB[(SQLite / Postgres<br/>orders · products · tickets · leads)]
    T --> Q[Approvals queue]
    KB --> H[Hybrid retriever]
    H --> V[(Qdrant vectors)]
    H --> B[BM25 index]
    D[Docs: .md .pdf .csv] -->|load · chunk · embed| V
    D --> B
    Q -->|person approves| O[Outbox / email provider]
```

1. The agent sends the conversation and tool schemas (generated from pydantic models) to Gemini with automatic function calling turned off, so our loop runs every tool itself.
2. Each tool call is validated, run under a timeout, retried on transient failures, and the result (or a structured error) goes back to the model.
3. The loop ends when the model answers, or when a safety limit is hit; then the request is handed to a person through a ticket.

## Reliability

| Failure | What happens | Test |
|---|---|---|
| Model calls a tool that doesn't exist | Structured `unknown_tool` error listing valid tools; the model recovers | `test_hallucinated_tool_name_is_recoverable` |
| Model sends bad arguments | Pydantic validation; the model gets a field-level message (e.g. `order_id: Input should be a valid integer`) | `test_invalid_arguments_are_explained_to_the_model` |
| Upstream API down (simulated warehouse 503) | Retried with exponential backoff; after 3 attempts the agent escalates with a ticket | `test_transient_failures_are_retried`, `test_tool_outage_escalates_to_ticket` |
| Slow tool | Timeout per call, counted as a retryable failure | `test_slow_tools_time_out` |
| Tool crashes | Logged server-side; the model gets a generic message, never stack traces or SQL | `test_crashing_tool_does_not_leak_internals` |
| Agent loops | Hard step limit, then a ticket | `test_step_limit_stops_runaway_agent` |
| Gemini unavailable | Retries on 429/5xx; if still failing, the customer gets an apology and a ticket | `test_llm_outage_fails_safe` |
| Question not covered by the docs | Low-confidence flag (term coverage + similarity); the agent says so and creates a ticket instead of guessing | `test_out_of_scope_question_escalates_instead_of_guessing` |
| Someone asks about another person's order | Payment details are only returned when the email matches the order | `test_order_lookup_hides_payment_details_until_verified` |

## Evaluation

### Retrieval

Run: `python -m eval.run_retrieval_eval --embedder lsa` (offline) or `--embedder gemini`.

A retrieved chunk counts as relevant only if it comes from the gold document **and** contains the gold fact. Results with the **offline embedder** (TF-IDF + SVD, no API key), which is what CI runs:

| Chunking | Retrieval | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Abstains on unanswerable | False abstains |
|---|---|---|---|---|---|---|---|---|
| fixed | bm25 | 32 | 64% | 86% | 89% | 0.747 | 50% | 11% |
| fixed | dense | 32 | 43% | 73% | 89% | 0.603 | 62% | 18% |
| fixed | hybrid | 32 | 52% | 82% | 91% | 0.672 | 62% | 14% |
| heading | bm25 | 61 | 52% | 77% | 86% | 0.658 | 50% | 11% |
| heading | dense | 61 | 48% | 66% | 77% | 0.579 | 62% | 25% |
| heading | hybrid | 61 | 50% | 70% | 86% | 0.625 | 62% | 18% |
| **packed** | **hybrid** | **31** | **57%** | **82%** | **91%** | **0.695** | **50%** | **14%** |
| packed | bm25 | 31 | 59% | 84% | 89% | 0.717 | 50% | 11% |
| packed | dense | 31 | 52% | 73% | 89% | 0.651 | 62% | 18% |

What the numbers show:

- **Hybrid beats vector-only** in every chunking strategy (hit@5 up to +9 points), because BM25 catches exact terms like *COD*, *HUID* and SKUs.
- **One chunk per section is too small.** Short sections lose context, and `heading` is the weakest strategy. Packing neighbouring sections (`packed`) fixes this and keeps section-level citations, so it is the default.
- **The remaining misses are paraphrases**, e.g. *"Do you deliver to Dubai?"* when the policy says *UAE*, or *"send it back"* versus *return*. A corpus-fitted embedder can't bridge these; a pre-trained one should. Run the Gemini evaluation to measure it.
- The question set is small (52 questions) and was also used to pick the default chunking, so treat the numbers as indicative.

### End-to-end answers

Run: `python -m eval.run_agent_eval` with `LLM_PROVIDER=gemini`. It runs the full agent on every question and reports: gold source cited, gold fact in the answer, LLM-judge correctness and faithfulness to the retrieved passages, and whether out-of-scope questions were escalated rather than guessed. Results are written to `eval/results/agent_gemini.json`.

| Metric (Gemini) | Result |
|---|---|
| Answer correct (LLM judge) | _run `make eval`_ |
| Faithful to retrieved passages | _run `make eval`_ |
| Gold source cited | _run `make eval`_ |
| Out-of-scope questions escalated | _run `make eval`_ |

## Quick start

```bash
git clone <this repo> && cd opspilot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add GEMINI_API_KEY
uvicorn app.api.main:api --reload
# open http://localhost:8000
```

No API key? Run fully offline with a rule-based stand-in for the LLM and the offline embedder:

```bash
LLM_PROVIDER=offline EMBEDDER=lsa uvicorn app.api.main:api --reload
```

With Docker (API + Qdrant server):

```bash
cp .env.example .env && docker compose up --build
```

Tests: `pytest -q` (34 tests, no network needed).

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | `{"message", "session_id"?}` → answer, citations, tool trace, latency |
| `POST` | `/search` | Raw retrieval with scores and confidence, for debugging |
| `GET` | `/approvals` | Drafts waiting for a person |
| `POST` | `/approvals/{id}/approve` · `/reject` | Approve (sends via the outbox) or reject |
| `GET` | `/tickets`, `/leads` | Escalations and CRM leads created by the agent |
| `POST` | `/ingest` | Re-read `data/docs` and rebuild the index |
| `GET` | `/health` | Model, embedder, chunk count |

## Project structure

```
app/
  rag/        loaders (md/pdf/csv) · chunking · embeddings · hybrid retriever · pipeline
  agent/      llm (Gemini + offline) · tools · runner (agent loop) · store (SQLAlchemy models)
  api/        FastAPI app
  static/     chat UI with agent trace and approvals queue
eval/         questions.jsonl · retrieval eval · end-to-end agent eval
data/docs/    sample brand documents (fictional)
tests/        34 tests: chunking, retrieval, tools, agent failure modes, Gemini adapter, API
```

## Design decisions

- **Own agent loop instead of a framework.** About 120 lines, so every retry, timeout and limit is visible and tested.
- **Tool schemas come from pydantic models**, so the schema the LLM sees and the validation the tool runs can't drift apart.
- **Errors are data for the model.** A failed tool returns `{ok: false, error, message}` so the model can fix its arguments, ask the customer, or escalate.
- **Pluggable embedders** (Gemini, sentence-transformers, offline) behind one interface, so the evaluation compares them on the same questions.
- **Consequential actions need a person.** The agent can draft outreach but only a human approval sends it.

## Next steps

- Cross-encoder reranking on the top 20, and LLM query rewriting for paraphrases.
- Postgres + pgvector to keep vectors and business data in one database.
- Streaming responses and per-tool latency metrics (OpenTelemetry).
- WhatsApp channel via the Business API.

---
Noorika Jewels, its policies, products, orders and customers are fictional sample data.
