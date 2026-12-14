"""The agent loop: the LLM picks tools, we run them safely, results go back to the LLM,
until it answers or a safety limit is hit."""

import time
import uuid
from dataclasses import dataclass, field

from .llm import LLM, LLMResponse
from .store import Store, Ticket
from .tools import ToolRegistry, ToolResult

SYSTEM_PROMPT = """You are OpsPilot, the customer and operations assistant for Noorika Jewels, an Indian D2C jewellery brand.

Rules:
1. For any question about policies, products, prices, shipping, returns, warranty, sizing, care, payments, gold purity, custom orders or stores, call search_knowledge_base first. Answer ONLY from the passages it returns and cite each fact like [returns-and-exchanges.md › Return window]. Never invent a policy, price or timeline.
2. If search_knowledge_base returns low_confidence: true, or the passages do not answer the question, say you don't have that information and call create_support_ticket so a person follows up. Do not guess.
3. For order questions call get_order_status. Pass the customer's email if they gave it. Only share payment details when identity_verified is true.
4. Break multi-part requests into steps: e.g. look up the order, then search the return policy, then combine both into one answer (check dates against the policy).
5. When a customer shows buying intent (custom or bridal orders, bulk/corporate gifting, a quote) and gives contact details, call capture_lead, then draft_outreach_email. Emails are never sent automatically: tell the customer the team will follow up.
6. If a tool returns ok: false, read the error. Fix invalid arguments and retry once; for not_found ask the customer to check; for unavailable apologise and create a support ticket.
7. Damaged, missing or wrong deliveries are urgent: create a ticket with priority "urgent".
8. Be concise and warm. Use ₹ for prices. Today's date matters for return windows: compare it with delivered_date."""


@dataclass
class Step:
    tool: str
    args: dict
    ok: bool
    result: dict
    attempts: int
    latency_ms: int


@dataclass
class AgentResult:
    answer: str
    session_id: str
    steps: list[Step] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    stopped: str = "answered"  # answered | step_limit | llm_error
    model: str = ""
    latency_ms: int = 0


class Agent:
    def __init__(self, llm: LLM, tools: ToolRegistry, store: Store, max_steps: int = 6,
                 today: str | None = None):
        self.llm, self.tools, self.store, self.max_steps = llm, tools, store, max_steps
        self.today = today
        self.sessions: dict[str, list[dict]] = {}

    def _system(self) -> str:
        today = self.today or time.strftime("%Y-%m-%d")
        return f"{SYSTEM_PROMPT}\n\nToday's date: {today}."

    def run(self, message: str, session_id: str | None = None) -> AgentResult:
        start = time.perf_counter()
        session_id = session_id or uuid.uuid4().hex[:12]
        history = self.sessions.setdefault(session_id, [])
        history.append({"role": "user", "content": message})
        result = AgentResult(answer="", session_id=session_id, model=self.llm.name)

        for _ in range(self.max_steps):
            try:
                response: LLMResponse = self.llm.generate(self._system(), history, self.tools.declarations())
            except Exception as e:  # LLM down after its own retries: fail safe, hand off to a human
                ticket_id = self._fallback_ticket(message, f"LLM error: {type(e).__name__}: {e}")
                result.answer = (f"Sorry, I'm having trouble right now. I've passed your message to our team "
                                 f"(ticket #{ticket_id}) and they'll reply within 24 hours.")
                result.stopped = "llm_error"
                break

            history.append({"role": "assistant", "content": response.text,
                            "tool_calls": response.tool_calls, "raw": response.raw})
            if not response.tool_calls:
                result.answer = response.text or "Sorry, I couldn't produce an answer. Could you rephrase?"
                break

            for call in response.tool_calls:
                outcome: ToolResult = self.tools.execute(call.name, call.args)
                payload = outcome.for_model()
                history.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": payload})
                result.steps.append(Step(call.name, outcome.args, outcome.ok, payload,
                                         outcome.attempts, outcome.latency_ms))
                if call.name == "search_knowledge_base" and outcome.ok:
                    result.citations += [r["citation"] for r in outcome.data["results"]]
        else:
            ticket_id = self._fallback_ticket(message, f"Agent hit the {self.max_steps}-step limit")
            result.answer = (f"This needs a closer look from our team. I've created ticket #{ticket_id} "
                             f"and they'll get back to you within 24 hours.")
            result.stopped = "step_limit"

        # Keep only the citations the answer actually uses (fall back to all retrieved).
        used = [c for c in dict.fromkeys(result.citations) if c in result.answer]
        result.citations = used or list(dict.fromkeys(result.citations))
        self._trim(history)
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        return result

    def _fallback_ticket(self, message: str, reason: str) -> int:
        with self.store.session() as s:
            t = Ticket(subject="Assistant could not complete a request", priority="normal",
                       description=f"Customer message: {message}\nReason: {reason}")
            s.add(t)
            s.commit()
            return t.id

    @staticmethod
    def _trim(history: list[dict], keep_turns: int = 10) -> None:
        """Bound memory: keep the last N user turns and everything after them."""
        user_idx = [i for i, m in enumerate(history) if m["role"] == "user"]
        if len(user_idx) > keep_turns:
            del history[: user_idx[-keep_turns]]


