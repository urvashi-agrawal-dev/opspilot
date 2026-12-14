from sqlalchemy import select

from app.agent.llm import LLMResponse, ToolCall
from app.agent.runner import Agent
from app.agent.store import Approval, Ticket


def tools_used(result):
    return [s.tool for s in result.steps]


def test_policy_question_is_answered_with_citations(app):
    r = app.agent.run("How long do I have to return a ring?")
    assert tools_used(r) == ["search_knowledge_base"]
    assert "15 days" in r.answer
    assert any("returns-and-exchanges.md" in c for c in r.citations)


def test_multi_step_order_plus_policy(app):
    r = app.agent.run("Where is my order 1042 and can I return it if I don't like it?")
    assert set(tools_used(r)) == {"get_order_status", "search_knowledge_base"}
    assert "Dispatched" in r.answer and "BLU2210042" in r.answer


def test_lead_capture_then_draft_waits_for_approval(app):
    r = app.agent.run("Hi, I'm Meera Kapoor. I'm interested in a custom bridal set, "
                      "budget ₹3,00,000. Email meera@example.com")
    assert tools_used(r) == ["capture_lead", "draft_outreach_email"]
    with app.store.session() as s:
        approval = s.scalars(select(Approval)).one()
        assert approval.status == "pending" and approval.payload["to"] == "meera@example.com"


def test_out_of_scope_question_escalates_instead_of_guessing(app):
    r = app.agent.run("Do you sell luxury watches?")
    assert tools_used(r) == ["search_knowledge_base", "create_support_ticket"]
    assert "ticket" in r.answer.lower()


def test_tool_outage_escalates_to_ticket(app):
    app.store.inventory_failures_to_inject = 10
    r = app.agent.run("Is the Ira Diamond Studs in stock?")
    assert "create_support_ticket" in tools_used(r)


class LoopingLLM:
    """Misbehaving model that never stops calling tools."""
    name = "looping"

    def generate(self, system, messages, tools):
        return LLMResponse(tool_calls=[ToolCall("c", "search_knowledge_base", {"query": "returns policy"})])


class BrokenLLM:
    name = "broken"

    def generate(self, system, messages, tools):
        raise TimeoutError("model API unreachable")


def test_step_limit_stops_runaway_agent(app):
    agent = Agent(LoopingLLM(), app.tools, app.store, max_steps=3)
    r = agent.run("hello")
    assert r.stopped == "step_limit" and len(r.steps) == 3
    with app.store.session() as s:
        assert s.scalars(select(Ticket)).first() is not None


def test_llm_outage_fails_safe(app):
    agent = Agent(BrokenLLM(), app.tools, app.store)
    r = agent.run("Where is my order?")
    assert r.stopped == "llm_error" and "ticket" in r.answer


def test_hallucinated_tool_name_is_recoverable(app):
    class Confused:
        name = "confused"
        calls = 0

        def generate(self, system, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(tool_calls=[ToolCall("c1", "refund_order", {"order_id": 1})])
            assert messages[-1]["content"]["error"] == "unknown_tool"  # model sees the error
            return LLMResponse(text="I can't issue refunds directly, but I can raise a ticket.")

    r = Agent(Confused(), app.tools, app.store).run("refund order 1")
    assert r.stopped == "answered" and "ticket" in r.answer


def test_sessions_keep_conversation_history(app):
    first = app.agent.run("How long do I have to return a ring?")
    app.agent.run("And for earrings?", session_id=first.session_id)
    history = app.agent.sessions[first.session_id]
    assert sum(m["role"] == "user" for m in history) == 2
