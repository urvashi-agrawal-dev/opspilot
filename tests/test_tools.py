import time

from pydantic import BaseModel

from app.agent.tools import Tool, ToolRegistry


def test_unknown_tool_returns_structured_error(app):
    r = app.tools.execute("delete_all_orders", {})
    assert not r.ok and r.error == "unknown_tool"
    assert "search_knowledge_base" in r.message


def test_invalid_arguments_are_explained_to_the_model(app):
    r = app.tools.execute("get_order_status", {"order_id": "abc"})
    assert not r.ok and r.error == "invalid_arguments" and "order_id" in r.message
    r = app.tools.execute("capture_lead", {"name": "Asha", "interest": "bridal set"})
    assert not r.ok and "email or a phone" in r.message


def test_order_lookup_hides_payment_details_until_verified(app):
    anon = app.tools.execute("get_order_status", {"order_id": 1041})
    assert anon.ok and anon.data["identity_verified"] is False and "amount_inr" not in anon.data
    verified = app.tools.execute("get_order_status", {"order_id": 1041, "email": "ananya@example.com"})
    assert verified.data["identity_verified"] is True and verified.data["amount_inr"] == 3780
    wrong = app.tools.execute("get_order_status", {"order_id": 1041, "email": "someone@example.com"})
    assert not wrong.ok and wrong.error == "verification_failed"


def test_missing_order_is_not_retried(app):
    r = app.tools.execute("get_order_status", {"order_id": 9999})
    assert not r.ok and r.error == "not_found" and r.attempts == 1


def test_transient_failures_are_retried(app):
    app.store.inventory_failures_to_inject = 2  # warehouse API fails twice, then recovers
    r = app.tools.execute("check_inventory", {"product": "NJ-E302"})
    assert r.ok and r.attempts == 3 and r.data["products"][0]["units_available"] == 6


def test_gives_up_after_retries(app):
    app.store.inventory_failures_to_inject = 10
    r = app.tools.execute("check_inventory", {"product": "NJ-E302"})
    assert not r.ok and r.error == "unavailable" and r.attempts == 3


class _Args(BaseModel):
    x: int = 1


def test_slow_tools_time_out():
    slow = Tool("slow", "sleeps", _Args, lambda a: time.sleep(1))
    registry = ToolRegistry([slow], timeout_s=0.1, retries=1)
    r = registry.execute("slow", {})
    assert not r.ok and r.error == "unavailable" and "timed out" in r.message


def test_crashing_tool_does_not_leak_internals():
    def boom(a):
        raise RuntimeError("password=hunter2 in SQL")
    registry = ToolRegistry([Tool("boom", "crashes", _Args, boom)], retries=0)
    r = registry.execute("boom", {})
    assert not r.ok and r.error == "tool_crashed" and "hunter2" not in r.message


def test_outreach_is_queued_for_approval_not_sent(app):
    lead = app.tools.execute("capture_lead", {"name": "Asha", "email": "asha@example.com", "interest": "bridal"})
    draft = app.tools.execute("draft_outreach_email", {
        "lead_id": lead.data["lead_id"], "subject": "Your bridal enquiry",
        "body": "Thank you for your enquiry, our designer will call you soon."})
    assert draft.ok and draft.data["status"] == "pending_human_approval"


def test_tool_schemas_are_llm_friendly(app):
    for decl in app.tools.declarations():
        params = decl["parameters"]
        assert params["type"] == "object"
        for prop in params["properties"].values():
            assert "anyOf" not in prop  # simplified for function-calling APIs
