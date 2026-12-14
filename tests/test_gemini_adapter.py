"""Checks the Gemini adapter against the real google-genai types, without network calls."""

from types import SimpleNamespace

from google.genai import types

from app.agent.llm import GeminiLLM, ToolCall
from app.agent.runner import Agent


class FakeModels:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self.responses.pop(0)


def gemini_with(responses) -> tuple[GeminiLLM, FakeModels]:
    llm = GeminiLLM.__new__(GeminiLLM)  # skip the real client
    models = FakeModels(responses)
    llm.client, llm.model, llm.name = SimpleNamespace(models=models), "gemini-test", "gemini:test"
    return llm, models


def response(*parts) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def test_function_calls_are_parsed_and_declared():
    llm, models = gemini_with([response(types.Part(function_call=types.FunctionCall(
        id="fc1", name="get_order_status", args={"order_id": 1042})))])
    out = llm.generate("sys", [{"role": "user", "content": "where is 1042"}],
                       [{"name": "get_order_status", "description": "d",
                         "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}}}}])
    assert out.tool_calls == [ToolCall("fc1", "get_order_status", {"order_id": 1042})]
    config = models.calls[0]["config"]
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].name == "get_order_status"


def test_parallel_tool_results_go_back_in_one_turn():
    llm, _ = gemini_with([])
    calls = [ToolCall("a", "get_order_status", {"order_id": 1}), ToolCall("b", "search_knowledge_base", {"query": "x"})]
    contents = llm._contents([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": calls, "raw": None},
        {"role": "tool", "tool_call_id": "a", "name": "get_order_status", "content": {"ok": True}},
        {"role": "tool", "tool_call_id": "b", "name": "search_knowledge_base", "content": {"ok": True}},
    ])
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert [p.function_response.name for p in contents[2].parts] == ["get_order_status", "search_knowledge_base"]
    assert contents[2].parts[0].function_response.id == "a"


def test_full_agent_loop_with_gemini_adapter(app):
    llm, models = gemini_with([
        response(types.Part(function_call=types.FunctionCall(id="c1", name="search_knowledge_base",
                                                             args={"query": "COD fee"}))),
        response(types.Part(text="Yes, a ₹50 COD handling fee applies. [payments-and-cod.md › Cash on delivery]")),
    ])
    result = Agent(llm, app.tools, app.store).run("Is there a COD fee?")
    assert result.answer.startswith("Yes, a ₹50")
    assert [s.tool for s in result.steps] == ["search_knowledge_base"]
    # Second request carried the model's own turn (raw, with any thought signatures) and the tool result.
    second = models.calls[1]["contents"]
    assert [c.role for c in second] == ["user", "model", "user"]
    assert second[2].parts[0].function_response.response["ok"] is True
