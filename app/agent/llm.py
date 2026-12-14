"""LLM backends for the agent.

Messages use one internal format so the agent loop doesn't depend on a vendor SDK:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [ToolCall], "raw": <vendor object>}
  {"role": "tool", "tool_call_id": str, "name": str, "content": dict}
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

log = logging.getLogger("opspilot.llm")


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None


class LLM(Protocol):
    name: str

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


# ---------------------------------------------------------------- Gemini

def _is_retryable(exc: BaseException) -> bool:
    from google.genai import errors

    return isinstance(exc, errors.APIError) and getattr(exc, "code", None) in (408, 429, 500, 502, 503, 504)


class GeminiLLM:
    """Gemini with native function calling (automatic calling disabled: our loop runs the tools)."""

    def __init__(self, api_key: str, model: str, thinking_level: str = "low", timeout_s: float = 45.0):
        from google import genai
        from google.genai import types

        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for LLM_PROVIDER=gemini")
        # A hard timeout per request, so a stalled call can't hang the chat.
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model = model
        self.thinking_level = (thinking_level or "").upper() or None
        self.name = f"gemini:{model}"

    def _contents(self, messages: list[dict]) -> list:
        from google.genai import types

        contents: list = []
        for m in messages:
            if m["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
            elif m["role"] == "assistant":
                if m.get("raw") is not None:  # keeps Gemini's thought signatures intact
                    contents.append(m["raw"])
                    continue
                parts = [types.Part(text=m["content"])] if m.get("content") else []
                parts += [types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args))
                          for c in m.get("tool_calls", [])]
                contents.append(types.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = types.Part.from_function_response(name=m["name"], response=m["content"], id=m["tool_call_id"])
                # Responses to parallel calls go back together in one turn.
                previous = contents[-1] if contents else None
                if previous is not None and previous.role == "user" and previous.parts[0].function_response:
                    previous.parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    @retry(retry=retry_if_exception(_is_retryable), stop=stop_after_attempt(4),
           wait=wait_exponential(min=1, max=16), reraise=True)
    def _call(self, contents, config):
        return self.client.models.generate_content(model=self.model, contents=contents, config=config)

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        from google.genai import errors, types

        # Temperature is left at the model default, as Google recommends for Gemini 3.x.
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level) if self.thinking_level else None,
        )
        start = time.perf_counter()
        try:
            response = self._call(self._contents(messages), config)
        except errors.ClientError as e:
            # Older models don't accept thinking_level: drop it once and carry on without it.
            if self.thinking_level and "thinking" in str(e).lower():
                log.warning("model %s rejected thinking_level; continuing without it", self.model)
                self.thinking_level, config.thinking_config = None, None
                response = self._call(self._contents(messages), config)
            else:
                raise
        log.info("gemini call took %.1fs (%d tool calls)", time.perf_counter() - start,
                 len(response.function_calls or []))
        if not response.candidates or response.candidates[0].content is None:
            return LLMResponse(text="")
        content = response.candidates[0].content
        calls = [ToolCall(id=fc.id or f"call_{i}", name=fc.name, args=dict(fc.args or {}))
                 for i, fc in enumerate(response.function_calls or [])]
        text = "".join(p.text for p in (content.parts or []) if p.text and not getattr(p, "thought", False))
        return LLMResponse(text=text.strip(), tool_calls=calls, raw=content)


# ---------------------------------------------------------------- Offline stand-in

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"\+?\d[\d \-]{8,14}\d")
_ORDER = re.compile(r"(?:order|#)\D{0,12}(\d{3,6})", re.I)
_SKU = re.compile(r"\bNJ-[A-Z]\d{3}\b", re.I)
_LEAD_WORDS = ("bridal", "custom", "bulk", "corporate", "quote", "interested in", "consultation", "gifting")
_STOCK_WORDS = ("in stock", "stock", "availability", "available")


class OfflineLLM:
    """Deterministic rule-based stand-in for an LLM.

    It plans tool calls from keywords and answers extractively from tool results, so the
    demo, the API and the test suite run without an API key. It is not meant to be smart:
    real answers come from GeminiLLM.
    """

    name = "offline"

    def __init__(self, product_names: list[str] | None = None):
        self.product_names = sorted(product_names or [], key=len, reverse=True)

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        user = messages[last_user]["content"]
        results = [m for m in messages[last_user + 1:] if m["role"] == "tool"]
        if not results:
            return LLMResponse(tool_calls=self._plan(user))
        return self._follow_up(user, results)

    # -- planning
    def _plan(self, user: str) -> list[ToolCall]:
        text, lower, calls = user, user.lower(), []
        email = _EMAIL.search(text)
        order = _ORDER.search(text)
        if order:
            args = {"order_id": int(order.group(1))}
            if email:
                args["email"] = email.group(0)
            calls.append(("get_order_status", args))
        product = self._find_product(text)
        if product and any(w in lower for w in _STOCK_WORDS):
            calls.append(("check_inventory", {"product": product}))
        phone = _PHONE.search(text)
        if any(w in lower for w in _LEAD_WORDS) and (email or phone):
            name = re.search(r"(?i:i am|i'm|my name is|this is)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)", text)
            budget = re.search(r"(?:₹|rs\.?|inr|budget(?: of| is)?)\s*([\d,]{4,})", lower)
            lead = {"name": name.group(1) if name else "Website visitor", "interest": text[:300]}
            if email:
                lead["email"] = email.group(0)
            if phone and not email:
                lead["phone"] = phone.group(0)
            if budget:
                lead["budget_inr"] = int(budget.group(1).replace(",", ""))
            calls.append(("capture_lead", lead))
        # Anything that reads like a question about policy/products also goes to the knowledge base.
        query = _EMAIL.sub("", _ORDER.sub("", text)).strip(" ,.?") + "?"
        is_question = "?" in text or re.match(r"(how|what|when|where|can|do|does|is|are|which|why)\b", lower)
        asks_policy = re.search(r"\b(return|refund|exchange|warranty|ship|deliver|resize|cod|emi|polish|clean)", lower)
        if not calls or (is_question and (asks_policy or not order) and len(query) > 8):
            calls.append(("search_knowledge_base", {"query": query}))
        return [ToolCall(id=f"call_{i}", name=n, args=a) for i, (n, a) in enumerate(calls)]

    def _find_product(self, text: str) -> str | None:
        sku = _SKU.search(text)
        if sku:
            return sku.group(0).upper()
        lower = text.lower()
        return next((p for p in self.product_names if p.lower() in lower), None)

    # -- after tools ran
    def _follow_up(self, user: str, results: list[dict]) -> LLMResponse:
        by_name = {m["name"]: m["content"] for m in results}
        called = set(by_name)
        lead = by_name.get("capture_lead")
        if lead and lead["ok"] and "draft_outreach_email" not in called:
            return LLMResponse(tool_calls=[ToolCall("call_draft", "draft_outreach_email", {
                "lead_id": lead["data"]["lead_id"],
                "subject": "Your Noorika enquiry: next steps",
                "body": ("Thank you for reaching out to Noorika Jewels. A design consultant will share "
                         "options and a quote for your request, and you can book a free 30-minute "
                         "consultation by video call or at our Jaipur studio."),
            })])
        kb = by_name.get("search_knowledge_base")
        failed = [n for n, r in by_name.items() if not r["ok"] and r["error"] in ("unavailable", "tool_crashed")]
        needs_ticket = (kb and kb["ok"] and kb["data"]["low_confidence"] and not by_name.keys() - {
            "search_knowledge_base"}) or failed
        if needs_ticket and "create_support_ticket" not in called:
            subject = f"Customer question needs a human: {user[:80]}"
            return LLMResponse(tool_calls=[ToolCall("call_ticket", "create_support_ticket", {
                "subject": subject, "description": f"Customer asked: {user}", "priority": "normal"})])
        return LLMResponse(text=self._compose(user, by_name))

    def _compose(self, user: str, by_name: dict) -> str:
        lines = []
        order = by_name.get("get_order_status")
        if order:
            if order["ok"]:
                d = order["data"]
                line = f"Order #{d['order_id']} ({d['product']}) is **{d['status']}**."
                if d.get("delivered_date"):
                    line += f" It was delivered on {d['delivered_date']}."
                elif d.get("tracking_id"):
                    line += f" Tracking ID: {d['tracking_id']}."
                lines.append(line)
            elif order["error"] == "not_found":
                lines.append("I couldn't find that order. Could you double-check the order number?")
            elif order["error"] == "verification_failed":
                lines.append("That email doesn't match the order, so I can't share its details.")
            else:
                lines.append("I couldn't look up that order right now.")
        inv = by_name.get("check_inventory")
        if inv:
            if inv["ok"]:
                for p in inv["data"]["products"]:
                    stock = f"in stock ({p['units_available']} available)" if p["in_stock"] else "out of stock"
                    lines.append(f"{p['name']} ({p['sku']}) is {stock} at ₹{p['price_inr']:,}.")
            else:
                lines.append(f"I couldn't check stock right now: {inv['message']}")
        kb = by_name.get("search_knowledge_base")
        ticket = by_name.get("create_support_ticket")
        if kb and kb["ok"] and not (kb["data"]["low_confidence"] and ticket):
            lines.append(self._extract(user, kb["data"]["results"]))
        if ticket and ticket["ok"]:
            t = ticket["data"]
            prefix = "I couldn't find a reliable answer in our policies, so " if kb else ""
            lines.append(f"{prefix}I've created support ticket #{t['ticket_id']}; the team will reply within "
                         f"{t['reply_within']}.")
        draft = by_name.get("draft_outreach_email")
        lead = by_name.get("capture_lead")
        if lead:
            if lead["ok"]:
                lines.append(f"I've saved your details for our design team (lead #{lead['data']['lead_id']}).")
            else:
                lines.append(f"I couldn't save your details: {lead['message']}")
        if draft and draft["ok"]:
            lines.append(f"A follow-up email is drafted and waiting for team approval "
                         f"(approval #{draft['data']['approval_id']}).")
        return "\n\n".join(lines) or "Sorry, I couldn't work that out. Could you rephrase?"

    @staticmethod
    def _extract(question: str, results: list[dict]) -> str:
        """Pick the 2 sentences that best cover the question, weighting rare words higher."""
        import math

        from ..rag.retriever import tokenize

        terms = set(tokenize(question))
        candidates = []
        for r in results[:3]:
            body = r["text"].split(" > ", 1)[-1]
            body = re.sub(r"(^|\|\s*)[^:|.]{1,60}:\s", " ", body)  # drop "Section: " labels
            for sentence in re.split(r"(?<=[.!?])\s+", body):
                if sentence.strip():
                    candidates.append((sentence.strip(), r["citation"], set(tokenize(sentence))))
        if not candidates:
            return ""
        df = {t: sum(t in toks for _, _, toks in candidates) for t in terms}
        n = len(candidates)

        def score(item):
            return sum(math.log(1 + n / df[t]) for t in terms & item[2] if df[t])

        # Trust the retriever's ranking: answer from the top passage, fall back to the next ones.
        top_citation = results[0]["citation"]
        top = sorted((c for c in candidates if c[1] == top_citation), key=score, reverse=True)
        chosen = [c for c in top[:2] if score(c) > 0]
        if not chosen:
            ranked = sorted(candidates, key=score, reverse=True)
            chosen = [c for c in ranked[:2] if score(c) > 0] or ranked[:1]
        cites = list(dict.fromkeys(c for _, c, _ in chosen))
        return " ".join(s for s, _, _ in chosen) + " " + " ".join(f"[{c}]" for c in cites)