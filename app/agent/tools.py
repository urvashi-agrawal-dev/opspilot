"""Tools the agent can call. Each tool has a pydantic argument model (which is also the JSON
schema sent to the LLM), a handler, and runs under a timeout with retries for transient errors."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, EmailStr, Field, ValidationError, model_validator
from sqlalchemy import func, or_, select

from ..rag.retriever import HybridRetriever
from .store import Approval, Lead, Order, Product, Store, Ticket

log = logging.getLogger("opspilot.tools")


class ToolError(Exception):
    """A permanent failure the model should see and react to (e.g. order not found)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class TransientToolError(Exception):
    """A temporary failure (timeout, upstream API down) that is worth retrying."""


# ---------------------------------------------------------------- argument schemas

class SearchArgs(BaseModel):
    query: str = Field(min_length=3, description="Self-contained search query, e.g. 'return window for rings'")
    top_k: int = Field(4, ge=1, le=8, description="Number of passages to return")


class OrderArgs(BaseModel):
    order_id: int = Field(ge=1, description="Numeric order number, e.g. 1042")
    email: EmailStr | None = Field(None, description="Customer email, if the customer gave it, to verify identity")


class InventoryArgs(BaseModel):
    product: str = Field(min_length=2, description="SKU (e.g. NJ-R101) or product name (e.g. 'Ira Diamond Studs')")


class TicketArgs(BaseModel):
    subject: str = Field(min_length=5, max_length=200)
    description: str = Field(min_length=10, description="What the customer needs and what was already tried")
    priority: Literal["low", "normal", "urgent"] = "normal"
    order_id: int | None = None
    customer_email: EmailStr | None = None


class LeadArgs(BaseModel):
    name: str = Field(min_length=2)
    email: EmailStr | None = None
    phone: str | None = Field(None, pattern=r"^\+?[0-9 \-]{8,16}$")
    interest: str = Field(min_length=3, description="What the lead wants, e.g. 'bridal set, polki, for February'")
    budget_inr: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def needs_contact(self):
        if not (self.email or self.phone):
            raise ValueError("a lead needs an email or a phone number")
        return self


class OutreachArgs(BaseModel):
    lead_id: int = Field(ge=1)
    subject: str = Field(min_length=5, max_length=120)
    body: str = Field(min_length=20, max_length=2000)


# ---------------------------------------------------------------- tool plumbing

@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]

    def schema(self) -> dict:
        """JSON schema for the LLM, simplified: Optional[X] becomes X (left out of 'required')."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for key, prop in schema.get("properties", {}).items():
            prop.pop("title", None)
            options = [o for o in prop.pop("anyOf", []) if o.get("type") != "null"]
            if options:
                prop.update(options[0])
            if prop.get("default", ...) is None:
                prop.pop("default")
        return schema


@dataclass
class ToolResult:
    name: str
    args: dict
    ok: bool
    data: Any = None
    error: str | None = None
    message: str | None = None
    attempts: int = 1
    latency_ms: int = 0

    def for_model(self) -> dict:
        """What the LLM sees: data on success, a structured error it can recover from otherwise."""
        if self.ok:
            return {"ok": True, "data": self.data}
        return {"ok": False, "error": self.error, "message": self.message}


class ToolRegistry:
    def __init__(self, tools: list[Tool], timeout_s: float = 8.0, retries: int = 2):
        self.tools = {t.name: t for t in tools}
        self.timeout_s, self.retries = timeout_s, retries
        self._pool = ThreadPoolExecutor(max_workers=4)

    def declarations(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "parameters": t.schema()}
                for t in self.tools.values()]

    def execute(self, name: str, raw_args: dict | None) -> ToolResult:
        raw_args = dict(raw_args or {})
        start = time.perf_counter()

        def done(**kw) -> ToolResult:
            return ToolResult(name=name, args=raw_args, latency_ms=int((time.perf_counter() - start) * 1000), **kw)

        tool = self.tools.get(name)
        if tool is None:
            return done(ok=False, error="unknown_tool",
                        message=f"No tool named '{name}'. Available: {', '.join(self.tools)}")
        try:
            args = tool.args_model.model_validate(raw_args)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}" for err in e.errors())
            return done(ok=False, error="invalid_arguments", message=problems)

        attempts, last_error = 0, ""
        while attempts <= self.retries:
            attempts += 1
            future = self._pool.submit(tool.handler, args)
            try:
                return done(ok=True, data=future.result(timeout=self.timeout_s), attempts=attempts)
            except ToolError as e:
                return done(ok=False, error=e.code, message=e.message, attempts=attempts)
            except FutureTimeout:
                last_error = f"timed out after {self.timeout_s}s"
            except TransientToolError as e:
                last_error = str(e)
            except Exception:  # unexpected bug: log details server-side, give the model a safe message
                log.exception("tool %s crashed with args %s", name, raw_args)
                return done(ok=False, error="tool_crashed", attempts=attempts,
                            message=f"{name} hit an internal error. Do not retry; escalate with a support ticket.")
            if attempts <= self.retries:
                time.sleep(0.2 * 2 ** (attempts - 1))  # exponential backoff
        return done(ok=False, error="unavailable", attempts=attempts,
                    message=f"{name} failed after {attempts} attempts ({last_error}). Try later or escalate.")


# ---------------------------------------------------------------- tool implementations

def build_tools(store: Store, retriever: HybridRetriever, settings) -> ToolRegistry:
    def search_knowledge_base(a: SearchArgs) -> dict:
        hits = retriever.search(a.query, k=a.top_k)
        conf = retriever.confidence(a.query, hits, settings.min_similarity, settings.min_term_coverage)
        return {
            "results": [{"citation": h.chunk.citation, "text": h.chunk.text} for h in hits],
            **conf,
        }

    def get_order_status(a: OrderArgs) -> dict:
        with store.session() as s:
            order = s.get(Order, a.order_id)
            if order is None:
                raise ToolError("not_found", f"No order {a.order_id}. Ask the customer to check the number.")
            product = s.get(Product, order.sku)
            verified = a.email is not None and a.email.lower() == order.email.lower()
            if a.email is not None and not verified:
                raise ToolError("verification_failed", "That email does not match this order.")
            data = {
                "order_id": order.order_id, "status": order.status, "product": product.name if product else order.sku,
                "sku": order.sku, "order_date": order.order_date, "delivered_date": order.delivered_date,
                "city": order.city, "tracking_id": order.tracking_id, "identity_verified": verified,
            }
            if verified:  # only share payment details with the verified customer
                data.update(customer_name=order.customer_name, amount_inr=order.amount_inr,
                            payment_method=order.payment_method)
            return data

    def check_inventory(a: InventoryArgs) -> dict:
        if store.inventory_failures_to_inject > 0:
            store.inventory_failures_to_inject -= 1
            raise TransientToolError("warehouse API returned 503")
        q = a.product.strip()
        with store.session() as s:
            rows = s.scalars(select(Product).where(or_(func.lower(Product.sku) == q.lower(),
                                                       func.lower(Product.name).contains(q.lower())))).all()
            if not rows:
                raise ToolError("not_found", f"No product matching '{q}'. Search the catalog by name or SKU.")
            return {"products": [{"sku": p.sku, "name": p.name, "price_inr": p.price_inr, "in_stock": p.stock > 0,
                                  "units_available": p.stock} for p in rows]}

    def create_support_ticket(a: TicketArgs) -> dict:
        with store.session() as s:
            t = Ticket(**a.model_dump())
            s.add(t)
            s.commit()
            reply_within = "4 business hours" if a.priority == "urgent" else "24 hours"
            return {"ticket_id": t.id, "priority": t.priority, "reply_within": reply_within}

    def capture_lead(a: LeadArgs) -> dict:
        with store.session() as s:
            lead = Lead(**a.model_dump(), source="chat")
            s.add(lead)
            s.commit()
            return {"lead_id": lead.id, "saved_to": "CRM"}

    def draft_outreach_email(a: OutreachArgs) -> dict:
        with store.session() as s:
            lead = s.get(Lead, a.lead_id)
            if lead is None:
                raise ToolError("not_found", f"No lead {a.lead_id}. Capture the lead first.")
            if not lead.email:
                raise ToolError("no_email", "This lead has no email address; ask for one or use phone follow-up.")
            approval = Approval(kind="outreach_email",
                                payload={"lead_id": lead.id, "to": lead.email, "subject": a.subject, "body": a.body})
            s.add(approval)
            s.commit()
            return {"approval_id": approval.id, "status": "pending_human_approval",
                    "note": "Not sent. A team member must approve it in the approvals queue."}

    return ToolRegistry([
        Tool("search_knowledge_base",
             "Search Noorika's policies, guides and product catalog. Use for any question about returns, "
             "shipping, warranty, sizing, care, payments, gold purity, custom orders, stores or products. "
             "Returns passages with citations and a low_confidence flag.", SearchArgs, search_knowledge_base),
        Tool("get_order_status",
             "Look up an order by number. Pass the customer's email if given, to verify identity and unlock "
             "payment details.", OrderArgs, get_order_status),
        Tool("check_inventory", "Check live stock and price for a product by SKU or name.",
             InventoryArgs, check_inventory),
        Tool("create_support_ticket",
             "Escalate to the human support team: use when the knowledge base cannot answer, a tool keeps "
             "failing, or the customer reports a damaged, missing or wrong delivery (priority urgent).",
             TicketArgs, create_support_ticket),
        Tool("capture_lead",
             "Save a potential customer to the CRM when they show buying intent (custom/bridal order, bulk or "
             "corporate gifting, a quote request) and share an email or phone number.", LeadArgs, capture_lead),
        Tool("draft_outreach_email",
             "Draft a follow-up email to a captured lead. It is NOT sent: it waits in the approvals queue for "
             "a person to approve.", OutreachArgs, draft_outreach_email),
    ], timeout_s=settings.tool_timeout_s, retries=settings.tool_retries)
