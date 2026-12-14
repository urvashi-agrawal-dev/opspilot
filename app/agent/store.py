"""Business data the agent's tools act on: products, orders, support tickets, CRM leads,
and the human-approval queue. SQLite by default; any SQLAlchemy URL works (e.g. Postgres)."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"
    sku: Mapped[str] = mapped_column(String(20), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(40))
    metal: Mapped[str] = mapped_column(String(20))
    purity: Mapped[str] = mapped_column(String(10))
    price_inr: Mapped[int] = mapped_column(Integer)
    stock: Mapped[int] = mapped_column(Integer)


class Order(Base):
    __tablename__ = "orders"
    order_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(120))
    sku: Mapped[str] = mapped_column(String(20))
    quantity: Mapped[int] = mapped_column(Integer)
    amount_inr: Mapped[int] = mapped_column(Integer)
    payment_method: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(30))
    order_date: Mapped[str] = mapped_column(String(10))
    delivered_date: Mapped[str | None] = mapped_column(String(10), nullable=True)
    city: Mapped[str] = mapped_column(String(60))
    tracking_id: Mapped[str | None] = mapped_column(String(30), nullable=True)


class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subject: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    priority: Mapped[str] = mapped_column(String(10))
    order_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    customer_email: Mapped[str | None] = mapped_column(String(120), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Lead(Base):
    __tablename__ = "leads"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(120), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(30), nullable=True)
    interest: Mapped[str] = mapped_column(Text)
    budget_inr: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(40), default="chat")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Approval(Base):
    """An action the agent proposed that a person must approve (e.g. an outreach email)."""
    __tablename__ = "approvals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|approved|rejected
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(80), nullable=True)


class Store:
    def __init__(self, database_url: str):
        kwargs: dict = {}
        if database_url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if database_url in ("sqlite://", "sqlite:///:memory:"):
                kwargs["poolclass"] = StaticPool  # one shared in-memory DB across tool threads
        self.engine = create_engine(database_url, **kwargs)
        Base.metadata.create_all(self.engine)
        self.session: sessionmaker[Session] = sessionmaker(self.engine, expire_on_commit=False)
        # Test hook: number of upcoming inventory lookups that should fail as if the
        # warehouse API were down. Used to prove retries work.
        self.inventory_failures_to_inject = 0

    def seed(self, docs_dir: str, seed_dir: str) -> None:
        with self.session() as s:
            if s.scalar(select(Product).limit(1)) is not None:
                return
            with (Path(docs_dir) / "catalog.csv").open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    s.add(Product(sku=r["sku"], name=r["name"], category=r["category"], metal=r["metal"],
                                  purity=r["purity"], price_inr=int(r["price_inr"]), stock=int(r["stock"])))
            with (Path(seed_dir) / "orders.csv").open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    s.add(Order(order_id=int(r["order_id"]), customer_name=r["customer_name"], email=r["email"],
                                sku=r["sku"], quantity=int(r["quantity"]), amount_inr=int(r["amount_inr"]),
                                payment_method=r["payment_method"], status=r["status"], order_date=r["order_date"],
                                delivered_date=r["delivered_date"] or None, city=r["city"],
                                tracking_id=r["tracking_id"] or None))
            s.commit()

    @staticmethod
    def as_dict(row) -> dict:
        out = {}
        for col in row.__table__.columns:
            value = getattr(row, col.name)
            out[col.name] = value.isoformat() if isinstance(value, datetime) else value
        return out

    def outbox_line(self, approval: Approval) -> str:
        return json.dumps({"sent_at": _now().isoformat(), **approval.payload})
