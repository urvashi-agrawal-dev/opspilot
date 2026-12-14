"""Wire settings -> knowledge base -> store -> tools -> LLM -> agent."""

from dataclasses import dataclass

from sqlalchemy import select

from .agent.llm import GeminiLLM, OfflineLLM
from .agent.runner import Agent
from .agent.store import Product, Store
from .agent.tools import ToolRegistry, build_tools
from .config import Settings
from .rag.pipeline import build_retriever
from .rag.retriever import HybridRetriever


@dataclass
class App:
    settings: Settings
    retriever: HybridRetriever
    store: Store
    tools: ToolRegistry
    agent: Agent


def build_app(settings: Settings, today: str | None = None) -> App:
    retriever = build_retriever(settings)
    store = Store(settings.database_url)
    store.seed(settings.docs_dir, settings.seed_dir)
    tools = build_tools(store, retriever, settings)
    if settings.llm_provider == "gemini":
        llm = GeminiLLM(settings.gemini_api_key, settings.gemini_model,
                        settings.gemini_thinking_level, settings.llm_timeout_s)
    else:
        with store.session() as s:
            names = [p.name for p in s.scalars(select(Product))]
        llm = OfflineLLM(names)
    agent = Agent(llm, tools, store, max_steps=settings.max_agent_steps, today=today)
    return App(settings, retriever, store, tools, agent)