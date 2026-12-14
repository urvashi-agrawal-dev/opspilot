import pytest

from app.config import Settings
from app.factory import build_app


@pytest.fixture
def settings(tmp_path):
    return Settings(llm_provider="offline", embedder="lsa", qdrant_path=":memory:", qdrant_url="",
                    database_url="sqlite://", gemini_api_key="", tool_retries=2, tool_timeout_s=2.0)


@pytest.fixture
def app(settings):
    return build_app(settings, today="2026-12-14")
