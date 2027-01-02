import pytest
from httpx import ASGITransport, AsyncClient

from llm_gateway.app import create_app
from llm_gateway.config import Settings
from llm_gateway.providers.mock import MockProvider

PLATFORM = {"Authorization": "Bearer dev-platform-key"}
SEARCH = {"Authorization": "Bearer dev-search-key"}
TRIAL = {"Authorization": "Bearer dev-trial-key"}


@pytest.fixture
def providers():
    return {name: MockProvider(name) for name in ("openai", "anthropic", "ollama")}


@pytest.fixture
def settings():
    return Settings(
        gateway_provider_mode="mock",
        gateway_redis_url="",
        gateway_teams="platform:dev-platform-key:600:50:50,search:dev-search-key:60:2:20,trial:dev-trial-key:60:5:0.000001",
        gateway_breaker_failure_threshold=2,
        gateway_breaker_reset_s=30,
    )


@pytest.fixture
async def client(settings, providers):
    app = create_app(settings, providers)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        c.app = app
        yield c


def chat_body(**kw):
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Summarise the incident report"}]}
    body.update(kw)
    return body
