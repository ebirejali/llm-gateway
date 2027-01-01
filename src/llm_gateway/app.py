from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response

from llm_gateway import observability as obs
from llm_gateway.budget import BudgetExceeded, BudgetTracker, InMemoryBudgetStore, RedisBudgetStore
from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.config import Settings, TeamConfig
from llm_gateway.providers.base import Provider
from llm_gateway.providers.http_providers import AnthropicProvider, OllamaProvider, OpenAIProvider
from llm_gateway.providers.mock import MockProvider
from llm_gateway.rate_limit import InMemoryTokenBucket, RedisTokenBucket
from llm_gateway.router import AllProvidersFailed, ProviderRouter
from llm_gateway.schemas import ChatRequest, ChatResponse


def build_providers(settings: Settings) -> dict[str, Provider]:
    if settings.gateway_provider_mode == "live":
        return {
            "openai": OpenAIProvider(settings.openai_api_key, settings.gateway_request_timeout_s),
            "anthropic": AnthropicProvider(settings.anthropic_api_key, settings.gateway_request_timeout_s),
            "ollama": OllamaProvider(settings.ollama_base_url, settings.gateway_request_timeout_s),
        }
    return {name: MockProvider(name) for name in ("openai", "anthropic", "ollama")}


def create_app(settings: Settings | None = None, providers: dict[str, Provider] | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        for p in app.state.providers.values():
            await p.aclose()

    app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.providers = providers or build_providers(settings)

    redis_client = None
    if settings.gateway_redis_url:
        import redis.asyncio as aioredis

        redis_client = aioredis.from_url(settings.gateway_redis_url, decode_responses=True)
    app.state.limiter = RedisTokenBucket(redis_client) if redis_client else InMemoryTokenBucket()
    app.state.budgets = BudgetTracker(RedisBudgetStore(redis_client) if redis_client else InMemoryBudgetStore())
    breaker = CircuitBreaker(settings.gateway_breaker_failure_threshold, settings.gateway_breaker_reset_s)
    app.state.router = ProviderRouter(app.state.providers, settings.provider_order, breaker)

    async def team_from_key(authorization: str | None = Header(default=None)) -> TeamConfig:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        key = authorization.split(" ", 1)[1].strip()
        team = settings.teams.get(key)
        if team is None:
            raise HTTPException(status_code=401, detail="unknown api key")
        return team

    @app.get("/healthz")
    async def healthz():
        return {
            "status": "ok",
            "providers": {
                name: {"enabled": p.enabled, "circuit": app.state.router.breaker.state(name)}
                for name, p in app.state.providers.items()
            },
        }

    @app.get("/metrics")
    async def metrics():
        body, ctype = obs.metrics_payload()
        return Response(content=body, media_type=ctype)

    @app.post("/v1/chat/completions", response_model=ChatResponse)
    async def chat(request: ChatRequest, team: TeamConfig = Depends(team_from_key)):
        allowed, retry = await app.state.limiter.allow(team.name, team.requests_per_minute, team.burst)
        if not allowed:
            obs.REQUESTS.labels(team=team.name, status="rate_limited").inc()
            raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": str(int(retry) + 1)})
        try:
            await app.state.budgets.check(team.name, team.monthly_budget_usd)
        except BudgetExceeded:
            obs.REQUESTS.labels(team=team.name, status="budget_exceeded").inc()
            raise HTTPException(status_code=402, detail=f"monthly budget exhausted for team {team.name}")
        try:
            response = await app.state.router.complete(request)
        except KeyError:
            raise HTTPException(status_code=400, detail=f"unknown provider {request.provider!r}")
        except AllProvidersFailed as exc:
            obs.REQUESTS.labels(team=team.name, status="upstream_failed").inc()
            raise HTTPException(status_code=502, detail={"error": "all providers failed", "attempts": [a.model_dump() for a in exc.attempts]})
        await app.state.budgets.record(team.name, response.cost_usd)
        obs.COST.labels(team=team.name, provider=response.provider).inc(response.cost_usd)
        obs.REQUESTS.labels(team=team.name, status="ok").inc()
        return response

    @app.get("/v1/teams/me/usage")
    async def usage(team: TeamConfig = Depends(team_from_key)):
        spent = await app.state.budgets.store.spent(team.name)
        return {"team": team.name, "spent_usd": round(spent, 6), "budget_usd": team.monthly_budget_usd}

    @app.post("/admin/providers/{name}/{action}")
    async def toggle(name: str, action: str, team: TeamConfig = Depends(team_from_key)):
        if name not in app.state.providers or action not in ("enable", "disable"):
            raise HTTPException(status_code=404, detail="unknown provider or action")
        app.state.providers[name].enabled = action == "enable"
        return {"provider": name, "enabled": app.state.providers[name].enabled}

    return app


app = create_app()
