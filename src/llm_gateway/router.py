import time
import uuid

from llm_gateway import observability as obs
from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.pricing import cost_usd
from llm_gateway.providers.base import Provider, ProviderError
from llm_gateway.schemas import Attempt, ChatRequest, ChatResponse


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[Attempt]) -> None:
        super().__init__("all providers failed")
        self.attempts = attempts


class ProviderRouter:
    def __init__(self, providers: dict[str, Provider], order: list[str], breaker: CircuitBreaker) -> None:
        self.providers = providers
        self.order = order
        self.breaker = breaker

    def candidates(self, pinned: str | None) -> list[str]:
        if pinned:
            if pinned not in self.providers:
                raise KeyError(pinned)
            return [pinned]
        return [p for p in self.order if p in self.providers]

    async def complete(self, request: ChatRequest) -> ChatResponse:
        attempts: list[Attempt] = []
        names = self.candidates(request.provider)
        for name in names:
            provider = self.providers[name]
            if not provider.enabled:
                attempts.append(Attempt(provider=name, outcome="disabled", latency_ms=0.0))
                obs.PROVIDER_CALLS.labels(provider=name, outcome="disabled").inc()
                continue
            if not self.breaker.allow(name):
                attempts.append(Attempt(provider=name, outcome="circuit_open", latency_ms=0.0))
                obs.PROVIDER_CALLS.labels(provider=name, outcome="circuit_open").inc()
                continue
            start = time.perf_counter()
            try:
                with obs.get_tracer().start_as_current_span(f"provider.{name}"):
                    result = await provider.complete(request)
            except ProviderError as exc:
                latency = (time.perf_counter() - start) * 1000
                self.breaker.record_failure(name)
                outcome = "timeout" if type(exc).__name__ == "ProviderTimeout" else "error"
                attempts.append(Attempt(provider=name, outcome=outcome, latency_ms=round(latency, 2), detail=str(exc)))
                obs.PROVIDER_CALLS.labels(provider=name, outcome=outcome).inc()
                obs.set_breaker_state(name, self.breaker.state(name))
                continue
            latency = (time.perf_counter() - start) * 1000
            self.breaker.record_success(name)
            obs.set_breaker_state(name, "closed")
            obs.PROVIDER_CALLS.labels(provider=name, outcome="success").inc()
            attempts.append(Attempt(provider=name, outcome="success", latency_ms=round(latency, 2)))
            fallback = len(attempts) > 1
            if fallback:
                obs.FALLBACKS.labels(provider=name).inc()
            obs.LATENCY.labels(provider=name).observe(latency / 1000)
            obs.TOKENS.labels(provider=name, kind="prompt").inc(result.usage.prompt_tokens)
            obs.TOKENS.labels(provider=name, kind="completion").inc(result.usage.completion_tokens)
            return ChatResponse(
                id=f"gw-{uuid.uuid4().hex[:16]}",
                provider=name,
                model=result.model,
                content=result.content,
                usage=result.usage,
                cost_usd=cost_usd(result.model, result.usage.prompt_tokens, result.usage.completion_tokens),
                fallback_used=fallback,
                attempts=attempts,
            )
        raise AllProvidersFailed(attempts)
