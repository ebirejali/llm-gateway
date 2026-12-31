import asyncio

from llm_gateway.providers.base import Provider, ProviderError, ProviderTimeout
from llm_gateway.pricing import estimate_tokens
from llm_gateway.schemas import ChatRequest, ProviderResult, Usage


class MockProvider(Provider):
    """Deterministic stand-in for a real provider.

    Failure modes can be injected so failover and timeout handling can be
    exercised locally without paid API keys.
    """

    def __init__(self, name: str, latency_s: float = 0.0) -> None:
        super().__init__()
        self.name = name
        self.latency_s = latency_s
        self.fail_with: str | None = None  # None | "error" | "timeout"
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ProviderResult:
        self.calls += 1
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        if self.fail_with == "timeout":
            raise ProviderTimeout(f"{self.name} timed out")
        if self.fail_with == "error":
            raise ProviderError(f"{self.name} returned 503")
        prompt = "\n".join(m.content for m in request.messages)
        content = f"[{self.name} mock] {request.messages[-1].content[:200]}"
        return ProviderResult(
            provider=self.name,
            model=request.model,
            content=content,
            usage=Usage(
                prompt_tokens=estimate_tokens(prompt),
                completion_tokens=estimate_tokens(content),
            ),
        )
