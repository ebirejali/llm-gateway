import httpx

from llm_gateway.pricing import estimate_tokens
from llm_gateway.providers.base import Provider, ProviderError, ProviderTimeout
from llm_gateway.schemas import ChatRequest, ProviderResult, Usage


class _HTTPProvider(Provider):
    def __init__(self, timeout_s: float) -> None:
        super().__init__()
        self.timeout_s = timeout_s
        self.client = httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        await self.client.aclose()

    async def _post(self, url: str, headers: dict[str, str], payload: dict) -> dict:
        try:
            resp = await self.client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name} timed out after {self.timeout_s}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name} connection error: {exc}") from exc
        if resp.status_code >= 400:
            raise ProviderError(f"{self.name} returned {resp.status_code}: {resp.text[:200]}")
        return resp.json()


class OpenAIProvider(_HTTPProvider):
    name = "openai"

    def __init__(self, api_key: str, timeout_s: float, base_url: str = "https://api.openai.com/v1") -> None:
        super().__init__(timeout_s)
        self.api_key = api_key
        self.base_url = base_url

    async def complete(self, request: ChatRequest) -> ProviderResult:
        data = await self._post(
            f"{self.base_url}/chat/completions",
            {"Authorization": f"Bearer {self.api_key}"},
            {
                "model": request.model,
                "messages": [m.model_dump() for m in request.messages],
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
            },
        )
        try:
            content = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
        except (KeyError, IndexError) as exc:
            raise ProviderError("openai response missing choices") from exc
        return ProviderResult(
            provider=self.name,
            model=data.get("model", request.model),
            content=content,
            usage=Usage(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            ),
        )


# Anthropic and Ollama use different model names than OpenAI. Map the requested
# model to a sensible default per provider when it belongs to another vendor.
ANTHROPIC_DEFAULT = "claude-3-5-haiku-latest"
OLLAMA_DEFAULT = "llama3.1"


class AnthropicProvider(_HTTPProvider):
    name = "anthropic"

    def __init__(self, api_key: str, timeout_s: float, base_url: str = "https://api.anthropic.com/v1") -> None:
        super().__init__(timeout_s)
        self.api_key = api_key
        self.base_url = base_url

    async def complete(self, request: ChatRequest) -> ProviderResult:
        model = request.model if request.model.startswith("claude") else ANTHROPIC_DEFAULT
        system = "\n".join(m.content for m in request.messages if m.role == "system")
        messages = [m.model_dump() for m in request.messages if m.role != "system"]
        payload: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system:
            payload["system"] = system
        data = await self._post(
            f"{self.base_url}/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            payload,
        )
        try:
            content = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
            usage = data.get("usage", {})
        except (KeyError, TypeError) as exc:
            raise ProviderError("anthropic response missing content") from exc
        return ProviderResult(
            provider=self.name,
            model=data.get("model", model),
            content=content,
            usage=Usage(
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
            ),
        )


class OllamaProvider(_HTTPProvider):
    name = "ollama"

    def __init__(self, base_url: str, timeout_s: float) -> None:
        super().__init__(timeout_s)
        self.base_url = base_url.rstrip("/")

    async def complete(self, request: ChatRequest) -> ProviderResult:
        model = request.model if request.model.startswith(("llama", "qwen", "mistral", "gemma")) else OLLAMA_DEFAULT
        data = await self._post(
            f"{self.base_url}/api/chat",
            {},
            {
                "model": model,
                "messages": [m.model_dump() for m in request.messages],
                "stream": False,
                "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
            },
        )
        content = (data.get("message") or {}).get("content")
        if content is None:
            raise ProviderError("ollama response missing message")
        prompt = "\n".join(m.content for m in request.messages)
        return ProviderResult(
            provider=self.name,
            model=model,
            content=content,
            usage=Usage(
                prompt_tokens=data.get("prompt_eval_count") or estimate_tokens(prompt),
                completion_tokens=data.get("eval_count") or estimate_tokens(content),
            ),
        )
