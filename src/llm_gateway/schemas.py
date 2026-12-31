from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str = "gpt-4o-mini"
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    # Optional pin. When unset the gateway walks the configured provider order.
    provider: str | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ProviderResult(BaseModel):
    provider: str
    model: str
    content: str
    usage: Usage


class Attempt(BaseModel):
    provider: str
    outcome: str
    latency_ms: float
    detail: str | None = None


class ChatResponse(BaseModel):
    id: str
    provider: str
    model: str
    content: str
    usage: Usage
    cost_usd: float
    fallback_used: bool
    attempts: list[Attempt]
