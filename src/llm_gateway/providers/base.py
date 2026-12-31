from abc import ABC, abstractmethod

from llm_gateway.schemas import ChatRequest, ProviderResult


class ProviderError(Exception):
    """Provider returned an error or an unusable response."""


class ProviderTimeout(ProviderError):
    """Provider did not answer within the request timeout."""


class Provider(ABC):
    name: str

    def __init__(self) -> None:
        # Manual kill switch, used by the admin endpoint and by the failover demo.
        self.enabled = True

    @abstractmethod
    async def complete(self, request: ChatRequest) -> ProviderResult: ...

    async def aclose(self) -> None:
        return None
