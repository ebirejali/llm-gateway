from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class TeamConfig(BaseModel):
    name: str
    api_key: str
    requests_per_minute: int = 60
    burst: int = 10
    monthly_budget_usd: float = 10.0


def parse_teams(raw: str) -> dict[str, TeamConfig]:
    """Parse 'name:key:rpm:burst:budget' entries separated by commas, keyed by api key."""
    teams: dict[str, TeamConfig] = {}
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        parts = entry.split(":")
        if len(parts) != 5:
            raise ValueError(f"invalid team entry: {entry!r}")
        name, key, rpm, burst, budget = parts
        teams[key] = TeamConfig(
            name=name,
            api_key=key,
            requests_per_minute=int(rpm),
            burst=int(burst),
            monthly_budget_usd=float(budget),
        )
    return teams


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gateway_provider_mode: str = "mock"
    gateway_provider_order: str = "openai,anthropic,ollama"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    gateway_redis_url: str = ""
    gateway_teams: str = "platform:dev-platform-key:120:20:50,search:dev-search-key:60:10:20"
    gateway_request_timeout_s: float = 20.0
    gateway_breaker_failure_threshold: int = 3
    gateway_breaker_reset_s: float = 30.0

    @property
    def provider_order(self) -> list[str]:
        return [p.strip() for p in self.gateway_provider_order.split(",") if p.strip()]

    @property
    def teams(self) -> dict[str, TeamConfig]:
        return parse_teams(self.gateway_teams)
