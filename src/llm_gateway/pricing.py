"""Token estimation and per-model prices in USD per 1M tokens (input, output)."""

PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "llama3.1": (0.0, 0.0),  # self-hosted, infra cost tracked separately
}

DEFAULT_PRICE = (1.00, 3.00)


def estimate_tokens(text: str) -> int:
    # Roughly 4 characters per token for English text. Good enough for budgeting.
    return max(1, len(text) // 4)


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = PRICES.get(model, DEFAULT_PRICE)
    return round(prompt_tokens * pin / 1_000_000 + completion_tokens * pout / 1_000_000, 8)
