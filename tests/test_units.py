import pytest

from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.config import parse_teams
from llm_gateway.pricing import cost_usd, estimate_tokens
from llm_gateway.rate_limit import InMemoryTokenBucket


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


async def test_token_bucket_refills_over_time():
    clock = FakeClock()
    bucket = InMemoryTokenBucket(clock=clock)
    assert (await bucket.allow("a", 60, 2))[0]
    assert (await bucket.allow("a", 60, 2))[0]
    allowed, retry = await bucket.allow("a", 60, 2)
    assert not allowed and retry == pytest.approx(1.0)
    clock.t = 1.0  # 60 per minute == 1 per second
    assert (await bucket.allow("a", 60, 2))[0]


async def test_buckets_are_isolated_per_key():
    bucket = InMemoryTokenBucket()
    assert (await bucket.allow("a", 60, 1))[0]
    assert not (await bucket.allow("a", 60, 1))[0]
    assert (await bucket.allow("b", 60, 1))[0]


def test_breaker_half_open_then_closes():
    clock = FakeClock()
    cb = CircuitBreaker(failure_threshold=2, reset_s=10, clock=clock)
    cb.record_failure("p")
    cb.record_failure("p")
    assert cb.state("p") == "open" and not cb.allow("p")
    clock.t = 11
    assert cb.allow("p") and cb.state("p") == "half_open"
    cb.record_failure("p")
    assert cb.state("p") == "open"
    clock.t = 30
    assert cb.allow("p")
    cb.record_success("p")
    assert cb.state("p") == "closed"


def test_parse_teams_and_pricing():
    teams = parse_teams("a:k1:10:2:5,b:k2:20:4:7.5")
    assert teams["k2"].monthly_budget_usd == 7.5
    with pytest.raises(ValueError):
        parse_teams("broken")
    assert estimate_tokens("abcd" * 10) == 10
    assert cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
