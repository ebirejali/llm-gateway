from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS = Counter(
    "gateway_requests_total", "Chat completion requests", ["team", "status"]
)
PROVIDER_CALLS = Counter(
    "gateway_provider_calls_total", "Calls to upstream providers", ["provider", "outcome"]
)
FALLBACKS = Counter(
    "gateway_fallbacks_total", "Requests served by a non-primary provider", ["provider"]
)
LATENCY = Histogram(
    "gateway_request_duration_seconds",
    "End-to-end gateway latency",
    ["provider"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30),
)
TOKENS = Counter("gateway_tokens_total", "Tokens processed", ["provider", "kind"])
COST = Counter("gateway_cost_usd_total", "Estimated spend in USD", ["team", "provider"])
BREAKER = Gauge("gateway_circuit_state", "0 closed, 1 half_open, 2 open", ["provider"])

_STATE_VALUE = {"closed": 0, "half_open": 1, "open": 2}


def set_breaker_state(provider: str, state: str) -> None:
    BREAKER.labels(provider=provider).set(_STATE_VALUE[state])


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


_provider_ready = False


def get_tracer():
    global _provider_ready
    if not _provider_ready:
        trace.set_tracer_provider(TracerProvider(resource=Resource.create({"service.name": "llm-gateway"})))
        _provider_ready = True
    return trace.get_tracer("llm-gateway")
