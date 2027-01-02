from conftest import PLATFORM, SEARCH, TRIAL, chat_body


async def test_requires_api_key(client):
    r = await client.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 401
    r = await client.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


async def test_primary_provider_serves_request(client):
    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "openai"
    assert data["fallback_used"] is False
    assert data["usage"]["prompt_tokens"] > 0


async def test_failover_when_primary_switched_off(client):
    r = await client.post("/admin/providers/openai/disable", headers=PLATFORM)
    assert r.status_code == 200 and r.json()["enabled"] is False

    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "anthropic"
    assert data["fallback_used"] is True
    assert [a["outcome"] for a in data["attempts"]] == ["disabled", "success"]

    await client.post("/admin/providers/openai/enable", headers=PLATFORM)
    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert r.json()["provider"] == "openai"


async def test_failover_cascades_to_third_provider(client):
    await client.post("/admin/providers/openai/disable", headers=PLATFORM)
    await client.post("/admin/providers/anthropic/disable", headers=PLATFORM)
    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert r.status_code == 200
    assert r.json()["provider"] == "ollama"


async def test_all_providers_off_returns_502(client):
    for name in ("openai", "anthropic", "ollama"):
        await client.post(f"/admin/providers/{name}/disable", headers=PLATFORM)
    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert r.status_code == 502
    assert len(r.json()["detail"]["attempts"]) == 3


async def test_failover_on_upstream_error_and_timeout(client, providers):
    providers["openai"].fail_with = "timeout"
    providers["anthropic"].fail_with = "error"
    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "ollama"
    assert [a["outcome"] for a in data["attempts"]] == ["timeout", "error", "success"]


async def test_circuit_opens_after_repeated_failures(client, providers):
    providers["openai"].fail_with = "error"
    for _ in range(2):
        await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    assert providers["openai"].calls == 2
    r = await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    # breaker is open now, openai is skipped without being called
    assert providers["openai"].calls == 2
    assert r.json()["attempts"][0]["outcome"] == "circuit_open"
    health = (await client.get("/healthz")).json()
    assert health["providers"]["openai"]["circuit"] == "open"


async def test_pinned_provider_does_not_fall_back(client):
    await client.post("/admin/providers/anthropic/disable", headers=PLATFORM)
    r = await client.post("/v1/chat/completions", json=chat_body(provider="anthropic"), headers=PLATFORM)
    assert r.status_code == 502
    r = await client.post("/v1/chat/completions", json=chat_body(provider="gemini"), headers=PLATFORM)
    assert r.status_code == 400


async def test_rate_limit_per_team(client):
    # search team burst is 2
    codes = [(await client.post("/v1/chat/completions", json=chat_body(), headers=SEARCH)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


async def test_budget_enforced_per_team(client):
    first = await client.post("/v1/chat/completions", json=chat_body(), headers=TRIAL)
    assert first.status_code == 200
    second = await client.post("/v1/chat/completions", json=chat_body(), headers=TRIAL)
    assert second.status_code == 402
    usage = (await client.get("/v1/teams/me/usage", headers=TRIAL)).json()
    assert usage["spent_usd"] > 0


async def test_metrics_endpoint(client):
    await client.post("/v1/chat/completions", json=chat_body(), headers=PLATFORM)
    r = await client.get("/metrics")
    assert r.status_code == 200
    assert "gateway_requests_total" in r.text
    assert "gateway_provider_calls_total" in r.text
