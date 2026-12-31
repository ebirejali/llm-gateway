import time
from dataclasses import dataclass
from typing import Protocol


class RateLimiter(Protocol):
    async def allow(self, key: str, rate_per_minute: int, burst: int) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        ...


@dataclass
class _Bucket:
    tokens: float
    updated: float


class InMemoryTokenBucket:
    """Token bucket kept in process memory. Used in tests and when Redis is not configured."""

    def __init__(self, clock=time.monotonic) -> None:
        self._buckets: dict[str, _Bucket] = {}
        self._clock = clock

    async def allow(self, key: str, rate_per_minute: int, burst: int) -> tuple[bool, float]:
        now = self._clock()
        refill = rate_per_minute / 60.0
        bucket = self._buckets.get(key) or _Bucket(tokens=float(burst), updated=now)
        bucket.tokens = min(float(burst), bucket.tokens + (now - bucket.updated) * refill)
        bucket.updated = now
        if bucket.tokens >= 1:
            bucket.tokens -= 1
            self._buckets[key] = bucket
            return True, 0.0
        self._buckets[key] = bucket
        retry = (1 - bucket.tokens) / refill if refill > 0 else 60.0
        return False, round(retry, 3)


# Atomic refill-and-consume in one round trip, so concurrent gateway replicas
# sharing Redis cannot over-admit.
_LUA = """
local key = KEYS[1]
local rate = tonumber(ARGV[1]) / 60.0
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil then tokens = burst; ts = now end
tokens = math.min(burst, tokens + (now - ts) * rate)
local allowed = 0
local retry = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
else
  retry = (1 - tokens) / rate
end
redis.call('HMSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, 3600)
return {allowed, tostring(retry)}
"""


class RedisTokenBucket:
    def __init__(self, redis_client) -> None:
        self._redis = redis_client
        self._script = redis_client.register_script(_LUA)

    async def allow(self, key: str, rate_per_minute: int, burst: int) -> tuple[bool, float]:
        allowed, retry = await self._script(keys=[f"rl:{key}"], args=[rate_per_minute, burst, time.time()])
        return bool(int(allowed)), round(float(retry), 3)
