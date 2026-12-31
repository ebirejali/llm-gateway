from datetime import datetime, timezone
from typing import Protocol


def current_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class BudgetStore(Protocol):
    async def spent(self, team: str) -> float: ...
    async def add(self, team: str, amount: float) -> float: ...


class InMemoryBudgetStore:
    def __init__(self) -> None:
        self._spent: dict[tuple[str, str], float] = {}

    async def spent(self, team: str) -> float:
        return self._spent.get((team, current_period()), 0.0)

    async def add(self, team: str, amount: float) -> float:
        k = (team, current_period())
        self._spent[k] = self._spent.get(k, 0.0) + amount
        return self._spent[k]


class RedisBudgetStore:
    def __init__(self, redis_client) -> None:
        self._redis = redis_client

    def _key(self, team: str) -> str:
        return f"budget:{team}:{current_period()}"

    async def spent(self, team: str) -> float:
        val = await self._redis.get(self._key(team))
        return float(val) if val else 0.0

    async def add(self, team: str, amount: float) -> float:
        val = await self._redis.incrbyfloat(self._key(team), amount)
        await self._redis.expire(self._key(team), 60 * 60 * 24 * 62)
        return float(val)


class BudgetExceeded(Exception):
    pass


class BudgetTracker:
    def __init__(self, store: BudgetStore) -> None:
        self.store = store

    async def check(self, team: str, limit_usd: float) -> None:
        if await self.store.spent(team) >= limit_usd:
            raise BudgetExceeded(team)

    async def record(self, team: str, amount: float) -> float:
        return await self.store.add(team, amount)
