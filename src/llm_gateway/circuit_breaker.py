import time
from dataclasses import dataclass, field


@dataclass
class _State:
    failures: int = 0
    opened_at: float | None = None
    half_open: bool = False


@dataclass
class CircuitBreaker:
    """Per-provider breaker: closed -> open after N consecutive failures,
    open -> half-open after reset_s, half-open -> closed on success or open on failure."""

    failure_threshold: int = 3
    reset_s: float = 30.0
    clock: callable = time.monotonic
    _states: dict[str, _State] = field(default_factory=dict)

    def _get(self, name: str) -> _State:
        return self._states.setdefault(name, _State())

    def allow(self, name: str) -> bool:
        st = self._get(name)
        if st.opened_at is None:
            return True
        if self.clock() - st.opened_at >= self.reset_s:
            st.half_open = True
            return True
        return False

    def state(self, name: str) -> str:
        st = self._get(name)
        if st.opened_at is None:
            return "closed"
        if st.half_open or self.clock() - st.opened_at >= self.reset_s:
            return "half_open"
        return "open"

    def record_success(self, name: str) -> None:
        self._states[name] = _State()

    def record_failure(self, name: str) -> None:
        st = self._get(name)
        st.failures += 1
        if st.half_open or st.failures >= self.failure_threshold:
            st.opened_at = self.clock()
            st.half_open = False
