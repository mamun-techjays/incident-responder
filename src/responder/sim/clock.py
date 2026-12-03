"""Simulated clock (SPEC §3.1). Time is whole minutes and only moves forward."""

from responder.errors import SimError
from responder.types import SimMinute


class SimClock:
    def __init__(self, start: SimMinute = 0) -> None:
        if start < 0:
            raise SimError(f"the clock cannot start before minute 0 (got {start})")
        self._now = start

    @property
    def now(self) -> SimMinute:
        return self._now

    def advance(self, minutes: int) -> None:
        if minutes < 0:
            raise SimError(f"the clock cannot go backwards (asked to advance {minutes} minutes)")
        self._now += minutes
