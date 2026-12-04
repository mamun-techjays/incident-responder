"""What faults and distractors contribute to one simulated minute (SPEC §3.3)."""

from typing import Protocol

from pydantic import Field

from responder.sim.state import SimModel
from responder.types import ActionName, ConfigValue, LogLevel, SimMinute


class LogEvent(SimModel):
    """A log line before the world assigns it a stable id and timestamp."""

    service: str
    level: LogLevel
    message: str


class Effects(SimModel):
    """Metric overrides (service -> metric -> absolute value) and extra log lines for a minute."""

    metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    logs: list[LogEvent] = Field(default_factory=list)


NO_EFFECTS = Effects()


class StateView(Protocol):
    """The part of the world an effect may read, each as it was at minute `t`."""

    def config_at(self, service: str, t: SimMinute) -> dict[str, ConfigValue]: ...

    def version_at(self, service: str, t: SimMinute) -> str: ...

    def last_restart(self, service: str, t: SimMinute) -> SimMinute | None:
        """The latest minute at or before `t` when `service` was restarted, or None."""
        ...

    def last_applied(self, service: str, action: ActionName, t: SimMinute) -> SimMinute | None:
        """The latest minute at or before `t` when `action` took effect on `service`, or None.

        Only fixes that change no config are recorded here: `renew_cert` and `free_disk`.
        """
        ...


class EffectSource(Protocol):
    """Anything that changes what a minute looks like: a fault or a red herring."""

    def effects(self, view: StateView, t: SimMinute) -> Effects: ...
