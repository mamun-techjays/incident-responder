"""The `Fault` interface (SPEC §3.3).

A fault is data plus pure functions. It describes the deploys it adds to history, what each
minute looks like while its cause is present, the truth about it, and when its alert is clear.
It never mutates the world: the generator puts its deploys into the world it builds, and effects
are read from config at each minute, so a correct fix clears the symptoms on its own.
"""

from abc import ABC, abstractmethod
from typing import ClassVar, Literal, Protocol

from responder.errors import SimError
from responder.sim.effects import Effects, StateView
from responder.sim.state import DeployRecord, SimModel
from responder.types import FaultName, FaultType, GroundTruth, MetricSeries, SimMinute

Comparator = Literal["above", "below"]


class AlertRule(SimModel):
    service: str
    metric: str
    comparator: Comparator
    threshold: float
    fires_at: SimMinute
    title: str
    description: str


def on_ok_side(comparator: Comparator, threshold: float, value: float) -> bool:
    """True when `value` would not trigger an alert with this comparator and threshold."""
    return value <= threshold if comparator == "above" else value >= threshold


class ObservedWorld(Protocol):
    """What resolution checks may read: the clock and metric series, as the agent could."""

    @property
    def now(self) -> SimMinute: ...

    def metric(
        self, service: str, metric: str, start: SimMinute, end: SimMinute, step: int = 1
    ) -> MetricSeries: ...


class Fault(ABC):
    name: ClassVar[FaultName]  # the incident, as selected
    fault_type: ClassVar[FaultType]  # its root-cause category, as the agent must answer

    @property
    @abstractmethod
    def alert_rule(self) -> AlertRule: ...

    @abstractmethod
    def injected_deploys(self) -> list[DeployRecord]:
        """Deploys this fault adds to history (empty if it is not caused by a deploy)."""

    @abstractmethod
    def effects(self, view: StateView, t: SimMinute) -> Effects:
        """Symptoms at minute `t`, given the config in effect then."""

    @abstractmethod
    def ground_truth(self) -> GroundTruth: ...

    def is_resolved(self, world: ObservedWorld, window_min: int = 5) -> bool:
        """True when every alert-metric point in the last `window_min` minutes is on the OK side."""
        if window_min < 1:
            raise SimError(f"window_min must be at least 1 (got {window_min})")
        rule = self.alert_rule
        start = max(0, world.now - window_min + 1)
        series = world.metric(rule.service, rule.metric, start, world.now)
        return all(on_ok_side(rule.comparator, rule.threshold, p.v) for p in series.points)
