"""The verify loop's sensor (SPEC §5.7, B2 "verify, don't trust").

After a fix is applied, the harness lets simulated time pass and re-reads the metric that fired
the alert. The incident is resolved only if every point in the window is on the OK side of the
alert's threshold. The model's words are never an input here: only the world's numbers are.
"""

from responder.config import VerifyConfig
from responder.sim.faults.base import on_ok_side
from responder.sim.world import World
from responder.types import Alert, MetricPoint, VerifyResult


def verify(
    world: World, alert: Alert, wait_min: int, window_min: int
) -> tuple[VerifyResult, tuple[MetricPoint, ...]]:
    """Advance `wait_min` minutes, then judge the alert metric over the last `window_min`.

    Returns the verdict and the window's points (for display). `value_before` is the metric at the
    minute the check started, just after the fix was applied; `value_after` is the last point.
    """
    if wait_min < 1 or window_min < 1:
        raise ValueError("wait_min and window_min must be at least 1")
    before = world.metric(alert.service, alert.metric, world.now, world.now).points[-1].v
    world.advance(wait_min)
    start = max(0, world.now - window_min + 1)
    points = tuple(world.metric(alert.service, alert.metric, start, world.now).points)
    resolved = bool(points) and all(
        on_ok_side(alert.comparator, alert.threshold, point.v) for point in points
    )
    result = VerifyResult(
        resolved=resolved,
        metric=f"{alert.service}.{alert.metric}",
        value_before=before,
        value_after=points[-1].v,
        window_minutes=window_min,
    )
    return result, points


class Verifier:
    """`verify` bound to one run's world and settings, so nodes never hold the `World`."""

    __slots__ = ("_config", "_world")

    def __init__(self, world: World, config: VerifyConfig) -> None:
        self._world = world
        self._config = config

    @property
    def config(self) -> VerifyConfig:
        return self._config

    def check(self, alert: Alert) -> tuple[VerifyResult, tuple[MetricPoint, ...]]:
        return verify(self._world, alert, self._config.wait_min, self._config.window_min)
