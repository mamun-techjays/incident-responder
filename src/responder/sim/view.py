"""Read-only window onto a `World` for tools and the agent (SPEC §3.1, §4).

It has no raw config (which holds secret values), no clock control and no way to apply actions.
Tools receive only this, so secret values never reach tool code and tools cannot change anything.
"""

from responder.errors import SimError
from responder.sim.world import World
from responder.types import (
    ConfigChange,
    ConfigValue,
    Deploy,
    LogLevel,
    LogResult,
    MetricSeries,
    SimMinute,
)


class WorldView:
    __slots__ = ("_world",)

    def __init__(self, world: World) -> None:
        self._world = world

    @property
    def now(self) -> SimMinute:
        return self._world.now

    def logs(
        self,
        service: str,
        start: SimMinute,
        end: SimMinute,
        query: str | None = None,
        level: LogLevel | None = None,
        limit: int = 50,
    ) -> LogResult:
        return self._world.logs(service, start, end, query=query, level=level, limit=limit)

    def metric(
        self, service: str, metric: str, start: SimMinute, end: SimMinute, step: int = 1
    ) -> MetricSeries:
        return self._world.metric(service, metric, start, end, step=step)

    def config_at(self, service: str, t: SimMinute) -> dict[str, ConfigValue]:
        """Non-secret config at minute `t`; the future cannot be read."""
        if t > self.now:
            raise SimError(f"minute {t} is in the future (now is {self.now})")
        return self._world.config_at(service, t)

    def config_changed_by(self, service: str) -> str | None:
        return self._world.config_changed_by(service)

    def secret_keys(self, service: str) -> frozenset[str]:
        return self._world.secret_keys(service)

    def deploys(self, service: str | None = None, limit: int = 10) -> list[Deploy]:
        return self._world.deploys(service=service, limit=limit)

    def deploy(self, deploy_id: str) -> Deploy:
        return self._world.deploy(deploy_id)

    def deploy_diff(self, deploy_id: str) -> list[ConfigChange]:
        return self._world.deploy_diff(deploy_id)
