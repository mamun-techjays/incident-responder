"""The simulated system (SPEC §3.1).

Logs and metrics are not stored up front; each minute is computed from the seed and the state in
effect at that minute (config, deploys, restarts) plus fault and distractor effects. Log lines get
stable ids `L<n>` in the order minutes are generated.

Past minutes never change: every action takes effect from the next minute (`now + 1`), so anything
the agent has already read stays exactly as it was.
"""

import re
from bisect import insort
from collections.abc import Mapping, Sequence
from typing import Final, assert_never

from responder.errors import SimError
from responder.sim.clock import SimClock
from responder.sim.effects import Effects, EffectSource, LogEvent
from responder.sim.faults.base import Fault
from responder.sim.logs import LEVEL_RANK, background_lines
from responder.sim.metrics import METRIC_UNITS, SERVICE_METRICS, SERVICES, baseline
from responder.sim.state import (
    INDEX_KIND,
    INDEX_PREFIX,
    INDEX_SERVICE,
    DeployRecord,
    SecretStore,
    ServiceState,
    SimModel,
    index_key,
    same_kind,
)
from responder.types import (
    ActionEffect,
    ActionName,
    ConfigChange,
    ConfigValue,
    Deploy,
    LogLevel,
    LogLine,
    LogResult,
    MetricPoint,
    MetricSeries,
    ProposedAction,
    SimMinute,
    Token,
    action_target,
)

_IDENTIFIER: Final = re.compile(r"[a-z_][a-z0-9_]{0,62}")


class _ConfigEvent(SimModel):
    effective_from: SimMinute
    seq: int
    service: str
    key: str
    value: ConfigValue | None  # None removes the key
    source: str | None  # deploy id, or None for a direct config update

    def sort_key(self) -> tuple[int, int]:
        return (self.effective_from, self.seq)


class World:
    def __init__(
        self,
        *,
        seed: int,
        services: Mapping[str, ServiceState],
        deploys: Sequence[DeployRecord],
        faults: Sequence[Fault],
        secrets: SecretStore,
        distractors: Sequence[EffectSource] = (),
        now: SimMinute = 0,
        jitter: float = 0.05,
    ) -> None:
        if set(services) != set(SERVICES):
            raise SimError(f"services must be exactly {SERVICES}, got {sorted(services)}")
        if not 0 <= jitter < 1:
            raise SimError(f"jitter must be in [0, 1), got {jitter}")
        for service in SERVICES:
            overlap = secrets.keys_for(service) & set(services[service].config)
            if overlap:
                raise SimError(f"{service}: keys are both config and secret: {sorted(overlap)}")

        self._seed = seed
        self._services = dict(services)
        self._faults = tuple(faults)
        self._distractors = tuple(distractors)
        self._secrets = secrets
        self._jitter = jitter
        self._clock = SimClock(now)

        self._deploys: list[DeployRecord] = []
        self._config_events: list[_ConfigEvent] = []
        self._restarts: list[tuple[str, SimMinute]] = []
        self._applied: list[tuple[str, ActionName, SimMinute]] = []  # renew_cert, free_disk
        for record in sorted(deploys, key=lambda r: r.deploy.ts):
            self._add_deploy(record)

        self._lines: list[LogLine] = []
        self._minute_starts: list[int] = []  # index into _lines of each generated minute
        self._effects_cache: dict[SimMinute, Effects] = {}

    # --- clock -------------------------------------------------------------------------------

    @property
    def now(self) -> SimMinute:
        return self._clock.now

    def advance(self, minutes: int) -> None:
        self._clock.advance(minutes)

    # --- read-only queries -------------------------------------------------------------------

    def logs(
        self,
        service: str,
        start: SimMinute,
        end: SimMinute,
        query: str | None = None,
        level: LogLevel | None = None,
        limit: int = 50,
    ) -> LogResult:
        """Lines for `service` in `[start, end]` (clipped to now), oldest first.

        `level` is a minimum severity, `query` a case-insensitive substring. When more than
        `limit` lines match, the most recent `limit` are returned and `truncated` is set.
        """
        self._check_service(service)
        self._check_window(start, end)
        if limit < 1:
            raise SimError(f"limit must be at least 1, got {limit}")
        if level is not None and level not in LEVEL_RANK:
            raise SimError(f"unknown log level {level!r}")
        stop = min(end, self.now)
        if start > stop:
            return LogResult(lines=[], total_matches=0, truncated=False)

        self._generate_until(stop)
        first = self._minute_starts[start]
        last = self._minute_starts[stop + 1] if stop + 1 < len(self._minute_starts) else None
        min_rank = LEVEL_RANK[level] if level is not None else 0
        needle = query.casefold() if query else None
        matches = [
            line
            for line in self._lines[first:last]
            if line.service == service
            and LEVEL_RANK[line.level] >= min_rank
            and (needle is None or needle in line.message.casefold())
        ]
        return LogResult(
            lines=matches[-limit:], total_matches=len(matches), truncated=len(matches) > limit
        )

    def metric(
        self, service: str, metric: str, start: SimMinute, end: SimMinute, step: int = 1
    ) -> MetricSeries:
        """Points for `metric` in `[start, end]` (clipped to now) every `step` minutes."""
        self._check_service(service)
        if metric not in SERVICE_METRICS[service]:
            raise SimError(f"{service} has no metric {metric!r}")
        self._check_window(start, end)
        if step < 1:
            raise SimError(f"step must be at least 1, got {step}")
        stop = min(end, self.now)
        points = [
            MetricPoint(t=t, v=self._metric_value(service, metric, t))
            for t in range(start, stop + 1, step)
        ]
        return MetricSeries(unit=METRIC_UNITS[metric], points=points)

    def config_at(self, service: str, t: SimMinute) -> dict[str, ConfigValue]:
        """Non-secret config of `service` as it was at minute `t`."""
        self._check_service(service)
        values = dict(self._services[service].config)
        for event in self._config_events:
            if event.effective_from > t:
                break
            if event.service != service:
                continue
            if event.value is None:
                values.pop(event.key, None)
            else:
                values[event.key] = event.value
        return values

    def config(self, service: str) -> dict[str, ConfigValue]:
        """Raw current config including secret values. Never hand this to the agent directly."""
        return {**self.config_at(service, self.now), **self._secrets.for_service(service)}

    def secret_keys(self, service: str) -> frozenset[str]:
        self._check_service(service)
        return self._secrets.keys_for(service)

    def deploys(self, service: str | None = None, limit: int = 10) -> list[Deploy]:
        """Deploys up to now, newest first."""
        if service is not None:
            self._check_service(service)
        if limit < 1:
            raise SimError(f"limit must be at least 1, got {limit}")
        visible = [
            (record.deploy.ts, order, record.deploy)
            for order, record in enumerate(self._deploys)
            if record.deploy.ts <= self.now
            and (service is None or record.deploy.service == service)
        ]
        visible.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [deploy for _, _, deploy in visible[:limit]]

    def deploy(self, deploy_id: str) -> Deploy:
        return self._find_deploy(deploy_id).deploy

    def deploy_diff(self, deploy_id: str) -> list[ConfigChange]:
        return list(self._find_deploy(deploy_id).config_diff)

    def config_changed_by(self, service: str) -> str | None:
        """Deploy behind the latest config change in effect now.

        None when that change was a direct config update, or when there has been no change.
        """
        self._check_service(service)
        source = None
        for event in self._config_events:
            if event.effective_from > self.now:
                break
            if event.service == service:
                source = event.source
        return source

    def version_at(self, service: str, t: SimMinute) -> str:
        """The version `service` was running at minute `t`."""
        self._check_service(service)
        version = self._services[service].version
        for record in self._deploys:
            if record.deploy.service == service and record.effective_from <= t:
                version = record.deploy.version
        return version

    def last_restart(self, service: str, t: SimMinute) -> SimMinute | None:
        """The latest minute at or before `t` when `service` was restarted, or None."""
        self._check_service(service)
        return max((at for s, at in self._restarts if s == service and at <= t), default=None)

    def last_applied(self, service: str, action: ActionName, t: SimMinute) -> SimMinute | None:
        """The latest minute at or before `t` when `action` took effect on `service`, or None."""
        self._check_service(service)
        return max(
            (at for s, a, at in self._applied if s == service and a is action and at <= t),
            default=None,
        )

    def is_resolved(self, window_min: int = 5) -> bool:
        """True when every fault's alert metric has been on the OK side for `window_min` minutes."""
        return all(fault.is_resolved(self, window_min) for fault in self._faults)

    # --- state changes -----------------------------------------------------------------------

    def apply(self, action: ProposedAction, token: Token) -> ActionEffect:
        """Apply an approved fix, effective from the next minute (SPEC §3.1, §5.1).

        Only `harness/executor.py` calls this, after the approval gate approved the action and the
        broker redeemed `token` for it (a test enforces that). The token must name this exact
        action and target; anything else raises `SimError` and changes nothing.
        """
        if not isinstance(token, Token):
            raise SimError("apply needs a broker token")
        try:
            target = action_target(action)
        except ValueError as err:
            raise SimError(str(err)) from err
        if token.scope is not action.action or token.target != target:
            raise SimError(f"token {token.id} does not allow {action.action.value} on {target}")
        self._apply_action(action)
        return ActionEffect(
            action=action,
            token_id=token.id,
            applied_at=self.now,
            effective_from=self.now + 1,
            detail=f"{action.action.value} on {target}, effective from minute {self.now + 1}",
        )

    def _apply_action(self, action: ProposedAction) -> None:
        """Apply a fix, effective from the next minute.

        Private. In `src/` only `apply` calls it, after checking the broker token; simulator tests
        call it directly to check fix paths without the harness.
        """
        match action.action:
            case ActionName.ROLLBACK_DEPLOY:
                _expect_params(action, {"deploy_id"})
                self._rollback(_str_param(action, "deploy_id"))
            case ActionName.UPDATE_CONFIG:
                _expect_params(action, {"service", "key", "value"})
                self._update_config(
                    _str_param(action, "service"), _str_param(action, "key"), action.params["value"]
                )
            case ActionName.RESTART_SERVICE:
                _expect_params(action, {"service"})
                service = _str_param(action, "service")
                self._check_service(service)
                self._restarts.append((service, self.now + 1))
            case ActionName.CREATE_INDEX:
                _expect_params(action, {"table", "column"})
                self._create_index(_str_param(action, "table"), _str_param(action, "column"))
            case ActionName.RENEW_CERT | ActionName.FREE_DISK:
                _expect_params(action, {"service"})
                service = _str_param(action, "service")
                self._check_service(service)
                self._applied.append((service, action.action, self.now + 1))
            case _:
                assert_never(action.action)

    def _rollback(self, deploy_id: str) -> None:
        target = self._find_deploy(deploy_id)
        rollback_id = f"{deploy_id}-rollback"
        if any(record.deploy.id == rollback_id for record in self._deploys):
            raise SimError(f"deploy {deploy_id} was already rolled back")
        service = target.deploy.service
        effective = self.now + 1
        current = self.config_at(service, effective)
        self._add_deploy(
            DeployRecord(
                deploy=Deploy(
                    id=rollback_id,
                    ts=self.now,
                    service=service,
                    version=target.previous_version,
                    summary=f"rollback of {deploy_id}",
                ),
                previous_version=self.version_at(service, self.now),
                config_diff=[
                    ConfigChange(key=change.key, old=current.get(change.key), new=change.old)
                    for change in target.config_diff
                ],
                effective_from=effective,
            )
        )

    def _update_config(self, service: str, key: str, value: str | int | float) -> None:
        self._check_service(service)
        if key in self._secrets.keys_for(service):
            raise SimError(f"{service}/{key} is a secret and cannot be changed")
        if key.startswith(INDEX_PREFIX):
            raise SimError(f"{service}/{key} is an index; indexes change only through create_index")
        effective = self.now + 1
        current = self.config_at(service, effective)
        if key not in current:
            raise SimError(f"{service} has no config key {key!r}")
        if not same_kind(current[key], value):
            raise SimError(f"{service}/{key} expects a {type(current[key]).__name__}")
        self._add_config_event(effective, service, key, value, source=None)

    def _create_index(self, table: str, column: str) -> None:
        for name in (table, column):
            if not _IDENTIFIER.fullmatch(name):
                raise SimError(f"create_index: {name!r} is not a valid table or column name")
        key = index_key(table, column)
        effective = self.now + 1
        if key in self.config_at(INDEX_SERVICE, effective):
            raise SimError(f"an index on {table}.{column} already exists")
        self._add_config_event(effective, INDEX_SERVICE, key, INDEX_KIND, source=None)

    def _add_deploy(self, record: DeployRecord) -> None:
        if record.deploy.service not in SERVICES:
            raise SimError(f"deploy {record.deploy.id} targets unknown service")
        if any(r.deploy.id == record.deploy.id for r in self._deploys):
            raise SimError(f"duplicate deploy id {record.deploy.id}")
        if record.deploy.ts > self.now:
            raise SimError(f"deploy {record.deploy.id} is in the future")
        touched = {c.key for c in record.config_diff} & self._secrets.keys_for(
            record.deploy.service
        )
        if touched:
            raise SimError(
                f"deploy {record.deploy.id} changes secret keys {sorted(touched)}; "
                "secrets are not config"
            )
        self._deploys.append(record)
        for change in record.config_diff:
            self._add_config_event(
                record.effective_from,
                record.deploy.service,
                change.key,
                change.new,
                source=record.deploy.id,
            )

    def _add_config_event(
        self,
        effective_from: SimMinute,
        service: str,
        key: str,
        value: ConfigValue | None,
        source: str | None,
    ) -> None:
        event = _ConfigEvent(
            effective_from=effective_from,
            seq=len(self._config_events),
            service=service,
            key=key,
            value=value,
            source=source,
        )
        insort(self._config_events, event, key=_ConfigEvent.sort_key)

    # --- generation --------------------------------------------------------------------------

    def _generate_until(self, t: SimMinute) -> None:
        for minute in range(len(self._minute_starts), t + 1):
            self._minute_starts.append(len(self._lines))
            for event in self._log_events_at(minute):
                self._lines.append(
                    LogLine(
                        id=f"L{len(self._lines) + 1}",
                        ts=minute,
                        service=event.service,
                        level=event.level,
                        message=event.message,
                    )
                )

    def _log_events_at(self, t: SimMinute) -> list[LogEvent]:
        events = [line for s in SERVICES for line in background_lines(self._seed, s, t)]
        for record in self._deploys:
            if record.effective_from == t:
                deploy = record.deploy
                events.append(
                    LogEvent(
                        service=deploy.service,
                        level="INFO",
                        message=f"deploy {deploy.id} applied: version {deploy.version}",
                    )
                )
        for event in self._config_events:
            if event.effective_from == t and event.source is None:
                events.append(
                    LogEvent(service=event.service, level="INFO", message=_direct_update(event))
                )
        for service, at in self._restarts:
            if at == t:
                events.append(LogEvent(service=service, level="INFO", message="service restarted"))
        events.extend(self._effects(t).logs)
        return events

    def _effects(self, t: SimMinute) -> Effects:
        cached = self._effects_cache.get(t)
        if cached is not None:
            return cached
        metrics: dict[str, dict[str, float]] = {}
        logs: list[LogEvent] = []
        for source in (*self._distractors, *self._faults):  # faults win on the same metric
            effects = source.effects(self, t)
            for service, values in effects.metrics.items():
                metrics.setdefault(service, {}).update(values)
            logs.extend(effects.logs)
        merged = Effects(metrics=metrics, logs=logs)
        if t <= self.now:  # minutes up to now can no longer change
            self._effects_cache[t] = merged
        return merged

    def _metric_value(self, service: str, metric: str, t: SimMinute) -> float:
        value = self._effects(t).metrics.get(service, {}).get(metric)
        if value is None:
            value = baseline(self._seed, service, metric, t, self._jitter)
        if metric == "restarts":
            value += sum(1 for s, at in self._restarts if s == service and at <= t)
        return value

    # --- helpers -----------------------------------------------------------------------------

    def _find_deploy(self, deploy_id: str) -> DeployRecord:
        for record in self._deploys:
            if record.deploy.id == deploy_id and record.deploy.ts <= self.now:
                return record
        raise SimError(f"unknown deploy {deploy_id!r}")

    @staticmethod
    def _check_service(service: str) -> None:
        if service not in SERVICES:
            raise SimError(f"unknown service {service!r}")

    @staticmethod
    def _check_window(start: SimMinute, end: SimMinute) -> None:
        if start < 0 or end < start:
            raise SimError(f"invalid window [{start}, {end}]")


def _direct_update(event: _ConfigEvent) -> str:
    """The log line for a config change made outside a deploy."""
    if event.key.startswith(INDEX_PREFIX):
        return f"index created on {event.key.removeprefix(INDEX_PREFIX)}"
    return f"config updated: {event.key}={event.value}"


def _expect_params(action: ProposedAction, names: set[str]) -> None:
    if set(action.params) != names:
        raise SimError(f"{action.action.value} takes params {sorted(names)}")


def _str_param(action: ProposedAction, name: str) -> str:
    value = action.params[name]
    if not isinstance(value, str):
        raise SimError(f"{action.action.value}: param {name!r} must be a string")
    return value
