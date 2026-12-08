"""A scripted stand-in model for offline runs (`RESPONDER_LLM=fake`): CLI and UI demos, and tests.

It reads only what the agent sends it, the alert message and the wrapped tool results, and never
the scenario's ground truth. So its diagnosis is right only when the tools show the cause. Each
request is answered from what the conversation already holds:
1. Look: the alert metric over the last 30 minutes, and the alerting service's deploys and config.
2. Narrow: the newest of those deploys, and the service's logs over the same window: ERROR lines
   for an error_rate alert, WARN and above otherwise.
3. Follow, when the rules below do not explain what it has: if those logs name another service it
   has not looked at yet (the one named most often), list that service's deploys and read its WARN
   and ERROR logs, then look at its newest deploy. At most two follows, so api -> db and
   queue -> api -> db are both reachable. Diagnosis then reads the last service it followed to.
4. Stop investigating.
5. Diagnose. First from what the logs say outright:
   - "No space left on device": `disk_full` in the service that logged it, free its disk;
   - "certificate has expired" in the alerting service's own logs: `expired_cert` there, renew it;
   - "<name> returned 503" for a dependency outside the system's services: `external_outage`,
     that dependency is the culprit, and there is no fix.
   Then from the newest deploy:
   - it dropped an index (a removed `index.<table>.<column>` key): `missing_index`, recreate it;
   - it shortened a timeout on calls to an upstream dependency: `downstream_timeout`, roll it back;
   - it changed other config: `bad_config_deploy`, roll it back;
   - it changed no config and the logs show requests timing out for a db connection from a full
     pool: `connection_leak`, roll it back;
   - it changed no config, the alert is on memory_pct and memory kept rising: `memory_leak`,
     roll it back;
   - otherwise "unknown", with no fix.

After a fix that did not clear the alert, the harness says so in a message naming the fix it
applied. The model never proposes an applied fix again: for a leak it falls back to restarting the
leaking service (a mitigation), and otherwise it answers "unknown" with no fix. It reads the
current minute from the latest harness message that states it.

It is built for the supported faults and makes no claim beyond them.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Final

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from responder.agent.nodes.finalize import describe_action
from responder.errors import LLMError
from responder.harness.guardrails import unwrap_tool_result
from responder.incident import ModelInfo
from responder.llm.client import LLMRequest, LLMResponse, ToolCall, make_tool_call
from responder.llm.fake import FakeLLM, reply
from responder.sim.metrics import SERVICES
from responder.sim.state import INDEX_PREFIX
from responder.types import (
    ActionName,
    Alert,
    ConfigChange,
    ConfigValue,
    DeployDetail,
    DeployList,
    Diagnosis,
    Evidence,
    FaultType,
    LogLine,
    LogResult,
    MetricSeries,
    ProposedAction,
)

SCRIPTED_MODEL: Final = ModelInfo(alias="fake", model="scripted-offline", reasoning_effort=None)
LOOK_BACK_MIN: Final = 30
RISING_BY: Final = 2.0  # how much a metric must gain over the look-back to count as climbing
_MAX_STEPS: Final = 50  # more than any budget allows; each step answers from the request
MAX_FOLLOWS: Final = 2  # services followed to beyond the alerting one

_ALERT: Final = re.compile(r"<alert>\n(.*?)\n</alert>", re.DOTALL)
_NOW: Final = re.compile(r"It is now minute (\d+)\.")
_APPLIED: Final = re.compile(r"The harness applied (?P<fix>.+?) at minute \d+, waited")
_UNAVAILABLE: Final = re.compile(r"\b(?P<name>[a-z][a-z0-9-]*) returned 503\b")
_NAMES: Final = {service: re.compile(rf"\b{re.escape(service)}\b") for service in SERVICES}


def scripted_llm() -> FakeLLM:
    return FakeLLM([_step] * _MAX_STEPS, alias=SCRIPTED_MODEL.alias)


@dataclass(frozen=True, slots=True)
class _Call:
    """One tool call the model made and the result it got back."""

    tool: str
    args: dict[str, JsonValue]
    ref: str  # the tool record id, which evidence cites
    body: dict[str, JsonValue]

    def parsed[M: BaseModel](self, model: type[M]) -> M | None:
        try:
            return model.model_validate(_unshaped(self.body))
        except ValidationError:  # an error result: {"error": ...}
            return None


_SHAPING_KEYS: Final = frozenset(
    {
        "shaped",
        "note",
        "dropped",
        "dropped_keys",
        "dropped_lines",
        "returned",
        "total_points",
        "change_point",
    }
)


def _unshaped(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """A result the context manager shaped (T2.4), read back as the plain result it came from:
    the lines it kept plus each pattern's newest line, or the points it kept."""
    kind = body.get("shaped")
    if kind is None:
        return body
    if kind == "logs":
        patterns = body.get("patterns")
        kept = body.get("lines")
        lines: list[JsonValue] = list(kept) if isinstance(kept, list) else []
        if isinstance(patterns, list):
            lines += [p["newest"] for p in patterns if isinstance(p, dict) and "newest" in p]
        parsed = {line.id: line for line in TypeAdapter(list[LogLine]).validate_python(lines)}
        ordered = sorted(parsed.values(), key=lambda line: (line.ts, int(line.id[1:])))
        return {
            "lines": [line.model_dump(mode="json") for line in ordered],
            "total_matches": body.get("total_matches", len(ordered)),
            "truncated": body.get("truncated", False),
        }
    if kind == "metrics":
        return {"unit": body.get("unit"), "points": body.get("points")}
    return {key: value for key, value in body.items() if key not in _SHAPING_KEYS}


@dataclass(frozen=True, slots=True)
class _Seen:
    alert: Alert
    now: int
    calls: tuple[_Call, ...]  # in the order they were made
    issued: int  # tool calls asked for so far, answered or not
    applied: frozenset[str] = frozenset()  # fixes the harness applied that did not work

    @property
    def start(self) -> int:
        return max(0, self.now - LOOK_BACK_MIN)

    @property
    def visited(self) -> list[str]:
        """The services whose deploys were listed, in order: the alerting one, then follows."""
        return [str(c.args.get("service")) for c in self.calls if c.tool == "list_deploys"]

    @property
    def current(self) -> str:
        """The service under study: the last one followed to, else the alerting one."""
        visited = self.visited
        return visited[-1] if visited else self.alert.service

    def made(self, tool: str) -> bool:
        return any(call.tool == tool for call in self.calls)

    def asked_for_deploy(self, deploy_id: str) -> bool:
        return any(
            c.tool == "get_deploy" and c.args.get("deploy_id") == deploy_id for c in self.calls
        )

    def result[M: BaseModel](
        self, tool: str, model: type[M], service: str | None = None
    ) -> tuple[str, M] | None:
        """The latest successful result of `tool` (for `service`, if given), or None."""
        for call in reversed(self.calls):
            if call.tool != tool or (service is not None and call.args.get("service") != service):
                continue
            parsed = call.parsed(model)
            if parsed is not None:
                return call.ref, parsed
        return None

    def deploy_detail(self) -> tuple[str, DeployDetail] | None:
        """The latest deploy read for the service under study, or None."""
        for call in reversed(self.calls):
            detail = call.parsed(DeployDetail) if call.tool == "get_deploy" else None
            if detail is not None and detail.deploy.service == self.current:
                return call.ref, detail
        return None

    def logs(self) -> tuple[str, LogResult] | None:
        return self.result("search_logs", LogResult, service=self.current)

    def call(self, offset: int, tool: str, args: dict[str, JsonValue]) -> ToolCall:
        return make_tool_call(tool, args, f"fake_{self.issued + offset}")


def _step(request: LLMRequest) -> LLMResponse:
    seen = _read(request)
    if request.response_schema == Diagnosis.__name__:
        return reply(_diagnose(seen).model_dump_json())
    service = seen.alert.service
    if not seen.made("list_deploys"):
        return reply(
            tool_calls=[
                seen.call(
                    1,
                    "get_metrics",
                    {
                        "service": service,
                        "metric": seen.alert.metric,
                        "start_min": seen.start,
                        "end_min": seen.now,
                    },
                ),
                seen.call(2, "list_deploys", {"service": service}),
                seen.call(3, "read_config", {"service": service}),
            ]
        )
    if not seen.made("search_logs"):
        calls = []
        deploys = seen.result("list_deploys", DeployList)
        if deploys is not None and deploys[1].deploys:
            newest = deploys[1].deploys[0].id
            calls.append(seen.call(1, "get_deploy", {"deploy_id": newest}))
        level = "ERROR" if seen.alert.metric == "error_rate" else "WARN"
        calls.append(seen.call(len(calls) + 1, "search_logs", _logs_args(seen, service, level)))
        return reply(tool_calls=calls)
    calls = _next_calls(seen)
    if calls:
        return reply(tool_calls=calls)
    return reply("I have the alert metric, the newest deploy and the logs that explain it.")


def _logs_args(seen: _Seen, service: str, level: str) -> dict[str, JsonValue]:
    return {
        "service": service,
        "start_min": seen.start,
        "end_min": seen.now,
        "level": level,
        "limit": 20,
    }


def _next_calls(seen: _Seen) -> list[ToolCall]:
    """What to look at after the first two steps, or nothing when it is time to diagnose."""
    if _cause_seen(seen) is not None:
        return []
    deploys = seen.result("list_deploys", DeployList, service=seen.current)
    if deploys is not None and deploys[1].deploys:
        newest = deploys[1].deploys[0].id
        if not seen.asked_for_deploy(newest):
            return [seen.call(1, "get_deploy", {"deploy_id": newest})]
    if len(seen.visited) > MAX_FOLLOWS:
        return []
    logs = seen.logs()
    target = _named_service(logs[1].lines if logs else [], set(seen.visited))
    if target is None:
        return []
    return [
        seen.call(1, "list_deploys", {"service": target}),
        seen.call(2, "search_logs", _logs_args(seen, target, "WARN")),
    ]


def _named_service(lines: list[LogLine], skip: set[str]) -> str | None:
    """The service these lines name most often, other than their own and those in `skip`.

    Ties go to the first in `SERVICES`.
    """
    counts: Counter[str] = Counter()
    for line in lines:
        for service, pattern in _NAMES.items():
            if service != line.service and service not in skip and pattern.search(line.message):
                counts[service] += 1
    if not counts:
        return None
    return max(SERVICES, key=lambda service: (counts[service], -SERVICES.index(service)))


def _read(request: LLMRequest) -> _Seen:
    from_harness = [m.content for m in request.messages if m.role == "user"]
    first_user = from_harness[0] if from_harness else ""
    alert_match = _ALERT.search(first_user)
    nows = [int(found) for text in from_harness for found in _NOW.findall(text)]
    if alert_match is None or not nows:
        raise LLMError("scripted model: the conversation has no alert message")
    applied = frozenset(found["fix"] for text in from_harness for found in _APPLIED.finditer(text))
    asked: dict[str, ToolCall] = {}
    calls: list[_Call] = []
    for message in request.messages:
        for tool_call in message.tool_calls:
            asked[tool_call.id] = tool_call
        if message.role != "tool" or message.tool_call_id not in asked:
            continue
        unwrapped = unwrap_tool_result(message.content)
        if unwrapped is not None:
            tool_call = asked[message.tool_call_id]
            ref, body = unwrapped
            calls.append(_Call(tool_call.name, tool_call.arguments or {}, ref, body))
    return _Seen(
        alert=Alert.model_validate_json(alert_match.group(1)),
        now=nows[-1],
        calls=tuple(calls),
        issued=len(asked),
        applied=applied,
    )


@dataclass(frozen=True, slots=True)
class _Cause:
    category: FaultType
    service: str  # the culprit
    summary: str
    fix: ProposedAction | None
    confidence: float = 0.8
    line: LogLine | None = None  # the log line that shows the cause, if one does


def _cause_seen(seen: _Seen) -> _Cause | None:
    detail = seen.deploy_detail()
    metrics = seen.result("get_metrics", MetricSeries)
    logs = seen.logs()
    return _cause(
        seen.alert,
        detail[1] if detail else None,
        metrics[1] if metrics else None,
        logs[1].lines if logs else [],
    )


def _diagnose(seen: _Seen) -> Diagnosis:
    alert = seen.alert
    detail = seen.deploy_detail()
    metrics = seen.result("get_metrics", MetricSeries)
    logs = seen.logs()
    lines = logs[1].lines if logs is not None else []
    seen_cause = _cause_seen(seen)
    cause = _untried(seen_cause, seen.applied)
    evidence = [*_deploy_evidence(detail), *_metric_evidence(alert, metrics)]
    cited = cause.line if cause is not None and cause.line is not None else None
    if cited is None and lines:
        cited = lines[-1]
    if logs is not None and cited is not None:
        evidence.append(
            Evidence(
                tool_call_id=logs[0],
                ref=cited.id,
                claim=f"{cited.level} at minute {cited.ts}: {cited.message[:150]}",
            )
        )
    if not evidence:
        raise LLMError("scripted model: no tool result to cite")
    if cause is None:
        summary = (
            "The newest deploy does not explain the alert; the cause is not clear."
            if seen_cause is None
            else "The fix for the likely cause was applied and did not clear the alert, so the "
            "cause is not clear."
        )
        return Diagnosis(
            category=FaultType.UNKNOWN,
            culprit_service=alert.service,
            summary=summary,
            evidence=evidence,
            confidence=0.3,
            proposed_fix=None,
        )
    return Diagnosis(
        category=cause.category,
        culprit_service=cause.service,
        summary=cause.summary[:400],
        evidence=evidence,
        confidence=cause.confidence,
        proposed_fix=cause.fix,
    )


def _untried(cause: _Cause | None, applied: frozenset[str]) -> _Cause | None:
    """`cause` with a fix the harness has not applied yet, or None when there is none to try."""
    if cause is None or cause.fix is None or describe_action(cause.fix) not in applied:
        return cause
    if cause.category in (FaultType.MEMORY_LEAK, FaultType.CONNECTION_LEAK):
        restart = ProposedAction(
            action=ActionName.RESTART_SERVICE,
            params={"service": cause.service},
            rationale=f"Restart {cause.service} to free what it leaked, as a mitigation.",
        )
        if describe_action(restart) not in applied:
            summary = f"{cause.summary} The rollback did not clear the alert; restart instead."
            return replace(cause, summary=summary, fix=restart, confidence=0.5)
    return None


def _cause(
    alert: Alert,
    detail: DeployDetail | None,
    metrics: MetricSeries | None,
    lines: list[LogLine],
) -> _Cause | None:
    return _cause_in_logs(alert, lines) or _cause_in_deploy(alert, detail, metrics, lines)


def _cause_in_logs(alert: Alert, lines: list[LogLine]) -> _Cause | None:
    """A cause the logs state outright, whatever the deploys show."""
    full = _last_with(lines, "No space left on device")
    if full is not None:
        summary = (
            f"{full.service} has run out of disk space: at minute {full.ts} it logged "
            f"'{full.message[:120]}', and {alert.service} {alert.metric} rose above "
            f"{alert.threshold:g}. Writes fail until space is freed."
        )
        fix = ProposedAction(
            action=ActionName.FREE_DISK,
            params={"service": full.service},
            rationale=f"Free disk space on {full.service} so writes succeed again.",
        )
        return _Cause(FaultType.DISK_FULL, full.service, summary, fix, line=full)
    own = [line for line in lines if line.service == alert.service]
    expired = _last_with(own, "certificate has expired")
    if expired is not None:
        summary = (
            f"{alert.service}'s TLS certificate has expired: at minute {expired.ts} its logs say "
            f"'{expired.message[:120]}', and {alert.metric} rose above {alert.threshold:g}."
        )
        fix = ProposedAction(
            action=ActionName.RENEW_CERT,
            params={"service": alert.service},
            rationale=f"Renew the expired TLS certificate on {alert.service}.",
        )
        return _Cause(FaultType.EXPIRED_CERT, alert.service, summary, fix, line=expired)
    outside = _outside_outage(lines)
    if outside is not None:
        dependency, line = outside
        summary = (
            f"{dependency}, a dependency outside this system, is failing on its side: at minute "
            f"{line.ts} {line.service} logs '{line.message[:120]}'. Nothing in this system "
            "changed to explain it."
        )
        return _Cause(FaultType.EXTERNAL_OUTAGE, dependency, summary, None, line=line)
    return None


def _outside_outage(lines: list[LogLine]) -> tuple[str, LogLine] | None:
    """The newest ERROR line saying an outside dependency answered 503, with its name."""
    for line in reversed(lines):
        found = _UNAVAILABLE.search(line.message)
        if line.level == "ERROR" and found is not None and found["name"] not in SERVICES:
            return found["name"], line
    return None


def _last_with(lines: list[LogLine], text: str) -> LogLine | None:
    return next((line for line in reversed(lines) if text in line.message), None)


def _cause_in_deploy(
    alert: Alert, detail: DeployDetail | None, metrics: MetricSeries | None, lines: list[LogLine]
) -> _Cause | None:
    if detail is None:
        return None
    deploy, diff = detail.deploy, detail.config_diff
    rollback = ProposedAction(
        action=ActionName.ROLLBACK_DEPLOY,
        params={"deploy_id": deploy.id},
        rationale=f"Undo {deploy.id}.",
    )
    dropped = next((c for c in diff if c.key.startswith(INDEX_PREFIX) and c.new is None), None)
    if dropped is not None:
        table, _, column = dropped.key.removeprefix(INDEX_PREFIX).partition(".")
        summary = (
            f"Deploy {deploy.id} to {deploy.service} at minute {deploy.ts} dropped the index on "
            f"{table}.{column}; queries on it now scan the whole table and {alert.metric} rose "
            f"above {alert.threshold:g}."
        )
        fix = ProposedAction(
            action=ActionName.CREATE_INDEX,
            params={"table": table, "column": column},
            rationale=f"Recreate the index on {table}.{column} that {deploy.id} dropped.",
        )
        return _Cause(FaultType.MISSING_INDEX, deploy.service, summary, fix)
    shortened = next((c for c in diff if _shortened_upstream_timeout(c)), None)
    if shortened is not None:
        summary = (
            f"Deploy {deploy.id} to {deploy.service} at minute {deploy.ts} cut {shortened.key} "
            f"from {shortened.old} to {shortened.new}; calls to the dependency now time out and "
            f"{alert.metric} rose above {alert.threshold:g}."
        )
        fix = rollback.model_copy(
            update={"rationale": f"Undo {deploy.id}, which made the timeout too short."}
        )
        return _Cause(FaultType.DOWNSTREAM_TIMEOUT, deploy.service, summary, fix)
    if diff:
        change = diff[0]
        summary = (
            f"Deploy {deploy.id} to {deploy.service} at minute {deploy.ts} changed {change.key} "
            f"from {change.old} to {change.new}; {alert.metric} rose above {alert.threshold:g} "
            "after it."
        )
        fix = rollback.model_copy(
            update={"rationale": f"Undo the config change made by {deploy.id}."}
        )
        return _Cause(FaultType.BAD_CONFIG_DEPLOY, deploy.service, summary, fix)
    starved = _last_with(lines, "acquiring db connection from pool")
    if starved is not None:
        summary = (
            f"{deploy.service} ran out of db connections: at minute {starved.ts} it logged "
            f"'{starved.message[:100]}', but the pool size did not change. The newest deploy, "
            f"{deploy.id} ({deploy.version}) at minute {deploy.ts}, changed no config, so its code "
            "is the likely leak."
        )
        fix = rollback.model_copy(
            update={"rationale": f"Roll back {deploy.id}, whose new version leaks connections."}
        )
        return _Cause(FaultType.CONNECTION_LEAK, deploy.service, summary, fix, line=starved)
    points = metrics.points if metrics is not None else []
    if alert.metric == "memory_pct" and len(points) > 1 and points[-1].v - points[0].v >= RISING_BY:
        summary = (
            f"{alert.service} memory_pct kept climbing, from {points[0].v:g}% to "
            f"{points[-1].v:g}% over minutes {points[0].t}-{points[-1].t}. The newest deploy, "
            f"{deploy.id} ({deploy.version}) at minute {deploy.ts}, changed no config, so its "
            "code is the likely leak."
        )
        fix = rollback.model_copy(
            update={"rationale": f"Roll back {deploy.id}, whose new version leaks memory."}
        )
        return _Cause(FaultType.MEMORY_LEAK, deploy.service, summary, fix, confidence=0.7)
    return None


def _shortened_upstream_timeout(change: ConfigChange) -> bool:
    old, new = change.old, change.new
    return (
        change.key.startswith("upstream.")
        and change.key.endswith("timeout_ms")
        and isinstance(old, int | float)
        and isinstance(new, int | float)
        and new < old
    )


def _deploy_evidence(detail: tuple[str, DeployDetail] | None) -> list[Evidence]:
    if detail is None:
        return []
    call_id, found = detail
    deploy = found.deploy
    evidence = [
        Evidence(
            tool_call_id=call_id,
            ref=deploy.id,
            claim=f"{deploy.service} {deploy.version} was deployed at minute {deploy.ts}.",
        )
    ]
    if found.config_diff:
        change = found.config_diff[0]
        evidence.append(Evidence(tool_call_id=call_id, ref=change.key, claim=_change_claim(change)))
    return evidence


def _change_claim(change: ConfigChange) -> str:
    if change.new is None:
        return f"That deploy removed {change.key} (it was {_shown(change.old)})."
    return f"That deploy changed {change.key} from {change.old} to {change.new}."


def _shown(value: ConfigValue | None) -> str:
    return "absent" if value is None else str(value)


def _metric_evidence(alert: Alert, metrics: tuple[str, MetricSeries] | None) -> list[Evidence]:
    if metrics is None or not metrics[1].points:
        return []
    call_id, series = metrics
    points = series.points
    window = f"{points[0].t}-{points[-1].t}" if len(points) > 1 else f"{points[0].t}"
    peak = max(point.v for point in points)
    return [
        Evidence(
            tool_call_id=call_id,
            ref=f"{alert.service}.{alert.metric}@{window}",
            claim=f"{alert.metric} peaked at {peak:g} {series.unit}; "
            f"the alert threshold is {alert.threshold:g}.",
        )
    ]
