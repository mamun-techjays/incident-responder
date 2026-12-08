"""The mechanical evidence check (SPEC B5, EVALS "evidence validity").

Each `Evidence` must cite a tool call that ran in this run and succeeded, and its `ref` must
appear in that call's result:
- a log line id (`L42`) from `search_logs`;
- a metric `service.metric`, optionally `@t` or `@start-end`, from `get_metrics` for that service
  and metric, with the minutes inside the points returned;
- a config key, or the `last_changed_by` deploy id, from `read_config`;
- a deploy id from `list_deploys`; a deploy id or changed config key from `get_deploy`.

Matching is exact and case-sensitive. Whether the claim is true is a judgment for the eval judge;
this check only proves the citation is real. `describe_ref` also says what a citation points at,
for the CLI and the UI.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Final, assert_never

from pydantic import JsonValue

from responder.types import (
    CommandResult,
    ConfigValue,
    ConfigView,
    Deploy,
    DeployDetail,
    DeployList,
    Diagnosis,
    LogResult,
    MemoryResult,
    MetricSeries,
    RunbookList,
    RunbookText,
    SimMinute,
    ToolFailure,
    ToolRecord,
)

_METRIC_REF: Final = re.compile(
    r"(?P<service>[a-z][a-z0-9_]*)\.(?P<metric>[a-z][a-z0-9_]*)(?:@(?P<start>\d+)(?:-(?P<end>\d+))?)?"
)
_MAX_QUOTED: Final = 80


def ref_in_record(ref: str, record: ToolRecord) -> bool:
    """True if `ref` appears in the successful result of `record`."""
    return describe_ref(ref, record) is not None


def describe_ref(ref: str, record: ToolRecord) -> str | None:
    """One line saying what `ref` points at in `record`'s result, or None if it is not there."""
    result = record.result
    if isinstance(result, ToolFailure):
        return None
    if isinstance(result, LogResult):
        line = next((line for line in result.lines if line.id == ref), None)
        if line is None:
            return None
        return f"minute {line.ts} {line.service} {line.level} {line.message}"
    if isinstance(result, MetricSeries):
        return _describe_metric(ref, record.args, result)
    if isinstance(result, ConfigView):
        if ref in result.values:
            return f"{ref} = {_value(result.values[ref])}"
        return f"config last changed by {ref}" if ref == result.last_changed_by else None
    if isinstance(result, DeployList):
        deploy = next((d for d in result.deploys if d.id == ref), None)
        return _describe_deploy(deploy) if deploy is not None else None
    if isinstance(result, DeployDetail):
        if ref == result.deploy.id:
            return _describe_deploy(result.deploy)
        change = next((c for c in result.config_diff if c.key == ref), None)
        return f"{ref}: {_value(change.old)} -> {_value(change.new)}" if change else None
    if isinstance(result, CommandResult):
        if not result.allowed or ref != record.args.get("command"):
            return None
        return f"{ref}: {result.stdout.splitlines()[0] if result.stdout else ''}"
    if isinstance(result, RunbookList | RunbookText | MemoryResult):
        return None  # guidance or history, not evidence about this system now (`_not_evidence`)
    assert_never(result)


def evidence_problems(diagnosis: Diagnosis, records: Sequence[ToolRecord]) -> list[str]:
    """One line per evidence item that fails the check, numbered from 1; empty if all pass."""
    by_id = {record.id: record for record in records}
    problems = []
    for n, item in enumerate(diagnosis.evidence, start=1):
        record = by_id.get(item.tool_call_id)
        if record is None:
            problems.append(
                f"evidence {n}: {_quote(item.tool_call_id)} matches no tool call in this run"
            )
        elif isinstance(record.result, ToolFailure):
            problems.append(
                f"evidence {n}: tool call {record.id} failed ({record.result.code}), "
                "so it cannot support a claim"
            )
        elif (what := _not_evidence(record)) is not None:
            problems.append(
                f"evidence {n}: {record.id} is {what}, not evidence; cite a tool result that "
                "shows the system"
            )
        elif not ref_in_record(item.ref, record):
            problems.append(
                f"evidence {n}: ref {_quote(item.ref)} does not appear in the result of "
                f"{record.id} ({record.tool})"
            )
    return problems


def _not_evidence(record: ToolRecord) -> str | None:
    """What a result is when it cannot support a claim: a runbook or a past incident."""
    if isinstance(record.result, RunbookList | RunbookText):
        return "a runbook, which is guidance"
    if isinstance(record.result, MemoryResult):
        return "a search of past incidents, which is history"
    return None


def metric_window(
    ref: str, args: Mapping[str, JsonValue], series: MetricSeries
) -> tuple[SimMinute, SimMinute] | None:
    """The first and last minute a metric `ref` cites in `series`, or None if it cites nothing.

    `series` is the result of a `get_metrics` call made with `args`. A ref without `@` cites the
    whole series; `@t` cites the point at minute `t`; `@start-end` cites a window inside the
    points that holds at least one of them.
    """
    match = _METRIC_REF.fullmatch(ref)
    if match is None or not series.points:
        return None
    if (match["service"], match["metric"]) != (args.get("service"), args.get("metric")):
        return None
    times = [point.t for point in series.points]
    if match["start"] is None:
        return min(times), max(times)
    start = int(match["start"])
    end = int(match["end"]) if match["end"] is not None else start
    if start == end:
        return (start, end) if start in times else None
    if not (min(times) <= start < end <= max(times)):
        return None
    if not any(start <= t <= end for t in times):  # a window between two sparse points
        return None
    return start, end


def _describe_metric(ref: str, args: Mapping[str, JsonValue], series: MetricSeries) -> str | None:
    window = metric_window(ref, args, series)
    if window is None:
        return None
    start, end = window
    values = [p.v for p in series.points if start <= p.t <= end]
    if start == end:
        return f"{values[0]:g} {series.unit} at minute {start}"
    return (
        f"{values[0]:g} to {values[-1]:g} {series.unit}, max {max(values):g}, minutes {start}-{end}"
    )


def _describe_deploy(deploy: Deploy) -> str:
    return f"{deploy.id}: {deploy.service} {deploy.version} at minute {deploy.ts}, {deploy.summary}"


def _value(value: ConfigValue | None) -> str:
    return "(unset)" if value is None else str(value)


def _quote(text: str) -> str:
    """The model's own text, shortened, for a problem message."""
    return repr(text if len(text) <= _MAX_QUOTED else text[:_MAX_QUOTED] + "...")
