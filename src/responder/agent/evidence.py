"""The mechanical evidence check (SPEC B5, EVALS "evidence validity").

Each `Evidence` must cite a tool call that ran in this run and succeeded, and its `ref` must
appear in that call's result:
- a log line id (`L42`) from `search_logs`;
- a metric `service.metric`, optionally `@t` or `@start-end`, from `get_metrics` for that service
  and metric, with the minutes inside the points returned;
- a config key, or the `last_changed_by` deploy id, from `read_config`;
- a deploy id from `list_deploys`; a deploy id or changed config key from `get_deploy`.

Matching is exact and case-sensitive. Whether the claim is true is a judgment for the eval judge;
this check only proves the citation is real.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Final, assert_never

from pydantic import JsonValue

from responder.types import (
    ConfigView,
    DeployDetail,
    DeployList,
    Diagnosis,
    LogResult,
    MetricSeries,
    ToolFailure,
    ToolRecord,
)

_METRIC_REF: Final = re.compile(
    r"(?P<service>[a-z][a-z0-9_]*)\.(?P<metric>[a-z][a-z0-9_]*)(?:@(?P<start>\d+)(?:-(?P<end>\d+))?)?"
)
_MAX_QUOTED: Final = 80


def ref_in_record(ref: str, record: ToolRecord) -> bool:
    """True if `ref` appears in the successful result of `record`."""
    result = record.result
    if isinstance(result, ToolFailure):
        return False
    if isinstance(result, LogResult):
        return any(line.id == ref for line in result.lines)
    if isinstance(result, MetricSeries):
        return _metric_ref_in(ref, record.args, result)
    if isinstance(result, ConfigView):
        return ref in result.values or ref == result.last_changed_by
    if isinstance(result, DeployList):
        return any(deploy.id == ref for deploy in result.deploys)
    if isinstance(result, DeployDetail):
        return ref == result.deploy.id or any(change.key == ref for change in result.config_diff)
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
        elif not ref_in_record(item.ref, record):
            problems.append(
                f"evidence {n}: ref {_quote(item.ref)} does not appear in the result of "
                f"{record.id} ({record.tool})"
            )
    return problems


def _metric_ref_in(ref: str, args: Mapping[str, JsonValue], series: MetricSeries) -> bool:
    match = _METRIC_REF.fullmatch(ref)
    if match is None or not series.points:
        return False
    if (match["service"], match["metric"]) != (args.get("service"), args.get("metric")):
        return False
    if match["start"] is None:
        return True
    start = int(match["start"])
    end = int(match["end"]) if match["end"] is not None else start
    minutes = {point.t for point in series.points}
    if start == end:
        return start in minutes
    return start < end and min(minutes) <= start and end <= max(minutes)


def _quote(text: str) -> str:
    """The model's own text, shortened, for a problem message."""
    return repr(text if len(text) <= _MAX_QUOTED else text[:_MAX_QUOTED] + "...")
