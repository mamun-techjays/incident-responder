"""The context manager (SPEC §5.3): what the model is shown, within a budget.

The `ToolRecord` always keeps the whole result, so the evidence check and the trace are unchanged.
Only the text the model reads is shaped:
- A result whose compact JSON fits `max_tokens` (about 4 characters a token) is shown whole.
- A larger log result is grouped into patterns: messages with numbers, ids and hosts masked. They
  are ranked by severity, then count, then recency, and each keeps its first and last minute, up to
  3 original line ids and its newest line. ERROR and WARN lines that occur once are always kept
  (up to a cap), because a cause often shows up once. What was dropped is counted.
- A metric series of more than 30 points is downsampled. The first and last points, the minimum,
  the maximum and both sides of the largest step are kept, and the step is named as
  `change_point`.
- Any other result that is too large keeps the start of its list and says how much was dropped.

`model_view` shapes the conversation as a whole. It adds the harness's scratchpad notes to the
system message, and once the history is longer than its limit, it replaces tool results that a
later identical query superseded with a pointer to the newer result.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from pydantic import JsonValue

from responder.harness.guardrails import encode_body, result_body, unwrap_tool_result, wrap_body
from responder.llm.client import Message
from responder.types import (
    ConfigView,
    DeployDetail,
    DeployList,
    LogLine,
    LogResult,
    MemoryResult,
    MetricPoint,
    MetricSeries,
    RunbookText,
    ToolRecord,
)

CHARS_PER_TOKEN: Final = 4
MAX_METRIC_POINTS_SHOWN: Final = 30
MAX_UNIQUE_LINES: Final = 12
MAX_IDS_PER_PATTERN: Final = 3
MAX_MESSAGE_CHARS: Final = 200  # per line shown in a shaped log result
MAX_SCRATCHPAD_NOTES: Final = 5

_SEVERITY: Final = {"ERROR": 3, "WARN": 2, "INFO": 1, "DEBUG": 0}
_MASKS: Final = (
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<host>"),
    (re.compile(r"\b[a-z][a-z0-9-]*(?:\.[a-z0-9-]+)+:\d+\b"), "<host>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<id>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<id>"),
    (re.compile(r"\b[a-z]{1,4}-[0-9a-f]{4,}\b"), "<id>"),
    (re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{4,}\b"), "<id>"),  # hex, mixed
    (re.compile(r"-?\d+(?:\.\d+)?"), "<n>"),
)


def budget_chars(max_tokens: int) -> int:
    return max_tokens * CHARS_PER_TOKEN


def size(body: JsonValue) -> int:
    """Characters `body` takes inside the tool-result tags."""
    return len(encode_body(body))


def shape(record: ToolRecord, max_tokens: int) -> JsonValue:
    """The JSON body the model is shown for `record`, at most `max_tokens` (as characters / 4)."""
    limit = budget_chars(max_tokens)
    whole = result_body(record)
    result = record.result
    if isinstance(result, MetricSeries) and len(result.points) > MAX_METRIC_POINTS_SHOWN:
        return _fit_or_note(_shaped_metrics(result, limit), limit, "metrics")
    if size(whole) <= limit:
        return whole
    if isinstance(result, LogResult):
        return _fit_or_note(_shaped_logs(result, limit), limit, "logs")
    if isinstance(result, MetricSeries):
        return _fit_or_note(_shaped_metrics(result, limit), limit, "metrics")
    if isinstance(result, DeployList):
        return _fit_or_note(_trimmed(whole, "deploys", limit), limit, "deploys")
    if isinstance(result, DeployDetail):
        return _fit_or_note(_trimmed(whole, "config_diff", limit), limit, "deploy")
    if isinstance(result, ConfigView):
        return _fit_or_note(_trimmed_config(result, limit), limit, "config")
    if isinstance(result, RunbookText):
        return _fit_or_note(_trimmed_runbook(result, limit), limit, "runbook")
    if isinstance(result, MemoryResult):
        return _fit_or_note(_trimmed(whole, "matches", limit), limit, "memory")
    return _too_large(record.tool)


# --- logs ---------------------------------------------------------------------------------------


def template(message: str) -> str:
    """A log message with numbers, ids and hosts masked, so repeats of one event group together."""
    text = message
    for pattern, mask in _MASKS:
        text = pattern.sub(mask, text)
    return text


@dataclass(slots=True)
class _Pattern:
    level: str
    service: str
    template: str
    lines: list[LogLine] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.lines)

    @property
    def newest(self) -> LogLine:
        return self.lines[-1]

    def shown(self) -> dict[str, JsonValue]:
        return {
            "template": self.template[:MAX_MESSAGE_CHARS],
            "level": self.level,
            "service": self.service,
            "count": self.count,
            "first_min": self.lines[0].ts,
            "last_min": self.newest.ts,
            "line_ids": [line.id for line in self.lines[-MAX_IDS_PER_PATTERN:]],
            "newest": _line(self.newest),
        }


def _line(line: LogLine) -> dict[str, JsonValue]:
    shown = line.model_dump(mode="json")
    if len(line.message) > MAX_MESSAGE_CHARS:
        shown["message"] = line.message[:MAX_MESSAGE_CHARS] + "..."
    return shown


def _patterns(lines: Sequence[LogLine]) -> list[_Pattern]:
    groups: dict[tuple[str, str, str], _Pattern] = {}
    for line in lines:  # oldest first, as tools return them
        key = (line.level, line.service, template(line.message))
        groups.setdefault(key, _Pattern(*key)).lines.append(line)
    return list(groups.values())


def _shaped_logs(result: LogResult, limit: int) -> dict[str, JsonValue]:
    patterns = _patterns(result.lines)
    once = [p for p in patterns if p.count == 1 and _SEVERITY.get(p.level, 0) >= _SEVERITY["WARN"]]
    once.sort(key=lambda p: (_SEVERITY[p.level], p.newest.ts), reverse=True)
    unique, unique_over_cap = once[:MAX_UNIQUE_LINES], max(0, len(once) - MAX_UNIQUE_LINES)
    single = {id(p) for p in once}
    grouped = [p for p in patterns if id(p) not in single]
    grouped.sort(key=lambda p: (_SEVERITY.get(p.level, 0), p.count, p.newest.ts), reverse=True)

    def body(lines: list[_Pattern], groups: list[_Pattern]) -> dict[str, JsonValue]:
        return {
            "shaped": "logs",
            "note": (
                "Too many lines to show: lines that occur once at WARN or ERROR are listed whole, "
                "the rest grouped into patterns (numbers, ids and hosts masked). Cite line ids."
            ),
            "total_matches": result.total_matches,
            "returned": len(result.lines),
            "truncated": result.truncated,
            "lines": [_line(p.newest) for p in sorted(lines, key=lambda p: p.newest.ts)],
            "patterns": [p.shown() for p in groups],
            "dropped": {
                "unique_lines": unique_over_cap + len(unique) - len(lines),
                "patterns": len(grouped) - len(groups),
            },
        }

    # Drop the lowest priority first: patterns from the bottom of the ranking, then single lines
    # from the bottom (WARN before ERROR, older before newer).
    shown_lines, shown_groups = list(unique), list(grouped)
    candidate = body(shown_lines, shown_groups)
    while size(candidate) > limit and (shown_groups or shown_lines):
        lowest_group = shown_groups[-1] if shown_groups else None
        lowest_line = shown_lines[-1] if shown_lines else None
        group_rank = _SEVERITY.get(lowest_group.level, 0) if lowest_group is not None else -1
        line_rank = _SEVERITY[lowest_line.level] if lowest_line is not None else None
        if lowest_group is not None and (line_rank is None or group_rank <= line_rank):
            shown_groups.pop()
        else:
            shown_lines.pop()
        candidate = body(shown_lines, shown_groups)
    return candidate


# --- metrics ------------------------------------------------------------------------------------


def change_point(points: Sequence[MetricPoint]) -> int | None:
    """The index of the point after the largest step between neighbours, or None (< 2 points)."""
    if len(points) < 2:
        return None
    return max(range(1, len(points)), key=lambda i: (abs(points[i].v - points[i - 1].v), -i))


def _shaped_metrics(series: MetricSeries, limit: int) -> dict[str, JsonValue]:
    points = series.points
    step = change_point(points)
    low = min(range(len(points)), key=lambda i: (points[i].v, i)) if points else None
    high = max(range(len(points)), key=lambda i: (points[i].v, -i)) if points else None
    must = {i for i in (0, len(points) - 1, low, high) if i is not None and i >= 0}
    if step is not None:
        must |= {step - 1, step}

    def body(keep: set[int]) -> dict[str, JsonValue]:
        chosen = sorted(keep)
        shown: dict[str, JsonValue] = {
            "shaped": "metrics",
            "note": "Downsampled: first, last, min, max and both sides of the largest step kept.",
            "unit": series.unit,
            "total_points": len(points),
            "points": [points[i].model_dump(mode="json") for i in chosen],
            "change_point": None,
        }
        if step is not None:
            shown["change_point"] = {
                "t": points[step].t,
                "from": points[step - 1].v,
                "to": points[step].v,
            }
        if low is not None and high is not None:
            shown["min"] = points[low].model_dump(mode="json")
            shown["max"] = points[high].model_dump(mode="json")
        return shown

    slots = max(0, MAX_METRIC_POINTS_SHOWN - len(must))
    while True:
        keep = set(must) | _evenly(len(points), slots)
        candidate = body(keep)
        if size(candidate) <= limit or slots == 0:
            return candidate
        slots -= 1


def _evenly(count: int, slots: int) -> set[int]:
    if slots <= 0 or count == 0:
        return set()
    if slots >= count:
        return set(range(count))
    return {round(i * (count - 1) / max(1, slots - 1)) for i in range(slots)} if slots > 1 else {0}


# --- other results ------------------------------------------------------------------------------


def _trimmed(whole: JsonValue, key: str, limit: int) -> JsonValue:
    if not isinstance(whole, dict) or not isinstance(whole.get(key), list):
        return whole
    items: list[JsonValue] = list(whole[key])  # type: ignore[arg-type]
    total = len(items)
    while items:
        candidate = {**whole, key: items, "shaped": key, "dropped": total - len(items)}
        if size(candidate) <= limit:
            return candidate
        items.pop()
    return {**whole, key: [], "shaped": key, "dropped": total}


def _trimmed_config(view: ConfigView, limit: int) -> JsonValue:
    keys = sorted(view.values)
    total = len(keys)
    while True:
        candidate: dict[str, JsonValue] = {
            "shaped": "config",
            "values": {key: view.values[key] for key in keys},
            "redacted_keys": list(view.redacted_keys),
            "last_changed_by": view.last_changed_by,
            "dropped_keys": total - len(keys),
        }
        if size(candidate) <= limit or not keys:
            return candidate
        keys.pop()


def _fit_or_note(body: JsonValue, limit: int, kind: str) -> JsonValue:
    return body if size(body) <= limit else _too_large(kind)


def _trimmed_runbook(book: RunbookText, limit: int) -> JsonValue:
    """The runbook with lines dropped from the end of its body until it fits (T2.5)."""
    lines = book.body.splitlines()
    total = len(lines)
    while True:
        candidate: dict[str, JsonValue] = {
            "name": book.name,
            "description": book.description,
            "body": "\n".join(lines),
            "shaped": "runbook",
            "dropped_lines": total - len(lines),
        }
        if size(candidate) <= limit or not lines:
            return candidate
        lines.pop()


def _too_large(kind: str) -> dict[str, JsonValue]:
    return {
        "shaped": "too_large",
        "note": f"The {kind} result is too large to show; ask for a narrower window or fewer "
        "items.",
    }


# --- the conversation ---------------------------------------------------------------------------


def model_view(
    messages: Sequence[Message], scratchpad: Sequence[str], max_history_tokens: int
) -> list[Message]:
    """The messages the model is sent: scratchpad notes added to the system message, and, once the
    history is over budget, superseded tool results replaced by a pointer to the newer one."""
    view = list(messages)
    notes = list(scratchpad)[-MAX_SCRATCHPAD_NOTES:]
    if notes and view and view[0].role == "system":
        listed = "\n".join(f"- {note}" for note in notes)
        view[0] = view[0].model_copy(
            update={"content": f"{view[0].content}\n\nHarness notes so far (trusted):\n{listed}"}
        )
    limit = budget_chars(max_history_tokens)
    if _history_chars(view) <= limit:
        return view
    for index, newer in _superseded(view):
        view[index] = view[index].model_copy(update={"content": _pointer(view[index], view[newer])})
        if _history_chars(view) <= limit:
            break
    return view


def _history_chars(messages: Sequence[Message]) -> int:
    return sum(len(m.content) for m in messages)


_SAME_QUERY_ARGS: Final = (
    *("service", "metric", "deploy_id", "query", "level", "command"),
    *("name", "symptom"),  # T2.5: runbooks
)


def _superseded(messages: Sequence[Message]) -> list[tuple[int, int]]:
    """(older tool result's index, the same query's newer result's index), oldest first."""
    calls = {call.id: call for m in messages for call in m.tool_calls}
    newest: dict[str, int] = {}
    pairs = []
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        call = calls.get(message.tool_call_id or "") if message.role == "tool" else None
        if call is None or call.arguments is None:
            continue
        args = call.arguments
        key = encode_body([call.name, *(args.get(name) for name in _SAME_QUERY_ARGS)])
        if key in newest:
            pairs.append((index, newest[key]))
        else:
            newest[key] = index
    return sorted(pairs)


def _pointer(old: Message, newer: Message) -> str:
    old_id = unwrap_tool_result(old.content)
    new_id = unwrap_tool_result(newer.content)
    if old_id is None or new_id is None:
        return old.content
    note: JsonValue = {
        "superseded_by": new_id[0],
        "note": f"An older result of the same query; {new_id[0]} has the newer one.",
    }
    return wrap_body(old_id[0], encode_body(note))
