"""The context manager (T2.4, SPEC §5.3): what the model is shown fits the budget, and the
evidence that matters survives the trimming."""

import json

from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import JsonValue

from responder.harness.context import (
    MAX_IDS_PER_PATTERN,
    MAX_METRIC_POINTS_SHOWN,
    budget_chars,
    change_point,
    model_view,
    shape,
    size,
    template,
)
from responder.harness.guardrails import result_body, unwrap_tool_result, wrap_tool_result
from responder.llm.client import Message, make_tool_call
from responder.types import (
    ActionName,
    ConfigView,
    Deploy,
    DeployList,
    FaultType,
    IncidentMatch,
    IncidentRecord,
    LogLine,
    LogResult,
    MemoryResult,
    MetricPoint,
    MetricSeries,
    Outcome,
    RunbookText,
    ToolOutput,
    ToolRecord,
)

BUDGET = 1500  # tokens, as in config/agent.yaml
LIMIT = budget_chars(BUDGET)

NOISE = (  # (level, template with {n} and {h} holes): repeats of one event mask to one pattern
    ("INFO", "GET /api/orders/{n} 200 in {n}ms from {h}"),
    ("INFO", "cache hit ratio {n}% over the last {n}s"),
    ("WARN", "slow request /api/search took {n}ms (budget {n}ms)"),
    ("WARN", "retrying call to {h} after {n}ms"),
    ("ERROR", "upstream {h} reset the connection after {n} bytes"),
    ("ERROR", "request {n} failed: deadline exceeded after {n}ms"),
)
CAUSAL = "TLS handshake failed: certificate has expired (notAfter passed)"


def _record(result: ToolOutput, tool: str = "search_logs") -> ToolRecord:
    return ToolRecord(id="tc_1", tool=tool, args={}, sim_min=500, result=result)


def _logs(lines: list[LogLine]) -> LogResult:
    return LogResult(lines=lines, total_matches=len(lines), truncated=False)


def _noise(n: int, ts: int, which: int, number: int) -> LogLine:
    level, text = NOISE[which % len(NOISE)]
    host = f"10.0.{number % 255}.{(number * 7) % 255}:{8000 + number % 100}"
    message = text.format(n=number, h=host).replace(str(number), str(number + n), 1)
    return LogLine(id=f"L{n}", ts=ts, service="api", level=level, message=message)  # type: ignore[arg-type]


def _shown_ids(body: JsonValue) -> set[str]:
    assert isinstance(body, dict)
    ids = {line["id"] for line in body.get("lines", [])}  # type: ignore[index,union-attr]
    for pattern in body.get("patterns", []):  # type: ignore[union-attr]
        ids |= set(pattern["line_ids"]) | {pattern["newest"]["id"]}  # type: ignore[index]
    return ids


# --- pass-through and templates ----------------------------------------------------------------


def test_a_result_that_fits_is_shown_whole() -> None:
    record = _record(_logs([_noise(i, 100 + i, i, i) for i in range(5)]))

    assert shape(record, BUDGET) == result_body(record)


def test_wrapping_a_shaped_body_keeps_the_untrusted_tags() -> None:
    record = _record(_logs([_noise(i, 100 + i, i, i) for i in range(200)]))

    wrapped = wrap_tool_result(record, shape(record, BUDGET))
    unwrapped = unwrap_tool_result(wrapped)

    assert unwrapped is not None and unwrapped[0] == "tc_1"
    assert unwrapped[1]["shaped"] == "logs"


def test_templates_mask_numbers_ids_and_hosts() -> None:
    assert template("GET /api/orders/123 200 in 45ms from 10.0.0.7:8080") == (
        "GET /api/orders/<n> <n> in <n>ms from <host>"
    )
    assert template("deploy d-1a2b3c rolled out to db-2.internal:5432") == (
        "deploy <id> rolled out to <host>"
    )
    assert template("trace 9f86d081 at 0x7ffe") == "trace <id> at <id>"
    assert template("certificate has expired") == "certificate has expired"


# --- logs ---------------------------------------------------------------------------------------


def _big_logs() -> list[LogLine]:
    lines = [_noise(i, 100 + i // 3, i, i) for i in range(1, 190)]
    lines.insert(120, LogLine(id="L999", ts=140, service="api", level="ERROR", message=CAUSAL))
    return lines


def test_large_logs_are_grouped_into_ranked_patterns_with_original_ids() -> None:
    lines = _big_logs()
    body = shape(_record(_logs(lines)), BUDGET)

    assert isinstance(body, dict) and body["shaped"] == "logs"
    assert size(body) <= LIMIT
    patterns = body["patterns"]
    assert isinstance(patterns, list) and patterns
    ranks = [({"ERROR": 3, "WARN": 2, "INFO": 1}[p["level"]], p["count"]) for p in patterns]  # type: ignore[index]
    assert ranks == sorted(ranks, reverse=True)  # severity, then count
    real = {line.id: line for line in lines}
    for pattern in patterns:
        assert isinstance(pattern, dict)
        ids = pattern["line_ids"]
        assert isinstance(ids, list) and 1 <= len(ids) <= MAX_IDS_PER_PATTERN
        assert all(i in real for i in ids)  # original, citable ids
        assert pattern["first_min"] <= pattern["last_min"]  # type: ignore[operator]
    assert body["total_matches"] == len(lines)


def test_a_line_that_occurs_once_survives_whole() -> None:
    body = shape(_record(_logs(_big_logs())), BUDGET)

    assert isinstance(body, dict)
    kept = {line["id"]: line for line in body["lines"]}  # type: ignore[index,union-attr]
    assert kept["L999"]["message"] == CAUSAL  # type: ignore[index]


def test_what_was_dropped_is_counted() -> None:
    body = shape(_record(_logs(_big_logs())), 300)  # a small budget forces drops

    assert isinstance(body, dict) and body["shaped"] == "logs"
    assert size(body) <= budget_chars(300)
    dropped = body["dropped"]
    assert isinstance(dropped, dict) and dropped["patterns"] > 0  # type: ignore[operator]
    assert "L999" in _shown_ids(body)  # the ERROR line seen once is the last to go


def test_a_huge_log_message_is_cut_in_the_shaped_view_only() -> None:
    long = LogLine(id="L1", ts=1, service="api", level="ERROR", message="x" * 50_000)
    record = _record(_logs([long]))

    body = shape(record, BUDGET)

    assert size(body) <= LIMIT
    assert isinstance(record.result, LogResult) and len(record.result.lines[0].message) == 50_000


@settings(max_examples=150, deadline=None)
@given(
    noise=st.lists(st.tuples(st.integers(0, len(NOISE) - 1), st.integers(0, 10_000)), max_size=199),
    position=st.integers(0, 199),
    level=st.sampled_from(["ERROR", "WARN"]),
)
def test_the_causal_line_always_survives_any_amount_of_noise(
    noise: list[tuple[int, int]], position: int, level: str
) -> None:
    lines = [_noise(i + 1, 100 + i, which, number) for i, (which, number) in enumerate(noise)]
    at = min(position, len(lines))
    ts = lines[at - 1].ts if at else 100
    causal = LogLine(id="L9999", ts=ts, service="api", level=level, message=CAUSAL)  # type: ignore[arg-type]
    lines.insert(at, causal)

    body = shape(_record(_logs(lines)), BUDGET)

    assert size(body) <= LIMIT
    assert "L9999" in _shown_ids(body)


@settings(max_examples=100, deadline=None)
@given(
    messages=st.lists(st.text(max_size=400), min_size=1, max_size=200),
    levels=st.lists(st.sampled_from(["DEBUG", "INFO", "WARN", "ERROR"]), min_size=1),
    budget=st.integers(100, 3000),
)
def test_any_log_result_fits_any_budget(
    messages: list[str], levels: list[str], budget: int
) -> None:
    lines = [
        LogLine(id=f"L{i}", ts=i, service="db", level=levels[i % len(levels)], message=m)  # type: ignore[arg-type]
        for i, m in enumerate(messages)
    ]

    assert size(shape(_record(_logs(lines)), budget)) <= budget_chars(budget)


# --- metrics ------------------------------------------------------------------------------------


def _series(values: list[float]) -> MetricSeries:
    return MetricSeries(unit="%", points=[MetricPoint(t=10 + i, v=v) for i, v in enumerate(values)])


def test_a_short_series_is_shown_whole() -> None:
    record = _record(_series([1.0] * MAX_METRIC_POINTS_SHOWN), "get_metrics")

    assert shape(record, BUDGET) == result_body(record)


def test_a_long_series_keeps_its_extremes_ends_and_step() -> None:
    values = [50.0 + (i % 5) * 0.1 for i in range(200)]
    values[150:] = [95.0 + (i % 3) * 0.1 for i in range(50)]  # the step is at index 150
    values[30] = 10.0  # the minimum
    record = _record(_series(values), "get_metrics")

    body = shape(record, BUDGET)

    assert isinstance(body, dict) and body["shaped"] == "metrics"
    points = body["points"]
    assert isinstance(points, list) and len(points) <= MAX_METRIC_POINTS_SHOWN
    times = [p["t"] for p in points]  # type: ignore[index]
    assert times == sorted(times)
    assert {10, 209, 10 + 30, 10 + 149, 10 + 150} <= set(times)  # type: ignore[arg-type]
    assert body["change_point"] == {"t": 160, "from": values[149], "to": values[150]}
    assert body["total_points"] == 200
    assert body["min"] == {"t": 40, "v": 10.0}


def test_the_change_point_is_the_largest_step() -> None:
    points = [MetricPoint(t=i, v=v) for i, v in enumerate([1, 1, 2, 9, 9, 3])]

    assert change_point(points) == 3
    assert change_point(points[:1]) is None


@settings(max_examples=150, deadline=None)
@given(
    length=st.integers(MAX_METRIC_POINTS_SHOWN + 1, 240),
    data=st.data(),
    jump=st.floats(20, 500),
)
def test_the_causal_step_always_survives_downsampling(
    length: int, data: st.DataObject, jump: float
) -> None:
    step = data.draw(st.integers(1, length - 1))
    noise = data.draw(st.lists(st.floats(0, 1), min_size=length, max_size=length))
    values = [n + (jump if i >= step else 0.0) for i, n in enumerate(noise)]

    body = shape(_record(_series(values), "get_metrics"), BUDGET)

    assert size(body) <= LIMIT
    assert isinstance(body, dict)
    times = {p["t"] for p in body["points"]}  # type: ignore[index,union-attr]
    assert {10 + step - 1, 10 + step} <= times
    assert body["change_point"]["t"] == 10 + step  # type: ignore[index,call-overload]


@settings(max_examples=150, deadline=None)
@given(
    values=st.lists(
        st.floats(-1e9, 1e9, allow_nan=False), min_size=MAX_METRIC_POINTS_SHOWN + 1, max_size=240
    ),
    budget=st.integers(100, 400),
)
def test_any_long_series_fits_even_a_tiny_budget(values: list[float], budget: int) -> None:
    body = shape(_record(_series(values), "get_metrics"), budget)

    assert size(body) <= budget_chars(budget)


def test_a_series_too_long_for_the_budget_says_so() -> None:
    values = [123456789.12345678 + (i % 7) * 1.0000001 for i in range(240)]
    values[50], values[100] = -987654321.12345678, 987654321.12345678  # min, max
    values[180:] = [v + 5e8 for v in values[180:]]  # a step at 180: six points must stay

    body = shape(_record(_series(values), "get_metrics"), 100)

    assert body == {
        "shaped": "too_large",
        "note": "The metrics result is too large to show; ask for a narrower window or fewer "
        "items.",
    }


# --- other results ------------------------------------------------------------------------------


def test_a_long_deploy_list_keeps_the_newest_and_counts_the_rest() -> None:
    deploys = [
        Deploy(id=f"d-{i:06x}", ts=1000 - i, service="api", version=f"1.{i}", summary="s" * 300)
        for i in range(50)
    ]
    body = shape(_record(DeployList(deploys=deploys), "list_deploys"), BUDGET)

    assert isinstance(body, dict) and body["shaped"] == "deploys"
    assert size(body) <= LIMIT
    shown = body["deploys"]
    assert isinstance(shown, list) and shown[0]["id"] == "d-000000"  # type: ignore[index]
    assert body["dropped"] == 50 - len(shown)


def test_a_large_config_drops_keys_and_says_how_many() -> None:
    view = ConfigView(
        values={f"key.{i:03d}": "v" * 100 for i in range(200)},
        redacted_keys=[],
        last_changed_by=None,
    )
    body = shape(_record(view, "read_config"), BUDGET)

    assert isinstance(body, dict) and body["shaped"] == "config"
    assert size(body) <= LIMIT and body["dropped_keys"] > 0  # type: ignore[operator]


def test_a_result_that_cannot_fit_says_so() -> None:
    deploy = Deploy(id="d-000001", ts=1, service="api", version="1", summary="s" * 5_000)
    body = shape(_record(DeployList(deploys=[deploy]), "list_deploys"), 100)

    assert isinstance(body, dict) and body["shaped"] in ("deploys", "too_large")
    assert size(body) <= budget_chars(100)


# --- the conversation ---------------------------------------------------------------------------


def _conversation(results: int, chars: int) -> list[Message]:
    """System, user, then `results` rounds of one search_logs call on the same query."""
    messages = [Message(role="system", content="sys"), Message(role="user", content="alert")]
    for n in range(1, results + 1):
        call = make_tool_call("search_logs", {"service": "api", "level": "ERROR"}, f"c{n}")
        messages.append(Message(role="assistant", tool_calls=[call]))
        body = json.dumps({"lines": [], "pad": "p" * chars})
        content = f'<tool_result id="tc_{n}" untrusted="true">\n{body}\n</tool_result>'
        messages.append(
            Message(role="tool", tool_call_id=f"c{n}", name="search_logs", content=content)
        )
    return messages


def test_scratchpad_notes_join_the_system_message() -> None:
    view = model_view(_conversation(1, 10), ["Rejected: restart_service did not help."], 12_000)

    assert view[0].content.startswith("sys\n\nHarness notes so far (trusted):\n- Rejected:")
    assert [m.role for m in view] == ["system", "user", "assistant", "tool"]


def test_under_the_limit_nothing_is_summarized() -> None:
    messages = _conversation(3, 100)

    assert model_view(messages, [], 12_000) == messages


def test_over_the_limit_superseded_results_point_to_the_newest() -> None:
    messages = _conversation(3, 20_000)  # ~60k characters, over a 12k-character history budget

    view = model_view(messages, [], 3_000)

    tools = [m for m in view if m.role == "tool"]
    first, second, newest = (unwrap_tool_result(m.content) for m in tools)
    assert first is not None and first[1]["superseded_by"] == "tc_3"
    assert second is not None and second[1]["superseded_by"] == "tc_3"
    assert newest is not None and "pad" in newest[1]  # the newest result is kept whole
    assert len(view) == len(messages)  # same turns, same order: only contents shrink
    assert messages[3].content != view[3].content  # the input was not changed in place


def test_different_queries_are_not_superseded() -> None:
    messages = _conversation(2, 20_000)
    other = make_tool_call("search_logs", {"service": "db", "level": "ERROR"}, "c2")
    messages[4] = Message(role="assistant", tool_calls=[other])

    view = model_view(messages, [], 3_000)

    assert view == messages  # nothing repeats, so nothing is superseded, even over the limit


# --- runbooks (T2.5) ----------------------------------------------------------------------------


def test_two_different_runbooks_are_not_superseded() -> None:
    messages = _conversation(2, 20_000)
    for index, (call_id, name) in ((2, ("c1", "slow-database")), (4, ("c2", "config-regression"))):
        call = make_tool_call("load_runbook", {"name": name}, call_id)
        messages[index] = Message(role="assistant", tool_calls=[call])

    assert model_view(messages, [], 3_000) == messages


def test_a_runbook_that_fits_is_shown_whole() -> None:
    book = RunbookText(name="slow-database", description="latency", body="# Slow\n1. check")

    assert shape(_record(book, "load_runbook"), 1500) == result_body(_record(book, "load_runbook"))


def test_a_long_runbook_keeps_its_first_lines_and_says_how_many_were_dropped() -> None:
    body = "\n".join(f"{n}. step number {n} of the checklist" for n in range(1, 101))
    book = RunbookText(name="slow-database", description="latency", body=body)

    shaped = shape(_record(book, "load_runbook"), 200)

    assert isinstance(shaped, dict) and shaped["shaped"] == "runbook"
    assert shaped["name"] == "slow-database" and shaped["description"] == "latency"
    kept = str(shaped["body"]).splitlines()
    assert kept == body.splitlines()[: len(kept)] and 0 < len(kept) < 100
    assert shaped["dropped_lines"] == 100 - len(kept)
    assert size(shaped) <= budget_chars(200)


@given(lines=st.integers(1, 200), max_tokens=st.integers(100, 1500))
@settings(max_examples=60, deadline=None)
def test_any_runbook_fits_any_budget(lines: int, max_tokens: int) -> None:
    body = "\n".join(f"- line {n}: " + "x" * (n % 60) for n in range(lines))
    book = RunbookText(name="config-regression", description="d" * 200, body=body[:4096])

    assert size(shape(_record(book, "load_runbook"), max_tokens)) <= budget_chars(max_tokens)


def test_a_long_memory_result_keeps_its_best_matches() -> None:
    record = IncidentRecord(
        id="inc_1",
        created_at="2026-10-01",
        alert_text="api error_rate above 5%",
        summary="bad_config_deploy in api; rollback_deploy cleared the alert (verified).",
        fault_type=FaultType.BAD_CONFIG_DEPLOY,
        culprit="api",
        fix_action=ActionName.ROLLBACK_DEPLOY,
        outcome=Outcome.RESOLVED,
        tags=["api", "bad_config_deploy", "rollback_deploy", "resolved"],
    )
    found = MemoryResult(
        matches=[IncidentMatch(record=record, score=0.9 - n / 10) for n in range(5)]
    )

    shaped = shape(_record(found, "search_memory"), 150)

    assert isinstance(shaped, dict) and shaped["shaped"] == "matches"
    kept = shaped["matches"]
    assert isinstance(kept, list) and 0 < len(kept) < 5 and shaped["dropped"] == 5 - len(kept)
    assert kept[0] == found.matches[0].model_dump(mode="json")
    assert size(shaped) <= budget_chars(150)
