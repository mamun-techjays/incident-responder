"""Mechanical evidence check (T1.5, EVALS "evidence validity"): every cited tool call and ref must
exist in the run's tool records."""

import pytest

from responder.agent.evidence import describe_ref, evidence_problems, ref_in_record
from responder.types import (
    ConfigChange,
    ConfigView,
    Deploy,
    DeployDetail,
    DeployList,
    Diagnosis,
    Evidence,
    FaultType,
    LogLine,
    LogResult,
    MetricPoint,
    MetricSeries,
    ToolFailure,
    ToolOutput,
    ToolRecord,
)

DEPLOY = Deploy(id="d-1a2b3c", ts=250, service="api", version="1.8.1", summary="release")


def _record(n: int, tool: str, result: ToolOutput | ToolFailure, **args: str | int) -> ToolRecord:
    return ToolRecord(id=f"tc_{n}", tool=tool, args=dict(args), sim_min=260, result=result)


LOGS = _record(
    1,
    "search_logs",
    LogResult(
        lines=[LogLine(id="L42", ts=251, service="api", level="ERROR", message="x")],
        total_matches=1,
        truncated=False,
    ),
)
METRIC = _record(
    2,
    "get_metrics",
    MetricSeries(unit="%", points=[MetricPoint(t=t, v=1.0) for t in range(240, 261)]),
    service="api",
    metric="error_rate",
    start_min=240,
    end_min=260,
)
CONFIG = _record(
    3,
    "read_config",
    ConfigView(
        values={"db.pool.max_connections": 5, "db.password": "***redacted***"},
        redacted_keys=["db.password"],
        last_changed_by="d-1a2b3c",
    ),
    service="api",
)
DEPLOYS = _record(4, "list_deploys", DeployList(deploys=[DEPLOY]))
DETAIL = _record(
    5,
    "get_deploy",
    DeployDetail(
        deploy=DEPLOY,
        config_diff=[ConfigChange(key="db.pool.max_connections", old=100, new=5)],
    ),
    deploy_id="d-1a2b3c",
)
FAILED = _record(6, "get_deploy", ToolFailure(code="not_found", message="no deploy"))
RECORDS = [LOGS, METRIC, CONFIG, DEPLOYS, DETAIL, FAILED]


@pytest.mark.parametrize(
    ("record", "ref"),
    [
        (LOGS, "L42"),
        (METRIC, "api.error_rate"),
        (METRIC, "api.error_rate@250"),
        (METRIC, "api.error_rate@240-260"),
        (CONFIG, "db.pool.max_connections"),
        (CONFIG, "db.password"),
        (CONFIG, "d-1a2b3c"),  # last_changed_by
        (DEPLOYS, "d-1a2b3c"),
        (DETAIL, "d-1a2b3c"),
        (DETAIL, "db.pool.max_connections"),
    ],
)
def test_refs_found_in_their_record(record: ToolRecord, ref: str) -> None:
    assert ref_in_record(ref, record)


@pytest.mark.parametrize(
    ("record", "ref"),
    [
        (LOGS, "L43"),
        (LOGS, "l42"),
        (METRIC, "db.error_rate@250"),
        (METRIC, "api.cpu_pct@250"),
        (METRIC, "api.error_rate@230-250"),
        (METRIC, "api.error_rate@255-250"),
        (METRIC, "api.error_rate@261"),
        (METRIC, "error_rate"),
        (CONFIG, "db.pool.timeout_ms"),
        (DEPLOYS, "d-ffffff"),
        (DETAIL, "db.pool.timeout_ms"),
        (FAILED, "d-1a2b3c"),
    ],
)
def test_refs_not_in_their_record(record: ToolRecord, ref: str) -> None:
    assert not ref_in_record(ref, record)


def _diagnosis(*evidence: tuple[str, str]) -> Diagnosis:
    return Diagnosis(
        category=FaultType.UNKNOWN,  # the only category that needs no proposed fix
        culprit_service="api",
        summary="test diagnosis",
        evidence=[Evidence(tool_call_id=tc, ref=ref, claim="shows it") for tc, ref in evidence],
        confidence=0.5,
        proposed_fix=None,
    )


def test_valid_evidence_has_no_problems() -> None:
    diagnosis = _diagnosis(
        ("tc_1", "L42"), ("tc_5", "d-1a2b3c"), ("tc_2", "api.error_rate@250-255")
    )

    assert evidence_problems(diagnosis, RECORDS) == []


def test_each_kind_of_bad_evidence_is_reported() -> None:
    diagnosis = _diagnosis(
        ("tc_1", "L42"),
        ("tc_99", "L42"),
        ("tc_6", "d-1a2b3c"),
        ("tc_1", "L77"),
    )

    problems = evidence_problems(diagnosis, RECORDS)

    assert len(problems) == 3
    assert "tc_99" in problems[0] and "no tool call" in problems[0]
    assert "tc_6" in problems[1] and "failed" in problems[1]
    assert "L77" in problems[2] and "tc_1" in problems[2]


@pytest.mark.parametrize(
    ("record", "ref", "shown"),
    [
        (LOGS, "L42", "minute 251 api ERROR x"),
        (METRIC, "api.error_rate@250", "1 % at minute 250"),
        (METRIC, "api.error_rate@240-260", "1 to 1 %, max 1, minutes 240-260"),
        (CONFIG, "db.pool.max_connections", "db.pool.max_connections = 5"),
        (CONFIG, "d-1a2b3c", "config last changed by d-1a2b3c"),
        (DEPLOYS, "d-1a2b3c", "d-1a2b3c: api 1.8.1 at minute 250, release"),
        (DETAIL, "db.pool.max_connections", "db.pool.max_connections: 100 -> 5"),
        (LOGS, "L43", None),
        (FAILED, "d-1a2b3c", None),
    ],
)
def test_describe_ref_shows_what_a_citation_points_at(
    record: ToolRecord, ref: str, shown: str | None
) -> None:
    assert describe_ref(ref, record) == shown
