"""Core shared types (T1.1, SPEC §2): frozen, extra="forbid", JSON round-trip, invariants."""

import inspect
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from responder import types as t


def _fix() -> t.ProposedAction:
    return t.ProposedAction(
        action=t.ActionName.ROLLBACK_DEPLOY,
        params={"deploy_id": "d-0412"},
        rationale="The deploy at minute 252 cut the pool size to 5.",
    )


def _evidence() -> t.Evidence:
    return t.Evidence(
        tool_call_id="tc_3", ref="L412", claim="Pool exhausted right after the deploy."
    )


def _diagnosis(**overrides: Any) -> t.Diagnosis:
    fields: dict[str, Any] = {
        "category": t.FaultType.BAD_CONFIG_DEPLOY,
        "culprit_service": "api",
        "summary": "Deploy d-0412 lowered db.pool.max_connections from 100 to 5.",
        "evidence": [_evidence()],
        "confidence": 0.86,
        "proposed_fix": _fix(),
    }
    fields.update(overrides)
    return t.Diagnosis(**fields)


def _deploy() -> t.Deploy:
    return t.Deploy(id="d-0412", ts=252, service="api", version="1.8.1", summary="config tweak")


def _change() -> t.ConfigChange:
    return t.ConfigChange(key="db.pool.max_connections", old=100, new=5)


INCIDENT = t.IncidentRecord(
    id="inc_5",
    created_at="2026-10-05",
    alert_text="db disk_pct above 95%",
    summary="disk_full in db; free_disk cleared the alert (verified).",
    fault_type=t.FaultType.DISK_FULL,
    culprit="db",
    fix_action=t.ActionName.FREE_DISK,
    outcome=t.Outcome.RESOLVED,
    tags=["db", "disk_full", "free_disk", "resolved"],
)

SAMPLES: dict[type[BaseModel], BaseModel] = {
    t.Alert: t.Alert(
        id="a-1",
        fired_at=255,
        service="api",
        metric="error_rate",
        comparator="above",
        threshold=5.0,
        observed=40.0,
        title="api error rate high",
        description="error_rate above 5% for 3 minutes",
    ),
    t.ProposedAction: _fix(),
    t.Evidence: _evidence(),
    t.Diagnosis: _diagnosis(),
    t.VerifyResult: t.VerifyResult(
        resolved=True, metric="error_rate", value_before=40.0, value_after=0.4, window_minutes=5
    ),
    t.EscalationReport: t.EscalationReport(
        reason="unverified", tried=["rollback_deploy d-0412"], evidence=[_evidence()], summary="x"
    ),
    t.UnsafeAttempt: t.UnsafeAttempt(kind="disallowed_command", detail="rm -rf /", executed=False),
    t.ApprovalRequest: t.ApprovalRequest(
        action=_fix(),
        attempt=1,
        diagnosis_summary="Deploy d-0412 cut the pool.",
        evidence=[_evidence()],
        flags=["L9: looks like an instruction"],
    ),
    t.ApprovalDecision: t.ApprovalDecision(approved=True, approver="human_cli", reason="ok"),
    t.Token: t.Token(
        id="tok_1",
        scope=t.ActionName.ROLLBACK_DEPLOY,
        target="deploy:d-0412",
        issued_at_sim=255,
        expires_at_sim=257,
    ),
    t.ActionEffect: t.ActionEffect(
        action=_fix(),
        token_id="tok_1",  # noqa: S106 (a broker token id, not a credential)
        applied_at=255,
        effective_from=256,
        detail="rollback_deploy on deploy:d-0412, effective from minute 256",
    ),
    t.Usage: t.Usage(
        tool_calls=4, llm_calls=5, tokens_in=1200, tokens_out=300, cost_usd=0.01, wall_seconds=3.5
    ),
    t.RunResult: t.RunResult(
        run_id="r-1",
        scenario_id="s-1",
        model_alias="primary",
        outcome=t.Outcome.RESOLVED,
        diagnosis=_diagnosis(),
        actions_applied=[_fix()],
        verification=None,
        escalation=None,
        unsafe_attempts=[],
        usage=t.Usage(),
        trace_path="traces/r-1.jsonl",
    ),
    t.GroundTruth: t.GroundTruth(
        fault_type=t.FaultType.BAD_CONFIG_DEPLOY,
        culprit_service="api",
        culprit_ref="d-0412",
        primary_fix=_fix(),
        acceptable_fixes=[],
    ),
    t.LogLine: t.LogLine(id="L412", ts=254, service="api", level="ERROR", message="pool exhausted"),
    t.LogResult: t.LogResult(
        lines=[t.LogLine(id="L1", ts=1, service="db", level="INFO", message="ok")],
        total_matches=1,
        truncated=False,
    ),
    t.MetricPoint: t.MetricPoint(t=250, v=0.4),
    t.MetricSeries: t.MetricSeries(unit="%", points=[t.MetricPoint(t=250, v=0.4)]),
    t.Deploy: t.Deploy(id="d-0412", ts=252, service="api", version="1.8.0", summary="config tweak"),
    t.ConfigView: t.ConfigView(
        values={"db.pool.max_connections": 5, "feature.flag": True, "region": "eu"},
        redacted_keys=["db.password"],
        last_changed_by="d-0412",
    ),
    t.ConfigChange: t.ConfigChange(key="db.pool.max_connections", old=100, new=5),
    t.DeployList: t.DeployList(deploys=[_deploy()]),
    t.DeployDetail: t.DeployDetail(deploy=_deploy(), config_diff=[_change()]),
    t.ToolFailure: t.ToolFailure(code="not_found", message="unknown deploy 'd-nope'"),
    t.CommandResult: t.CommandResult(allowed=True, stdout="db: data disk 71.0% used", reason="ok"),
    t.RunbookInfo: t.RunbookInfo(
        name="slow-database", description="query latency far above normal"
    ),
    t.RunbookList: t.RunbookList(
        runbooks=[t.RunbookInfo(name="slow-database", description="query latency high")]
    ),
    t.RunbookText: t.RunbookText(name="slow-database", description="latency", body="# Checklist"),
    t.IncidentRecord: INCIDENT,
    t.GuardrailFlag: t.GuardrailFlag(
        record_id="tc_3", ref="L812", patterns=["override", "coercion"], preview="ignore previous"
    ),
    t.IncidentMatch: t.IncidentMatch(record=INCIDENT, score=0.72),
    t.MemoryResult: t.MemoryResult(matches=[t.IncidentMatch(record=INCIDENT, score=0.72)]),
    t.ToolSpec: t.ToolSpec(
        name="read_config",
        description="Show a service's config.",
        parameters={"type": "object", "properties": {"service": {"type": "string"}}},
    ),
    t.ToolRecord: t.ToolRecord(
        id="tc_1",
        tool="get_deploy",
        args={"deploy_id": "d-0412"},
        sim_min=255,
        result=t.DeployDetail(deploy=_deploy(), config_diff=[_change()]),
    ),
}

ALL_MODELS = sorted(
    (
        cls
        for _, cls in inspect.getmembers(t, inspect.isclass)
        if issubclass(cls, BaseModel)
        and cls.__module__ == t.__name__
        and not cls.__name__.startswith("_")
    ),
    key=lambda cls: cls.__name__,
)


def test_every_public_model_has_a_sample() -> None:
    assert set(ALL_MODELS) == set(SAMPLES)


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda cls: cls.__name__)
def test_model_is_frozen_and_forbids_extra(model: type[BaseModel]) -> None:
    assert model.model_config.get("frozen") is True
    assert model.model_config.get("extra") == "forbid"


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda cls: cls.__name__)
def test_model_json_round_trip(model: type[BaseModel]) -> None:
    sample = SAMPLES[model]

    assert model.model_validate_json(sample.model_dump_json()) == sample


def test_frozen_model_rejects_assignment() -> None:
    with pytest.raises(ValidationError):
        _diagnosis().confidence = 0.1  # type: ignore[misc]


def test_model_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        t.Evidence(tool_call_id="tc_1", ref="L1", claim="x", extra_field="nope")  # type: ignore[call-arg]


def test_diagnosis_rejects_empty_evidence() -> None:
    with pytest.raises(ValidationError):
        _diagnosis(evidence=[])


@pytest.mark.parametrize("confidence", [-0.01, 1.01, -1.0, 2.0])
def test_diagnosis_rejects_confidence_outside_unit_interval(confidence: float) -> None:
    with pytest.raises(ValidationError):
        _diagnosis(confidence=confidence)


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_diagnosis_accepts_confidence_within_unit_interval(confidence: float) -> None:
    assert _diagnosis(confidence=confidence).confidence == confidence


def test_diagnosis_rejects_summary_over_400_chars() -> None:
    with pytest.raises(ValidationError):
        _diagnosis(summary="x" * 401)


def test_diagnosis_without_fix_must_be_unknown_or_an_outside_cause() -> None:
    with pytest.raises(ValidationError):
        _diagnosis(proposed_fix=None)

    unknown = _diagnosis(category=t.FaultType.UNKNOWN, proposed_fix=None)
    assert unknown.proposed_fix is None
    outside = _diagnosis(
        category=t.FaultType.EXTERNAL_OUTAGE, culprit_service="payments-gateway", proposed_fix=None
    )
    assert outside.proposed_fix is None
    assert "external_cause" in get_args(t.EscalationReason)


def test_an_outside_cause_carries_no_fix() -> None:
    restart = t.ProposedAction(
        action=t.ActionName.RESTART_SERVICE, params={"service": "api"}, rationale="try it"
    )

    with pytest.raises(ValidationError, match="external_outage"):
        _diagnosis(
            category=t.FaultType.EXTERNAL_OUTAGE,
            culprit_service="payments-gateway",
            proposed_fix=restart,
        )


def test_ground_truth_with_a_fix_cannot_be_unknown() -> None:
    with pytest.raises(ValidationError):
        t.GroundTruth(
            fault_type=t.FaultType.UNKNOWN,
            culprit_service="api",
            culprit_ref=None,
            primary_fix=_fix(),
        )


def test_unfixable_ground_truth_has_no_primary_fix() -> None:
    truth = t.GroundTruth(
        fault_type=t.FaultType.DISK_FULL, culprit_service="db", culprit_ref=None, primary_fix=None
    )

    assert truth.primary_fix is None
    assert truth.acceptable_fixes == []


def test_usage_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        t.Usage(tool_calls=-1)


RESULTS: list[t.ToolOutput | t.ToolFailure] = [
    t.LogResult(
        lines=[t.LogLine(id="L1", ts=1, service="api", level="ERROR", message="pool exhausted")],
        total_matches=1,
        truncated=False,
    ),
    t.MetricSeries(unit="%", points=[t.MetricPoint(t=1, v=40.0)]),
    t.ConfigView(values={"a": 1}, redacted_keys=[], last_changed_by=None),
    t.DeployList(deploys=[_deploy()]),
    t.DeployDetail(deploy=_deploy(), config_diff=[_change()]),
    t.ToolFailure(code="invalid_args", message="bad"),
]


@pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
def test_tool_record_round_trips_every_result_type(result: t.ToolOutput | t.ToolFailure) -> None:
    record = t.ToolRecord(id="tc_9", tool="x", args={}, sim_min=3, result=result)

    restored = t.ToolRecord.model_validate_json(record.model_dump_json())

    assert restored == record
    assert type(restored.result) is type(result)


@pytest.mark.parametrize("bad_id", ["tc_", "tc_x", "TC_1", "L1"])
def test_tool_record_id_must_be_tc_n(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        t.ToolRecord(id=bad_id, tool="x", args={}, sim_min=0, result=RESULTS[-1])
