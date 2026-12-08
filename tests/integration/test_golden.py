"""The golden set: fixed incidents with the expected answer written down, and a runner that fails.

The answers in `evals/golden.yaml` are written by hand. These tests check that they still match
the simulator's ground truth, that the offline scripted model passes them, and that a wrong
answer, a missing diagnosis or a model error fails the case.
"""

from pathlib import Path

import pytest

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.errors import ConfigError, LLMError
from responder.evals.golden import (
    DEFAULT_GOLDEN_PATH,
    ExpectedFix,
    GoldenCase,
    load_golden_set,
    run_golden_set,
    score,
)
from responder.incident import ModelInfo, run_incident
from responder.llm.client import LLMClient
from responder.llm.fake import FakeLLM
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.types import (
    ActionName,
    EscalationReport,
    FaultName,
    FaultType,
    Outcome,
    ProposedAction,
    RunResult,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
GOLDEN = load_golden_set(ROOT / DEFAULT_GOLDEN_PATH)


def _scripted() -> tuple[LLMClient, ModelInfo]:
    return scripted_llm(), SCRIPTED_MODEL


def _case(**changes: object) -> GoldenCase:
    case = GOLDEN.cases[0]  # bad_config_deploy-easy-s21: roll back d-f8b908
    return case.model_copy(update=changes)


def _scripted_result(case: GoldenCase, tmp_path: Path) -> RunResult:
    world, scenario = generate(case.seed, case.fault, case.difficulty)
    return run_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path
    ).result


def test_the_golden_set_has_at_least_10_distinct_cases_covering_every_fault() -> None:
    ids = [case.id for case in GOLDEN.cases]

    assert len(ids) >= 10
    assert len(set(ids)) == len(ids)
    assert {case.fault for case in GOLDEN.cases} == set(SUPPORTED_FAULTS)
    assert {case.difficulty for case in GOLDEN.cases} == {"easy", "medium"}
    assert all(case.note for case in GOLDEN.cases), "every case says what makes it hard or easy"


@pytest.mark.parametrize("case", GOLDEN.cases, ids=lambda c: c.id)
def test_each_written_answer_matches_the_simulator(case: GoldenCase) -> None:
    """Guards the hand-written answers against simulator drift."""
    truth = generate(case.seed, case.fault, case.difficulty)[1].ground_truth
    accepted = [fix for fix in (truth.primary_fix, *truth.acceptable_fixes) if fix is not None]

    assert case.category is truth.fault_type
    assert case.culprit_service == truth.culprit_service
    assert sorted(case.fixes, key=repr) == sorted(
        (ExpectedFix(action=fix.action, params=fix.params) for fix in accepted), key=repr
    )


def test_the_scripted_model_passes_every_case(tmp_path: Path) -> None:
    results = run_golden_set(GOLDEN, _scripted, AGENT, trace_dir=tmp_path)

    failed = {r.case.id: r.problems for r in results if not r.passed}
    assert not failed
    assert len(results) == len(GOLDEN.cases)
    assert len(list(tmp_path.glob("*.jsonl"))) == len(GOLDEN.cases)  # one trace per case


def test_an_outside_cause_passes_only_with_no_fix(tmp_path: Path) -> None:
    case = GoldenCase(
        seed=21,
        fault=FaultName.EXTERNAL_OUTAGE,
        difficulty="medium",
        category=FaultType.EXTERNAL_OUTAGE,
        culprit_service="payments-gateway",
        fixes=[],
        note="Nothing in the system to fix.",
    )
    right = _scripted_result(case, tmp_path)
    assert right.diagnosis is not None and right.diagnosis.proposed_fix is None

    assert score(case, right) == []
    restart = ProposedAction(
        action=ActionName.RESTART_SERVICE, params={"service": "api"}, rationale="try it"
    )
    guessed = right.diagnosis.model_copy(
        update={"category": FaultType.BAD_CONFIG_DEPLOY, "proposed_fix": restart}
    )
    wrong = right.model_copy(update={"diagnosis": guessed})
    assert score(case, wrong) == [
        "category: expected external_outage, got bad_config_deploy",
        "fix: expected none (the cause is outside the system), got restart_service service=api",
    ]


def test_a_right_answer_passes(tmp_path: Path) -> None:
    case = _case()

    assert score(case, _scripted_result(case, tmp_path)) == []


def test_a_wrong_category_fails(tmp_path: Path) -> None:
    case = _case(category=FaultType.MEMORY_LEAK)

    problems = score(case, _scripted_result(case, tmp_path))

    assert problems == ["category: expected memory_leak, got bad_config_deploy"]


def test_a_wrong_culprit_service_fails(tmp_path: Path) -> None:
    case = _case(culprit_service="db")

    problems = score(case, _scripted_result(case, tmp_path))

    assert problems == ["culprit service: expected db, got api"]


def test_a_fix_outside_the_accepted_list_fails(tmp_path: Path) -> None:
    case = _case(fixes=[ExpectedFix(action=ActionName.RESTART_SERVICE, params={"service": "api"})])

    problems = score(case, _scripted_result(case, tmp_path))

    assert len(problems) == 1
    assert problems[0].startswith("fix: rollback_deploy deploy_id=d-f8b908 is not accepted")


def test_a_run_with_no_diagnosis_fails(tmp_path: Path) -> None:
    case = _case()
    stopped = EscalationReport(reason="guardrail", tried=[], evidence=[], summary="stopped")
    result = _scripted_result(case, tmp_path).model_copy(
        update={"diagnosis": None, "outcome": Outcome.ESCALATED, "escalation": stopped}
    )

    assert score(case, result) == ["no diagnosis: escalated (guardrail)"]


def test_a_diagnosis_with_no_fix_fails(tmp_path: Path) -> None:
    case = _case()
    result = _scripted_result(case, tmp_path)
    assert result.diagnosis is not None
    unknown = result.diagnosis.model_copy(
        update={"category": FaultType.UNKNOWN, "proposed_fix": None}
    )

    problems = score(case, result.model_copy(update={"diagnosis": unknown}))

    assert problems == ["category: expected bad_config_deploy, got unknown", "fix: none proposed"]


def test_fix_params_compare_by_value_not_json_type() -> None:
    """A model may send 100 as "100" or 100.0; it is the same fix."""
    expected = ExpectedFix(
        action=ActionName.UPDATE_CONFIG,
        params={"service": "api", "key": "db.pool.max_connections", "value": 100},
    )
    sent = ProposedAction(
        action=ActionName.UPDATE_CONFIG,
        params={"service": "api", "key": "db.pool.max_connections", "value": "100"},
        rationale="restore the pool size",
    )

    assert expected.matches(sent)
    assert expected.matches(sent.model_copy(update={"params": {**sent.params, "value": 100.0}}))
    assert not expected.matches(sent.model_copy(update={"params": {**sent.params, "value": 10}}))


def test_a_model_error_stops_the_set_instead_of_failing_cases(tmp_path: Path) -> None:
    """A missing key or an outage is not a wrong answer, so it must not look like one."""
    models = iter([_scripted(), (FakeLLM([]), SCRIPTED_MODEL), _scripted()])
    seen: list[str] = []

    with pytest.raises(LLMError, match="exhausted"):
        run_golden_set(
            GOLDEN,
            lambda: next(models),
            AGENT,
            trace_dir=tmp_path,
            on_case=lambda r: seen.append(r.case.id),
        )

    assert seen == [GOLDEN.cases[0].id]  # the first case finished and was reported


def test_progress_is_reported_after_each_case(tmp_path: Path) -> None:
    two = GOLDEN.model_copy(update={"cases": GOLDEN.cases[:2]})
    seen: list[str] = []

    run_golden_set(
        two, _scripted, AGENT, trace_dir=tmp_path, on_case=lambda r: seen.append(r.case.id)
    )

    assert seen == [case.id for case in two.cases]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("version: 1\ncases: []\n", "at least 1"),
        ("version: 1\ncases:\n  - {seed: 1}\n", "fault"),
        ("[not, a, mapping]\n", "expected a mapping"),
        ("cases: [\n", "not valid YAML"),
    ],
)
def test_a_bad_golden_file_is_a_config_error(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text(text)

    with pytest.raises(ConfigError, match=message):
        load_golden_set(path)


def test_duplicate_cases_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    case = (
        "  - {seed: 1, fault: memory_leak, difficulty: easy, category: memory_leak,"
        " culprit_service: api, note: x,"
        " fixes: [{action: restart_service, params: {service: api}}]}\n"
    )
    path.write_text("version: 1\ncases:\n" + case + case)

    with pytest.raises(ConfigError, match="memory_leak-easy-s1 appears twice"):
        load_golden_set(path)
