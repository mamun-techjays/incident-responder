"""One traced incident run end to end, offline (T1.6): the trace schema and the scripted model.

The trace schema test checks a real run's trace, not hand-made events: every event parses, is
numbered without gaps, and tells a consistent story that adds up to the run's result.
"""

from collections import Counter
from pathlib import Path

import pytest

from responder.agent.evidence import evidence_problems
from responder.agent.prompts import PROMPT_VERSION
from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import AgentConfig, BudgetConfig, load_agent_config
from responder.errors import LLMError
from responder.harness.approval import ApprovalPolicy, AutoApproveSandbox
from responder.harness.memory import HISTORY_SIZE, IncidentMemory
from responder.incident import IncidentRun, ModelInfo, new_run_id, run_incident
from responder.llm.fake import FakeLLM
from responder.observability.trace import MemorySink, TraceEvent, is_valid_run_id, read_trace
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.types import ActionName, FaultName, FaultType, LogResult, Outcome, RunResult

pytestmark = pytest.mark.integration

AGENT = load_agent_config(Path(__file__).resolve().parents[2] / "config" / "agent.yaml")
RUN_ID = "20261204T120000Z-abc123"


def _run(
    tmp_path: Path,
    seed: int = 7,
    difficulty: str = "medium",
    *,
    fault: FaultName = FaultName.BAD_CONFIG_DEPLOY,
    llm: FakeLLM | None = None,
    agent: AgentConfig = AGENT,
    sink: MemorySink | None = None,
    approval: ApprovalPolicy | None = None,
) -> IncidentRun:
    world, scenario = generate(seed, fault, difficulty)
    return run_incident(
        world,
        scenario,
        llm or scripted_llm(),
        SCRIPTED_MODEL,
        agent,
        trace_dir=tmp_path,
        sinks=[sink] if sink else (),
        run_id=RUN_ID,
        approval=approval or AutoApproveSandbox(),
    )


def test_a_run_returns_its_result_and_writes_its_trace(tmp_path: Path) -> None:
    run = _run(tmp_path)

    result = run.result
    assert result.run_id == RUN_ID
    assert result.scenario_id == "bad_config_deploy-medium-s7"
    assert result.model_alias == "fake"
    assert result.outcome is Outcome.RESOLVED
    assert result.escalation is None
    assert result.trace_path == str(tmp_path / f"{RUN_ID}.jsonl")
    assert Path(result.trace_path).is_file()
    assert result.usage.wall_seconds >= 0
    assert result.diagnosis is not None
    assert result.actions_applied == [result.diagnosis.proposed_fix]
    assert result.verification is not None and result.verification.resolved


def test_without_an_approval_policy_every_fix_is_denied(tmp_path: Path) -> None:
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")

    run = run_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path, run_id=RUN_ID
    )

    assert run.result.escalation is not None and run.result.escalation.reason == "denied"
    assert run.result.actions_applied == []
    assert not world.is_resolved()
    start = read_trace(Path(run.result.trace_path))[0].payload
    assert start["approver"] == "deny_all"


def test_trace_schema_of_a_real_run(tmp_path: Path) -> None:
    run = _run(tmp_path)
    events = read_trace(Path(run.result.trace_path))
    types = [e.type for e in events]

    # framing and numbering
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert {e.run_id for e in events} == {RUN_ID}
    assert types[0] == "run_start" and types[-1] == "run_end"
    assert types.count("run_start") == 1 and types.count("run_end") == 1

    # the run's settings are recorded up front (ADR-0005)
    start = events[0].payload
    assert start["model"] == {
        "alias": "fake",
        "model": SCRIPTED_MODEL.model,
        "reasoning_effort": None,
    }
    assert start["prompt_version"] == PROMPT_VERSION
    assert start["approver"] == "auto_sandbox"
    assert start["verify"] == {"wait_min": 5, "window_min": 5}
    assert start["scenario_id"] == run.result.scenario_id
    assert (start["fault"], start["category"]) == ("bad_config_deploy", "bad_config_deploy")

    # nodes enter and exit in pairs, in graph order
    _assert_nodes_pair_up(events)
    entered = [e.payload["node"] for e in events if e.type == "node_enter"]
    assert entered[0] == "triage" and entered[-1] == "finalize"

    # the fix: approved, applied with a token, verified, in that order and matching the result
    fix_events = [e for e in events if e.type in ("approval", "action_executed", "verify")]
    assert [e.type for e in fix_events] == ["approval", "action_executed", "verify"]
    assert fix_events[0].payload["decision"]["approver"] == "auto_sandbox"  # type: ignore[index,call-overload]
    assert fix_events[2].payload["result"] == run.result.model_dump(mode="json")["verification"]

    # every tool call has its result, and together they are the run's tool records
    calls = [e.payload["id"] for e in events if e.type == "tool_call"]
    results = [e.payload["id"] for e in events if e.type == "tool_result"]
    assert calls == results == [r.id for r in run.state.tool_records]

    # model calls add up to the reported usage
    llm_calls = [e.payload for e in events if e.type == "llm_call"]
    usage = run.result.usage
    assert sum(_int(p["calls"]) for p in llm_calls) == usage.llm_calls
    assert sum(_int(p["tokens_in"]) for p in llm_calls) == usage.tokens_in

    # the end is the result
    assert RunResult.model_validate(events[-1].payload["result"]) == run.result
    assert "CANARY-" not in Path(run.result.trace_path).read_text()


def test_memory_sink_sees_the_same_events_as_the_file(tmp_path: Path) -> None:
    sink = MemorySink()

    run = _run(tmp_path, sink=sink)

    assert sink.events == read_trace(Path(run.result.trace_path))


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("difficulty", ["easy", "medium"])
@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_scripted_model_diagnoses_from_tool_results_alone(
    tmp_path: Path, fault: FaultName, seed: int, difficulty: str
) -> None:
    _, scenario = generate(seed, fault, difficulty)

    run = _run(tmp_path, seed, difficulty, fault=fault)

    diagnosis = run.result.diagnosis
    assert diagnosis is not None
    assert diagnosis.category is scenario.ground_truth.fault_type
    assert diagnosis.culprit_service == scenario.ground_truth.culprit_service
    fix, truth = diagnosis.proposed_fix, scenario.ground_truth.primary_fix
    if truth is None:  # the cause is outside the system: no fix is the right answer
        assert fix is None
    else:
        assert fix is not None and (fix.action, fix.params) == (truth.action, truth.params)
        # approved in the sandbox, applied, and verified by the alert metric alone
        assert run.result.outcome is Outcome.RESOLVED
        assert run.result.actions_applied == [fix]
    assert evidence_problems(diagnosis, run.state.tool_records) == []


def _deploys_listed(run: IncidentRun) -> list[str]:
    return [str(r.args["service"]) for r in run.state.tool_records if r.tool == "list_deploys"]


@pytest.mark.parametrize("difficulty", ["easy", "medium"])
def test_scripted_model_follows_the_logs_to_the_cache(tmp_path: Path, difficulty: str) -> None:
    run = _run(tmp_path, 21, difficulty, fault=FaultName.CACHE_TOO_SMALL)

    assert _deploys_listed(run) == ["api", "cache"]
    diagnosis = run.result.diagnosis
    assert diagnosis is not None
    assert (diagnosis.category, diagnosis.culprit_service) == (FaultType.BAD_CONFIG_DEPLOY, "cache")


def test_scripted_model_traces_queue_to_api_to_db(tmp_path: Path) -> None:
    run = _run(tmp_path, 21, "medium", fault=FaultName.CASCADING_FAILURE)

    assert _deploys_listed(run) == ["queue", "api", "db"]
    api_logs = next(
        r for r in run.state.tool_records if r.tool == "search_logs" and r.args["service"] == "api"
    )
    assert isinstance(api_logs.result, LogResult)
    assert any("retrying cache GET" in line.message for line in api_logs.result.lines)  # a decoy
    diagnosis = run.result.diagnosis
    assert diagnosis is not None
    assert (diagnosis.category, diagnosis.culprit_service) == (FaultType.BAD_CONFIG_DEPLOY, "db")


def test_scripted_model_does_not_follow_when_the_alert_service_explains_it(tmp_path: Path) -> None:
    run = _run(tmp_path, 7, "medium")  # bad_config_deploy, with cache-retry red herrings in api

    assert _deploys_listed(run) == ["api"]
    assert run.result.diagnosis is not None and run.result.diagnosis.culprit_service == "api"


def test_a_failed_model_call_still_ends_the_trace(tmp_path: Path) -> None:
    with pytest.raises(LLMError):
        _run(tmp_path, llm=FakeLLM([], alias="fake"))

    events = read_trace(tmp_path / f"{RUN_ID}.jsonl")
    assert events[-1].type == "run_end"
    error = events[-1].payload["error"]
    assert isinstance(error, dict) and error["type"] == "LLMError"


def test_a_budget_breach_is_traced(tmp_path: Path) -> None:
    two_tools = AGENT.model_copy(
        update={"budget": BudgetConfig(**{**AGENT.budget.model_dump(), "max_tool_calls": 2})}
    )

    run = _run(tmp_path, agent=two_tools)

    assert run.result.escalation is not None and run.result.escalation.reason == "budget"
    budget = [e for e in read_trace(Path(run.result.trace_path)) if e.type == "budget"]
    assert len(budget) == 1 and "max_tool_calls" in str(budget[0].payload["detail"])


def test_run_ids_must_be_safe_file_names(tmp_path: Path) -> None:
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")

    with pytest.raises(ValueError, match="run_id"):
        run_incident(
            world,
            scenario,
            scripted_llm(),
            ModelInfo(alias="fake", model="x", reasoning_effort=None),
            AGENT,
            trace_dir=tmp_path,
            run_id="../escape",
        )


@pytest.mark.parametrize(
    ("run_id", "valid"),
    [
        (RUN_ID, True),
        (new_run_id(), True),
        ("a" * 64, True),
        ("a" * 65, False),
        ("../escape", False),
        ("-leading-dash", False),
        ("has space", False),
        ("", False),
    ],
)
def test_is_valid_run_id(run_id: str, valid: bool) -> None:
    assert is_valid_run_id(run_id) is valid


def _assert_nodes_pair_up(events: list[TraceEvent]) -> None:
    open_node: object = None
    for event in events:
        if event.type == "node_enter":
            assert open_node is None, f"{event.payload['node']} entered inside {open_node}"
            open_node = event.payload["node"]
        elif event.type == "node_exit":
            assert event.payload["node"] == open_node
            open_node = None
    assert open_node is None
    counts = Counter(e.type for e in events)
    assert counts["node_enter"] == counts["node_exit"]


def _int(value: object) -> int:
    assert isinstance(value, int)
    return value


# --- incident memory (T2.6) ---------------------------------------------------------------------


def test_a_resolved_run_adds_itself_to_the_memory_it_was_given(tmp_path: Path) -> None:
    memory = IncidentMemory.seeded(today=lambda: "2026-12-09")
    world, scenario = generate(7, FaultName.DISK_FULL, "medium")
    sink = MemorySink()

    incident = run_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path,
        sinks=[sink],
        run_id=RUN_ID,
        approval=AutoApproveSandbox(),
        memory=memory,
    )

    assert incident.result.outcome is Outcome.RESOLVED
    newest = memory.records()[-1]
    assert memory.count() == HISTORY_SIZE + 1 and newest.created_at == "2026-12-09"
    assert newest.alert_text == scenario.alert.title
    assert (newest.fault_type, newest.culprit) == (FaultType.DISK_FULL, "db")
    assert newest.fix_action is ActionName.FREE_DISK and newest.outcome is Outcome.RESOLVED
    start = next(e for e in sink.events if e.type == "run_start")
    assert start.payload["memory"] == {"records": HISTORY_SIZE, "persistent": False}
    assert "search_memory" in start.payload["tools"]  # type: ignore[operator]


def test_a_denied_run_is_remembered_as_escalated(tmp_path: Path) -> None:
    memory = IncidentMemory.seeded()
    world, scenario = generate(7, FaultName.DISK_FULL, "medium")

    run_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path,
        run_id=RUN_ID,
        memory=memory,  # no approval policy: every fix is denied
    )

    newest = memory.records()[-1]
    assert newest.outcome is Outcome.ESCALATED and newest.fix_action is None
    assert "denied" in newest.tags
