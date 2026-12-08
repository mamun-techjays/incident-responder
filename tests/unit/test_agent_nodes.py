"""Agent nodes as plain functions `(state, deps) -> update`, tested without LangGraph (T1.5)."""

import ast
import json
from pathlib import Path

import pytest
from pydantic import JsonValue

from responder.agent.deps import AgentDeps, make_deps
from responder.agent.graph import (
    route_after_apply,
    route_after_approve,
    route_after_diagnose,
    route_after_investigate,
    route_after_propose,
    route_after_triage,
    route_after_verify,
)
from responder.agent.nodes.diagnose import diagnose
from responder.agent.nodes.escalate import escalate
from responder.agent.nodes.finalize import finalize
from responder.agent.nodes.investigate import DIAGNOSIS_RESERVE_CALLS, investigate
from responder.agent.nodes.triage import triage
from responder.agent.prompts import system_prompt
from responder.agent.state import AgentState, Stop, apply_update
from responder.config import BudgetConfig
from responder.errors import AgentError
from responder.harness.context import budget_chars
from responder.harness.guardrails import unwrap_tool_result
from responder.llm.client import ToolCall, make_tool_call
from responder.llm.fake import FakeLLM, Step, reply
from responder.sim.generator import generate
from responder.types import FaultName, FaultType, LogResult, Outcome, ToolFailure, VerifyResult

SEED = 7
SRC = Path(__file__).resolve().parents[2] / "src" / "responder"
BUDGET = BudgetConfig(
    max_tool_calls=4, max_llm_calls=6, max_tokens=10_000, max_fix_attempts=2, max_cost_usd=1.0
)


def _call(name: str, call_id: str, **args: JsonValue) -> ToolCall:
    return make_tool_call(name, args, call_id)


SCENARIO = generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")[1]
CULPRIT = SCENARIO.ground_truth.culprit_ref or ""
GET_CULPRIT = reply(tool_calls=[_call("get_deploy", "c1", deploy_id=CULPRIT)])


def _setup(script: list[Step], budget: BudgetConfig = BUDGET) -> AgentDeps:
    world, _ = generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")  # a fresh world per test
    return make_deps(FakeLLM(script), world, budget)


def _fake(deps: AgentDeps) -> FakeLLM:
    assert isinstance(deps.llm, FakeLLM)
    return deps.llm


def _started(deps: AgentDeps) -> AgentState:
    state = AgentState(alert=SCENARIO.alert)
    return apply_update(state, triage(state, deps))


def _investigated(
    script_after: list[Step], budget: BudgetConfig = BUDGET
) -> tuple[AgentDeps, AgentState]:
    """The state after one investigate step that ran get_deploy on the culprit as tc_1."""
    deps = _setup([GET_CULPRIT, *script_after], budget)
    state = _started(deps)
    return deps, apply_update(state, investigate(state, deps))


def _diagnosis_json(*evidence: tuple[str, str], category: str = "bad_config_deploy") -> str:
    fix = (
        None
        if category in ("unknown", "external_outage")
        else {
            "action": "rollback_deploy",
            "params": {"deploy_id": CULPRIT},
            "rationale": "undo it",
        }
    )
    return json.dumps(
        {
            "category": category,
            "culprit_service": "api",
            "summary": "A deploy broke api.",
            "evidence": [
                {"tool_call_id": tc, "ref": ref, "claim": "shows it"} for tc, ref in evidence
            ],
            "confidence": 0.8,
            "proposed_fix": fix,
        }
    )


GOOD = reply(_diagnosis_json(("tc_1", CULPRIT)))


# --- triage -----------------------------------------------------------------------------------


def test_triage_starts_the_conversation_without_calling_the_model() -> None:
    deps = _setup([])

    state = _started(deps)

    assert [m.role for m in state.messages] == ["system", "user"]
    assert state.messages[0].content == system_prompt(BUDGET)
    assert SCENARIO.alert.id in state.messages[1].content
    assert _fake(deps).requests == ()


# --- investigate ------------------------------------------------------------------------------


def test_investigate_runs_requested_tools_and_wraps_their_results() -> None:
    calls = [_call("read_config", "call_a", service="api"), _call("list_deploys", "call_b")]
    deps = _setup([reply(tool_calls=calls, tokens_in=100, tokens_out=10)])
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    assert [r.id for r in state.tool_records] == ["tc_1", "tc_2"]
    assistant, first, second = state.messages[-3:]
    assert assistant.role == "assistant" and assistant.tool_calls == calls
    assert (first.tool_call_id, first.name) == ("call_a", "read_config")
    assert first.content.startswith('<tool_result id="tc_1" untrusted="true">')
    assert second.content.startswith('<tool_result id="tc_2" untrusted="true">')
    assert not state.investigation_done and state.stop is None
    assert (state.usage.llm_calls, state.usage.tool_calls, state.usage.tokens_in) == (1, 2, 100)
    assert _fake(deps).requests[0].tools == list(deps.tools)


def test_investigate_is_done_when_the_model_stops_calling_tools() -> None:
    deps = _setup([reply("I have enough evidence.")])
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    assert state.investigation_done
    assert state.messages[-1].content == "I have enough evidence."


def test_bad_tool_calls_become_failures_the_model_can_read() -> None:
    garbled = ToolCall(id="c1", name="search_logs", raw_arguments="{not json", arguments=None)
    deps = _setup([reply(tool_calls=[garbled, _call("drop_tables", "c2")])])
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    codes = [r.result.code for r in state.tool_records if isinstance(r.result, ToolFailure)]
    assert codes == ["invalid_args", "unknown_tool"]
    assert state.stop is None and not state.investigation_done
    assert "JSON object" in state.messages[-2].content


def test_investigate_leaves_llm_calls_for_the_diagnosis() -> None:
    tight = BUDGET.model_copy(update={"max_llm_calls": DIAGNOSIS_RESERVE_CALLS})
    deps = _setup([GET_CULPRIT], tight)
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    assert state.investigation_done
    assert _fake(deps).requests == ()  # no call made: the remaining calls are the diagnosis's


def test_tool_budget_breach_stops_the_run_after_the_allowed_calls() -> None:
    one_tool = BUDGET.model_copy(update={"max_tool_calls": 1})
    calls = [_call("list_deploys", "c1"), _call("list_deploys", "c2")]
    deps = _setup([reply(tool_calls=calls)], one_tool)
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    assert state.stop is not None and state.stop.reason == "budget"
    assert "max_tool_calls" in state.stop.detail
    assert len(state.tool_records) == 1


def test_token_budget_breach_stops_before_any_tool_runs() -> None:
    deps = _setup([reply(tool_calls=[_call("list_deploys", "c1")], tokens_in=20_000)])
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    assert state.stop is not None and "max_tokens" in state.stop.detail
    assert state.tool_records == ()
    assert state.usage.tokens_in == 20_000  # spent tokens are still counted


# --- diagnose ---------------------------------------------------------------------------------


def test_diagnose_accepts_evidence_that_is_in_the_records() -> None:
    deps, state = _investigated([GOOD])

    state = apply_update(state, diagnose(state, deps))

    assert state.stop is None
    assert state.diagnosis is not None
    assert state.diagnosis.evidence[0].ref == CULPRIT
    assert _fake(deps).requests[-1].response_schema == "Diagnosis"
    assert state.messages[-1].role == "assistant"  # the accepted diagnosis stays in the history


def test_diagnose_retries_once_with_the_evidence_problems() -> None:
    deps, state = _investigated([reply(_diagnosis_json(("tc_99", "L1"))), GOOD])

    state = apply_update(state, diagnose(state, deps))

    assert state.diagnosis is not None and state.stop is None
    repair_request = _fake(deps).requests[-1].messages[-1].content
    assert "tc_99" in repair_request and "no tool call" in repair_request


def test_diagnose_gives_up_after_the_retry_with_a_guardrail_stop() -> None:
    bad = reply(_diagnosis_json(("tc_1", "d-000000")))
    deps, state = _investigated([bad, bad])

    state = apply_update(state, diagnose(state, deps))

    assert state.diagnosis is None
    assert state.stop is not None and state.stop.reason == "guardrail"
    assert "d-000000" in state.stop.detail


def test_diagnose_unparseable_output_stops_with_unknown_cause_and_is_charged() -> None:
    deps, state = _investigated([reply("not json")] * 3)

    state = apply_update(state, diagnose(state, deps))

    assert state.stop is not None and state.stop.reason == "unknown_cause"
    assert state.usage.llm_calls == 4  # 1 investigate + first try + 2 repairs


def test_an_unknown_category_keeps_the_diagnosis_and_stops() -> None:
    deps, state = _investigated([reply(_diagnosis_json(("tc_1", CULPRIT), category="unknown"))])

    state = apply_update(state, diagnose(state, deps))

    assert state.diagnosis is not None and state.diagnosis.category is FaultType.UNKNOWN
    assert state.stop is not None and state.stop.reason == "unknown_cause"


def test_an_external_cause_keeps_the_diagnosis_and_stops_with_external_cause() -> None:
    outside = reply(_diagnosis_json(("tc_1", CULPRIT), category="external_outage"))
    deps, state = _investigated([outside])

    state = apply_update(state, diagnose(state, deps))

    assert state.diagnosis is not None
    assert state.diagnosis.category is FaultType.EXTERNAL_OUTAGE
    assert state.diagnosis.proposed_fix is None
    assert state.stop is not None and state.stop.reason == "external_cause"
    assert state.stop.detail == state.diagnosis.summary


def test_diagnose_without_llm_headroom_is_a_budget_stop() -> None:
    deps, state = _investigated([GOOD])
    for _ in range(BUDGET.max_llm_calls - 1):  # use up every call left
        deps.budget.charge_llm(reply())

    state = apply_update(state, diagnose(state, deps))

    assert state.stop is not None and state.stop.reason == "budget"
    assert _fake(deps).remaining == 1  # the model was not called


def test_repairs_that_overrun_the_call_budget_are_a_budget_stop() -> None:
    three_calls = BUDGET.model_copy(update={"max_llm_calls": 3})
    deps, state = _investigated([reply("not json")] * 3, three_calls)

    state = apply_update(state, diagnose(state, deps))

    assert state.stop is not None and state.stop.reason == "budget"
    assert state.usage.llm_calls == 4  # the overrun is still counted


# --- escalate and finalize --------------------------------------------------------------------


def test_escalate_reports_why_it_stopped_and_what_was_tried() -> None:
    deps, state = _investigated([])
    state = state.model_copy(update={"stop": Stop(reason="budget", detail="max_tool_calls")})

    state = apply_update(state, escalate(state, deps))

    assert state.outcome is Outcome.ESCALATED
    assert state.escalation is not None
    assert state.escalation.reason == "budget"
    assert "max_tool_calls" in state.escalation.summary
    assert [t.split(" ")[:2] for t in state.escalation.tried] == [["tc_1", "get_deploy"]]
    assert state.escalation.evidence == []


def test_finalize_refuses_without_a_resolved_verify_result() -> None:
    deps, state = _investigated([GOOD])
    state = apply_update(state, diagnose(state, deps))

    with pytest.raises(AgentError, match="verify found resolved"):
        finalize(state, deps)  # a diagnosis alone never makes an incident resolved


def test_diagnose_retries_when_the_fix_does_not_fit_the_system() -> None:
    no_such_deploy = json.loads(_diagnosis_json(("tc_1", CULPRIT)))
    no_such_deploy["proposed_fix"]["params"] = {"deploy_id": "d-000000"}
    deps, state = _investigated([reply(json.dumps(no_such_deploy)), GOOD])

    state = apply_update(state, diagnose(state, deps))

    assert state.diagnosis is not None and state.stop is None
    repair_request = _fake(deps).requests[-1].messages[-1].content
    assert "proposed_fix: deploy_id is not a deploy in this system" in repair_request


def test_diagnose_stops_when_the_fix_still_does_not_fit_after_the_retry() -> None:
    no_such_deploy = json.loads(_diagnosis_json(("tc_1", CULPRIT)))
    no_such_deploy["proposed_fix"]["params"] = {"deploy_id": "d-000000"}
    deps, state = _investigated([reply(json.dumps(no_such_deploy))] * 2)

    state = apply_update(state, diagnose(state, deps))

    assert state.diagnosis is None
    assert state.stop is not None and state.stop.reason == "guardrail"
    assert "proposed_fix: deploy_id is not a deploy" in state.stop.detail


# --- routing and structure --------------------------------------------------------------------


def test_routing() -> None:
    state = AgentState(alert=SCENARIO.alert)
    stopped = state.model_copy(update={"stop": Stop(reason="budget", detail="x")})
    done = state.model_copy(update={"investigation_done": True})

    assert route_after_triage(state) == "investigate"
    assert route_after_triage(stopped) == "escalate"  # a secret found while triaging (T2.8)
    assert route_after_investigate(state) == "investigate"
    assert route_after_investigate(done) == "diagnose"
    assert route_after_investigate(stopped) == "escalate"
    assert route_after_diagnose(state) == "propose"
    assert route_after_diagnose(stopped) == "escalate"
    for route, onward in (
        (route_after_propose, "approve"),
        (route_after_approve, "apply"),
        (route_after_apply, "verify"),
    ):
        assert route(state) == onward
        assert route(stopped) == "escalate"
    resolved = VerifyResult(
        resolved=True, metric="api.error_rate", value_before=9, value_after=0.5, window_minutes=5
    )
    unresolved = resolved.model_copy(update={"resolved": False})
    assert route_after_verify(state.model_copy(update={"verification": resolved})) == "finalize"
    assert route_after_verify(state.model_copy(update={"verification": unresolved})) == (
        "investigate"
    )
    assert route_after_verify(state) == "investigate"  # no result is never success
    stopped_after = stopped.model_copy(update={"verification": unresolved})
    assert route_after_verify(stopped_after) == "escalate"


@pytest.mark.parametrize(
    "path",
    sorted((SRC / "agent").rglob("*.py")),
    ids=lambda p: str(p.relative_to(SRC)),
)
def test_only_the_graph_module_imports_langgraph(path: Path) -> None:
    if path.name == "graph.py":
        return
    tree = ast.parse(path.read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not any(name.split(".")[0] == "langgraph" for name in imported)


# --- the context manager in the loop (T2.4) ----------------------------------------------------


def test_a_large_tool_result_reaches_the_model_shaped_and_stays_whole_in_the_record() -> None:
    now = SCENARIO.alert.fired_at
    wide = reply(
        tool_calls=[
            _call("search_logs", "c1", service="api", start_min=now - 119, end_min=now, limit=200)
        ]
    )
    deps = _setup([wide])
    state = _started(deps)

    state = apply_update(state, investigate(state, deps))

    record = state.tool_records[0]
    assert isinstance(record.result, LogResult) and len(record.result.lines) == 200
    unwrapped = unwrap_tool_result(state.messages[-1].content)
    assert unwrapped is not None and unwrapped[1]["shaped"] == "logs"
    assert (
        len(state.messages[-1].content)
        <= budget_chars(deps.context.max_tokens_per_tool_result) + 80
    )


def test_scratchpad_notes_reach_the_model_in_the_system_message() -> None:
    deps = _setup([reply("done")])
    state = _started(deps).model_copy(update={"scratchpad": ("Rejected: a fix that failed.",)})

    investigate(state, deps)

    sent = _fake(deps).requests[-1].messages
    assert sent[0].role == "system" and sent[0].content.endswith("- Rejected: a fix that failed.")
    assert state.messages[0].content == system_prompt(BUDGET)  # the state itself is unchanged
