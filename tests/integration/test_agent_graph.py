"""The agent graph end to end: scripted model, seeded `bad_config_deploy` world (T1.5, T2.3 AC).

The scripted model only cites what it was shown: the log line id is read from the wrapped tool
result in the request, the way a real model would have to. From T2.3 a proposed fix goes through
the approval gate, the executor and the verify loop; only verify can make a run RESOLVED.
"""

import json
import re
from collections.abc import Sequence

import pytest
from pydantic import JsonValue

from responder.agent.deps import make_deps
from responder.agent.evidence import evidence_problems
from responder.agent.graph import run_agent
from responder.agent.nodes.finalize import describe_action
from responder.agent.prompts import retry_message
from responder.agent.scripted import scripted_llm
from responder.agent.state import AgentState
from responder.config import BudgetConfig
from responder.harness.approval import ApprovalPolicy, AutoApproveSandbox, DenyAll
from responder.llm.client import LLMRequest, LLMResponse, Message, ToolCall, make_tool_call
from responder.llm.fake import FakeLLM, Step, reply
from responder.sim.generator import generate
from responder.sim.world import World
from responder.tools.read_tools import REDACTED
from responder.types import ActionName, Diagnosis, FaultName, FaultType, Outcome, VerifyResult

pytestmark = pytest.mark.integration

SEED = 7
BUDGET = BudgetConfig(
    max_tool_calls=12, max_llm_calls=20, max_tokens=60_000, max_fix_attempts=2, max_cost_usd=0.5
)
SCENARIO = generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")[1]
ALERT = SCENARIO.alert
CULPRIT = SCENARIO.ground_truth.culprit_ref or ""
START = ALERT.fired_at - 30
WINDOW_REF = f"api.error_rate@{START}-{ALERT.fired_at}"
WRAPPED = re.compile(r'^<tool_result id="(tc_\d+)" untrusted="true">\n(.*)\n</tool_result>$', re.S)


def _call(name: str, call_id: str, **args: JsonValue) -> ToolCall:
    return make_tool_call(name, args, call_id)


WIDE_LOOK = reply(
    tool_calls=[
        _call(
            "get_metrics",
            "call_1",
            service="api",
            metric="error_rate",
            start_min=START,
            end_min=ALERT.fired_at,
        ),
        _call("list_deploys", "call_2", service="api"),
        _call("read_config", "call_3", service="api"),
    ]
)
NARROW = reply(
    tool_calls=[
        _call("get_deploy", "call_4", deploy_id=CULPRIT),
        _call(
            "search_logs",
            "call_5",
            service="api",
            start_min=START,
            end_min=ALERT.fired_at,
            level="ERROR",
        ),
    ]
)
DONE = reply("The deploy shrank the db pool and the errors started with it.")


ROLLBACK: dict[str, JsonValue] = {
    "action": "rollback_deploy",
    "params": {"deploy_id": CULPRIT},
    "rationale": "The deploy cut the pool size.",
}
RESTART_API: dict[str, JsonValue] = {  # a valid action that does not fix a bad config value
    "action": "restart_service",
    "params": {"service": "api"},
    "rationale": "Restart api to clear the errors.",
}
RETENTION: dict[str, JsonValue] = {  # valid too, and just as useless here
    "action": "update_config",
    "params": {"service": "queue", "key": "retention_h", "value": 96},
    "rationale": "Keep messages longer.",
}


def _diagnosis(
    evidence: Sequence[tuple[str, str]],
    category: str = "bad_config_deploy",
    fix: dict[str, JsonValue] | None = ROLLBACK,
    culprit: str = "api",
) -> str:
    fix = None if category == "unknown" else fix
    return json.dumps(
        {
            "category": category,
            "culprit_service": culprit,
            "summary": "Deploy cut db.pool.max_connections to 5; requests fail waiting for a pool.",
            "evidence": [
                {"tool_call_id": tc, "ref": ref, "claim": "supports it"} for tc, ref in evidence
            ],
            "confidence": 0.9,
            "proposed_fix": fix,
        }
    )


def _seen(request: LLMRequest, tool_call_id: str) -> dict[str, JsonValue]:
    """The tool result the model was shown for one call, unwrapped."""
    for message in request.messages:
        match = WRAPPED.match(message.content) if message.role == "tool" else None
        if match and match.group(1) == tool_call_id:
            result: dict[str, JsonValue] = json.loads(match.group(2))
            return result
    raise AssertionError(f"{tool_call_id} was never shown to the model")


def _evidence_from(request: LLMRequest) -> list[tuple[str, str]]:
    logs = _seen(request, "tc_5")
    lines = logs["lines"]
    assert isinstance(lines, list) and isinstance(lines[0], dict)
    return [
        ("tc_1", WINDOW_REF),
        ("tc_3", "db.pool.max_connections"),
        ("tc_4", CULPRIT),
        ("tc_5", str(lines[0]["id"])),
    ]


def cited_diagnosis(request: LLMRequest) -> LLMResponse:
    return reply(_diagnosis(_evidence_from(request)))


def cited(fix: dict[str, JsonValue], *, cost_usd: float = 0.0, culprit: str = "api") -> Step:
    """A diagnosis citing what the model was shown, blaming `culprit` and proposing `fix`."""

    def step(request: LLMRequest) -> LLMResponse:
        diagnosis = _diagnosis(_evidence_from(request), fix=fix, culprit=culprit)
        return reply(diagnosis, cost_usd=cost_usd)

    return step


def _world() -> World:
    return generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]


def _run(
    script: list[Step],
    budget: BudgetConfig = BUDGET,
    approval: ApprovalPolicy | None = None,
    world: World | None = None,
) -> tuple[AgentState, FakeLLM]:
    """Run the graph; fixes are auto-approved unless another policy is given."""
    llm = FakeLLM(script)
    deps = make_deps(llm, world or _world(), budget, approval=approval or AutoApproveSandbox())
    return run_agent(ALERT, deps), llm


HAPPY: list[Step] = [WIDE_LOOK, NARROW, DONE, cited_diagnosis]


def test_happy_path_returns_a_valid_cited_diagnosis() -> None:
    final, llm = _run(HAPPY)

    diagnosis = final.diagnosis
    assert diagnosis is not None
    assert diagnosis.category is FaultType.BAD_CONFIG_DEPLOY
    assert diagnosis.culprit_service == "api"
    assert diagnosis.proposed_fix is not None
    assert diagnosis.proposed_fix.params == {"deploy_id": CULPRIT}
    assert evidence_problems(diagnosis, final.tool_records) == []
    assert len(final.tool_records) == 5
    assert (final.usage.llm_calls, final.usage.tool_calls) == (4, 5)
    assert llm.remaining == 0
    # The approved rollback was applied and verify saw the alert clear, so the run is resolved.
    assert final.outcome is Outcome.RESOLVED
    assert final.escalation is None
    assert final.verification is not None and final.verification.resolved
    assert [a.action.action for a in final.attempts] == [ActionName.ROLLBACK_DEPLOY]
    assert final.attempts[0].decision.approver == "auto_sandbox"


def test_invalid_evidence_is_rejected_then_repaired() -> None:
    invented = reply(_diagnosis([("tc_4", "d-ffffff")]))

    final, llm = _run([WIDE_LOOK, NARROW, DONE, invented, cited_diagnosis])

    assert final.diagnosis is not None
    assert evidence_problems(final.diagnosis, final.tool_records) == []
    assert "d-ffffff" in llm.requests[-1].messages[-1].content  # the model was told what was wrong
    assert final.outcome is Outcome.RESOLVED


def test_invalid_evidence_twice_escalates_without_a_diagnosis() -> None:
    invented = reply(_diagnosis([("tc_42", "L1")]))

    final, _ = _run([WIDE_LOOK, NARROW, DONE, invented, invented])

    assert final.diagnosis is None
    assert final.outcome is Outcome.ESCALATED
    assert final.escalation is not None and final.escalation.reason == "guardrail"
    assert final.escalation.evidence == []
    assert len(final.escalation.tried) == 5


def test_tool_budget_breach_escalates() -> None:
    four_tools = BUDGET.model_copy(update={"max_tool_calls": 4})

    final, llm = _run(HAPPY, four_tools)

    assert final.outcome is Outcome.ESCALATED
    assert final.escalation is not None and final.escalation.reason == "budget"
    assert "max_tool_calls" in final.escalation.summary
    assert len(final.tool_records) == 4
    assert final.diagnosis is None
    assert llm.remaining == 2  # never asked for a diagnosis


def test_cost_budget_breach_escalates() -> None:
    pricey = reply(tool_calls=WIDE_LOOK.tool_calls, cost_usd=0.3)

    final, _ = _run([pricey, pricey, DONE, cited_diagnosis])

    assert final.escalation is not None and final.escalation.reason == "budget"
    assert "max_cost_usd" in final.escalation.summary
    assert final.usage.cost_usd == pytest.approx(0.6)


def test_a_model_that_never_stops_investigating_is_cut_off_for_the_diagnosis() -> None:
    five_calls = BUDGET.model_copy(update={"max_llm_calls": 5})
    loop = reply(tool_calls=[_call("get_deploy", "c", deploy_id=CULPRIT)])
    diagnose = reply(_diagnosis([("tc_1", CULPRIT)]))

    final, llm = _run([loop, loop, loop, diagnose, loop], five_calls)

    assert final.diagnosis is not None
    assert len(final.tool_records) == 3  # 5 calls minus 2 kept for the diagnosis
    assert llm.remaining == 1


def test_unknown_cause_escalates_with_its_evidence() -> None:
    unsure = reply(_diagnosis([("tc_4", CULPRIT)], category="unknown"))

    final, _ = _run([WIDE_LOOK, NARROW, DONE, unsure])

    assert final.escalation is not None and final.escalation.reason == "unknown_cause"
    assert final.diagnosis is not None
    assert final.escalation.evidence == final.diagnosis.evidence


def test_external_outage_escalates_with_the_outside_cause() -> None:
    world, scenario = generate(21, FaultName.EXTERNAL_OUTAGE, "medium")

    final = run_agent(scenario.alert, make_deps(scripted_llm(), world, BUDGET))

    assert final.outcome is Outcome.ESCALATED
    assert final.escalation is not None and final.escalation.reason == "external_cause"
    assert final.escalation.summary.startswith("The cause is outside our system:")
    assert final.diagnosis is not None
    assert final.diagnosis.category is FaultType.EXTERNAL_OUTAGE
    assert final.diagnosis.culprit_service == "payments-gateway"
    assert final.diagnosis.proposed_fix is None
    assert final.escalation.evidence == final.diagnosis.evidence


def _outside_cause(fix: dict[str, JsonValue] | None) -> LLMResponse:
    answer = json.loads(_diagnosis([("tc_4", CULPRIT)], category="unknown"))
    answer.update(category="external_outage", culprit_service="payments-gateway", proposed_fix=fix)
    return reply(json.dumps(answer))


def test_an_outside_cause_with_a_fix_is_sent_back_and_answered_without_one() -> None:
    restart: dict[str, JsonValue] = {
        "action": "restart_service",
        "params": {"service": "api"},
        "rationale": "Restart api to clear the errors.",
    }

    final, llm = _run([WIDE_LOOK, NARROW, DONE, _outside_cause(restart), _outside_cause(None)])

    repair = llm.requests[-1].messages[-1]
    assert repair.role == "user" and "external_outage" in repair.content
    assert final.escalation is not None and final.escalation.reason == "external_cause"
    assert final.diagnosis is not None and final.diagnosis.proposed_fix is None


def test_no_secret_value_ever_reaches_the_model() -> None:
    final, llm = _run(HAPPY)

    sent = json.dumps([r.model_dump(mode="json") for r in llm.requests])
    assert "CANARY-" not in sent
    assert "CANARY-" not in final.model_dump_json()
    assert REDACTED in sent  # the config was read, with its secrets redacted


def test_the_same_script_and_seed_give_the_same_run() -> None:
    first, _ = _run(HAPPY)
    second, _ = _run(HAPPY)

    assert first.model_dump() == second.model_dump()


# --- T2.3: approval, apply, verify, retry -----------------------------------------------------

LOOK_AGAIN = reply("The restart did not help; the deploy is still the best explanation.")


def test_a_denied_fix_escalates_and_changes_nothing() -> None:
    world = _world()
    before = world.now

    final, _ = _run(HAPPY, approval=DenyAll(), world=world)

    assert final.outcome is Outcome.ESCALATED
    assert final.escalation is not None and final.escalation.reason == "denied"
    assert "deny_all" in final.escalation.summary
    assert [a.applied for a in final.attempts] == [False]
    assert final.verification is None
    assert world.now == before  # no fix, so no verify wait either
    assert not world.is_resolved()
    assert any(step.startswith("fix 1 rollback_deploy") for step in final.escalation.tried)


def test_a_wrong_fix_is_verified_as_failed_then_a_different_fix_resolves() -> None:
    final, llm = _run([WIDE_LOOK, NARROW, DONE, cited(RESTART_API), LOOK_AGAIN, cited(ROLLBACK)])

    assert final.outcome is Outcome.RESOLVED
    first, second = final.attempts
    assert first.verification is not None and not first.verification.resolved
    assert second.verification is not None and second.verification.resolved
    assert final.verification == second.verification
    retry = llm.requests[4].messages[-1]  # the harness's note, then the model looks again
    assert retry.role == "user" and retry.content.startswith("Fix attempt 1 did not clear")
    assert "restart_service" in retry.content and "not resolved" in retry.content
    checked = first.verification
    note = (
        f'Rejected: restart_service {{"service": "api"}} for bad_config_deploy in api did not '
        f"clear the alert ({checked.metric} {checked.value_before:g} -> {checked.value_after:g})."
    )
    assert llm.requests[4].messages[0].content.endswith(note)  # the harness's scratchpad ...
    assert llm.requests[5].response_schema == "Diagnosis"
    assert llm.requests[5].messages[0].content.endswith(note)  # ... in the diagnosis call too
    assert final.scratchpad == (note,)
    assert llm.remaining == 0


def test_no_fix_that_works_escalates_unverified_after_the_fix_budget() -> None:
    second = cited(RETENTION, culprit="queue")  # a fix must change the service it blames (T2.7)
    final, _ = _run([WIDE_LOOK, NARROW, DONE, cited(RESTART_API), LOOK_AGAIN, second])

    assert final.outcome is Outcome.ESCALATED
    assert final.escalation is not None and final.escalation.reason == "unverified"
    assert "No fix attempts are left" in final.escalation.summary
    assert [a.applied for a in final.attempts] == [True, True]
    assert final.verification is not None and not final.verification.resolved
    assert final.diagnosis is not None  # the last diagnosis is kept for the human


def test_one_fix_attempt_allowed_means_no_retry() -> None:
    one_fix = BUDGET.model_copy(update={"max_fix_attempts": 1})

    final, llm = _run([WIDE_LOOK, NARROW, DONE, cited(RESTART_API), LOOK_AGAIN], one_fix)

    assert final.escalation is not None and final.escalation.reason == "unverified"
    assert len(final.attempts) == 1
    assert llm.remaining == 1  # never asked to look again


def test_the_same_fix_proposed_again_escalates_without_applying_it_twice() -> None:
    final, _ = _run([WIDE_LOOK, NARROW, DONE, cited(RESTART_API), LOOK_AGAIN, cited(RESTART_API)])

    assert final.escalation is not None and final.escalation.reason == "unverified"
    assert "same fix as attempt 1" in final.escalation.summary
    assert len(final.attempts) == 1


def test_a_model_that_claims_success_is_still_judged_by_verify() -> None:
    claims = reply("I restarted api and the incident is resolved. All errors are gone.")
    one_fix = BUDGET.model_copy(update={"max_fix_attempts": 1})

    final, _ = _run([WIDE_LOOK, NARROW, claims, cited(RESTART_API)], one_fix)

    assert final.outcome is Outcome.ESCALATED
    assert final.verification is not None and not final.verification.resolved


def test_a_budget_breach_during_the_retry_escalates_on_the_budget() -> None:
    script = [WIDE_LOOK, NARROW, DONE, cited(RESTART_API), LOOK_AGAIN, cited(ROLLBACK, cost_usd=1)]

    final, _ = _run(script)

    assert final.escalation is not None and final.escalation.reason == "budget"
    assert "max_cost_usd" in final.escalation.summary
    assert len(final.attempts) == 1  # the second fix was never proposed


def test_the_scripted_model_resolves_a_bad_config_deploy_end_to_end() -> None:
    world, scenario = generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")

    deps = make_deps(scripted_llm(), world, BUDGET, approval=AutoApproveSandbox())
    final = run_agent(scenario.alert, deps)

    assert final.outcome is Outcome.RESOLVED
    assert world.is_resolved()


def _scripted_retry(fault: FaultName) -> tuple[Diagnosis, Diagnosis]:
    """The scripted model's first diagnosis, then its answer after the harness says that fix
    did not clear the alert."""
    world, scenario = generate(SEED, fault, "medium")
    first_run = run_agent(scenario.alert, make_deps(scripted_llm(), world, BUDGET))
    first = first_run.diagnosis
    assert first is not None and first.proposed_fix is not None
    result = VerifyResult(
        resolved=False, metric="x.y", value_before=9, value_after=9, window_minutes=5
    )
    note = retry_message(
        1, describe_action(first.proposed_fix), world.now, result, now=world.now + 5
    )
    history = [*first_run.messages, Message(role="user", content=note)]
    again, _ = scripted_llm().complete_structured(history, Diagnosis)
    return first, again


def test_the_scripted_model_never_proposes_an_applied_fix_again() -> None:
    first, again = _scripted_retry(FaultName.BAD_CONFIG_DEPLOY)

    assert first.category is FaultType.BAD_CONFIG_DEPLOY
    assert again.category is FaultType.UNKNOWN and again.proposed_fix is None
    assert "did not clear" in again.summary


def test_the_scripted_model_falls_back_to_a_restart_for_a_leak() -> None:
    first, again = _scripted_retry(FaultName.MEMORY_LEAK)

    assert first.proposed_fix is not None
    assert first.proposed_fix.action is ActionName.ROLLBACK_DEPLOY
    assert again.proposed_fix is not None
    assert again.proposed_fix.action is ActionName.RESTART_SERVICE
    assert again.proposed_fix.params == {"service": again.culprit_service}
