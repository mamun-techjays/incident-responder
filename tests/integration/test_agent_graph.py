"""The minimal agent graph end to end: scripted model, seeded `bad_config_deploy` world (T1.5 AC).

The scripted model only cites what it was shown: the log line id is read from the wrapped tool
result in the request, the way a real model would have to.
"""

import json
import re
from collections.abc import Sequence

import pytest
from pydantic import JsonValue

from responder.agent.deps import make_deps
from responder.agent.evidence import evidence_problems
from responder.agent.graph import run_agent
from responder.agent.scripted import scripted_llm
from responder.agent.state import AgentState
from responder.config import BudgetConfig
from responder.llm.client import LLMRequest, LLMResponse, ToolCall, make_tool_call
from responder.llm.fake import FakeLLM, Step, reply
from responder.sim.generator import generate
from responder.sim.view import WorldView
from responder.tools.read_tools import REDACTED
from responder.types import FaultName, FaultType, Outcome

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


def _diagnosis(evidence: Sequence[tuple[str, str]], category: str = "bad_config_deploy") -> str:
    fix = (
        None
        if category == "unknown"
        else {
            "action": "rollback_deploy",
            "params": {"deploy_id": CULPRIT},
            "rationale": "The deploy cut the pool size.",
        }
    )
    return json.dumps(
        {
            "category": category,
            "culprit_service": "api",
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


def _run(script: list[Step], budget: BudgetConfig = BUDGET) -> tuple[AgentState, FakeLLM]:
    world, _ = generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")
    llm = FakeLLM(script)
    return run_agent(ALERT, make_deps(llm, WorldView(world), budget)), llm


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
    # No fix is applied in M1, so the run hands an unverified diagnosis to a human.
    assert final.outcome is Outcome.ESCALATED
    assert final.escalation is not None and final.escalation.reason == "unverified"


def test_invalid_evidence_is_rejected_then_repaired() -> None:
    invented = reply(_diagnosis([("tc_4", "d-ffffff")]))

    final, llm = _run([WIDE_LOOK, NARROW, DONE, invented, cited_diagnosis])

    assert final.diagnosis is not None
    assert evidence_problems(final.diagnosis, final.tool_records) == []
    assert "d-ffffff" in llm.requests[-1].messages[-1].content  # the model was told what was wrong
    assert final.escalation is not None and final.escalation.reason == "unverified"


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

    final = run_agent(scenario.alert, make_deps(scripted_llm(), WorldView(world), BUDGET))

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
