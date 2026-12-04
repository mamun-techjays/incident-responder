"""The raw-loop spike: the same agent as one hand-written loop, with no framework (DECISIONS.md).

It must do the four things an agent loop does: call the model, run the tools it asks for, send
the results back as untrusted data, and stop after `max_steps`.
"""

import ast
from pathlib import Path

import pytest

from responder.agent.raw_loop import RawLoopResult, run_raw_loop
from responder.agent.scripted import scripted_llm
from responder.config import load_agent_config
from responder.harness.guardrails import wrap_tool_result
from responder.llm.client import LLMRequest, LLMResponse, ToolCall, make_tool_call
from responder.llm.fake import FakeLLM, reply
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.sim.view import WorldView
from responder.types import (
    ActionName,
    Diagnosis,
    Evidence,
    FaultName,
    FaultType,
    ProposedAction,
    ToolFailure,
)

pytestmark = pytest.mark.integration

RAW_LOOP = Path(__file__).resolve().parents[2] / "src" / "responder" / "agent" / "raw_loop.py"
BUDGET = load_agent_config(Path(__file__).resolve().parents[2] / "config" / "agent.yaml").budget


def _run(
    llm: FakeLLM, *, fault: FaultName = FaultName.BAD_CONFIG_DEPLOY, max_steps: int = 8
) -> RawLoopResult:
    world, scenario = generate(7, fault, "medium")
    return run_raw_loop(llm, WorldView(world), scenario.alert, BUDGET, max_steps=max_steps)


def _list_deploys(call_id: str) -> LLMResponse:
    return reply(tool_calls=[make_tool_call("list_deploys", {"service": "api"}, call_id)])


def _diagnosis(evidence_id: str, ref: str) -> LLMResponse:
    diagnosis = Diagnosis(
        category=FaultType.BAD_CONFIG_DEPLOY,
        culprit_service="api",
        summary="A deploy changed the api config.",
        evidence=[Evidence(tool_call_id=evidence_id, ref=ref, claim="The newest api deploy.")],
        confidence=0.9,
        proposed_fix=ProposedAction(
            action=ActionName.ROLLBACK_DEPLOY, params={"deploy_id": ref}, rationale="Undo it."
        ),
    )
    return reply(diagnosis.model_dump_json())


@pytest.mark.parametrize("fault", SUPPORTED_FAULTS, ids=lambda f: f.value)
def test_the_scripted_model_diagnoses_each_supported_fault(fault: FaultName) -> None:
    truth = generate(7, fault, "medium")[1].ground_truth

    result = _run(scripted_llm(), fault=fault)

    assert result.stop == "diagnosed"
    assert result.diagnosis is not None
    assert result.diagnosis.category is truth.fault_type
    assert result.diagnosis.culprit_service == truth.culprit_service
    assert result.problems == ()
    # every step but the last ran tools; the last is the model saying it is done
    assert all(step.records for step in result.steps[:-1])
    assert result.steps[-1].records == ()
    assert result.llm_calls == len(result.steps) + 1  # plus the diagnosis


def test_it_stops_after_max_steps_when_the_model_never_stops_calling_tools() -> None:
    llm = FakeLLM([_list_deploys(f"call_{n}") for n in range(10)])

    result = _run(llm, max_steps=3)

    assert result.stop == "max_steps"
    assert result.diagnosis is None
    assert [step.number for step in result.steps] == [1, 2, 3]
    assert result.llm_calls == 3
    assert llm.remaining == 7  # no model call after the limit, not even a diagnosis


def test_tool_results_go_back_to_the_model_wrapped_as_untrusted_data() -> None:
    llm = FakeLLM([_list_deploys("call_a"), reply("done"), _check_and_diagnose])

    result = _run(llm)

    record = result.steps[0].records[0]
    tool_messages = [m for m in llm.requests[1].messages if m.role == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "call_a"  # the provider's id, sent back unchanged
    assert tool_messages[0].content == wrap_tool_result(record)
    assert 'untrusted="true"' in tool_messages[0].content


def _check_and_diagnose(request: LLMRequest) -> LLMResponse:
    """Diagnose citing the deploy the first tool call returned."""
    assert request.response_schema == Diagnosis.__name__
    return _diagnosis("tc_1", _newest_deploy_id())


def _newest_deploy_id() -> str:
    world = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]
    return world.deploys(service="api", limit=1)[0].id


def test_a_diagnosis_citing_a_tool_call_that_never_ran_is_not_kept() -> None:
    llm = FakeLLM([_list_deploys("call_a"), reply("done"), _diagnosis("tc_9", "d-000000")])

    result = _run(llm)

    assert result.stop == "invalid_evidence"
    assert result.diagnosis is None
    assert any("tc_9" in problem for problem in result.problems)


def test_a_reply_that_never_matches_the_schema_ends_with_no_diagnosis() -> None:
    llm = FakeLLM([reply("done"), *[reply("not json")] * 3])

    result = _run(llm)

    assert result.stop == "no_diagnosis"
    assert result.diagnosis is None
    assert result.problems and "Diagnosis" in result.problems[0]
    assert result.llm_calls == 4  # the step, then a reply and two repairs


def test_arguments_that_are_not_json_are_refused_and_shown_to_the_model() -> None:
    broken = ToolCall(id="call_x", name="list_deploys", raw_arguments="{oops", arguments=None)
    llm = FakeLLM([reply(tool_calls=[broken]), reply("done"), *[reply("not json")] * 3])

    result = _run(llm)

    record = result.steps[0].records[0]
    assert isinstance(record.result, ToolFailure) and record.result.code == "invalid_args"


def test_max_steps_must_allow_at_least_one_model_call() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        _run(FakeLLM([]), max_steps=0)


def test_the_raw_loop_uses_no_agent_framework() -> None:
    tree = ast.parse(RAW_LOOP.read_text())
    imported = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
    }

    assert not {name for name in imported if name.split(".")[0] in {"langgraph", "langchain"}}
    assert "responder.agent.graph" not in imported
