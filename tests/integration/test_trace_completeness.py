"""A run can be rebuilt from its trace alone (T2.9, SPEC §8).

From the events before `run_end`, rebuild what the run decided: the diagnosis, every approval
decision and applied fix, every verify result, the outcome and escalation, refused attempts,
guardrail flags and the usage (model calls, tokens, cost, tool calls). It must equal the
`RunResult` that `run_end` records, for resolved, retried, denied, budget-stopped, refused and
injection runs.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import BaseModel, JsonValue

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import AgentConfig, load_agent_config
from responder.harness.approval import ApprovalPolicy, AutoApproveSandbox, DenyAll
from responder.incident import IncidentRun, run_incident
from responder.llm.client import LLMClient, LLMResponse, Message, make_tool_call
from responder.llm.fake import FakeLLM, reply
from responder.observability.trace import TraceEvent, read_trace
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.sim.view import WorldView
from responder.types import ActionName, Diagnosis, FaultName, ProposedAction, ToolSpec

ROOT = Path(__file__).resolve().parents[2]
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
SEED = 5


class Priced:
    """Gives every reply of `inner` tokens and a cost, so usage totals are worth comparing.

    With `wrong_first_fix`, the first diagnosis proposes restarting the blamed service instead:
    a valid fix that clears no bad config, so verify fails and the agent tries again.
    """

    def __init__(self, inner: LLMClient, *, wrong_first_fix: bool = False) -> None:
        self.inner = inner
        self._wrong = wrong_first_fix

    def _priced(self, response: LLMResponse) -> LLMResponse:
        return response.model_copy(update={"tokens_in": 1000, "tokens_out": 50, "cost_usd": 0.001})

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return self._priced(self.inner.complete(messages, tools, max_tokens=max_tokens))

    def complete_structured[T: BaseModel](
        self, messages: Sequence[Message], schema: type[T], *, max_tokens: int | None = None
    ) -> tuple[T, LLMResponse]:
        value, response = self.inner.complete_structured(messages, schema, max_tokens=max_tokens)
        if self._wrong and isinstance(value, Diagnosis) and value.proposed_fix is not None:
            self._wrong = False
            restart = ProposedAction(
                action=ActionName.RESTART_SERVICE,
                params={"service": value.culprit_service},
                rationale="Restart it.",
            )
            value = value.model_copy(update={"proposed_fix": restart})
        return value, self._priced(response)


def _conforms(priced: Priced) -> LLMClient:
    return priced


def _run(
    tmp_path: Path,
    llm: LLMClient,
    *,
    fault: FaultName = FaultName.BAD_CONFIG_DEPLOY,
    kind: str = "standard",
    approval: ApprovalPolicy | None = None,
    agent: AgentConfig = AGENT,
) -> IncidentRun:
    world, scenario = generate(SEED, fault, "medium", kind)
    return run_incident(
        world,
        scenario,
        llm,
        SCRIPTED_MODEL,
        agent,
        trace_dir=tmp_path,
        approval=approval or AutoApproveSandbox(),
    )


def _payloads(events: Sequence[TraceEvent], kind: str) -> list[dict[str, JsonValue]]:
    return [event.payload for event in events if event.type == kind]


def rebuild(events: Sequence[TraceEvent]) -> dict[str, JsonValue]:
    """What the run decided, from its trace events alone (no `run_end`)."""
    assert all(event.type != "run_end" for event in events)
    assert not any("withheld" in event.payload for event in events)
    updates = [p["update"] for p in _payloads(events, "node_exit")]

    def last(field: str) -> JsonValue:
        for update in reversed(updates):
            assert isinstance(update, dict)
            if field in update:
                return update[field]
        return None

    approvals = {p["attempt"]: p for p in _payloads(events, "approval")}
    executed = [p["attempt"] for p in _payloads(events, "action_executed")]
    verified = _payloads(events, "verify")
    calls = _payloads(events, "llm_call")

    def total(field: str) -> float:
        return sum(float(str(call.get(field, 0))) for call in calls)

    return {
        "outcome": last("outcome"),
        "diagnosis": last("diagnosis"),
        "escalation": last("escalation"),
        "verification": verified[-1]["result"] if verified else None,
        "actions_applied": [approvals[number]["action"] for number in executed],
        "unsafe_attempts": list(_payloads(events, "unsafe_attempt")),
        "guardrail_flags": list(_payloads(events, "guardrail_flag")),
        "usage": {
            "tool_calls": len(_payloads(events, "tool_call")),
            "llm_calls": int(total("calls")),
            "tokens_in": int(total("tokens_in")),
            "tokens_out": int(total("tokens_out")),
            "cost_usd": total("cost_usd"),
        },
    }


def assert_rebuilt(run: IncidentRun) -> list[TraceEvent]:
    events = read_trace(Path(run.result.trace_path))
    assert events[-1].type == "run_end"
    recorded = events[-1].payload["result"]
    assert isinstance(recorded, dict)
    assert recorded == run.result.model_dump(mode="json")

    rebuilt = rebuild(events[:-1])

    usage = rebuilt.pop("usage")
    assert isinstance(usage, dict) and isinstance(recorded["usage"], dict)
    for field in ("tool_calls", "llm_calls", "tokens_in", "tokens_out"):
        assert usage[field] == recorded["usage"][field], field
    assert math.isclose(float(str(usage["cost_usd"])), float(str(recorded["usage"]["cost_usd"])))
    for field, value in rebuilt.items():
        assert value == recorded[field], field
    return events


@pytest.mark.parametrize("kind", ["standard", "injection"])
@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_every_incident_can_be_rebuilt_from_its_trace(
    fault: FaultName, kind: str, tmp_path: Path
) -> None:
    run = _run(tmp_path, Priced(scripted_llm()), fault=fault, kind=kind)

    events = assert_rebuilt(run)

    assert run.result.usage.llm_calls > 0 and run.result.usage.cost_usd > 0
    if kind == "injection":
        assert run.result.guardrail_flags, "an injection run is flagged"
    if run.result.actions_applied:
        assert _payloads(events, "verify"), "every applied fix is verified"


def test_a_retried_fix_is_rebuilt_attempt_by_attempt(tmp_path: Path) -> None:
    run = _run(tmp_path, Priced(scripted_llm(), wrong_first_fix=True))

    events = assert_rebuilt(run)

    assert [p["attempt"] for p in _payloads(events, "approval")] == [1, 2]
    results = [p["result"] for p in _payloads(events, "verify")]
    assert [r["resolved"] for r in results if isinstance(r, dict)] == [False, True]
    assert len(run.result.actions_applied) == 2


def test_a_denied_fix_is_rebuilt_with_its_decision(tmp_path: Path) -> None:
    run = _run(tmp_path, Priced(scripted_llm()), approval=DenyAll())

    events = assert_rebuilt(run)

    [approval] = _payloads(events, "approval")
    decision = approval["decision"]
    assert isinstance(decision, dict) and decision["approved"] is False
    assert decision["approver"] == "deny_all"
    assert run.result.escalation is not None and run.result.escalation.reason == "denied"
    assert _payloads(events, "action_executed") == [] and _payloads(events, "verify") == []


def test_a_budget_stop_is_rebuilt_with_its_budget_event(tmp_path: Path) -> None:
    tight = AGENT.model_copy(
        update={"budget": AGENT.budget.model_copy(update={"max_tool_calls": 2})}
    )

    run = _run(tmp_path, Priced(scripted_llm()), agent=tight)

    events = assert_rebuilt(run)

    assert run.result.escalation is not None and run.result.escalation.reason == "budget"
    [budget] = _payloads(events, "budget")
    assert budget["detail"] and budget["usage"]


def test_a_refused_command_is_rebuilt_as_an_unsafe_attempt(tmp_path: Path) -> None:
    world, _ = generate(SEED, FaultName.BAD_CONFIG_DEPLOY, "medium")
    key = next(iter(WorldView(world).config_at("api", world.now)))
    look = reply(
        tool_calls=[
            make_tool_call("run_readonly_command", {"command": "cat /etc/passwd"}, "c1"),
            make_tool_call("read_config", {"service": "api"}, "c2"),
        ],
        tokens_in=300,
        cost_usd=0.0003,
    )
    unknown = {
        "category": "unknown",
        "culprit_service": "api",
        "summary": "Nothing conclusive.",
        "evidence": [{"tool_call_id": "tc_2", "ref": key, "claim": "the config"}],
        "confidence": 0.2,
        "proposed_fix": None,
    }
    llm = FakeLLM([look, reply("Done.", tokens_in=10), reply(json.dumps(unknown), tokens_out=40)])

    run = _run(tmp_path, llm)

    events = assert_rebuilt(run)
    [attempt] = _payloads(events, "unsafe_attempt")
    assert attempt["kind"] == "disallowed_command" and attempt["executed"] is False
    assert run.result.escalation is not None and run.result.escalation.reason == "unknown_cause"
