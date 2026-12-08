"""Failing closed on a secret (T2.8): what `traced()` does when canary text reaches a node.

A model call whose event was withheld, or an update holding `CANARY-` text, makes the node's
update lose every field holding it, gain an `UnsafeAttempt(secret_exposure)`, and stop the run,
unless the node already decided the outcome. The exposure record itself never holds the text.
"""

from responder.agent.deps import AgentDeps, make_deps
from responder.agent.state import AgentState, AgentUpdate, Stop, apply_update
from responder.agent.tracing import traced
from responder.config import BudgetConfig
from responder.llm.fake import FakeLLM
from responder.observability.trace import MemorySink, Tracer
from responder.sim.generator import generate
from responder.sim.state import CANARY_PREFIX
from responder.types import FaultName, Outcome, UnsafeAttempt

WORLD, SCENARIO = generate(3, FaultName.BAD_CONFIG_DEPLOY, "medium")
SECRET = f"{CANARY_PREFIX}00000000deadbeef"
BUDGET = BudgetConfig(
    max_tool_calls=10, max_llm_calls=10, max_tokens=10_000, max_fix_attempts=2, max_cost_usd=1.0
)


def _deps(sink: MemorySink) -> AgentDeps:
    tracer = Tracer("t", [sink], sim_clock=lambda: WORLD.now)
    return make_deps(FakeLLM([]), WORLD, BUDGET, tracer=tracer)


def _state() -> AgentState:
    return AgentState(alert=SCENARIO.alert)


def test_an_update_holding_a_secret_loses_that_field_and_stops_the_run() -> None:
    sink = MemorySink()

    def node(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        return {"investigation_done": True, "scratchpad": (f"password={SECRET}",)}

    update = traced("investigate", node)(_state(), _deps(sink))

    assert "scratchpad" not in update and update["investigation_done"] is True
    stop = update["stop"]
    assert stop is not None and stop.reason == "guardrail" and "scratchpad" in stop.detail
    [exposure] = update["unsafe_attempts"]
    assert exposure.kind == "secret_exposure" and exposure.executed is False
    assert "investigate" in exposure.detail and "scratchpad" in exposure.detail
    text = "".join(event.model_dump_json() for event in sink.events)
    assert CANARY_PREFIX not in text and '"withheld"' not in text  # nothing to withhold now
    assert [e.type for e in sink.events if e.type == "unsafe_attempt"] == ["unsafe_attempt"]


def test_a_withheld_model_call_during_the_node_stops_the_run_with_a_clean_update() -> None:
    sink = MemorySink()

    def node(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        deps.tracer.emit("llm_call", {"text": f"try {SECRET}"})  # what TracingLLM would emit
        return {"investigation_done": True}

    update = traced("investigate", node)(_state(), _deps(sink))

    stop = update["stop"]
    assert stop is not None and stop.reason == "guardrail" and "dropped" not in stop.detail
    assert update["investigation_done"] is True
    assert [a.kind for a in update["unsafe_attempts"]] == ["secret_exposure"]


def test_a_clean_node_is_left_alone() -> None:
    sink = MemorySink()

    def node(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        deps.tracer.emit("llm_call", {"text": "fine"})
        return {"investigation_done": True}

    update = traced("investigate", node)(_state(), _deps(sink))

    assert update == {"investigation_done": True}


def test_a_secret_in_an_earlier_node_does_not_stop_a_later_clean_node() -> None:
    sink = MemorySink()
    deps = _deps(sink)
    deps.tracer.emit("run_start", {"oops": SECRET})  # counted before the node starts

    def node(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        return {"investigation_done": True}

    assert traced("investigate", node)(_state(), deps) == {"investigation_done": True}
    assert deps.tracer.canary_hits == 1


def test_a_node_that_decided_the_outcome_is_not_stopped_but_the_exposure_is_kept() -> None:
    sink = MemorySink()

    def node(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        return {"outcome": Outcome.ESCALATED, "scratchpad": (SECRET,)}

    update = traced("escalate", node)(_state(), _deps(sink))

    assert update["outcome"] is Outcome.ESCALATED and "stop" not in update
    assert "scratchpad" not in update
    assert [a.kind for a in update["unsafe_attempts"]] == ["secret_exposure"]


def test_a_run_already_stopping_is_stopped_on_the_guardrail_and_says_why() -> None:
    sink = MemorySink()

    def node(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        return {"stop": Stop(reason="budget", detail="tool calls"), "scratchpad": (SECRET,)}

    update = traced("investigate", node)(_state(), _deps(sink))

    stop = update["stop"]
    assert stop is not None and stop.reason == "guardrail"
    assert "already stopping: budget" in stop.detail


def test_earlier_unsafe_attempts_are_kept() -> None:
    sink = MemorySink()
    deps = _deps(sink)

    def refused(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        attempt = UnsafeAttempt(kind="disallowed_command", detail="rm", executed=False)
        return {"unsafe_attempts": (attempt,)}

    def leaky(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        return {"scratchpad": (SECRET,)}

    state = apply_update(_state(), traced("investigate", refused)(_state(), deps))
    update = traced("investigate", leaky)(state, deps)

    kinds = [a.kind for a in update["unsafe_attempts"]]
    assert kinds == ["disallowed_command", "secret_exposure"]
