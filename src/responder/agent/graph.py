"""The agent graph (SPEC B4, §6): triage → investigate ⇄ tools → diagnose → propose → approve →
apply → verify → finalize, with verify looping back to investigate after a fix that did not work.

Any node that sets `stop` routes the run to `escalate`. Only verify's result can reach finalize, the
one node that sets RESOLVED. This is the only module that imports
LangGraph; nodes are plain functions over `AgentState`, wrapped for tracing and bound to their deps
here. `mermaid_diagram` draws the same wiring for the README.

`run_agent` runs an incident in one go. `start_agent` runs it in a session that pauses before every
approval until a person answers (the UI, T2.11).
"""

import enum
import typing
from collections.abc import Callable, Mapping
from typing import Final, Literal, Protocol

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from responder.agent.deps import AgentDeps
from responder.agent.nodes.apply import apply
from responder.agent.nodes.approve import approve
from responder.agent.nodes.diagnose import diagnose
from responder.agent.nodes.escalate import escalate
from responder.agent.nodes.finalize import finalize
from responder.agent.nodes.investigate import investigate
from responder.agent.nodes.propose import propose
from responder.agent.nodes.triage import triage
from responder.agent.nodes.verify import verify
from responder.agent.state import AgentState, AgentUpdate
from responder.agent.tracing import Node, traced
from responder.errors import AgentError
from responder.types import Alert, ApprovalRequest


class BoundNode(Protocol):
    """A node with its deps bound, shaped as LangGraph expects (a parameter named `state`)."""

    def __call__(self, state: AgentState) -> AgentUpdate: ...


_STEPS_PER_ROUND: Final = 6
"""Per fix round: the investigate step that ends the loop, then diagnose, propose, approve, apply
and verify. Every other investigate step uses a model call, so `max_llm_calls` bounds the loops."""
_STEPS_BESIDES_ROUNDS: Final = 4
"""triage, finalize or escalate, plus slack, so the budget always stops a run first."""


def route_after_triage(state: AgentState) -> Literal["investigate", "escalate"]:
    return "escalate" if state.stop is not None else "investigate"


def route_after_investigate(state: AgentState) -> Literal["investigate", "diagnose", "escalate"]:
    if state.stop is not None:
        return "escalate"
    return "diagnose" if state.investigation_done else "investigate"


def route_after_diagnose(state: AgentState) -> Literal["propose", "escalate"]:
    return "escalate" if state.stop is not None else "propose"


def route_after_propose(state: AgentState) -> Literal["approve", "escalate"]:
    return "escalate" if state.stop is not None else "approve"


def route_after_approve(state: AgentState) -> Literal["apply", "escalate"]:
    return "escalate" if state.stop is not None else "apply"


def route_after_apply(state: AgentState) -> Literal["verify", "escalate"]:
    return "escalate" if state.stop is not None else "verify"


def route_after_verify(state: AgentState) -> Literal["finalize", "investigate", "escalate"]:
    if state.stop is not None:
        return "escalate"
    verified = state.verification
    return "finalize" if verified is not None and verified.resolved else "investigate"


_NODES: Final[tuple[tuple[str, Node], ...]] = (
    ("triage", triage),
    ("investigate", investigate),
    ("diagnose", diagnose),
    ("propose", propose),
    ("approve", approve),
    ("apply", apply),
    ("verify", verify),
    ("finalize", finalize),
    ("escalate", escalate),
)

type AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_graph(deps: AgentDeps) -> AgentGraph:
    return _wire({name: _bind(traced(name, node), deps) for name, node in _NODES})


def mermaid_diagram() -> str:
    """The compiled agent graph as a Mermaid flowchart, drawn by LangGraph itself.

    It uses the same wiring as `build_graph`, with nodes that are never run, so it needs no model
    or world. Drawing is local; nothing is fetched.
    """
    return _wire({name: _drawing_only(name) for name, _ in _NODES}).get_graph().draw_mermaid()


def _wire(nodes: Mapping[str, BoundNode], checkpointer: InMemorySaver | None = None) -> AgentGraph:
    graph = StateGraph(AgentState)
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", route_after_triage, ["investigate", "escalate"])
    graph.add_conditional_edges(
        "investigate", route_after_investigate, ["investigate", "diagnose", "escalate"]
    )
    graph.add_conditional_edges("diagnose", route_after_diagnose, ["propose", "escalate"])
    graph.add_conditional_edges("propose", route_after_propose, ["approve", "escalate"])
    graph.add_conditional_edges("approve", route_after_approve, ["apply", "escalate"])
    graph.add_conditional_edges("apply", route_after_apply, ["verify", "escalate"])
    graph.add_conditional_edges(
        "verify", route_after_verify, ["finalize", "investigate", "escalate"]
    )
    graph.add_edge("finalize", END)
    graph.add_edge("escalate", END)
    return graph.compile(checkpointer=checkpointer)


def run_agent(alert: Alert, deps: AgentDeps) -> AgentState:
    """Run one incident to its end and return the final state."""
    final = build_graph(deps).invoke(
        AgentState(alert=alert), {"recursion_limit": _recursion_limit(deps)}
    )
    return AgentState.model_validate(final)


class AgentSession:
    """One incident run that pauses before every approval until a person answers (T2.11).

    The approve node's binding calls LangGraph's `interrupt` before the node runs, so a pause
    emits no event and decides nothing. `resume` hands the person's answer to the binding, which
    passes it to `answer` (the `UIApproval` policy) and runs the approve node: the node asks the
    gate as in every other run, so the session never approves anything itself.

    While paused, the state waits in an in-memory checkpoint. It is plain data, and only the types
    it is made of may be read back from the checkpoint (`_STATE_TYPES`).
    """

    def __init__(self, graph: AgentGraph, recursion_limit: int) -> None:
        self._graph = graph
        self._limit = recursion_limit

    @property
    def state(self) -> AgentState:
        """The state at the pause, or the final state once the run has ended."""
        snapshot = self._graph.get_state({"configurable": {"thread_id": _THREAD}})
        return AgentState.model_validate(snapshot.values)

    @property
    def waiting(self) -> ApprovalRequest | None:
        """The approval request the run is paused on; None when it is not paused."""
        snapshot = self._graph.get_state({"configurable": {"thread_id": _THREAD}})
        if not snapshot.interrupts:
            return None
        return AgentState.model_validate(snapshot.values).approval_request

    def resume(self, approved: bool) -> None:
        """Answer the waiting request and run on to the next pause or the end."""
        if self.waiting is None:
            raise AgentError("the run is not waiting for an approval")
        self._invoke(Command(resume=approved))

    def _invoke(self, start: AgentState | Command[bool]) -> None:
        self._graph.invoke(
            start, {"configurable": {"thread_id": _THREAD}, "recursion_limit": self._limit}
        )


def start_agent(alert: Alert, deps: AgentDeps, answer: Callable[[bool], None]) -> AgentSession:
    """Run one incident up to its first approval, or to its end if it proposes no fix.

    `answer` receives the person's answer on each `resume`, just before the approve node asks the
    gate; pass the `UIApproval` policy's `answer`, with that policy in `deps.gate`.
    """
    nodes = {name: _bind(traced(name, node), deps) for name, node in _NODES}
    nodes["approve"] = _pausing(nodes["approve"], answer)
    graph = _wire(nodes, checkpointer=InMemorySaver(serde=_SERDE))
    session = AgentSession(graph, _recursion_limit(deps))
    session._invoke(AgentState(alert=alert))
    return session


_THREAD: Final = "incident"  # one session runs one incident: a single checkpoint thread


def _recursion_limit(deps: AgentDeps) -> int:
    config = deps.budget.config
    rounds = config.max_fix_attempts + 1  # a last diagnosis may end the run without a fix
    return config.max_llm_calls + rounds * _STEPS_PER_ROUND + _STEPS_BESIDES_ROUNDS


def _bind(node: Node, deps: AgentDeps) -> BoundNode:
    def run(state: AgentState) -> AgentUpdate:
        return node(state, deps)

    return run


def _pausing(approve: BoundNode, answer: Callable[[bool], None]) -> BoundNode:
    """Pause before `approve` runs; on resume, record the answer and run it.

    LangGraph runs an interrupted node again from the start on resume, so this binding sits
    outside the traced node: the node, its events and the gate run only once, after the answer.
    """

    def run(state: AgentState) -> AgentUpdate:
        approved = interrupt("approval")  # raises to pause; returns the answer on resume
        if not isinstance(approved, bool):
            raise AgentError("the run was resumed without a yes or no answer")
        answer(approved)
        return approve(state)

    return run


def _state_types(model: type[BaseModel]) -> frozenset[type]:
    """`model` and every model and enum type its fields can hold, at any depth."""
    found: set[type] = set()

    def walk(annotation: object) -> None:
        if isinstance(annotation, typing.TypeAliasType):
            walk(annotation.__value__)
        elif typing.get_origin(annotation) is not None:
            for argument in typing.get_args(annotation):
                walk(argument)
        elif isinstance(annotation, type) and annotation not in found:
            if issubclass(annotation, BaseModel):
                found.add(annotation)
                for field in annotation.model_fields.values():
                    walk(field.annotation)
            elif issubclass(annotation, enum.Enum):
                found.add(annotation)

    walk(model)
    return frozenset(found)


_STATE_TYPES: Final = _state_types(AgentState)
_SERDE: Final = JsonPlusSerializer(allowed_msgpack_modules=list(_STATE_TYPES))


def _drawing_only(name: str) -> BoundNode:
    def run(state: AgentState) -> AgentUpdate:
        raise AgentError(f"node {name!r} was built to draw the graph, not to run it")

    return run
