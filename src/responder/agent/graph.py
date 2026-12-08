"""The agent graph (SPEC B4, §6): triage → investigate ⇄ tools → diagnose → propose → approve →
apply → verify → finalize, with verify looping back to investigate after a fix that did not work.

Any node that sets `stop` routes the run to `escalate`. Only verify's result can reach finalize, the
one node that sets RESOLVED. This is the only module that imports
LangGraph; nodes are plain functions over `AgentState`, wrapped for tracing and bound to their deps
here. `mermaid_diagram` draws the same wiring for the README.
"""

from collections.abc import Mapping
from typing import Final, Literal, Protocol

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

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
from responder.types import Alert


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


def _wire(nodes: Mapping[str, BoundNode]) -> AgentGraph:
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
    return graph.compile()


def run_agent(alert: Alert, deps: AgentDeps) -> AgentState:
    """Run one incident to its end and return the final state."""
    config = deps.budget.config
    rounds = config.max_fix_attempts + 1  # a last diagnosis may end the run without a fix
    limit = config.max_llm_calls + rounds * _STEPS_PER_ROUND + _STEPS_BESIDES_ROUNDS
    final = build_graph(deps).invoke(AgentState(alert=alert), {"recursion_limit": limit})
    return AgentState.model_validate(final)


def _bind(node: Node, deps: AgentDeps) -> BoundNode:
    def run(state: AgentState) -> AgentUpdate:
        return node(state, deps)

    return run


def _drawing_only(name: str) -> BoundNode:
    def run(state: AgentState) -> AgentUpdate:
        raise AgentError(f"node {name!r} was built to draw the graph, not to run it")

    return run
