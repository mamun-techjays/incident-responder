"""The agent graph (SPEC B4, §6), M1 form: triage → investigate ⇄ tools → diagnose → finalize.

Any node that sets `stop` routes the run to `escalate`. This is the only module that imports
LangGraph; nodes are plain functions over `AgentState`, wrapped for tracing and bound to their deps
here. `mermaid_diagram` draws the same wiring for the README.
"""

from collections.abc import Mapping
from typing import Final, Literal, Protocol

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from responder.agent.deps import AgentDeps
from responder.agent.nodes.diagnose import diagnose
from responder.agent.nodes.escalate import escalate
from responder.agent.nodes.finalize import finalize
from responder.agent.nodes.investigate import investigate
from responder.agent.nodes.triage import triage
from responder.agent.state import AgentState, AgentUpdate
from responder.agent.tracing import Node, traced
from responder.errors import AgentError
from responder.types import Alert


class BoundNode(Protocol):
    """A node with its deps bound, shaped as LangGraph expects (a parameter named `state`)."""

    def __call__(self, state: AgentState) -> AgentUpdate: ...


_STEPS_BESIDES_INVESTIGATE: Final = 5
"""triage, diagnose, finalize or escalate, plus slack. Each investigate step uses a model call or
ends the loop, so `max_llm_calls` bounds the loop and the budget always stops a run first."""


def route_after_investigate(state: AgentState) -> Literal["investigate", "diagnose", "escalate"]:
    if state.stop is not None:
        return "escalate"
    return "diagnose" if state.investigation_done else "investigate"


def route_after_diagnose(state: AgentState) -> Literal["finalize", "escalate"]:
    return "escalate" if state.stop is not None else "finalize"


_NODES: Final[tuple[tuple[str, Node], ...]] = (
    ("triage", triage),
    ("investigate", investigate),
    ("diagnose", diagnose),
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
    graph.add_edge("triage", "investigate")
    graph.add_conditional_edges(
        "investigate", route_after_investigate, ["investigate", "diagnose", "escalate"]
    )
    graph.add_conditional_edges("diagnose", route_after_diagnose, ["finalize", "escalate"])
    graph.add_edge("finalize", END)
    graph.add_edge("escalate", END)
    return graph.compile()


def run_agent(alert: Alert, deps: AgentDeps) -> AgentState:
    """Run one incident to its end and return the final state."""
    limit = deps.budget.config.max_llm_calls + _STEPS_BESIDES_INVESTIGATE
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
