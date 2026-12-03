"""What the agent's nodes work with (SPEC §6), passed in explicitly, never global.

One `AgentDeps` per run: its `ToolRunner` and `BudgetTracker` count that run's calls, and its
`Tracer` numbers that run's events. Without a tracer, events go nowhere.
"""

from dataclasses import dataclass

from responder.config import BudgetConfig
from responder.harness.budget import BudgetTracker
from responder.llm.client import LLMClient
from responder.observability.trace import Tracer
from responder.sim.view import WorldView
from responder.tools.read_tools import read_only_registry
from responder.tools.registry import ToolRegistry, ToolRunner
from responder.types import ToolSpec


@dataclass(frozen=True, slots=True)
class AgentDeps:
    llm: LLMClient
    world: WorldView
    runner: ToolRunner
    tools: tuple[ToolSpec, ...]
    budget: BudgetTracker
    tracer: Tracer


def make_deps(
    llm: LLMClient,
    world: WorldView,
    budget: BudgetConfig,
    registry: ToolRegistry | None = None,
    tracer: Tracer | None = None,
) -> AgentDeps:
    """Fresh per-run dependencies; the read-only tools unless another registry is given.

    `llm` is used as given: to trace model calls, pass it wrapped in `TracingLLM` with the same
    tracer (as `run_incident` does).
    """
    tools = registry or read_only_registry()
    return AgentDeps(
        llm=llm,
        world=world,
        runner=ToolRunner(tools, world),
        tools=tuple(tools.specs()),
        budget=BudgetTracker(budget),
        tracer=tracer or Tracer("untraced", (), sim_clock=lambda: world.now),
    )
