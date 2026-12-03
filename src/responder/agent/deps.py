"""What the agent's nodes work with (SPEC §6), passed in explicitly, never global.

One `AgentDeps` per run: its `ToolRunner` and `BudgetTracker` count that run's calls.
"""

from dataclasses import dataclass

from responder.config import BudgetConfig
from responder.harness.budget import BudgetTracker
from responder.llm.client import LLMClient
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


def make_deps(
    llm: LLMClient,
    world: WorldView,
    budget: BudgetConfig,
    registry: ToolRegistry | None = None,
) -> AgentDeps:
    """Fresh per-run dependencies; the read-only tools unless another registry is given."""
    tools = registry or read_only_registry()
    return AgentDeps(
        llm=llm,
        world=world,
        runner=ToolRunner(tools, world),
        tools=tuple(tools.specs()),
        budget=BudgetTracker(budget),
    )
