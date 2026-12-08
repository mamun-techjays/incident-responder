"""What the agent's nodes work with (SPEC §6), passed in explicitly, never global.

One `AgentDeps` per run: its `ToolRunner` and `BudgetTracker` count that run's calls, and its
`Tracer` numbers that run's events. Without a tracer, events go nowhere.

The nodes get a read-only `WorldView`. The raw `World` is held only by the executor (which applies
approved fixes) and the verifier (which advances the clock and re-reads the alert metric).
"""

from dataclasses import dataclass

from responder.config import BudgetConfig, ContextConfig, VerifyConfig
from responder.harness.approval import ApprovalGate, ApprovalPolicy, DenyAll, PendingApproval
from responder.harness.broker import Broker
from responder.harness.budget import BudgetTracker
from responder.harness.executor import Executor
from responder.harness.memory import IncidentMemory
from responder.harness.skills import RunbookLibrary
from responder.harness.verify import Verifier
from responder.llm.client import LLMClient
from responder.observability.trace import Tracer
from responder.sim.view import WorldView
from responder.sim.world import World
from responder.tools.read_tools import read_only_registry
from responder.tools.registry import ToolRegistry, ToolRunner
from responder.types import ToolSpec

DEFAULT_VERIFY = VerifyConfig(wait_min=5, window_min=5)
DEFAULT_CONTEXT = ContextConfig(max_tokens_per_tool_result=1500)


@dataclass(frozen=True, slots=True)
class AgentDeps:
    llm: LLMClient
    world: WorldView
    runner: ToolRunner
    tools: tuple[ToolSpec, ...]
    budget: BudgetTracker
    tracer: Tracer
    context: ContextConfig
    runbooks: RunbookLibrary
    memory: IncidentMemory
    gate: ApprovalGate
    pending: PendingApproval
    broker: Broker
    executor: Executor
    verifier: Verifier


def make_deps(
    llm: LLMClient,
    world: World,
    budget: BudgetConfig,
    registry: ToolRegistry | None = None,
    tracer: Tracer | None = None,
    *,
    approval: ApprovalPolicy | None = None,
    verify: VerifyConfig = DEFAULT_VERIFY,
    context: ContextConfig = DEFAULT_CONTEXT,
    runbooks: RunbookLibrary | None = None,
    memory: IncidentMemory | None = None,
) -> AgentDeps:
    """Fresh per-run dependencies; the read-only tools unless another registry is given.

    `llm` is used as given: to trace model calls, pass it wrapped in `TracingLLM` with the same
    tracer (as `run_incident` does). Without an `approval` policy every fix is denied. Runbooks
    come from `runbooks/` unless another library is given, and memory is a fresh store holding
    the seeded history unless another is given.
    """
    view = WorldView(world)
    library = runbooks if runbooks is not None else RunbookLibrary()
    store = memory if memory is not None else IncidentMemory.seeded()
    tools = registry or read_only_registry(library, store)
    gate = ApprovalGate(approval or DenyAll())
    broker = Broker(gate, clock=lambda: view.now)
    return AgentDeps(
        llm=llm,
        world=view,
        runner=ToolRunner(tools, view),
        tools=tuple(tools.specs()),
        budget=BudgetTracker(budget),
        tracer=tracer or Tracer("untraced", (), sim_clock=lambda: view.now),
        context=context,
        runbooks=library,
        memory=store,
        gate=gate,
        pending=PendingApproval(),
        broker=broker,
        executor=Executor(world, gate, broker),
        verifier=Verifier(world, verify),
    )
