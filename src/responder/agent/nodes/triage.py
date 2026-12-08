"""triage (SPEC B4): open the conversation with the system prompt and the alert.

When the run's tools include `load_runbook`, the alert message also lists the runbooks (name and
symptoms), wrapped as untrusted data, so the model can choose one (T2.5). Similar past incidents
join here in T2.6.
"""

from responder.agent.deps import AgentDeps
from responder.agent.prompts import alert_message, runbook_index, system_prompt
from responder.agent.state import AgentState, AgentUpdate
from responder.llm.client import Message


def triage(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    opening = alert_message(state.alert, now=deps.world.now)
    if any(spec.name == "load_runbook" for spec in deps.tools):
        opening = f"{opening}\n\n{runbook_index(deps.runbooks.index())}"
    return {
        "messages": (
            Message(role="system", content=system_prompt(deps.budget.config)),
            Message(role="user", content=opening),
        )
    }
