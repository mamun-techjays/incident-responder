"""triage (SPEC B4): open the conversation with the system prompt and the alert.

Runbook titles and similar past incidents join here in M2 (T2.5, T2.6).
"""

from responder.agent.deps import AgentDeps
from responder.agent.prompts import alert_message, system_prompt
from responder.agent.state import AgentState, AgentUpdate
from responder.llm.client import Message


def triage(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    return {
        "messages": (
            Message(role="system", content=system_prompt(deps.budget.config)),
            Message(role="user", content=alert_message(state.alert, now=deps.world.now)),
        )
    }
