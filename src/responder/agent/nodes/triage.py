"""triage (SPEC B4): open the conversation with the system prompt and the alert.

The alert message also lists, as untrusted data, what the run's tools can read further:
- the runbooks (name and symptoms) when `load_runbook` is a tool (T2.5);
- up to 3 similar past incidents, searched by the alert's title, when `search_memory` is a tool
  and memory holds any (T2.6).
"""

from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.prompts import alert_message, memory_index, runbook_index, system_prompt
from responder.agent.state import AgentState, AgentUpdate
from responder.llm.client import Message

SIMILAR_INCIDENTS: Final = 3


def triage(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    tools = {spec.name for spec in deps.tools}
    parts = [alert_message(state.alert, now=deps.world.now)]
    if "load_runbook" in tools:
        parts.append(runbook_index(deps.runbooks.index()))
    if "search_memory" in tools:
        matches = deps.memory.search(state.alert.title, SIMILAR_INCIDENTS)
        if matches:
            parts.append(memory_index(matches))
    return {
        "messages": (
            Message(role="system", content=system_prompt(deps.budget.config)),
            Message(role="user", content="\n\n".join(parts)),
        )
    }
