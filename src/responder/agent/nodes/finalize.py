"""finalize (SPEC B4): the incident is resolved, because verify saw the alert clear.

This is the only node that sets RESOLVED, and it is reached only after verify; it checks the
verify result again rather than trusting the route. Nothing the model said is an input.
"""

import json

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate
from responder.errors import AgentError
from responder.types import Outcome, ProposedAction


def finalize(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    current = state.attempts[-1] if state.attempts else None
    verified = state.verification
    if current is None or current.effect is None or verified is None or not verified.resolved:
        raise AgentError("finalize needs an applied fix that verify found resolved")
    if current.verification != verified:
        raise AgentError("finalize: the latest verify result is not the latest attempt's")
    return {"outcome": Outcome.RESOLVED, "escalation": None, "usage": deps.budget.usage}


def describe_action(action: ProposedAction) -> str:
    return f"{action.action.value} {json.dumps(action.params, sort_keys=True)}"
