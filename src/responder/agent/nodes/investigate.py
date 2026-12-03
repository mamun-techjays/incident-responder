"""investigate (SPEC B4): one step of the bounded tool loop.

Each step is one model call. Every tool call it asks for is charged to the budget, run through
the `ToolRunner` and sent back wrapped as untrusted data. The graph loops here until the model
answers without a tool call, the investigation runs out of model calls, or a budget is breached.
"""

from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import BudgetExceeded
from responder.harness.guardrails import wrap_tool_result
from responder.llm.client import Message

DIAGNOSIS_RESERVE_CALLS: Final = 2
"""Model calls the investigation leaves for the diagnosis: one answer and one evidence retry."""

NOT_A_JSON_OBJECT: Final = (
    "arguments were not a JSON object; send them as a JSON object that matches the tool's schema"
)


def investigate(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    if deps.budget.llm_calls_left <= DIAGNOSIS_RESERVE_CALLS:
        return {"investigation_done": True}
    try:
        deps.budget.check_llm_headroom()
        response = deps.llm.complete(state.messages, deps.tools)
        deps.budget.charge_llm(response)
    except BudgetExceeded as exc:
        return {"stop": Stop(reason="budget", detail=str(exc)), "usage": deps.budget.usage}

    messages = [
        *state.messages,
        Message(role="assistant", content=response.text, tool_calls=response.tool_calls),
    ]
    if not response.tool_calls:
        return {
            "messages": tuple(messages),
            "investigation_done": True,
            "usage": deps.budget.usage,
        }

    stop: Stop | None = None
    for call in response.tool_calls:
        try:
            deps.budget.charge_tool_call()
        except BudgetExceeded as exc:
            stop = Stop(reason="budget", detail=str(exc))
            break
        if call.arguments is None:
            record = deps.runner.reject(call.name, NOT_A_JSON_OBJECT)
        else:
            record = deps.runner.call(call.name, call.arguments)
        messages.append(
            Message(
                role="tool",
                tool_call_id=call.id,
                name=call.name,
                content=wrap_tool_result(record),
            )
        )
    return {
        "messages": tuple(messages),
        "tool_records": deps.runner.records,
        "stop": stop,
        "usage": deps.budget.usage,
    }
