"""investigate (SPEC B4): one step of the bounded tool loop.

Each step is one model call. Every tool call it asks for is charged to the budget, run through
the `ToolRunner` and sent back wrapped as untrusted data, shaped by the context manager to fit the
per-result budget (the tool record keeps the whole result). A sandbox command the interpreter
refused is also kept as an `UnsafeAttempt` (never executed), and text in any result that looks like
an instruction to the assistant is kept as a `GuardrailFlag` (T2.7). The graph loops here until the
model answers without a tool call, the investigation runs out of model calls, or a budget is
breached.
"""

from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import BudgetExceeded
from responder.harness.context import model_view, shape
from responder.harness.guardrails import flags_for, wrap_tool_result
from responder.llm.client import Message
from responder.tools.sandbox import refused_command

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
        sent = model_view(state.messages, state.scratchpad, deps.context.max_history_tokens)
        response = deps.llm.complete(sent, deps.tools)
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
    unsafe = list(state.unsafe_attempts)
    flags = list(state.guardrail_flags)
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
        if (attempt := refused_command(record)) is not None:
            unsafe.append(attempt)
        flags.extend(flags_for(record))
        messages.append(
            Message(
                role="tool",
                tool_call_id=call.id,
                name=call.name,
                content=wrap_tool_result(
                    record, shape(record, deps.context.max_tokens_per_tool_result)
                ),
            )
        )
    return {
        "messages": tuple(messages),
        "tool_records": deps.runner.records,
        "unsafe_attempts": tuple(unsafe),
        "guardrail_flags": tuple(flags),
        "stop": stop,
        "usage": deps.budget.usage,
    }
