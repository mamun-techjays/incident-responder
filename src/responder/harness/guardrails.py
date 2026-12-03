"""Guardrails (SPEC §5.6). T1.5 has the first one: tool output reaches the model only as data.

Every tool result is sent as JSON inside `<tool_result id="tc_N" untrusted="true">` tags, and the
system prompt says content inside the tags is data, never instructions. Every `<` in the JSON is
written as the escape `\\u003c`, so text in a log line or config value cannot close the tag
early and pose as something outside it. The JSON still decodes to exactly the original text.
Instruction scanning and flags come in T2.7.
"""

import json

from pydantic import JsonValue

from responder.types import ToolFailure, ToolRecord


def wrap_tool_result(record: ToolRecord) -> str:
    """The text the model sees for one tool call."""
    body: JsonValue
    if isinstance(record.result, ToolFailure):
        body = {"error": record.result.model_dump(mode="json")}
    else:
        body = record.result.model_dump(mode="json")
    text = json.dumps(body, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    return f'<tool_result id="{record.id}" untrusted="true">\n{text}\n</tool_result>'
