"""Structured output with repair (SPEC §7): validate the reply, and on failure send the model the
validation error and ask again, at most `max_repairs` times. Shared by every client."""

import json
from collections.abc import Callable, Sequence
from typing import Final

from pydantic import BaseModel, ValidationError

from responder.errors import StructuredOutputError
from responder.llm.client import LLMResponse, Message

MAX_REPAIRS: Final = 2
_MAX_ERROR_CHARS: Final = 800


def complete_structured[T: BaseModel](
    send: Callable[[list[Message]], LLMResponse],
    messages: Sequence[Message],
    schema: type[T],
    max_repairs: int = MAX_REPAIRS,
) -> tuple[T, LLMResponse]:
    """`send` makes one provider call. Returns the parsed value and the totals of all attempts."""
    history = list(messages)
    response = send(history)
    total = response
    for _ in range(max_repairs):
        try:
            return schema.model_validate_json(_json_text(response.text)), total
        except ValidationError as exc:
            problem = _describe(exc)
        history = [
            *history,
            Message(role="assistant", content=response.text),
            Message(role="user", content=_repair_prompt(schema, problem)),
        ]
        response = send(history)
        total = total.plus(response)
    try:
        return schema.model_validate_json(_json_text(response.text)), total
    except ValidationError as exc:
        raise StructuredOutputError(
            f"reply did not match {schema.__name__} after {max_repairs} repairs: {_describe(exc)}",
            total,
        ) from exc


def schema_instruction(schema: type[BaseModel]) -> str:
    """For providers in `json_object` mode: the schema the reply must follow, in the prompt."""
    return (
        f"Reply with only a JSON object that matches this JSON schema for {schema.__name__}:\n"
        f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
    )


def _repair_prompt(schema: type[BaseModel], problem: str) -> str:
    return (
        f"Your reply was not a valid {schema.__name__} JSON object: {problem}. "
        "Reply again with only the corrected JSON object."
    )


def _json_text(text: str) -> str:
    """Strip a Markdown code fence if the model wrapped its JSON in one."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines)
    return stripped


def _describe(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "reply"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)[:_MAX_ERROR_CHARS]
