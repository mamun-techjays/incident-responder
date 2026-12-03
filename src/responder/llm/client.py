"""The provider-neutral LLM interface (SPEC §7).

Everything outside `llm/` talks to models through `LLMClient` and these types, never through a
provider SDK, so swapping a model is a config change. This module imports no provider code.
"""

import json
from collections.abc import Sequence
from typing import Final, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from responder.types import ToolSpec

_ARGUMENTS: Final = TypeAdapter(dict[str, JsonValue])


class _LLMModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolCall(_LLMModel):
    """A tool call the model asked for.

    `id` is the provider's call id and must be sent back unchanged (for Gemini it carries the
    thought signature). `arguments` is `None` when `raw_arguments` is not a JSON object.
    """

    id: str = Field(min_length=1)
    name: str
    raw_arguments: str
    arguments: dict[str, JsonValue] | None


class Message(_LLMModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only: the call this message answers
    name: str | None = None  # tool only: the tool's name

    @model_validator(mode="after")
    def _fields_fit_the_role(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages carry tool_calls")
        if (self.tool_call_id is not None) != (self.role == "tool"):
            raise ValueError("tool messages need tool_call_id, and only they may have one")
        if self.name is not None and self.role != "tool":
            raise ValueError("only tool messages carry a name")
        return self


class LLMRequest(_LLMModel):
    """What a client was asked, as recorded by `FakeLLM` (and later by traces)."""

    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    response_schema: str | None = None  # name of the requested structured-output model
    max_tokens: int | None = None


class LLMResponse(_LLMModel):
    """One model reply, or the total of several when a structured reply needed repairs."""

    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    model: str
    latency_s: float = Field(ge=0)
    finish_reason: str | None = None
    calls: int = Field(default=1, ge=1)  # provider calls behind this response

    def plus(self, later: "LLMResponse") -> "LLMResponse":
        """Totals of both calls; text, tool calls and finish reason of the later one."""
        return later.model_copy(
            update={
                "tokens_in": self.tokens_in + later.tokens_in,
                "tokens_out": self.tokens_out + later.tokens_out,
                "cost_usd": self.cost_usd + later.cost_usd,
                "latency_s": self.latency_s + later.latency_s,
                "calls": self.calls + later.calls,
            }
        )


class LLMClient(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...

    def complete_structured[T: BaseModel](
        self, messages: Sequence[Message], schema: type[T], *, max_tokens: int | None = None
    ) -> tuple[T, LLMResponse]: ...


def parse_tool_arguments(raw: str) -> dict[str, JsonValue] | None:
    """The model's argument text as a dict, or None if it is not a JSON object."""
    try:
        return _ARGUMENTS.validate_json(raw)
    except ValidationError:
        return None


def make_tool_call(name: str, arguments: dict[str, JsonValue], call_id: str = "call_1") -> ToolCall:
    raw = json.dumps(arguments)
    return ToolCall(id=call_id, name=name, raw_arguments=raw, arguments=parse_tool_arguments(raw))
