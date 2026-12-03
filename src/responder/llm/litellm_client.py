"""`LiteLLMClient` (SPEC §7): real models through LiteLLM, chosen by alias from config.

The only module that imports litellm. Settings follow ADR-0005: no temperature is sent, each
alias's `reasoning_effort` is. Cost comes from the price table in `config/models.yaml`, not from
LiteLLM. Provider errors are wrapped in `LLMError` with the error type and status only, because
provider messages can quote part of an API key.
"""

import json
import os
import time
from collections.abc import Callable, Sequence
from typing import Any, Final

# Without this, `import litellm` downloads a price map from the internet. Prices come from
# config/models.yaml, so the bundled copy is enough.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
import openai
from pydantic import BaseModel

from responder.config import ModelConfig, ModelsConfig
from responder.errors import LLMError
from responder.llm.client import (
    LLMClient,
    LLMResponse,
    Message,
    ToolCall,
    parse_tool_arguments,
)
from responder.llm.pricing import cost_usd
from responder.llm.structured import complete_structured, schema_instruction
from responder.types import ToolSpec

DEFAULT_TIMEOUT_S: Final = 60.0
DEFAULT_RETRIES: Final = 2


class LiteLLMClient:
    def __init__(
        self,
        alias: str | None,
        models: ModelsConfig,
        *,
        completion: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        num_retries: int = DEFAULT_RETRIES,
    ) -> None:
        self.config: ModelConfig = models.resolve(alias)
        self.alias = alias or models.default
        self._completion = completion or litellm.completion
        self._clock = clock
        self._timeout_s = timeout_s
        self._num_retries = num_retries

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return self._send(messages, tools or (), None, max_tokens)

    def complete_structured[T: BaseModel](
        self, messages: Sequence[Message], schema: type[T], *, max_tokens: int | None = None
    ) -> tuple[T, LLMResponse]:
        base = list(messages)
        response_format: dict[str, Any]
        if self.config.structured_output == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                    "strict": False,  # strict mode cannot express open dicts like action params
                },
            }
        else:
            response_format = {"type": "json_object"}
            base.append(Message(role="user", content=schema_instruction(schema)))

        def send(history: list[Message]) -> LLMResponse:
            return self._send(history, (), response_format, max_tokens)

        return complete_structured(send, base, schema)

    def _send(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_format: dict[str, Any] | None,
        max_tokens: int | None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [_to_litellm(m) for m in messages],
            "timeout": self._timeout_s,
            "num_retries": self._num_retries,
        }
        if tools:
            kwargs["tools"] = [_tool_to_litellm(t) for t in tools]
        if self.config.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.config.reasoning_effort
        if response_format is not None:
            kwargs["response_format"] = response_format
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        started = self._clock()
        try:
            raw = self._completion(**kwargs)
        except openai.OpenAIError as exc:
            status = getattr(exc, "status_code", None)
            detail = f"{type(exc).__name__}" + (f" (status {status})" if status else "")
            raise LLMError(f"model call failed for alias {self.alias!r}: {detail}") from exc
        latency = max(0.0, self._clock() - started)
        return self._parse(raw, kwargs["messages"], latency)

    def _parse(self, raw: Any, sent: list[dict[str, Any]], latency: float) -> LLMResponse:
        choice = raw.choices[0]
        message = choice.message
        text: str = message.content or ""
        calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                raw_arguments=call.function.arguments or "",
                arguments=parse_tool_arguments(call.function.arguments or ""),
            )
            for call in (message.tool_calls or [])
        ]
        usage = getattr(raw, "usage", None)
        if usage is not None and usage.prompt_tokens is not None:
            tokens_in, tokens_out = int(usage.prompt_tokens), int(usage.completion_tokens or 0)
        else:  # provider omitted usage: estimate, so budgets still see the spend
            tokens_in = int(litellm.token_counter(model=self.config.model, messages=sent))
            tokens_out = int(litellm.token_counter(model=self.config.model, text=text))
        return LLMResponse(
            text=text,
            tool_calls=calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd(tokens_in, tokens_out, self.config),
            model=self.config.model,
            latency_s=latency,
            finish_reason=choice.finish_reason,
        )


def _to_litellm(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        out: dict[str, Any] = {"role": "tool", "tool_call_id": message.tool_call_id}
        if message.name is not None:
            out["name"] = message.name
        out["content"] = message.content
        return out
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": call.id,  # unchanged: may carry a Gemini thought signature
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.raw_arguments},
                }
                for call in message.tool_calls
            ],
        }
    return {"role": message.role, "content": message.content}


def _tool_to_litellm(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": json.loads(json.dumps(spec.parameters)),
        },
    }


def _conforms(client: LiteLLMClient) -> LLMClient:
    """Type check only: LiteLLMClient satisfies the LLMClient protocol."""
    return client
