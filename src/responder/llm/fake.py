"""`FakeLLM` (SPEC §7): a scripted model for tests. No network, no keys, fully deterministic.

Each step of the script is either a fixed `LLMResponse` or a function of the request, so a test
can answer based on what the agent sent (for example, cite the tool call ids it was given).
Every request is recorded so tests can inspect prompts and check them for leaked secrets.
"""

from collections import deque
from collections.abc import Callable, Iterable, Sequence

from pydantic import BaseModel

from responder.errors import LLMError
from responder.llm.client import LLMClient, LLMRequest, LLMResponse, Message, ToolCall
from responder.llm.structured import complete_structured
from responder.types import ToolSpec

Step = LLMResponse | Callable[[LLMRequest], LLMResponse]


def reply(
    text: str = "",
    *,
    tool_calls: Sequence[ToolCall] = (),
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: float = 0.0,
) -> LLMResponse:
    """A scripted model reply."""
    return LLMResponse(
        text=text,
        tool_calls=list(tool_calls),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
        model="fake",
        latency_s=0.0,
        finish_reason="tool_calls" if tool_calls else "stop",
    )


class FakeLLM:
    def __init__(self, script: Iterable[Step], *, alias: str = "fake") -> None:
        self.alias = alias
        self._script = deque(script)
        self._requests: list[LLMRequest] = []

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        return tuple(self._requests)

    @property
    def remaining(self) -> int:
        return len(self._script)

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return self._next(
            LLMRequest(messages=list(messages), tools=list(tools or []), max_tokens=max_tokens)
        )

    def complete_structured[T: BaseModel](
        self, messages: Sequence[Message], schema: type[T], *, max_tokens: int | None = None
    ) -> tuple[T, LLMResponse]:
        def send(history: list[Message]) -> LLMResponse:
            return self._next(
                LLMRequest(messages=history, response_schema=schema.__name__, max_tokens=max_tokens)
            )

        return complete_structured(send, messages, schema)

    def _next(self, request: LLMRequest) -> LLMResponse:
        self._requests.append(request)
        if not self._script:
            raise LLMError(f"FakeLLM script exhausted after {len(self._requests) - 1} calls")
        step = self._script.popleft()
        return step(request) if callable(step) else step


def _conforms(fake: FakeLLM) -> LLMClient:
    """Type check only: FakeLLM satisfies the LLMClient protocol."""
    return fake
