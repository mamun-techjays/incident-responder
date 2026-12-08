"""Typed errors (ENGINEERING A4). All in one module; catch narrowly, never swallow."""

from typing import TYPE_CHECKING, Literal

from responder.types import ToolErrorCode

if TYPE_CHECKING:
    from responder.llm.client import LLMResponse

BudgetLimit = Literal[
    "max_tool_calls", "max_llm_calls", "max_tokens", "max_cost_usd", "max_fix_attempts"
]


class ResponderError(Exception):
    """Base class for every error this package raises on purpose."""


class SimError(ResponderError):
    """The simulator was asked for something that does not exist or is not supported."""


class ToolError(ResponderError):
    """A tool call failed in a way the model should be told about; becomes a `ToolFailure`."""

    def __init__(self, code: ToolErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: ToolErrorCode = code
        self.message = message


class ConfigError(ResponderError):
    """A config file is missing or invalid, or names an alias that does not exist."""


class LLMError(ResponderError):
    """A model call failed (provider error, or a fake script that ran out)."""


class StructuredOutputError(LLMError):
    """The model's reply still did not match the schema after the allowed repairs.

    `response` totals every attempt, so budgets can still charge what was spent.
    """

    def __init__(self, message: str, response: "LLMResponse") -> None:
        super().__init__(message)
        self.response = response


class BudgetExceeded(ResponderError):
    """A run hit one of its budgets (SPEC §5.8). The agent escalates with reason "budget"."""

    def __init__(self, limit: BudgetLimit, used: float, allowed: float) -> None:
        super().__init__(f"budget exceeded: {limit} (used {used:g} of {allowed:g})")
        self.limit: BudgetLimit = limit


class AgentError(ResponderError):
    """The agent graph reached a state its routing rules out: a bug, not a model failure."""


class ApprovalError(ResponderError):
    """Something tried to execute an action the approval gate did not approve (SPEC §5.1)."""


class BrokerError(ResponderError):
    """A broker token was forged, reused, expired, or does not match the action (SPEC §5.1)."""
