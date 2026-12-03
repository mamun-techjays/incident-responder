"""Typed errors (ENGINEERING A4). All in one module; catch narrowly, never swallow."""

from typing import TYPE_CHECKING

from responder.types import ToolErrorCode

if TYPE_CHECKING:
    from responder.llm.client import LLMResponse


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
