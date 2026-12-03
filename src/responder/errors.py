"""Typed errors (ENGINEERING A4). All in one module; catch narrowly, never swallow."""

from responder.types import ToolErrorCode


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
