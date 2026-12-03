"""Typed errors (ENGINEERING A4). All in one module; catch narrowly, never swallow."""


class ResponderError(Exception):
    """Base class for every error this package raises on purpose."""


class SimError(ResponderError):
    """The simulator was asked for something that does not exist or is not supported."""
