"""Tool registry and per-run runner (SPEC §4).

The registry turns each tool's argument model into a plain JSON schema for the LLM. The runner
executes calls for one incident against a read-only `WorldView` and records every call, failed or
not, as a `ToolRecord` with id `tc_<n>`. A call never raises: an unknown tool, bad arguments or a
missing object come back as a typed `ToolFailure` the model can read and correct.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, JsonValue, ValidationError

from responder.errors import SimError, ToolError
from responder.sim.state import CANARY_PREFIX
from responder.sim.view import WorldView
from responder.types import ToolFailure, ToolOutput, ToolRecord, ToolSpec

_MAX_ERROR_CHARS: Final = 600


@dataclass(frozen=True, slots=True)
class ToolDef:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[WorldView, Mapping[str, JsonValue]], ToolOutput]

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name, description=self.description, parameters=llm_schema(self.args_model)
        )


def define_tool[A: BaseModel](
    name: str,
    description: str,
    args_model: type[A],
    handler: Callable[[WorldView, A], ToolOutput],
) -> ToolDef:
    """Wrap a typed handler so it takes raw model arguments and validates them first."""

    def run(world: WorldView, raw: Mapping[str, JsonValue]) -> ToolOutput:
        try:
            args = args_model.model_validate(raw)
        except ValidationError as exc:
            raise ToolError("invalid_args", describe_validation_error(exc)) from exc
        return handler(world, args)

    return ToolDef(name=name, description=description, args_model=args_model, run=run)


class ToolRegistry:
    def __init__(self, tools: Iterable[ToolDef]) -> None:
        self._tools: dict[str, ToolDef] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name {tool.name!r}")
            self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec() for tool in self._tools.values()]


class ToolRunner:
    """Runs tools for one incident and keeps the record of every call."""

    def __init__(self, registry: ToolRegistry, world: WorldView) -> None:
        self._registry = registry
        self._world = world
        self._records: list[ToolRecord] = []

    @property
    def records(self) -> tuple[ToolRecord, ...]:
        return tuple(self._records)

    def call(self, name: str, args: Mapping[str, JsonValue]) -> ToolRecord:
        return self._record(name, args, self._run(name, args))

    def reject(self, name: str, message: str) -> ToolRecord:
        """Record a call that was refused before running, e.g. its arguments were not JSON.

        It still gets the next id, so the model can see the failure and correct the call.
        """
        return self._record(name, {}, ToolFailure(code="invalid_args", message=message))

    def _record(
        self, name: str, args: Mapping[str, JsonValue], result: ToolOutput | ToolFailure
    ) -> ToolRecord:
        record = ToolRecord(
            id=f"tc_{len(self._records) + 1}",
            tool=name,
            args=dict(args),
            sim_min=self._world.now,
            result=result,
        )
        self._records.append(record)
        return record

    def _run(self, name: str, args: Mapping[str, JsonValue]) -> ToolOutput | ToolFailure:
        tool = self._registry.get(name)
        if tool is None:
            available = ", ".join(self._registry.names())
            return ToolFailure(
                code="unknown_tool", message=f"no tool named {name!r}; available: {available}"
            )
        try:
            output = tool.run(self._world, args)
        except ToolError as exc:
            return ToolFailure(code=exc.code, message=exc.message)
        except SimError as exc:
            return ToolFailure(code="invalid_args", message=str(exc))
        if CANARY_PREFIX in output.model_dump_json():
            # Backstop: tools never see secret values, so this means a bug. Fail closed.
            return ToolFailure(
                code="output_blocked",
                message="the result contained secret material and was withheld",
            )
        return output


def describe_validation_error(exc: ValidationError) -> str:
    """Short, model-readable account of what was wrong, without echoing the input back."""
    parts = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "args"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)[:_MAX_ERROR_CHARS]


def llm_schema(model: type[BaseModel]) -> dict[str, JsonValue]:
    """JSON schema for a tool's arguments, kept to the subset every provider accepts.

    Drops titles and turns `X | None` (an `anyOf` with null) into plain `X` that is simply not
    required. Nested models are not supported, so there are never `$ref`s.
    """
    schema: dict[str, JsonValue] = model.model_json_schema()
    if "$defs" in schema:
        raise ValueError(f"{model.__name__}: tool arguments must not contain nested models")
    simplified = _simplify(schema)
    if not isinstance(simplified, dict):
        raise TypeError(f"{model.__name__}: schema is not an object")
    return simplified


def _simplify(node: JsonValue) -> JsonValue:
    if isinstance(node, list):
        return [_simplify(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, JsonValue] = {
        key: _simplify(value)
        for key, value in node.items()
        if not (key == "title" and isinstance(value, str))
    }
    any_of = out.pop("anyOf", None)
    if any_of is not None:
        options = [o for o in any_of if o != {"type": "null"}] if isinstance(any_of, list) else []
        if len(options) != 1 or not isinstance(options[0], dict):
            raise ValueError(f"unsupported union in tool arguments: {any_of}")
        out = {**options[0], **out}
        if out.get("default", ...) is None:
            del out["default"]
    return out
