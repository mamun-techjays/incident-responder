"""The README's tool reference, rendered from the exact specs the model is given (`just tools`).

Each tool's description is the model's text word for word (Markdown characters escaped), and
each argument row comes from the JSON schema sent with it, so the reference cannot drift from what
the model sees. A test fails if the README copy is out of date.
"""

from collections.abc import Sequence

from pydantic import JsonValue

from responder.types import ToolSpec


def tool_reference(specs: Sequence[ToolSpec]) -> str:
    """Markdown: per tool, its description and a table of its arguments."""
    lines: list[str] = []
    for spec in specs:
        lines += [
            f"#### `{spec.name}`",
            "",
            _markdown(spec.description),
            "",
            "| Argument | Type | Required | Description |",
            "| --- | --- | --- | --- |",
        ]
        properties = spec.parameters.get("properties")
        required = spec.parameters.get("required")
        if isinstance(properties, dict):
            for name, schema in properties.items():
                if not isinstance(schema, dict):
                    continue
                needed = "yes" if isinstance(required, list) and name in required else "no"
                lines.append(f"| `{name}` | {_type(schema)} | {needed} | {_description(schema)} |")
        lines.append("")
    return "\n".join(lines)


def _type(schema: dict[str, JsonValue]) -> str:
    enum = schema.get("enum")
    if isinstance(enum, list):
        return "one of " + ", ".join(f"`{value}`" for value in enum)
    kind = str(schema.get("type", "any"))
    low, high = schema.get("minimum"), schema.get("maximum")
    if low is not None and high is not None:
        return f"{kind}, {low} to {high}"
    if low is not None:
        return f"{kind}, at least {low}"
    longest = schema.get("maxLength")
    if longest is not None:
        return f"{kind}, up to {longest} chars"
    return kind


def _description(schema: dict[str, JsonValue]) -> str:
    text = _markdown(str(schema.get("description", "")))
    if "default" in schema:
        text += f" Default `{schema['default']}`."
    return text.strip()


def _markdown(text: str) -> str:
    """The model's text, shown literally: `*` would otherwise turn `***redacted***` bold."""
    return text.replace("*", "\\*").replace("|", "\\|")
