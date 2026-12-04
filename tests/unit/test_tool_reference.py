"""The README's tool reference is rendered from the specs the model is given, not hand-copied."""

import re
from pathlib import Path

from responder.tools.read_tools import read_only_registry
from responder.tools.reference import tool_reference
from responder.types import ToolSpec

README = Path(__file__).resolve().parents[2] / "README.md"
TOOLS_BLOCK = re.compile(r"<!-- tools:start[^>]*-->\n(.*?)<!-- tools:end -->", re.S)


def test_every_tool_and_argument_is_in_the_reference() -> None:
    specs = read_only_registry().specs()
    reference = tool_reference(specs)

    for spec in specs:
        assert f"#### `{spec.name}`" in reference
        assert spec.description.replace("*", "\\*") in reference  # the model's own words
        properties = spec.parameters["properties"]
        assert isinstance(properties, dict)
        for argument in properties:
            assert f"| `{argument}` |" in reference


def test_argument_rows_show_type_required_and_default() -> None:
    spec = ToolSpec(
        name="probe",
        description="A probe.",
        parameters={
            "type": "object",
            "properties": {
                "service": {"enum": ["api", "db"], "type": "string", "description": "Which."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                "query": {"type": "string", "maxLength": 200, "description": "a | b"},
            },
            "required": ["service"],
        },
    )

    rows = [line for line in tool_reference([spec]).splitlines() if line.startswith("| `")]

    assert rows == [
        "| `service` | one of `api`, `db` | yes | Which. |",
        "| `limit` | integer, 1 to 50 | no | Default `10`. |",
        "| `query` | string, up to 200 chars | no | a \\| b |",
    ]


def test_readme_shows_the_current_tool_reference() -> None:
    blocks = TOOLS_BLOCK.findall(README.read_text(encoding="utf-8"))

    assert blocks == [tool_reference(read_only_registry().specs())], (
        "The README's tool reference is out of date. Run `just tools` and paste the output "
        "between the <!-- tools:start --> and <!-- tools:end --> markers."
    )
