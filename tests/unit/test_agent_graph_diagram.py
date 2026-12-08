"""The README's agent graph is LangGraph's own drawing of the compiled graph, not a hand copy."""

import re
from pathlib import Path

from responder.agent.graph import mermaid_diagram

README = Path(__file__).resolve().parents[2] / "README.md"
MERMAID_BLOCK = re.compile(r"```mermaid\n(.*?)```", re.S)
ROUTES = (
    "__start__ --> triage;",
    "triage -.-> investigate;",
    "triage -.-> escalate;",  # a secret found while triaging stops the run (T2.8)
    "investigate -.-> investigate;",
    "investigate -.-> diagnose;",
    "investigate -.-> escalate;",
    "diagnose -.-> propose;",
    "diagnose -.-> escalate;",
    "propose -.-> approve;",
    "propose -.-> escalate;",
    "approve -.-> apply;",
    "approve -.-> escalate;",
    "apply -.-> verify;",
    "apply -.-> escalate;",
    "verify -.-> finalize;",
    "verify -.-> investigate;",  # a fix that did not clear the alert: look again
    "verify -.-> escalate;",
    "finalize --> __end__;",
    "escalate --> __end__;",
)


def _edges(diagram: str) -> list[str]:
    return sorted(line.strip() for line in diagram.splitlines() if "->" in line)


def test_diagram_draws_every_route_the_agent_can_take_and_no_other() -> None:
    assert _edges(mermaid_diagram()) == sorted(ROUTES)


def test_diagram_marks_routing_decisions_as_conditional() -> None:
    """Dotted edges come from `route_after_*`; solid ones are fixed."""
    conditional = [edge for edge in _edges(mermaid_diagram()) if "-.->" in edge]

    sources = {edge.split()[0] for edge in conditional}
    assert sources == {
        "triage",
        "investigate",
        "diagnose",
        "propose",
        "approve",
        "apply",
        "verify",
    }


def test_only_verify_leads_to_finalize() -> None:
    into_finalize = [e for e in _edges(mermaid_diagram()) if e.endswith("finalize;")]

    assert into_finalize == ["verify -.-> finalize;"]


def test_readme_shows_the_diagram_langgraph_draws() -> None:
    blocks = MERMAID_BLOCK.findall(README.read_text(encoding="utf-8"))

    assert blocks == [mermaid_diagram()], (
        "The README's agent graph is out of date. Run `just graph` and paste the output into the "
        "```mermaid block under 'How it works'."
    )
