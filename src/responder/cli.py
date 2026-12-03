"""Command-line entry point (`responder`).

Subcommands (`sim`, `run`, `eval`, `report`, `gate`) are added by later tasks.
"""

import typer

app = typer.Typer(
    name="responder",
    help="Verify-first AI incident responder over a simulated system.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """Verify-first AI incident responder over a simulated system."""
