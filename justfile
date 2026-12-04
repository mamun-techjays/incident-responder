# Task runner for the Verify-First Incident Responder. Run `just` to list recipes.
# Python tools run through uv, so they always use the versions locked in uv.lock.

# List recipes
default:
    @just --list

# Install dependencies and the git pre-commit hooks
setup:
    uv sync
    uv run pre-commit install

# Lint, typecheck and all offline tests (no network, no API keys)
ci: lint typecheck
    uv run pytest -q -m "not live"

# Fast offline tests only
test:
    uv run pytest -q -m "not live and not slow"

# Ruff lint and format check
lint:
    uv run ruff check .
    uv run ruff format --check .

# mypy, strict on src/
typecheck:
    uv run mypy

# Print the agent graph as LangGraph draws it from the compiled code (Mermaid; offline)
graph:
    @uv run python -c "import sys; from responder.agent.graph import mermaid_diagram; sys.stdout.write(mermaid_diagram())"

# Local Streamlit UI: run an incident or replay a saved trace (ADR-0002)
ui:
    uv run streamlit run src/responder/ui/app.py

# 10 dev scenarios with a real model (needs an API key; costs money). Works from T3.2.
eval-smoke model="primary":
    uv run responder eval --suite v1 --split dev --model {{model}} --limit 10

# Run one suite split for one model (needs an API key; costs money). Works from T3.2.
eval model="primary" split="dev":
    uv run responder eval --suite v1 --split {{split}} --model {{model}}

# Fail if eval metrics fall below evals/thresholds.yaml. Works from T3.6.
eval-gate run="latest":
    uv run responder gate --run {{run}} --thresholds evals/thresholds.yaml
