"""Smoke tests for the project scaffold (T0.1)."""

from typer.testing import CliRunner


def test_package_imports_and_has_version() -> None:
    import responder

    assert responder.__version__


def test_cli_help_exits_zero_and_prints_usage() -> None:
    from responder.cli import app

    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Usage" in result.output
