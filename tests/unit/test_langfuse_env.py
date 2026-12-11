"""`just langfuse-env` writes the local Langfuse stack's `.env` with fresh secrets (ADR-0012).

The script lives in `deploy/langfuse/`, outside the package: it is tooling a person runs once,
never code the agent can reach. It must fill every secret `.env.example` leaves empty, keep the
rest as written, never print a secret, and never overwrite an existing `.env` (the stack's data
volumes keep the passwords they were created with).
"""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy" / "langfuse" / "make_env.py"
EXAMPLE = ROOT / "deploy" / "langfuse" / ".env.example"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_env", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pairs(text: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            pairs[key] = value
    return pairs


@pytest.fixture
def stack(tmp_path: Path) -> Path:
    (tmp_path / ".env.example").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


def test_every_empty_secret_gets_its_own_random_value(stack: Path) -> None:
    assert _script().main(stack) == 0

    example, written = _pairs(EXAMPLE.read_text()), _pairs((stack / ".env").read_text())
    assert written.keys() == example.keys()
    filled = [key for key, value in example.items() if not value]
    assert filled and all(written[key] for key in filled)
    assert len({written[key] for key in filled}) == len(filled), "two secrets share a value"
    assert all(written[key] == value for key, value in example.items() if value)


def test_secrets_have_the_shapes_langfuse_expects(stack: Path) -> None:
    _script().main(stack)
    written = _pairs((stack / ".env").read_text())

    assert re.fullmatch(r"[0-9a-f]{64}", written["ENCRYPTION_KEY"])
    assert written["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"].startswith("pk-lf-")
    assert written["LANGFUSE_INIT_PROJECT_SECRET_KEY"].startswith("sk-lf-")
    assert re.fullmatch(r"[0-9a-f]+", written["POSTGRES_PASSWORD"]), "it goes inside a URL"
    password = written["LANGFUSE_INIT_USER_PASSWORD"]
    assert len(password) >= 12 and re.search(r"[A-Za-z]", password)
    assert re.search(r"\d", password) and re.search(r"[^A-Za-z0-9]", password)


def test_no_secret_is_printed(stack: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _script().main(stack)
    shown = capsys.readouterr().out
    example, written = _pairs(EXAMPLE.read_text()), _pairs((stack / ".env").read_text())

    assert shown, "it should say what to do next"
    assert not [key for key, value in example.items() if not value and written[key] in shown]


def test_the_file_is_readable_by_its_owner_only(stack: Path) -> None:
    _script().main(stack)

    assert (stack / ".env").stat().st_mode & 0o777 == 0o600


def test_an_existing_env_is_never_overwritten(stack: Path) -> None:
    (stack / ".env").write_text("POSTGRES_PASSWORD=kept\n")

    assert _script().main(stack) == 1
    assert (stack / ".env").read_text() == "POSTGRES_PASSWORD=kept\n"
