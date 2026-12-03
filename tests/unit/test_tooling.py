"""Tooling configuration checks (T0.2).

`just ci` excludes `live` tests by marker, so markers must be registered strictly
(a typo would otherwise silently include or exclude tests). mypy must stay strict on src/.
"""

import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_MARKERS = {"unit", "integration", "security", "property", "slow", "live"}


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_pytest_registers_required_markers_strictly() -> None:
    cfg = _pyproject()["tool"]["pytest"]["ini_options"]
    registered = {marker.split(":")[0].strip() for marker in cfg["markers"]}

    assert registered >= REQUIRED_MARKERS
    assert "--strict-markers" in cfg["addopts"]


def test_mypy_is_strict_on_src() -> None:
    cfg = _pyproject()["tool"]["mypy"]

    assert cfg["strict"] is True
    assert cfg["files"] == ["src"]
