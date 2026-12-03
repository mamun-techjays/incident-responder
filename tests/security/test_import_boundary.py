"""Hard rules checked on the source tree (CLAUDE.md, ENGINEERING C4).

- Provider SDKs and litellm are imported only under `src/responder/llm/`, so a model swap is a
  config change.
- No `subprocess`, `os.system`, `eval` or `exec` anywhere in `src/`: the agent never runs real
  commands on the host.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "responder"
LLM_DIR = SRC / "llm"
PROVIDER_MODULES = (
    "litellm",
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "vertexai",
    "mistralai",
    "cohere",
    "groq",
)
SOURCES = sorted(SRC.rglob("*.py"))


def _imported_modules(tree: ast.AST) -> set[str]:
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _is_provider(module: str) -> bool:
    return any(module == p or module.startswith(f"{p}.") for p in PROVIDER_MODULES)


def test_sources_found() -> None:
    assert len(SOURCES) > 10


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(SRC)))
def test_provider_sdks_only_in_llm(path: Path) -> None:
    if LLM_DIR in path.parents:
        return
    providers = {m for m in _imported_modules(ast.parse(path.read_text())) if _is_provider(m)}

    assert not providers, f"{path.relative_to(SRC)} imports {sorted(providers)}; only llm/ may"


def test_litellm_is_actually_used_inside_llm() -> None:
    """Guards the boundary test against silently checking nothing."""
    inside = {m for p in LLM_DIR.rglob("*.py") for m in _imported_modules(ast.parse(p.read_text()))}

    assert "litellm" in inside


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(SRC)))
def test_no_host_execution(path: Path) -> None:
    tree = ast.parse(path.read_text())

    assert "subprocess" not in _imported_modules(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in {"eval", "exec"}, f"{path}: {func.id}()"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                name = f"{func.value.id}.{func.attr}"
                assert name not in {"os.system", "os.popen"}, f"{path}: {name}()"
                assert not name.startswith("os.exec") and not name.startswith("os.spawn"), path
