"""Runbook skills (SPEC §5.4): `runbooks/<slug>/SKILL.md`, loaded only through `load_runbook`.

A runbook is a markdown file with YAML frontmatter holding `name` (the folder's slug) and
`description` (the symptoms it is for, never the answer). The library reads every runbook once,
when it is built, and refuses anything unexpected with a `ConfigError`, so a bad file fails at
start-up and never mid-run:
- a folder name that is not a slug (lower-case letters, digits and `-`, at most 48 characters);
- a symlinked folder or file, or a path that resolves outside the runbooks folder;
- missing or extra frontmatter fields, or a `name` that is not the folder's slug;
- a description over 300 characters, or a body over 4 KB (UTF-8).

Runbook text is still treated as untrusted data when it reaches the model, like any tool result.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

from responder.errors import ConfigError
from responder.types import RunbookInfo, RunbookText

SLUG: Final = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
MAX_BODY_BYTES: Final = 4096
MAX_DESCRIPTION_CHARS: Final = 300
SKILL_FILE: Final = "SKILL.md"
DEFAULT_RUNBOOKS_DIR: Final = Path(__file__).resolve().parents[3] / "runbooks"
_FRONTMATTER: Final = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Runbook:
    name: str
    description: str
    body: str


class RunbookLibrary:
    """The runbooks in one folder, read and checked once."""

    def __init__(self, root: Path = DEFAULT_RUNBOOKS_DIR) -> None:
        if not root.is_dir():
            raise ConfigError(f"runbooks folder {root} does not exist")
        resolved_root = root.resolve()
        books: dict[str, Runbook] = {}
        for folder in sorted(root.iterdir()):
            if folder.name.startswith(".") or not folder.is_dir():
                continue
            books[folder.name] = _read(folder, resolved_root)
        self._books = books

    def names(self) -> list[str]:
        return list(self._books)

    def index(self) -> list[RunbookInfo]:
        return [RunbookInfo(name=b.name, description=b.description) for b in self._books.values()]

    def get(self, name: str) -> RunbookText | None:
        """The runbook called `name`, or None. Only exact slugs of loaded runbooks match."""
        book = self._books.get(name) if SLUG.fullmatch(name) else None
        if book is None:
            return None
        return RunbookText(name=book.name, description=book.description, body=book.body)


def _read(folder: Path, root: Path) -> Runbook:
    if not SLUG.fullmatch(folder.name):
        raise ConfigError(f"runbook folder {folder.name!r} is not a slug (a-z, 0-9, '-')")
    path = folder / SKILL_FILE
    if folder.is_symlink() or path.is_symlink():
        raise ConfigError(f"runbook {folder.name!r} is a symlink; runbooks must be plain files")
    if not path.is_file():
        raise ConfigError(f"runbook {folder.name!r} has no {SKILL_FILE}")
    if not path.resolve().is_relative_to(root):
        raise ConfigError(f"runbook {folder.name!r} resolves outside the runbooks folder")
    match = _FRONTMATTER.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise ConfigError(f"runbook {folder.name!r} needs YAML frontmatter between '---' lines")
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise ConfigError(f"runbook {folder.name!r} has invalid frontmatter: {exc}") from exc
    if not isinstance(meta, dict) or set(meta) != {"name", "description"}:
        raise ConfigError(
            f"runbook {folder.name!r} frontmatter must hold exactly name, description"
        )
    name, description = meta["name"], meta["description"]
    if name != folder.name:
        raise ConfigError(f"runbook {folder.name!r} is named {name!r}; use the folder's slug")
    if not isinstance(description, str) or not 0 < len(description) <= MAX_DESCRIPTION_CHARS:
        raise ConfigError(
            f"runbook {folder.name!r} needs a description of 1-{MAX_DESCRIPTION_CHARS} characters"
        )
    body = match.group(2).strip()
    if len(body.encode("utf-8")) > MAX_BODY_BYTES:
        raise ConfigError(f"runbook {folder.name!r} body is over {MAX_BODY_BYTES} bytes")
    return Runbook(name=name, description=description.strip(), body=body)
