"""Write deploy/langfuse/.env for the local Langfuse stack (ADR-0012): `just langfuse-env`.

Every empty value in .env.example gets a fresh random secret. Values already set there are kept.
Secrets are never printed. An existing .env is never overwritten, because the stack's data
volumes keep the passwords they were first created with.

This is setup tooling a person runs once. It is not part of the responder package, and the
agent never reaches it.
"""

import os
import secrets
import sys
from collections.abc import Callable
from pathlib import Path

Secret = Callable[[], str]


def _hex() -> str:
    return secrets.token_hex(32)  # also safe inside a URL, e.g. DATABASE_URL's password


def _password() -> str:
    # Langfuse's sign-in asks for a letter, a digit and a symbol.
    return f"Lf{secrets.randbelow(10)}-{secrets.token_hex(12)}"


EXISTS = """{target} already exists, so it was left as it is.
To start over with new secrets, delete the stack and its data first:
  docker compose -f deploy/langfuse/docker-compose.yml --env-file deploy/langfuse/.env down -v
then delete {target} and run `just langfuse-env` again."""

SHAPES: dict[str, Secret] = {
    "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": lambda: f"pk-lf-{secrets.token_hex(16)}",
    "LANGFUSE_INIT_PROJECT_SECRET_KEY": lambda: f"sk-lf-{secrets.token_hex(16)}",
    "LANGFUSE_INIT_USER_PASSWORD": _password,
}


def render(example: str) -> str:
    """Fill every empty `KEY=` line of the example; keep comments and set values as they are."""
    lines = []
    for line in example.splitlines():
        key, sep, value = line.partition("=")
        if sep and not value.strip() and not key.lstrip().startswith("#"):
            line = f"{key}={SHAPES.get(key.strip(), _hex)()}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def main(stack: Path) -> int:
    target = stack / ".env"
    content = render((stack / ".env.example").read_text(encoding="utf-8"))
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print(EXISTS.format(target=target), file=sys.stderr)
        return 1
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)
    print(f"Wrote {target} with fresh secrets (readable by you only).")
    print("Next: `just langfuse-up`, then sign in at http://localhost:3000 with the")
    print("LANGFUSE_INIT_USER_EMAIL and LANGFUSE_INIT_USER_PASSWORD written there.")
    print("To export runs, set in the project's .env: RESPONDER_LANGFUSE=1,")
    print("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY (the two LANGFUSE_INIT_PROJECT_* keys).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parent))
