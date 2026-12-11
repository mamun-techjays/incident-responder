"""The self-hosted Langfuse stack (ADR-0012) stays on this machine and commits no secrets.

`deploy/langfuse/docker-compose.yml` is adapted from Langfuse's official file. These checks hold
whatever the upstream layout is:
- every published port listens on 127.0.0.1 only (upstream publishes some on all interfaces);
- every image is pinned, and Langfuse itself is v4.59.0 or later, which SDK v5 needs (MinIO is
  the one exception: upstream uses Chainguard's image, which is published free only as `latest`);
- Langfuse's own telemetry is off;
- every secret comes from the gitignored `deploy/langfuse/.env`: no value or default in the file;
- `.env.example` names every variable the stack reads, with every secret left empty;
- the project and its API keys are created on first boot, from that same file.
"""

import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
STACK = ROOT / "deploy" / "langfuse"
COMPOSE = STACK / "docker-compose.yml"
ENV_EXAMPLE = STACK / ".env.example"
MIN_LANGFUSE = (4, 59, 0)
# Whole name parts: NEXTAUTH_SECRET and REDIS_AUTH are secrets, NEXTAUTH_URL and
# AUTH_DISABLE_SIGNUP are not.
SECRET_NAME = re.compile(
    r"(^|_)(SECRET|PASSWORD|SALT|ENCRYPTION_KEY|ACCESS_KEY|PUBLIC_KEY|TOKEN)(_|$)|_AUTH$"
)
REFERENCE = re.compile(r"\$\{([A-Z0-9_]+)(:?[-?+][^}]*)?\}")
PLAIN_REFERENCE = re.compile(r"\$\{[A-Z0-9_]+(:\?[^}]*)?\}")  # ${NAME} or ${NAME:?why}, no default
UNPINNABLE = {"cgr.dev/chainguard/minio"}  # Chainguard's free images are published only as latest


def _compose() -> dict[str, Any]:
    loaded = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _services() -> dict[str, dict[str, Any]]:
    services = _compose()["services"]
    assert isinstance(services, dict) and services
    return services


def _environment(service: Mapping[str, Any]) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        pairs = (item.split("=", 1) for item in env)
        return {key: value for key, value in pairs}
    return {str(key): "" if value is None else str(value) for key, value in env.items()}


def _repository(service: Mapping[str, Any]) -> str:
    return str(service["image"]).rpartition(":")[0]


def _is_langfuse(service: Mapping[str, Any]) -> bool:
    return "/langfuse/langfuse" in _repository(service)


def _published(service: Mapping[str, Any]) -> Iterator[str | dict[str, Any]]:
    yield from service.get("ports") or []


def _env_example() -> dict[str, str]:
    pairs: dict[str, str] = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            pairs[key.strip()] = value.strip()
    return pairs


def test_every_published_port_listens_on_localhost_only() -> None:
    for name, service in _services().items():
        for port in _published(service):
            if isinstance(port, dict):
                assert port.get("host_ip") == "127.0.0.1", (name, port)
            else:
                assert str(port).startswith("127.0.0.1:"), (name, port)


def test_every_image_is_pinned() -> None:
    for name, service in _services().items():
        image = str(service["image"])
        repository, _, tag = image.rpartition(":")
        assert repository and "/" not in tag, f"{name}: {image} has no tag"
        assert tag != "latest" or repository in UNPINNABLE, f"{name}: {image} is not pinned"


def test_langfuse_is_a_v4_release_the_sdk_supports() -> None:
    tags = {str(s["image"]).rpartition(":")[2] for s in _services().values() if _is_langfuse(s)}

    assert len(tags) == 1, f"web and worker must run the same release: {sorted(tags)}"
    tag = tags.pop()
    assert re.fullmatch(r"\d+\.\d+\.\d+", tag), f"{tag}: pin an exact release"
    assert tuple(int(part) for part in tag.split(".")) >= MIN_LANGFUSE


def test_langfuse_telemetry_is_off() -> None:
    for name, service in _services().items():
        if _is_langfuse(service):
            assert _environment(service).get("TELEMETRY_ENABLED", "").lower() == "false", name


def test_no_secret_is_written_into_the_compose_file() -> None:
    text = COMPOSE.read_text(encoding="utf-8")
    for name, service in _services().items():
        for key, value in _environment(service).items():
            if SECRET_NAME.search(key):
                assert PLAIN_REFERENCE.fullmatch(value), f"{name}: {key} must come from .env"
    for match in REFERENCE.finditer(text):
        variable, default = match.group(1), match.group(2) or ""
        if SECRET_NAME.search(variable):
            assert not default.startswith((":-", "-")), f"{variable} has a default in the file"
    assert not re.search(r"://[^:/\s]+:(?!\$\{)[^@\s]+@", text), "a URL holds a literal password"


def test_the_example_env_names_every_variable_with_no_secret_values() -> None:
    example = _env_example()
    used = {match.group(1) for match in REFERENCE.finditer(COMPOSE.read_text(encoding="utf-8"))}

    assert used <= set(example), f"missing from .env.example: {sorted(used - set(example))}"
    leaked = [key for key, value in example.items() if SECRET_NAME.search(key) and value]
    assert not leaked, f"secrets with a value in .env.example: {leaked}"


def test_the_project_and_its_keys_exist_on_first_boot() -> None:
    web = [_environment(s) for s in _services().values() if _repository(s).endswith("/langfuse")]
    assert len(web) == 1
    for key in ("LANGFUSE_INIT_PROJECT_PUBLIC_KEY", "LANGFUSE_INIT_PROJECT_SECRET_KEY"):
        assert PLAIN_REFERENCE.fullmatch(web[0].get(key, "")), key


def test_the_stack_env_file_is_gitignored() -> None:
    patterns = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert ".env" in patterns, "an unanchored `.env` ignores deploy/langfuse/.env too"
    assert ".env.*" in patterns and "!.env.example" in patterns


@pytest.mark.parametrize("recipe", ["langfuse-env", "langfuse-up", "langfuse-down"])
def test_the_just_recipes_use_the_stack_and_its_env_file(recipe: str) -> None:
    justfile = (ROOT / "justfile").read_text(encoding="utf-8")
    body = re.search(rf"^{recipe}:.*\n((?:[ \t]+.*\n?)+)", justfile, re.M)

    assert body, f"no `just {recipe}`"
    assert "deploy/langfuse" in body.group(1)
