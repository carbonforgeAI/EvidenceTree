"""Fail-closed redaction helpers for scheduler and Codex wrappers."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping

_SECRET_NAME = re.compile(
    r"(?:api[_-]?key|access[_-]?token|auth(?:orization)?|credential|password|secret)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(?i)(?:bearer\s+)[A-Za-z0-9._~+/=-]+|(?:sk|sess)-[A-Za-z0-9_-]{12,}"
)


def redact_text(text: str, explicit_secrets: Iterable[str] = ()) -> str:
    redacted = text
    for secret in sorted(
        (value for value in explicit_secrets if value), key=len, reverse=True
    ):
        redacted = redacted.replace(secret, "<redacted>")
    return _SECRET_VALUE.sub("<redacted>", redacted)


def redact_argv(argv: Iterable[str], explicit_secrets: Iterable[str] = ()) -> list[str]:
    values = list(argv)
    redacted: list[str] = []
    hide_next = False
    for value in values:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        if value.startswith("--") and "=" in value:
            name, assigned = value.split("=", 1)
            redacted.append(f"{name}=<redacted>" if _SECRET_NAME.search(name) else value)
            continue
        redacted.append(redact_text(value, explicit_secrets))
        if _SECRET_NAME.search(value):
            hide_next = True
    return redacted


def safe_subprocess_environment(
    source: Mapping[str, str] | None = None, *, keep: Iterable[str] = ()
) -> dict[str, str]:
    """Return a minimal environment that cannot inherit ambient credentials."""

    source = source or os.environ
    allowed = {
        "HOME",
        "LANG",
        "LC_ALL",
        "PATH",
        "TMPDIR",
        "USER",
        "SINGULARITY_CACHEDIR",
        "SINGULARITY_TMPDIR",
        "APPTAINER_CACHEDIR",
        "APPTAINER_TMPDIR",
    }
    allowed.update(keep)
    return {
        key: value
        for key, value in source.items()
        if key in allowed and not _SECRET_NAME.search(key)
    }


def assert_secret_absent(value: object, secrets: Iterable[str]) -> None:
    rendered = str(value)
    for secret in secrets:
        if secret and secret in rendered:
            raise ValueError("secret material would be persisted or logged")
    if _SECRET_VALUE.search(rendered):
        raise ValueError("credential-like material would be persisted or logged")
