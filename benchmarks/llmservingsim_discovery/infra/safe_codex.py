"""Run an authenticated Codex command without persisting its API key."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from benchmarks.llmservingsim_discovery.costs import build_usage_record

from .budget import reserve as reserve_v1
from .budget import settle as settle_v1
from .permission_profile import PROFILE_NAME, write_profile
from .secret_safety import (
    assert_secret_absent,
    redact_argv,
    redact_text,
    safe_subprocess_environment,
)

_TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)

_CODEX_HOME_CLEANUP_ATTEMPTS = 100
_CODEX_HOME_CLEANUP_INTERVAL_SECONDS = 0.05
_CODEX_HOME_ABSENT_CHECKS = 40  # Two continuous seconds at the interval above.


def _remove_private_codex_home(path: Path, *, parent: Path) -> None:
    """Remove a private CODEX_HOME despite short-lived late cache writes."""

    resolved_parent = parent.resolve()
    if path.parent.resolve() != resolved_parent or not path.name.startswith(
        "codex-home-"
    ):
        raise ValueError("private CODEX_HOME is outside its task-local parent")
    absent_checks = 0
    for _ in range(_CODEX_HOME_CLEANUP_ATTEMPTS):
        if path.is_symlink():
            raise PermissionError("private CODEX_HOME was replaced by a symlink")
        if path.exists():
            metadata = path.lstat()
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.getuid()
                or stat.S_IMODE(metadata.st_mode) != 0o700
            ):
                raise PermissionError("private CODEX_HOME has unsafe ownership or type")
            auth_json = path / "auth.json"
            if auth_json.is_symlink():
                raise PermissionError("private Codex credential was replaced by a symlink")
            try:
                auth_metadata = auth_json.lstat()
            except FileNotFoundError:
                pass
            else:
                if (
                    not stat.S_ISREG(auth_metadata.st_mode)
                    or auth_metadata.st_uid != os.getuid()
                ):
                    raise PermissionError(
                        "private Codex credential has unsafe ownership or type"
                    )
                with suppress(FileNotFoundError):
                    auth_json.unlink()
                if auth_json.exists() or auth_json.is_symlink():
                    raise RuntimeError("private Codex credential removal failed")
            try:
                shutil.rmtree(path)
            except FileNotFoundError:
                pass
            except OSError as error:
                if error.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                    raise RuntimeError("private CODEX_HOME cleanup failed") from None
            absent_checks = 0
        else:
            absent_checks += 1
            if absent_checks >= _CODEX_HOME_ABSENT_CHECKS:
                return
        time.sleep(_CODEX_HOME_CLEANUP_INTERVAL_SECONDS)
    raise RuntimeError("private CODEX_HOME did not quiesce during cleanup")


@contextmanager
def _private_codex_home(local_tmp: Path) -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="codex-home-", dir=local_tmp))
    os.chmod(path, 0o700)
    try:
        yield path
    finally:
        _remove_private_codex_home(path, parent=local_tmp)


def _write_private_log(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    encoded = (
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.incoming-"
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb", closefd=False) as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
        os.close(descriptor)
        descriptor = -1
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != encoded:
                raise FileExistsError(
                    "a different authenticated job log exists"
                ) from None
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def _parse_one_turn_usage(output: str) -> dict[str, object]:
    completed: list[dict[str, int]] = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        event_type = event.get("type") or event.get("method")
        if event_type not in {"turn.completed", "turn/completed"}:
            continue
        usage = event.get("usage")
        if usage is None and isinstance(event.get("params"), dict):
            usage = event["params"].get("usage")
        if not isinstance(usage, dict):
            raise ValueError("completed Codex turn lacks a usage object")
        parsed: dict[str, int] = {}
        for field in _TOKEN_FIELDS:
            value = usage.get(field, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Codex usage {field} must be a nonnegative integer")
            parsed[field] = value
        if parsed["cached_input_tokens"] > parsed["input_tokens"]:
            raise ValueError("cached input tokens exceed total input tokens")
        if parsed["reasoning_output_tokens"] > parsed["output_tokens"]:
            raise ValueError("reasoning tokens exceed total output tokens")
        completed.append(parsed)
    if len(completed) != 1:
        raise ValueError("authenticated command must contain exactly one completed turn")
    usage = completed[0]
    return build_usage_record(
        usage,
        codex_transcript_sha256=hashlib.sha256(output.encode()).hexdigest(),
    )


def _read_private_secret(path: Path) -> str:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode != 0o600:
        raise PermissionError(f"API-key file must have mode 0600, found {mode:04o}")
    if path.stat().st_uid != os.getuid():
        raise PermissionError("API-key file must be owned by the Slurm job user")
    value = path.read_text(encoding="utf-8").strip()
    if len(value) < 16 or "\n" in value:
        raise ValueError("API-key file does not contain one plausible key")
    return value


def run_authenticated(
    *,
    codex: Path,
    secret_file: Path,
    ledger: Path,
    stage: str,
    episode_id: str,
    reservation_usd: str,
    local_tmp: Path,
    log_path: Path,
    command: list[str],
    sensitive_value_files: list[Path] | None = None,
    trusted_pythonpath: Path | None = None,
    command_timeout_seconds: float = 2400,
    permission_profile: str | None = None,
    budget_profile: str = "v1",
) -> int:
    if (
        not os.environ.get("SLURM_JOB_ID")
        or not os.environ.get("SLURM_TMPDIR")
        or not os.environ.get("EVIDENCETREE_TASK_TMPDIR")
    ):
        raise RuntimeError("authenticated Codex must run inside a Slurm allocation")
    task_tmp = Path(os.environ["EVIDENCETREE_TASK_TMPDIR"]).resolve()
    if not local_tmp.resolve().is_relative_to(task_tmp):
        raise ValueError("local_tmp must remain under $EVIDENCETREE_TASK_TMPDIR")
    if command_timeout_seconds <= 0:
        raise ValueError("authenticated command timeout must be positive")
    if permission_profile not in {None, PROFILE_NAME}:
        raise ValueError("authenticated runner only accepts the reviewed profile")
    if budget_profile == "v1":
        reserve_budget = reserve_v1
        settle_budget = settle_v1
    elif budget_profile == "v2":
        from benchmarks.llmservingsim_discovery_v2.budget import (
            reserve as reserve_v2,
        )
        from benchmarks.llmservingsim_discovery_v2.budget import (
            settle as settle_v2,
        )

        reserve_budget = reserve_v2
        settle_budget = settle_v2
    else:
        raise ValueError("budget_profile must be 'v1' or 'v2'")
    secret = _read_private_secret(secret_file)
    sensitive_values = [secret]
    for value_file in sensitive_value_files or []:
        if stat.S_IMODE(value_file.stat().st_mode) & 0o077:
            raise PermissionError("sensitive-value file must not be group/world accessible")
        sensitive_values.extend(
            line.strip()
            for line in value_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    assert_secret_absent(command, sensitive_values)
    if trusted_pythonpath is not None:
        trusted_pythonpath = trusted_pythonpath.resolve()
        if not trusted_pythonpath.is_dir():
            raise ValueError("trusted PYTHONPATH must be an existing directory")
        assert_secret_absent(str(trusted_pythonpath), sensitive_values)
    reserve_budget(ledger, stage, episode_id, reservation_usd)
    return_code = 1
    login_output = ""
    command_output = ""
    model_usage: dict[str, object] | None = None
    usage_error = ""
    permission_record: dict[str, object] | None = None
    local_tmp.mkdir(parents=True, exist_ok=True)
    try:
        with _private_codex_home(local_tmp) as codex_home:
            environment = safe_subprocess_environment()
            environment.update(
                {
                    "CODEX_HOME": str(codex_home),
                    "OTEL_SDK_DISABLED": "true",
                    "CODEX_DISABLE_ANALYTICS": "1",
                }
            )
            if trusted_pythonpath is not None:
                # This is the only ambient path admitted into the campaign
                # runner. It contains reviewed code, never provider resources.
                environment["PYTHONPATH"] = str(trusted_pythonpath)
            login = subprocess.run(
                [
                    str(codex),
                    "login",
                    "--with-api-key",
                    "-c",
                    "features.plugins=false",
                    "-c",
                    "features.multi_agent=false",
                ],
                input=secret + "\n",
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                env=environment,
                timeout=60,
            )
            # Drop the only in-memory key reference before the agent command.
            login_output = redact_text(login.stdout, sensitive_values)
            secret = ""
            if login.returncode != 0:
                raise RuntimeError(f"Codex API-key login failed: {login_output[-1000:]}")
            auth_json = codex_home / "auth.json"
            if auth_json.exists():
                os.chmod(auth_json, 0o600)
            if permission_profile is not None:
                permission_record = write_profile(codex_home / "config.toml")
            try:
                completed = subprocess.run(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                    env=environment,
                    timeout=command_timeout_seconds,
                )
                command_output = redact_text(completed.stdout, sensitive_values)
                return_code = completed.returncode
            except subprocess.TimeoutExpired as error:
                partial = error.stdout or ""
                if isinstance(partial, bytes):
                    partial = partial.decode("utf-8", errors="replace")
                command_output = redact_text(partial, sensitive_values)
                return_code = 124
                usage_error = "authenticated command exceeded its fixed timeout"
            if return_code == 0:
                try:
                    model_usage = _parse_one_turn_usage(command_output)
                except ValueError as error:
                    usage_error = str(error)
                    return_code = 65
    finally:
        # Conservatively charge the full reservation, including failed jobs. A
        # task retry therefore cannot silently create additional authorization.
        settle_budget(ledger, stage, episode_id)
        record = {
            "schema_version": "evidencetree.codex-job-log.v1",
            "stage": stage,
            "episode_id": episode_id,
            "command_redacted": redact_argv(command, sensitive_values),
            "return_code": return_code,
            "login_output_redacted": login_output,
            "output_redacted": command_output,
            "output_sha256": hashlib.sha256(command_output.encode()).hexdigest(),
            "model_usage": model_usage,
            "usage_error": usage_error or None,
            "permission_profile": permission_record,
        }
        assert_secret_absent(record, sensitive_values)
        _write_private_log(log_path, record)
    return return_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codex", type=Path, required=True)
    parser.add_argument("--secret-file", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "full"), required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--reservation-usd", required=True)
    parser.add_argument("--local-tmp", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--sensitive-value-file", type=Path, action="append", default=[])
    parser.add_argument("--trusted-pythonpath", type=Path)
    parser.add_argument("--command-timeout-seconds", type=float, default=2400)
    parser.add_argument("--permission-profile", choices=(PROFILE_NAME,))
    parser.add_argument("--budget-profile", choices=("v1", "v2"), default="v1")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command[:1] == ["--"]:
        command.pop(0)
    if not command:
        raise ValueError("authenticated command is required after --")
    return run_authenticated(
        codex=args.codex.resolve(),
        secret_file=args.secret_file.resolve(),
        ledger=args.ledger.resolve(),
        stage=args.stage,
        episode_id=args.episode_id,
        reservation_usd=args.reservation_usd,
        local_tmp=args.local_tmp.resolve(),
        log_path=args.log.resolve(),
        command=command,
        sensitive_value_files=[path.resolve() for path in args.sensitive_value_file],
        trusted_pythonpath=(
            None if args.trusted_pythonpath is None else args.trusted_pythonpath.resolve()
        ),
        command_timeout_seconds=args.command_timeout_seconds,
        permission_profile=args.permission_profile,
        budget_profile=args.budget_profile,
    )


if __name__ == "__main__":
    raise SystemExit(main())
