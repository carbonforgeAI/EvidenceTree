"""Create and verify the source-bound two-turn fallback precommit.

No caller-provided source digest is accepted.  The complete immutable staged
source tree is manifested and rechecked at every execution boundary.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

from carbonforge_minilab_host.servingsim.schema import canonical_json

from .two_turn_fallback import (
    TWO_TURN_CAMPAIGN_LABEL,
    TWO_TURN_EXPERIMENTS,
    TWO_TURN_MODEL_CALLS,
    TWO_TURN_POLICY_RUNS,
    TWO_TURN_PRECOMMIT_SCHEMA_VERSION,
    load_two_turn_precommit,
)

TEMPLATE_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-precommit-template.v4"
SOURCE_MANIFEST_SCHEMA_VERSION = "evidencetree.llmservingsim-staged-source-manifest.v1"
LAUNCH_RECEIPT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-launch-receipt.v3"
EVALUATION_LAUNCH_RECEIPT_SCHEMA_VERSION = (
    "evidencetree.llmservingsim-two-turn-evaluation-launch-receipt.v2"
)
FROZEN_EVALUATOR_VERIFICATION_SCHEMA_VERSION = (
    "evidencetree.llmservingsim-frozen-evaluator-source-verification.v1"
)
SCHEDULER_RECEIPT_SCHEMA_VERSION = "evidencetree.llmservingsim-scheduler-receipt.v1"
TEMPLATE_RELATIVE_PATH = Path(
    "slurm/llmservingsim_mcp_pilot/two_turn_fallback_precommit.template.json"
)
GLOBAL_PREREGISTRATION_RELATIVE_PATH = Path(
    "paper/data/llmservingsim/interleaved-global-evaluator-preregistration.json"
)
SCHEDULER_RECEIPT_RELATIVE_PATH = Path(
    "paper/data/llmservingsim/interleaved-scheduler-preexecution-receipt.json"
)
PRIMARY_INCOMPLETE_RELATIVE_PATH = Path(
    "paper/data/llmservingsim/interleaved-primary-incomplete-receipt.json"
)
EVALUATOR_SOURCE_COMMITMENT_RELATIVE_PATH = Path(
    "paper/data/llmservingsim/interleaved-evaluator-source-commitment.json"
)
EVALUATOR_SOURCE_TREE_RECEIPT_RELATIVE_PATH = Path(
    "paper/data/llmservingsim/interleaved-evaluator-source-full-tree-receipt.json"
)
EVALUATOR_SOURCE_MANIFEST_RELATIVE_PATH = Path(
    "paper/data/llmservingsim/interleaved-evaluator-source-full-tree-preexecution.sha256"
)
FALLBACK_RUNNER_RELATIVE_PATH = Path(
    "slurm/llmservingsim_mcp_pilot/run_two_turn_fallback.py"
)
INTERLEAVED_RUNNER_MODULE = (
    "slurm.llmservingsim_mcp_pilot.run_interleaved_scientist"
)
INTERLEAVED_RUNNER_RELATIVE_PATH = Path(
    "slurm/llmservingsim_mcp_pilot/run_interleaved_scientist.py"
)
REQUIRED_SOURCE_FILES = (
    Path("pyproject.toml"),
    Path("benchmarks/llmservingsim_mcp_pilot/two_turn_fallback.py"),
    Path("benchmarks/llmservingsim_mcp_pilot/prepare_two_turn_precommit.py"),
    Path("benchmarks/llmservingsim_mcp_pilot/two_turn_bundle_audit.py"),
    Path("benchmarks/llmservingsim_mcp_pilot/interleaved_campaign.py"),
    Path("benchmarks/llmservingsim_mcp_pilot/interleaved_oracle.py"),
    Path("benchmarks/llmservingsim_mcp_pilot/published_bundle_audit.py"),
    FALLBACK_RUNNER_RELATIVE_PATH,
    Path("slurm/llmservingsim_mcp_pilot/two_turn_fallback.sbatch"),
    Path("slurm/llmservingsim_mcp_pilot/submit_two_turn_fallback.sh"),
    Path("slurm/llmservingsim_mcp_pilot/audit_two_turn_fallback.sbatch"),
    Path("slurm/llmservingsim_mcp_pilot/reduce_two_turn_fallback_evaluator.sbatch"),
    Path("slurm/llmservingsim_mcp_pilot/score_two_turn_fallback.sbatch"),
    Path("slurm/llmservingsim_mcp_pilot/submit_two_turn_fallback_evaluation.sh"),
    INTERLEAVED_RUNNER_RELATIVE_PATH,
    Path("slurm/llmservingsim/common.sh"),
    Path("src/evidence_tree/__init__.py"),
    TEMPLATE_RELATIVE_PATH,
    GLOBAL_PREREGISTRATION_RELATIVE_PATH,
    SCHEDULER_RECEIPT_RELATIVE_PATH,
    PRIMARY_INCOMPLETE_RELATIVE_PATH,
    EVALUATOR_SOURCE_COMMITMENT_RELATIVE_PATH,
    EVALUATOR_SOURCE_TREE_RECEIPT_RELATIVE_PATH,
    EVALUATOR_SOURCE_MANIFEST_RELATIVE_PATH,
)
EVALUATOR_OUTPUT_RELATIVE_PATHS = (
    Path("interleaved-evaluator/cells"),
    Path("interleaved-evaluator/evaluator-bank.json"),
    Path("interleaved-evaluator/interleaved-score.json"),
)
EVALUATOR_INCOMING_GLOBS = (
    "interleaved-evaluator/cells/.cell-*.json.incoming-*",
    "interleaved-evaluator/.evaluator-bank.json.incoming-*",
    "interleaved-evaluator/.interleaved-score.json.incoming-*",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_object(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _lower_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _exact_afterok_job_ids(value: object, *, count: int) -> tuple[str, ...]:
    """Parse exact colon-separated job-ID tokens without substring matching."""

    if not isinstance(value, str):
        raise ValueError("evaluator dependency must be a string")
    parts = value.split(":")
    if (
        len(parts) != count + 1
        or parts[0] != "afterok"
        or any(not token.isdigit() for token in parts[1:])
        or len(set(parts[1:])) != count
    ):
        raise ValueError(f"dependency must contain exactly {count} afterok job IDs")
    return tuple(parts[1:])


def _require_exact_afterok_job_ids(value: object, expected: tuple[str, ...]) -> None:
    if _exact_afterok_job_ids(value, count=len(expected)) != expected:
        raise ValueError("dependency does not name the exact expected job IDs")


def _safe_absolute_directory(path: Path, label: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError(f"{label} must be an explicit real absolute directory")
    resolved = path.resolve()
    home = Path.home().resolve()
    if resolved in {Path("/"), home} or resolved.is_relative_to(home):
        raise ValueError(f"{label} must not be root or below the home directory")
    return resolved


def _require_read_only(path: Path, label: str) -> None:
    if stat.S_IMODE(path.lstat().st_mode) & 0o222:
        raise ValueError(f"{label} must be read-only for every user")


def _parse_staged_python(path: Path, label: str) -> ast.Module:
    """Parse a staged Python module without importing or executing it."""

    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError) as error:
        raise ValueError(f"{label} is not valid readable Python: {error}") from error


def _assigned_top_level_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.List, ast.Tuple)):
        return {
            name
            for item in target.elts
            for name in _assigned_top_level_names(item)
        }
    return set()


def _top_level_names(module: ast.Module) -> set[str]:
    """Return names bound directly by a module body."""

    names: set[str] = set()
    for statement in module.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(statement.name)
        elif isinstance(statement, ast.Assign):
            for target in statement.targets:
                names.update(_assigned_top_level_names(target))
        elif isinstance(statement, ast.AnnAssign):
            names.update(_assigned_top_level_names(statement.target))
        elif isinstance(statement, ast.Import):
            names.update(
                alias.asname or alias.name.split(".", 1)[0]
                for alias in statement.names
            )
        elif isinstance(statement, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in statement.names)
    return names


def verify_staged_runner_import_contract(staged_source: Path) -> dict[str, Any]:
    """Prove the frozen fallback runner's private imports exist in its dependency."""

    root = staged_source.resolve()
    runner = _parse_staged_python(
        root / FALLBACK_RUNNER_RELATIVE_PATH, "staged two-turn fallback runner"
    )
    dependency = _parse_staged_python(
        root / INTERLEAVED_RUNNER_RELATIVE_PATH,
        "staged interleaved-scientist runner",
    )
    imported: set[str] = set()
    for statement in ast.walk(runner):
        if (
            isinstance(statement, ast.ImportFrom)
            and statement.level == 0
            and statement.module == INTERLEAVED_RUNNER_MODULE
        ):
            if any(alias.name == "*" for alias in statement.names):
                raise ValueError("staged fallback runner may not use a wildcard import")
            imported.update(alias.name for alias in statement.names)
    available = _top_level_names(dependency)
    missing = sorted(imported - available)
    if missing:
        raise ValueError(
            "staged fallback runner import contract is incompatible; "
            f"{INTERLEAVED_RUNNER_RELATIVE_PATH} lacks top-level names: "
            + ", ".join(missing)
        )
    return {
        "runner": str(FALLBACK_RUNNER_RELATIVE_PATH),
        "dependency": str(INTERLEAVED_RUNNER_RELATIVE_PATH),
        "imported_top_level_names": sorted(imported),
        "all_imported_names_present": True,
    }


def source_tree_manifest(staged_source: Path) -> dict[str, Any]:
    """Hash every source entry and reject mutable or escaping content."""

    root = _safe_absolute_directory(staged_source, "staged source tree")
    _require_read_only(root, "staged source root")
    entries: list[dict[str, Any]] = []
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        directories.sort()
        files.sort()
        for name in [*directories, *files]:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if name in {".env", "auth.json", "openai-api-key", "anthropic-api-key"} or (
                name.startswith(".env.") and name != ".env.example"
            ):
                raise ValueError(
                    f"staged source contains a secret-bearing path: {relative}"
                )
            info = path.lstat()
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISLNK(info.st_mode):
                target = os.readlink(path)
                if os.path.isabs(target):
                    raise ValueError(f"staged source symlink is absolute: {relative}")
                resolved_target = (path.parent / target).resolve(strict=False)
                if not resolved_target.is_relative_to(root):
                    raise ValueError(f"staged source symlink escapes tree: {relative}")
                entries.append(
                    {
                        "path": relative,
                        "type": "symlink",
                        "mode": f"{mode:04o}",
                        "target": target,
                    }
                )
            elif stat.S_ISDIR(info.st_mode):
                _require_read_only(path, f"staged source directory {relative}")
                entries.append(
                    {"path": relative, "type": "directory", "mode": f"{mode:04o}"}
                )
            elif stat.S_ISREG(info.st_mode):
                _require_read_only(path, f"staged source file {relative}")
                entries.append(
                    {
                        "path": relative,
                        "type": "file",
                        "mode": f"{mode:04o}",
                        "size": info.st_size,
                        "sha256": _sha256_file(path),
                    }
                )
            else:
                raise ValueError(f"unsupported staged source entry: {relative}")
    by_path = {entry["path"]: entry for entry in entries}
    for required in REQUIRED_SOURCE_FILES:
        entry = by_path.get(required.as_posix())
        if not isinstance(entry, dict) or entry.get("type") != "file":
            raise ValueError(f"staged source lacks required file {required}")
    verify_staged_runner_import_contract(root)
    body = {
        "schema_version": SOURCE_MANIFEST_SCHEMA_VERSION,
        "root": str(root),
        "root_mode": f"{stat.S_IMODE(root.lstat().st_mode):04o}",
        "entries": entries,
    }
    return {**body, "tree_sha256": _sha256_object(body)}


def evaluator_output_gate(run_root: Path) -> dict[str, Any]:
    """Prove no exact output written by the committed evaluator exists."""

    root = _safe_absolute_directory(run_root, "scratch run root")
    present = [
        str(relative)
        for relative in EVALUATOR_OUTPUT_RELATIVE_PATHS
        if (root / relative).exists() or (root / relative).is_symlink()
    ]
    incoming = sorted(
        str(path.relative_to(root))
        for pattern in EVALUATOR_INCOMING_GLOBS
        for path in root.glob(pattern)
    )
    if present or incoming:
        raise RuntimeError(
            "existing evaluator output makes unopened-tape fallback invalid: "
            + ", ".join([*present, *incoming])
        )
    return {
        "checked_relative_paths": [str(path) for path in EVALUATOR_OUTPUT_RELATIVE_PATHS],
        "checked_incoming_globs": list(EVALUATOR_INCOMING_GLOBS),
        "all_absent": True,
    }


def _load_source_json(root: Path, relative: Path, label: str) -> tuple[dict[str, Any], str]:
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular staged-source file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value, _sha256_file(path)


def _scheduler_receipt(root: Path, expected_sha256: object) -> dict[str, Any]:
    receipt, file_sha256 = _load_source_json(
        root, SCHEDULER_RECEIPT_RELATIVE_PATH, "scheduler pre-execution receipt"
    )
    if file_sha256 != _lower_sha256(expected_sha256, "scheduler receipt file SHA-256"):
        raise ValueError("scheduler pre-execution receipt changed after template freeze")
    downstream = receipt.get("downstream_jobs")
    expected_names = {
        "et-lss-evaluator",
        "et-lss-campaign-audit",
        "et-lss-eval-reduce",
        "et-lss-eval-score",
    }
    if (
        receipt.get("schema_version") != SCHEDULER_RECEIPT_SCHEMA_VERSION
        or not isinstance(downstream, list)
        or {item.get("name") for item in downstream if isinstance(item, dict)}
        != expected_names
        or any(
            not isinstance(item, dict)
            or item.get("state") != "PENDING"
            or item.get("reason") != "Dependency"
            for item in downstream
        )
    ):
        raise ValueError("scheduler receipt does not prove all evaluator jobs were gated")
    return {
        "relative_path": str(SCHEDULER_RECEIPT_RELATIVE_PATH),
        "file_sha256": file_sha256,
        "receipt_sha256": _sha256_object(receipt),
        "downstream_job_ids": [str(item["job_id"]) for item in downstream],
        "scientist_array_job_id": str(receipt["scientist_array"]["job_id"]),
        "all_pending_on_dependencies_at_capture": True,
    }


def _primary_downstream_nonexecution(
    root: Path, expected_sha256: object, expected_file_sha256: object
) -> dict[str, Any]:
    """Authenticate the disclosed zero-runtime cancellation of the old DAG."""

    receipt, file_sha256 = _load_source_json(
        root, PRIMARY_INCOMPLETE_RELATIVE_PATH, "primary incomplete receipt"
    )
    if file_sha256 != _lower_sha256(
        expected_file_sha256, "primary incomplete receipt file SHA-256"
    ):
        raise ValueError("primary incomplete receipt changed after template freeze")
    downstream = receipt.get("downstream_nonexecution")
    if _sha256_object(downstream) != _lower_sha256(
        expected_sha256, "primary downstream nonexecution SHA-256"
    ):
        raise ValueError("primary downstream nonexecution evidence changed")
    specifications = (
        ("fresh_evaluator", "10512803", "evaluator_cell_files", 0, True),
        ("evaluator_reduction", "10512804", "evaluator_bank_exists", False, False),
        ("strict_bundle_audit", "10512968", "audit_output_exists", False, True),
        ("campaign_scoring", "10512805", "score_output_exists", False, False),
    )
    jobs: list[dict[str, Any]] = []
    if (
        receipt.get("schema_version")
        != "evidencetree.llmservingsim-interleaved-primary-status.v1"
        or receipt.get("authoritative_status") != "primary_incomplete"
        or not isinstance(downstream, dict)
    ):
        raise ValueError("primary receipt does not disclose an incomplete campaign")
    for name, job_id, output_field, output_absence, requires_reason in specifications:
        item = downstream.get(name)
        if (
            not isinstance(item, dict)
            or str(item.get("job_id")) != job_id
            or item.get("scheduler_state") != "CANCELLED"
            or item.get("started_at") is not None
            or item.get("elapsed") != "00:00:00"
            or item.get(output_field) != output_absence
            or (
                requires_reason
                and item.get("scheduler_reason") != "DependencyNeverSatisfied"
            )
        ):
            raise ValueError(f"old {name} job lacks zero-runtime cancellation proof")
        jobs.append(
            {
                "role": name,
                "job_id": job_id,
                "scheduler_state": "CANCELLED",
                "started_at": None,
                "elapsed": "00:00:00",
                "output_absence_field": output_field,
                "output_absence_value": output_absence,
            }
        )
    return {
        "relative_path": str(PRIMARY_INCOMPLETE_RELATIVE_PATH),
        "file_sha256": file_sha256,
        "receipt_sha256": _sha256_object(receipt),
        "downstream_nonexecution_sha256": _sha256_object(downstream),
        "jobs": jobs,
        "all_cancelled_zero_runtime": True,
    }


def _parse_sha256sum_manifest(raw: bytes) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if len(raw_line) < 68 or raw_line[64:68] != "  ./":
            raise ValueError(f"malformed evaluator source manifest line {line_number}")
        digest = _lower_sha256(raw_line[:64], f"manifest line {line_number} digest")
        relative = raw_line[68:]
        path = Path(relative)
        if (
            not relative
            or path.is_absolute()
            or ".." in path.parts
            or relative in entries
        ):
            raise ValueError(f"unsafe or duplicate evaluator manifest path: {relative}")
        entries[relative] = digest
    if not entries:
        raise ValueError("evaluator source manifest is empty")
    return entries


def _frozen_evaluator_binding(
    root: Path, evaluator: dict[str, Any]
) -> dict[str, Any]:
    commitment, commitment_sha256 = _load_source_json(
        root, EVALUATOR_SOURCE_COMMITMENT_RELATIVE_PATH, "evaluator source commitment"
    )
    receipt, receipt_sha256 = _load_source_json(
        root, EVALUATOR_SOURCE_TREE_RECEIPT_RELATIVE_PATH, "evaluator source receipt"
    )
    manifest_path = root / EVALUATOR_SOURCE_MANIFEST_RELATIVE_PATH
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("evaluator source manifest must be a regular staged-source file")
    manifest_raw = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
    expected = {
        "source_commitment_file_sha256": commitment_sha256,
        "source_full_tree_receipt_file_sha256": receipt_sha256,
        "source_full_tree_manifest_file_sha256": manifest_sha256,
    }
    for field, actual in expected.items():
        if actual != _lower_sha256(evaluator.get(field), field):
            raise ValueError(f"{field} changed after template freeze")
    manifest = receipt.get("manifest")
    permissions = receipt.get("source_permissions_after_capture")
    source_root = commitment.get("source_root")
    if (
        commitment.get("schema_version")
        != "evidencetree.llmservingsim-interleaved-evaluator-source-commitment.v1"
        or receipt.get("schema_version")
        != "evidencetree.llmservingsim-source-tree-receipt.v1"
        or source_root != receipt.get("remote_source_root")
        or not isinstance(source_root, str)
        or not Path(source_root).is_absolute()
        or not isinstance(manifest, dict)
        or manifest.get("repository_path")
        != str(EVALUATOR_SOURCE_MANIFEST_RELATIVE_PATH)
        or manifest.get("sha256") != manifest_sha256
        or manifest.get("regular_files") != 1731
        or manifest.get("source_bytes") != 78077653
        or not isinstance(permissions, dict)
        or permissions.get("owner_writable_regular_files") != 0
    ):
        raise ValueError("frozen evaluator source receipts disagree")
    entries = _parse_sha256sum_manifest(manifest_raw)
    if len(entries) != manifest["regular_files"]:
        raise ValueError("evaluator source manifest file count is inconsistent")
    committed_files = commitment.get("files")
    if not isinstance(committed_files, dict) or any(
        entries.get(relative) != digest for relative, digest in committed_files.items()
    ):
        raise ValueError("key evaluator source commitment disagrees with full manifest")
    return {
        "committed_source_root": source_root,
        "commitment_relative_path": str(EVALUATOR_SOURCE_COMMITMENT_RELATIVE_PATH),
        "commitment_file_sha256": commitment_sha256,
        "receipt_relative_path": str(EVALUATOR_SOURCE_TREE_RECEIPT_RELATIVE_PATH),
        "receipt_file_sha256": receipt_sha256,
        "manifest_relative_path": str(EVALUATOR_SOURCE_MANIFEST_RELATIVE_PATH),
        "manifest_file_sha256": manifest_sha256,
        "regular_files": manifest["regular_files"],
        "source_bytes": manifest["source_bytes"],
        "source_read_only_at_capture": True,
    }


def verify_frozen_evaluator_source(
    *, staged_source: Path, frozen_source: Path
) -> dict[str, Any]:
    """Rehash the separately frozen evaluator tree and reject any mutation."""

    staged_root = _safe_absolute_directory(staged_source, "staged source tree")
    template, _ = _template_and_evaluator(staged_root)
    evaluator = template["evaluator"]
    binding = _frozen_evaluator_binding(staged_root, evaluator)
    root = _safe_absolute_directory(frozen_source, "frozen evaluator source tree")
    if str(root) != binding["committed_source_root"]:
        raise ValueError("frozen evaluator source path differs from its commitment")
    _require_read_only(root, "frozen evaluator source root")
    manifest_raw = (staged_root / EVALUATOR_SOURCE_MANIFEST_RELATIVE_PATH).read_bytes()
    expected = _parse_sha256sum_manifest(manifest_raw)
    actual_paths: set[str] = set()
    source_bytes = 0
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        relative_current = current_path.relative_to(root)
        directories[:] = sorted(
            name
            for name in directories
            if name not in {".git", "__pycache__", ".pytest_cache"}
        )
        _require_read_only(current_path, f"frozen evaluator directory {relative_current}")
        for name in sorted(files):
            path = current_path / name
            relative = path.relative_to(root)
            if any(
                part in {".git", "__pycache__", ".pytest_cache"}
                for part in relative.parts
            ):
                continue
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"unsupported frozen evaluator entry: {relative}")
            _require_read_only(path, f"frozen evaluator file {relative}")
            relative_text = relative.as_posix()
            actual_paths.add(relative_text)
            source_bytes += info.st_size
            if expected.get(relative_text) != _sha256_file(path):
                raise ValueError(f"frozen evaluator file differs: {relative_text}")
    if actual_paths != set(expected):
        missing = sorted(set(expected) - actual_paths)
        extra = sorted(actual_paths - set(expected))
        raise ValueError(
            f"frozen evaluator inventory differs (missing={missing[:3]}, extra={extra[:3]})"
        )
    if source_bytes != binding["source_bytes"]:
        raise ValueError("frozen evaluator byte count differs from receipt")
    return {
        "schema_version": FROZEN_EVALUATOR_VERIFICATION_SCHEMA_VERSION,
        "source_root": str(root),
        "manifest_file_sha256": binding["manifest_file_sha256"],
        "regular_files": len(actual_paths),
        "source_bytes": source_bytes,
        "all_manifest_hashes_match": True,
        "source_tree_read_only": True,
    }


def _template_and_evaluator(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    template, _ = _load_source_json(root, TEMPLATE_RELATIVE_PATH, "precommit template")
    if (
        template.get("schema_version") != TEMPLATE_SCHEMA_VERSION
        or template.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
    ):
        raise ValueError("precommit template has an incompatible identity")
    evaluator = template.get("evaluator")
    if not isinstance(evaluator, dict):
        raise ValueError("precommit template evaluator block is missing")
    preregistration, file_sha256 = _load_source_json(
        root, GLOBAL_PREREGISTRATION_RELATIVE_PATH, "global evaluator preregistration"
    )
    if file_sha256 != evaluator.get("global_preregistration_file_sha256"):
        raise ValueError("global evaluator preregistration changed after template freeze")
    if (
        preregistration.get("evaluator_design_seed") != evaluator.get("design_seed")
        or preregistration.get("evaluator_design_sha256") != evaluator.get("design_sha256")
        or preregistration.get("tape_status") != "committed_not_instantiated"
    ):
        raise ValueError("template and existing evaluator preregistration disagree")
    scheduler = _scheduler_receipt(
        root, evaluator.get("scheduler_preexecution_receipt_file_sha256")
    )
    return template, scheduler


def _write_once(path: Path, value: object) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _resolve_output(run_root: Path, output: Path) -> tuple[Path, Path]:
    root = _safe_absolute_directory(run_root, "scratch run root")
    resolved = output.resolve()
    if output.is_symlink() or not resolved.is_relative_to(root):
        raise ValueError("output must stay below the explicit scratch run root")
    return root, resolved


def prepare_precommit(
    *,
    staged_source: Path,
    run_root: Path,
    output: Path,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Write one immutable precommit while proving the evaluator is unopened."""

    root, resolved_output = _resolve_output(run_root, output)
    source = source_tree_manifest(staged_source)
    template, scheduler = _template_and_evaluator(Path(source["root"]))
    primary_nonexecution = _primary_downstream_nonexecution(
        Path(source["root"]),
        template["evaluator"]["primary_downstream_nonexecution_sha256"],
        template["evaluator"]["primary_incomplete_receipt_file_sha256"],
    )
    frozen_evaluator = _frozen_evaluator_binding(
        Path(source["root"]), template["evaluator"]
    )
    fallback_root = root / "two-turn-fallback"
    if fallback_root.exists() and any(fallback_root.iterdir()):
        raise RuntimeError("fallback output already exists; precommit would be post hoc")
    gate = evaluator_output_gate(root)
    created = created_at_utc or dt.datetime.now(dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    value = {
        **{key: item for key, item in template.items() if key != "schema_version"},
        "schema_version": TWO_TURN_PRECOMMIT_SCHEMA_VERSION,
        "created_at_utc": created,
        "run_root": str(root),
        "staged_source_root": source["root"],
        "source_tree_manifest": source,
        "scheduler_preexecution_receipt": scheduler,
        "primary_downstream_nonexecution": primary_nonexecution,
        "frozen_evaluator_source_binding": frozen_evaluator,
        "evaluator_output_gate_at_precommit": gate,
    }
    _write_once(resolved_output, value)
    return load_two_turn_precommit(resolved_output)


def verify_precommit_environment(
    *, precommit_path: Path, staged_source: Path, run_root: Path
) -> dict[str, Any]:
    """Recompute every environmental binding immediately before execution."""

    precommit = load_two_turn_precommit(precommit_path)
    root = _safe_absolute_directory(run_root, "scratch run root")
    source = source_tree_manifest(staged_source)
    if precommit.get("run_root") != str(root):
        raise ValueError("precommit is bound to another scratch run root")
    if precommit.get("staged_source_root") != source["root"]:
        raise ValueError("precommit is bound to another staged source root")
    if precommit.get("source_tree_manifest") != source:
        raise ValueError("staged source tree differs from its full precommit manifest")
    template, scheduler = _template_and_evaluator(Path(source["root"]))
    if precommit.get("scheduler_preexecution_receipt") != scheduler:
        raise ValueError("scheduler pre-execution binding changed")
    primary_nonexecution = _primary_downstream_nonexecution(
        Path(source["root"]),
        template["evaluator"]["primary_downstream_nonexecution_sha256"],
        template["evaluator"]["primary_incomplete_receipt_file_sha256"],
    )
    if precommit.get("primary_downstream_nonexecution") != primary_nonexecution:
        raise ValueError("old cancelled downstream-job binding changed")
    frozen_evaluator = _frozen_evaluator_binding(
        Path(source["root"]), template["evaluator"]
    )
    if precommit.get("frozen_evaluator_source_binding") != frozen_evaluator:
        raise ValueError("frozen evaluator source binding changed")
    for key, item in template.items():
        if key != "schema_version" and precommit.get(key) != item:
            raise ValueError(f"precommit differs from staged template field {key}")
    gate = evaluator_output_gate(root)
    return {
        "precommit_sha256": _sha256_object(precommit),
        "source_tree_sha256": source["tree_sha256"],
        "evaluator_output_gate": gate,
        "primary_downstream_nonexecution": primary_nonexecution,
        "frozen_evaluator_source_binding": frozen_evaluator,
    }


def _evaluator_scheduler_gate(precommit_path: Path, array_job_id: str) -> dict[str, str]:
    """Restate the sealed evaluator's held-scheduler lineage in the receipt.

    The campaign audit requires the launch receipt to bind the originally
    held evaluator job and its primary-array dependency, both fixed verbatim
    in the precommit's scheduler pre-execution receipt, to this campaign's
    scientist array.
    """

    from benchmarks.llmservingsim_mcp_pilot.two_turn_fallback import (
        load_two_turn_precommit,
    )

    scheduler = load_two_turn_precommit(precommit_path)[
        "scheduler_preexecution_receipt"
    ]
    return {
        "job_id": scheduler["downstream_job_ids"][0],
        "depends_on_primary_array_job_id": scheduler["scientist_array_job_id"],
        "depends_on_fallback_array_job_id": array_job_id,
    }


def write_launch_receipt(
    *,
    precommit_path: Path,
    staged_source: Path,
    run_root: Path,
    array_job_id: str,
    frozen_evaluator_source: Path,
    evaluator_setup_root: Path,
    output: Path,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Write the held array job's immutable source/precommit launch receipt."""

    if not array_job_id.isdigit():
        raise ValueError("array job id must be numeric")
    root, resolved_output = _resolve_output(run_root, output)
    verification = verify_precommit_environment(
        precommit_path=precommit_path,
        staged_source=staged_source,
        run_root=root,
    )
    frozen_verification = verify_frozen_evaluator_source(
        staged_source=staged_source, frozen_source=frozen_evaluator_source
    )
    evaluator_setup = _safe_absolute_directory(
        evaluator_setup_root, "frozen evaluator setup root"
    )
    created = created_at_utc or dt.datetime.now(dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    value = {
        "schema_version": LAUNCH_RECEIPT_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "created_at_utc": created,
        "scheduler_state_when_written": "array_job_held",
        "array_job_id": array_job_id,
        "array_specification": "0-7",
        "conditions": ["evidencetree", "no_evidencetree"],
        "pair_indices": [0, 1, 2, 3],
        "model_calls_per_episode": TWO_TURN_MODEL_CALLS,
        "public_experiments_per_episode": TWO_TURN_EXPERIMENTS,
        "public_policy_runs_per_episode": TWO_TURN_POLICY_RUNS,
        "precommit_sha256": verification["precommit_sha256"],
        "staged_source_root": str(staged_source.resolve()),
        "source_tree_sha256": verification["source_tree_sha256"],
        "evaluator_output_gate_when_held": verification["evaluator_output_gate"],
        "old_primary_downstream_nonexecution": verification[
            "primary_downstream_nonexecution"
        ],
        "frozen_evaluator_source_verification_when_held": frozen_verification,
        "frozen_evaluator_setup_root": str(evaluator_setup),
        "evaluator_scheduler_gate": _evaluator_scheduler_gate(
            precommit_path, array_job_id
        ),
        "evaluation_plan": {
            "reuse_cancelled_job_ids": False,
            "fresh_evaluator_dependency": f"afterok:{array_job_id}",
            "fresh_evaluator_cells": 128,
            "fresh_fallback_bundle_audits": 8,
            "score_dependency": "fresh reducer plus fallback-specific audit",
        },
        "postcampaign_gate": (
            "all eight two_turn_bundle_audit episode checks must pass before scorer"
        ),
    }
    _write_once(resolved_output, value)
    return value


def verify_launch_receipt(
    *,
    receipt_path: Path,
    precommit_path: Path,
    staged_source: Path,
    run_root: Path,
    frozen_evaluator_source: Path,
    evaluator_setup_root: Path,
    array_job_id: str | None = None,
) -> dict[str, Any]:
    """Authenticate a held-job receipt and re-gate evaluator outputs."""

    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("launch receipt must be a regular file")
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    if not isinstance(receipt, dict) or raw != (canonical_json(receipt) + "\n").encode():
        raise ValueError("launch receipt must be canonical newline-terminated JSON")
    verification = verify_precommit_environment(
        precommit_path=precommit_path,
        staged_source=staged_source,
        run_root=run_root,
    )
    frozen_verification = verify_frozen_evaluator_source(
        staged_source=staged_source, frozen_source=frozen_evaluator_source
    )
    evaluator_setup = _safe_absolute_directory(
        evaluator_setup_root, "frozen evaluator setup root"
    )
    if (
        set(receipt)
        != {
            "schema_version",
            "campaign_label",
            "created_at_utc",
            "scheduler_state_when_written",
            "array_job_id",
            "array_specification",
            "conditions",
            "pair_indices",
            "model_calls_per_episode",
            "public_experiments_per_episode",
            "public_policy_runs_per_episode",
            "precommit_sha256",
            "staged_source_root",
            "source_tree_sha256",
            "evaluator_output_gate_when_held",
            "old_primary_downstream_nonexecution",
            "frozen_evaluator_source_verification_when_held",
            "frozen_evaluator_setup_root",
            "evaluator_scheduler_gate",
            "evaluation_plan",
            "postcampaign_gate",
        }
        or receipt.get("schema_version") != LAUNCH_RECEIPT_SCHEMA_VERSION
        or receipt.get("evaluator_scheduler_gate")
        != _evaluator_scheduler_gate(
            precommit_path, str(receipt.get("array_job_id"))
        )
        or receipt.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or receipt.get("scheduler_state_when_written") != "array_job_held"
        or receipt.get("array_specification") != "0-7"
        or receipt.get("conditions") != ["evidencetree", "no_evidencetree"]
        or receipt.get("pair_indices") != [0, 1, 2, 3]
        or receipt.get("model_calls_per_episode") != TWO_TURN_MODEL_CALLS
        or receipt.get("public_experiments_per_episode") != TWO_TURN_EXPERIMENTS
        or receipt.get("public_policy_runs_per_episode") != TWO_TURN_POLICY_RUNS
        or receipt.get("precommit_sha256") != verification["precommit_sha256"]
        or receipt.get("staged_source_root") != str(staged_source.resolve())
        or receipt.get("source_tree_sha256") != verification["source_tree_sha256"]
        or receipt.get("evaluator_output_gate_when_held", {}).get("all_absent") is not True
        or receipt.get("old_primary_downstream_nonexecution")
        != verification["primary_downstream_nonexecution"]
        or receipt.get("frozen_evaluator_source_verification_when_held")
        != frozen_verification
        or receipt.get("frozen_evaluator_setup_root") != str(evaluator_setup)
        or receipt.get("evaluation_plan")
        != {
            "reuse_cancelled_job_ids": False,
            "fresh_evaluator_dependency": f"afterok:{receipt.get('array_job_id')}",
            "fresh_evaluator_cells": 128,
            "fresh_fallback_bundle_audits": 8,
            "score_dependency": "fresh reducer plus fallback-specific audit",
        }
        or receipt.get("postcampaign_gate")
        != "all eight two_turn_bundle_audit episode checks must pass before scorer"
        or not isinstance(receipt.get("array_job_id"), str)
        or not receipt["array_job_id"].isdigit()
    ):
        raise ValueError("launch receipt is incompatible with this fallback execution")
    if array_job_id is not None and receipt["array_job_id"] != array_job_id:
        raise ValueError("launch receipt belongs to another scheduler array job")
    return {
        **verification,
        "launch_receipt_sha256": _sha256_file(receipt_path),
        "array_job_id": receipt["array_job_id"],
    }


def write_evaluation_launch_receipt(
    *,
    receipt_path: Path,
    precommit_path: Path,
    staged_source: Path,
    run_root: Path,
    frozen_evaluator_source: Path,
    evaluator_setup_root: Path,
    preregistration_path: Path,
    fallback_array_job_id: str,
    evaluator_array_job_id: str,
    audit_job_id: str,
    reducer_job_id: str,
    score_job_id: str,
    evaluator_dependency: str,
    audit_dependency: str,
    reducer_dependency: str,
    score_dependency: str,
    output: Path,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Bind a fresh held evaluator DAG; cancelled primary jobs are forbidden."""

    identifiers = {
        "fallback_array_job_id": fallback_array_job_id,
        "evaluator_array_job_id": evaluator_array_job_id,
        "audit_job_id": audit_job_id,
        "reducer_job_id": reducer_job_id,
        "score_job_id": score_job_id,
    }
    if any(not value.isdigit() for value in identifiers.values()):
        raise ValueError("every fresh evaluator DAG job id must be numeric")
    expected_dependencies = {
        "evaluator_dependency": (evaluator_dependency, (fallback_array_job_id,)),
        "audit_dependency": (audit_dependency, (fallback_array_job_id,)),
        "reducer_dependency": (reducer_dependency, (evaluator_array_job_id,)),
        "score_dependency": (score_dependency, (reducer_job_id, audit_job_id)),
    }
    for label, (raw, expected) in expected_dependencies.items():
        try:
            _require_exact_afterok_job_ids(raw, expected)
        except ValueError as error:
            raise ValueError(f"{label} does not name the exact fresh jobs") from error
    root, resolved_output = _resolve_output(run_root, output)
    launch = verify_launch_receipt(
        receipt_path=receipt_path,
        precommit_path=precommit_path,
        staged_source=staged_source,
        run_root=root,
        frozen_evaluator_source=frozen_evaluator_source,
        evaluator_setup_root=evaluator_setup_root,
        array_job_id=fallback_array_job_id,
    )
    preregistration = preregistration_path.resolve()
    if preregistration_path.is_symlink() or not preregistration.is_file():
        raise ValueError("global preregistration must be a regular file")
    precommit = load_two_turn_precommit(precommit_path)
    preregistration_sha256 = _sha256_file(preregistration)
    if preregistration_sha256 != precommit["evaluator"][
        "global_preregistration_file_sha256"
    ]:
        raise ValueError("fresh evaluator preregistration differs from precommit")
    frozen_verification = verify_frozen_evaluator_source(
        staged_source=staged_source, frozen_source=frozen_evaluator_source
    )
    created = created_at_utc or dt.datetime.now(dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    value = {
        "schema_version": EVALUATION_LAUNCH_RECEIPT_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "created_at_utc": created,
        "scheduler_state_when_written": "fresh_evaluator_and_audit_held",
        **identifiers,
        **{label: raw for label, (raw, _) in expected_dependencies.items()},
        "evaluator_array_specification": "0-127",
        "precommit_sha256": launch["precommit_sha256"],
        "scientist_launch_receipt_sha256": launch["launch_receipt_sha256"],
        "global_preregistration_path": str(preregistration),
        "global_preregistration_file_sha256": preregistration_sha256,
        "evaluator_design_sha256": precommit["evaluator"]["design_sha256"],
        "frozen_evaluator_source_verification": frozen_verification,
        "frozen_evaluator_setup_root": str(evaluator_setup_root.resolve()),
        "old_cancelled_job_ids_reused": False,
        "old_cancelled_job_ids": ["10512803", "10512804", "10512968", "10512805"],
        "evaluator_output_gate_before_submission": launch["evaluator_output_gate"],
        "authorized_bundle_audit": "two_turn_bundle_audit:8",
    }
    _write_once(resolved_output, value)
    return value


def verify_evaluation_launch_receipt(
    *,
    evaluation_receipt_path: Path,
    scientist_receipt_path: Path,
    precommit_path: Path,
    staged_source: Path,
    frozen_evaluator_source: Path,
    evaluator_setup_root: Path,
) -> dict[str, Any]:
    """Verify the immutable fresh-DAG receipt without reopening the output gate."""

    raw = evaluation_receipt_path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or raw != (canonical_json(value) + "\n").encode():
        raise ValueError("evaluation launch receipt must be canonical JSON")
    precommit = load_two_turn_precommit(precommit_path)
    frozen = verify_frozen_evaluator_source(
        staged_source=staged_source, frozen_source=frozen_evaluator_source
    )
    setup = _safe_absolute_directory(evaluator_setup_root, "frozen evaluator setup root")
    dependency_expectations = (
        ("evaluator_dependency", (value.get("fallback_array_job_id"),)),
        ("audit_dependency", (value.get("fallback_array_job_id"),)),
        ("reducer_dependency", (value.get("evaluator_array_job_id"),)),
        (
            "score_dependency",
            (value.get("reducer_job_id"), value.get("audit_job_id")),
        ),
    )
    try:
        dependencies_ok = all(
            _exact_afterok_job_ids(value.get(label), count=len(expected)) == expected
            for label, expected in dependency_expectations
        )
    except ValueError:
        dependencies_ok = False
    old_ids = {"10512803", "10512804", "10512968", "10512805"}
    fresh_ids = {
        str(value.get(key))
        for key in (
            "evaluator_array_job_id",
            "audit_job_id",
            "reducer_job_id",
            "score_job_id",
        )
    }
    if (
        value.get("schema_version") != EVALUATION_LAUNCH_RECEIPT_SCHEMA_VERSION
        or value.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or value.get("scheduler_state_when_written")
        != "fresh_evaluator_and_audit_held"
        or value.get("evaluator_array_specification") != "0-127"
        or value.get("precommit_sha256") != _sha256_object(precommit)
        or value.get("scientist_launch_receipt_sha256")
        != _sha256_file(scientist_receipt_path)
        or value.get("frozen_evaluator_source_verification") != frozen
        or value.get("frozen_evaluator_setup_root") != str(setup)
        or value.get("global_preregistration_file_sha256")
        != precommit["evaluator"]["global_preregistration_file_sha256"]
        or value.get("evaluator_design_sha256") != precommit["evaluator"]["design_sha256"]
        or value.get("old_cancelled_job_ids_reused") is not False
        or set(value.get("old_cancelled_job_ids", [])) != old_ids
        or fresh_ids & old_ids
        or not dependencies_ok
        or value.get("authorized_bundle_audit") != "two_turn_bundle_audit:8"
    ):
        raise ValueError("evaluation launch receipt does not bind the fresh fallback DAG")
    return {
        "evaluation_launch_receipt_sha256": _sha256_file(evaluation_receipt_path),
        "frozen_evaluator_source_verification": frozen,
        "fresh_job_ids": sorted(fresh_ids),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "verify"):
        child = subparsers.add_parser(name)
        child.add_argument("--staged-source", required=True, type=Path)
        child.add_argument("--run-root", required=True, type=Path)
        child.add_argument("--precommit", required=True, type=Path)
    subparsers.choices["prepare"].add_argument("--created-at-utc")
    launch = subparsers.add_parser("write-launch-receipt")
    launch.add_argument("--staged-source", required=True, type=Path)
    launch.add_argument("--run-root", required=True, type=Path)
    launch.add_argument("--precommit", required=True, type=Path)
    launch.add_argument("--array-job-id", required=True)
    launch.add_argument("--frozen-evaluator-source", required=True, type=Path)
    launch.add_argument("--evaluator-setup-root", required=True, type=Path)
    launch.add_argument("--output", required=True, type=Path)
    launch.add_argument("--created-at-utc")
    verify_launch = subparsers.add_parser("verify-launch-receipt")
    verify_launch.add_argument("--staged-source", required=True, type=Path)
    verify_launch.add_argument("--run-root", required=True, type=Path)
    verify_launch.add_argument("--precommit", required=True, type=Path)
    verify_launch.add_argument("--receipt", required=True, type=Path)
    verify_launch.add_argument("--frozen-evaluator-source", required=True, type=Path)
    verify_launch.add_argument("--evaluator-setup-root", required=True, type=Path)
    verify_launch.add_argument("--array-job-id")
    frozen = subparsers.add_parser("verify-frozen-evaluator-source")
    frozen.add_argument("--staged-source", required=True, type=Path)
    frozen.add_argument("--frozen-evaluator-source", required=True, type=Path)
    frozen.add_argument("--output", type=Path)
    evaluation = subparsers.add_parser("write-evaluation-launch-receipt")
    for name in ("staged-source", "run-root", "precommit", "receipt"):
        evaluation.add_argument(f"--{name}", required=True, type=Path)
    evaluation.add_argument("--frozen-evaluator-source", required=True, type=Path)
    evaluation.add_argument("--evaluator-setup-root", required=True, type=Path)
    evaluation.add_argument("--preregistration", required=True, type=Path)
    for name in (
        "fallback-array-job-id",
        "evaluator-array-job-id",
        "audit-job-id",
        "reducer-job-id",
        "score-job-id",
        "evaluator-dependency",
        "audit-dependency",
        "reducer-dependency",
        "score-dependency",
    ):
        evaluation.add_argument(f"--{name}", required=True)
    evaluation.add_argument("--output", required=True, type=Path)
    evaluation.add_argument("--created-at-utc")
    verify_evaluation = subparsers.add_parser("verify-evaluation-launch-receipt")
    for name in ("staged-source", "precommit"):
        verify_evaluation.add_argument(f"--{name}", required=True, type=Path)
    verify_evaluation.add_argument("--scientist-receipt", required=True, type=Path)
    verify_evaluation.add_argument("--evaluation-receipt", required=True, type=Path)
    verify_evaluation.add_argument("--frozen-evaluator-source", required=True, type=Path)
    verify_evaluation.add_argument("--evaluator-setup-root", required=True, type=Path)
    arguments = parser.parse_args(argv)
    if arguments.command == "prepare":
        value = prepare_precommit(
            staged_source=arguments.staged_source,
            run_root=arguments.run_root,
            output=arguments.precommit,
            created_at_utc=arguments.created_at_utc,
        )
    elif arguments.command == "verify":
        value = verify_precommit_environment(
            precommit_path=arguments.precommit,
            staged_source=arguments.staged_source,
            run_root=arguments.run_root,
        )
    elif arguments.command == "write-launch-receipt":
        value = write_launch_receipt(
            precommit_path=arguments.precommit,
            staged_source=arguments.staged_source,
            run_root=arguments.run_root,
            array_job_id=arguments.array_job_id,
            frozen_evaluator_source=arguments.frozen_evaluator_source,
            evaluator_setup_root=arguments.evaluator_setup_root,
            output=arguments.output,
            created_at_utc=arguments.created_at_utc,
        )
    elif arguments.command == "verify-launch-receipt":
        value = verify_launch_receipt(
            receipt_path=arguments.receipt,
            precommit_path=arguments.precommit,
            staged_source=arguments.staged_source,
            run_root=arguments.run_root,
            frozen_evaluator_source=arguments.frozen_evaluator_source,
            evaluator_setup_root=arguments.evaluator_setup_root,
            array_job_id=arguments.array_job_id,
        )
    elif arguments.command == "verify-frozen-evaluator-source":
        value = verify_frozen_evaluator_source(
            staged_source=arguments.staged_source,
            frozen_source=arguments.frozen_evaluator_source,
        )
        if arguments.output is not None:
            _write_once(arguments.output.resolve(), value)
    elif arguments.command == "write-evaluation-launch-receipt":
        value = write_evaluation_launch_receipt(
            receipt_path=arguments.receipt,
            precommit_path=arguments.precommit,
            staged_source=arguments.staged_source,
            run_root=arguments.run_root,
            frozen_evaluator_source=arguments.frozen_evaluator_source,
            evaluator_setup_root=arguments.evaluator_setup_root,
            preregistration_path=arguments.preregistration,
            fallback_array_job_id=arguments.fallback_array_job_id,
            evaluator_array_job_id=arguments.evaluator_array_job_id,
            audit_job_id=arguments.audit_job_id,
            reducer_job_id=arguments.reducer_job_id,
            score_job_id=arguments.score_job_id,
            evaluator_dependency=arguments.evaluator_dependency,
            audit_dependency=arguments.audit_dependency,
            reducer_dependency=arguments.reducer_dependency,
            score_dependency=arguments.score_dependency,
            output=arguments.output,
            created_at_utc=arguments.created_at_utc,
        )
    else:
        value = verify_evaluation_launch_receipt(
            evaluation_receipt_path=arguments.evaluation_receipt,
            scientist_receipt_path=arguments.scientist_receipt,
            precommit_path=arguments.precommit,
            staged_source=arguments.staged_source,
            frozen_evaluator_source=arguments.frozen_evaluator_source,
            evaluator_setup_root=arguments.evaluator_setup_root,
        )
    print(canonical_json(value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
