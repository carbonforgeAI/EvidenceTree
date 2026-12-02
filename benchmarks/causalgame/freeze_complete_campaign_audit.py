#!/usr/bin/env python3
"""Freeze the public, independently checkable subset of a complete campaign.

This command is deliberately fail-closed: it requires final campaign artifacts,
copies only an explicit allowlist, anonymizes the two identity-bearing metadata
files, bootstraps a deterministic audit projection, manifests the result, and
then runs the independent verifier over the finished bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CAMPAIGN_SCHEMA = "evidencetree.causalgame-official-campaign.v5"
BUNDLE_SCHEMA = "evidencetree.causalgame-complete-bundle.v1"
ARMS = ("domain_prompt_only", "evidence_gated_investigation")
TOP_RAW_FILES = (
    "RUN-SUMMARY.json",
    "SEED-REVEAL.json",
    "ADAPTED-MCP-CONTRACT.json",
    "RNG-PREFLIGHT.json",
    "PREREGISTRATION.sha256",
)
SESSION_FILES = (
    "SESSION-SUMMARY.json",
    "mcp-state/public-mcp-trace.jsonl",
    "mcp-state/frozen/frozen-submission.json",
    "mcp-state/stage2/STAGE2-SUMMARY.json",
    "mcp-state/stage2/provider-receipts/campaign-stage2-receipt.json",
)


class FreezeError(RuntimeError):
    """The source campaign is not safe or complete enough to freeze."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise FreezeError(message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def pointer_escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def anonymize(
    value: object, *, needle: str, replacement: str, pointer: str = ""
) -> tuple[object, list[str]]:
    changed: list[str] = []
    if isinstance(value, str):
        if needle in value:
            changed.append(pointer or "/")
            return value.replace(needle, replacement), changed
        return value, changed
    if isinstance(value, list):
        result = []
        for index, item in enumerate(value):
            updated, nested = anonymize(
                item,
                needle=needle,
                replacement=replacement,
                pointer=f"{pointer}/{index}",
            )
            result.append(updated)
            changed.extend(nested)
        return result, changed
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            updated, nested = anonymize(
                item,
                needle=needle,
                replacement=replacement,
                pointer=f"{pointer}/{pointer_escape(str(key))}",
            )
            result[key] = updated
            changed.extend(nested)
        return result, changed
    return value, changed


def source_record(source_manifest: Mapping[str, Any], relative: str) -> Mapping[str, Any]:
    record = source_manifest.get("files", {}).get(relative)
    require(isinstance(record, dict), f"source artifact manifest lacks {relative}")
    return record


def verify_source_member(
    source: Path, source_manifest: Mapping[str, Any], relative: str
) -> Path:
    path = source / relative
    record = source_record(source_manifest, relative)
    require(path.is_file(), f"source file is missing: {relative}")
    require(path.stat().st_size == record.get("bytes"), f"source size mismatch: {relative}")
    require(
        file_sha256(path) == record.get("sha256"), f"source digest mismatch: {relative}"
    )
    return path


def sanitize_source_member(
    *,
    source: Path,
    staging: Path,
    source_manifest: Mapping[str, Any],
    source_relative: str,
    output_relative: str,
    identity_home: str,
    require_change: bool = False,
) -> dict[str, Any] | None:
    source_path = verify_source_member(source, source_manifest, source_relative)
    output_path = staging / output_relative
    output_path.parent.mkdir(parents=True, exist_ok=True)
    details: dict[str, Any]
    changed = False
    if source_path.suffix == ".json":
        original = json.loads(source_path.read_text(encoding="utf-8"))
        sanitized, pointers = anonymize(
            original, needle=identity_home, replacement="<USER_HOME>"
        )
        changed = bool(pointers)
        details = {"changed_json_pointers": sorted(pointers)}
        if changed:
            write_json(output_path, sanitized)
    elif source_path.suffix == ".jsonl":
        sanitized_lines: list[str] = []
        changed_records: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            source_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            original = json.loads(line)
            sanitized, pointers = anonymize(
                original, needle=identity_home, replacement="<USER_HOME>"
            )
            sanitized_lines.append(
                json.dumps(
                    sanitized if pointers else original,
                    allow_nan=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
            if pointers:
                changed_records.append(
                    {
                        "line": line_number,
                        "changed_json_pointers": sorted(pointers),
                    }
                )
        changed = bool(changed_records)
        details = {"changed_jsonl_records": changed_records}
        if changed:
            output_path.write_text(
                "\n".join(sanitized_lines) + "\n",
                encoding="utf-8",
            )
    else:
        source_text = source_path.read_text(encoding="utf-8")
        changed_lines = [
            {
                "line": line_number,
                "occurrences": line.count(identity_home),
            }
            for line_number, line in enumerate(source_text.splitlines(), start=1)
            if identity_home in line
        ]
        changed = bool(changed_lines)
        details = {"changed_text_lines": changed_lines}
        if changed:
            output_path.write_text(
                source_text.replace(identity_home, "<USER_HOME>"),
                encoding="utf-8",
            )
    require(
        changed or not require_change,
        f"expected at least one identity path in {source_relative}",
    )
    if not changed:
        shutil.copy2(source_path, output_path)
        return None
    require(
        identity_home.encode() not in output_path.read_bytes(),
        f"identity path remains in {output_relative}",
    )
    return {
        "source_path": source_relative,
        "output_path": output_relative,
        "source_sha256": file_sha256(source_path),
        "output_sha256": file_sha256(output_path),
        "format": source_path.suffix.removeprefix(".") or "text",
        **details,
        "replacement": "<USER_HOME>",
        "replaced_value_sha256": hashlib.sha256(identity_home.encode()).hexdigest(),
    }


def stage_source_member(
    *,
    source: Path,
    staging: Path,
    source_manifest: Mapping[str, Any],
    source_relative: str,
    identity_home: str,
    transformations: list[dict[str, Any]],
    output_relative: str | None = None,
    require_change: bool = False,
) -> None:
    transformation = sanitize_source_member(
        source=source,
        staging=staging,
        source_manifest=source_manifest,
        source_relative=source_relative,
        output_relative=output_relative or source_relative,
        identity_home=identity_home,
        require_change=require_change,
    )
    if transformation is not None:
        transformations.append(transformation)


def run_verifier(
    verifier: Path, bundle: Path, *, expected_tasks: int, bootstrap: bool
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(repository_root) + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    command = [
        sys.executable,
        str(verifier),
        str(bundle),
        "--expected-task-count",
        str(expected_tasks),
    ]
    if bootstrap:
        command.append("--bootstrap-projection")
    subprocess.run(command, check=True, cwd=repository_root, env=environment)


def freeze(
    source_root: Path, output_root: Path, *, expected_tasks: int, verifier: Path
) -> Path:
    source = source_root.expanduser().resolve()
    output = output_root.expanduser().resolve()
    require(source.is_dir(), f"campaign source does not exist: {source}")
    require(not output.exists(), f"refusing to overwrite output: {output}")
    for name in (
        "RUN-SUMMARY.json",
        "SEED-REVEAL.json",
        "ARTIFACT-MANIFEST.json",
        "ARTIFACT-MANIFEST.sha256",
    ):
        require((source / name).is_file(), f"campaign has not finalized {name}")

    source_manifest_path = source / "ARTIFACT-MANIFEST.json"
    source_manifest_sha = file_sha256(source_manifest_path)
    detached = (source / "ARTIFACT-MANIFEST.sha256").read_text(encoding="utf-8").split()
    require(
        detached == [source_manifest_sha, "ARTIFACT-MANIFEST.json"],
        "source artifact manifest digest mismatch",
    )
    source_manifest = read_object(source_manifest_path)
    require(
        source_manifest.get("schema_version") == CAMPAIGN_SCHEMA, "campaign schema mismatch"
    )
    run_summary = read_object(source / "RUN-SUMMARY.json")
    require(
        run_summary.get("schema_version") == CAMPAIGN_SCHEMA, "RUN-SUMMARY schema mismatch"
    )
    prereg = read_object(source / "PREREGISTRATION.json")
    schedule = prereg.get("design", {}).get("exact_allocation_schedule")
    require(
        isinstance(schedule, list) and len(schedule) == expected_tasks,
        f"expected {expected_tasks} preregistered tasks",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        for name in ("ARTIFACT-MANIFEST.json", "ARTIFACT-MANIFEST.sha256"):
            shutil.copy2(source / name, staging / name)
        identity_home = os.path.expanduser("~")
        transformations: list[dict[str, Any]] = []
        for relative in TOP_RAW_FILES:
            stage_source_member(
                source=source,
                staging=staging,
                source_manifest=source_manifest,
                source_relative=relative,
                identity_home=identity_home,
                transformations=transformations,
            )

        stage_source_member(
            source=source,
            staging=staging,
            source_manifest=source_manifest,
            source_relative="PREREGISTRATION.json",
            output_relative="PREREGISTRATION.anonymous.json",
            identity_home=identity_home,
            transformations=transformations,
            require_change=True,
        )
        stage_source_member(
            source=source,
            staging=staging,
            source_manifest=source_manifest,
            source_relative="CODE-ENVIRONMENT-MANIFEST.json",
            output_relative="CODE-ENVIRONMENT-MANIFEST.anonymous.json",
            identity_home=identity_home,
            transformations=transformations,
            require_change=True,
        )

        for task in schedule:
            task_id = task.get("task_id")
            require(isinstance(task_id, str), "schedule contains a bad task id")
            for arm in ARMS:
                for suffix in SESSION_FILES:
                    relative = f"sessions/{arm}/{task_id}/{suffix}"
                    stage_source_member(
                        source=source,
                        staging=staging,
                        source_manifest=source_manifest,
                        source_relative=relative,
                        identity_home=identity_home,
                        transformations=transformations,
                    )

        for arm in ARMS:
            family_parent = source / "evidencetree" / arm
            families = [item for item in family_parent.iterdir() if item.is_dir()]
            require(len(families) == 1, f"expected one EvidenceTree family for {arm}")
            family = families[0]
            family_relative = family.relative_to(source).as_posix()
            members = [family / "manifest.json", *sorted(family.glob("events-*.jsonl"))]
            require(len(members) >= 2, f"EvidenceTree family has no events: {arm}")
            observed_names = {
                item.name
                for item in family.iterdir()
                if item.is_file() and item.name != ".event-writer.lock"
            }
            allowed_names = {item.name for item in members}
            require(
                observed_names == allowed_names,
                "unexpected EvidenceTree family file for "
                f"{arm}: {sorted(observed_names ^ allowed_names)}",
            )
            for member in members:
                relative = f"{family_relative}/{member.name}"
                stage_source_member(
                    source=source,
                    staging=staging,
                    source_manifest=source_manifest,
                    source_relative=relative,
                    identity_home=identity_home,
                    transformations=transformations,
                )

        write_json(
            staging / "ANONYMIZATION.json",
            {
                "schema_version": "evidencetree.causalgame-anonymization.v1",
                "method": (
                    "deterministic exact home-path replacement in all selected "
                    "JSON, JSONL, and text members"
                ),
                "transformations": sorted(
                    transformations,
                    key=lambda item: str(item["output_path"]),
                ),
                "identity_values_are_represented_only_by_sha256": True,
            },
        )

        # The projection is deterministic from the allowlisted evidence.  It is
        # generated before the bundle manifest so the manifest can bind it too.
        run_verifier(verifier, staging, expected_tasks=expected_tasks, bootstrap=True)

        files = {
            path.relative_to(staging).as_posix(): {
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in sorted(staging.rglob("*"))
            if path.is_file()
            and path.name not in {"BUNDLE-MANIFEST.json", "BUNDLE-MANIFEST.sha256"}
        }
        bundle_manifest = {
            "schema_version": BUNDLE_SCHEMA,
            "source_artifact_manifest_sha256": source_manifest_sha,
            "selection": (
                "public confirmation evidence; model transcripts and private "
                "controller/provider state excluded"
            ),
            "files": files,
        }
        write_json(staging / "BUNDLE-MANIFEST.json", bundle_manifest)
        bundle_manifest_sha = file_sha256(staging / "BUNDLE-MANIFEST.json")
        (staging / "BUNDLE-MANIFEST.sha256").write_text(
            f"{bundle_manifest_sha}  BUNDLE-MANIFEST.json\n",
            encoding="utf-8",
        )
        run_verifier(verifier, staging, expected_tasks=expected_tasks, bootstrap=False)
        staging.rename(output)
        return output
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_campaign", type=Path)
    parser.add_argument("output_bundle", type=Path)
    parser.add_argument("--expected-task-count", type=int, default=18)
    parser.add_argument(
        "--verifier",
        type=Path,
        default=Path(__file__).with_name("verify_complete_campaign_bundle.py"),
    )
    args = parser.parse_args(argv)
    try:
        output = freeze(
            args.source_campaign,
            args.output_bundle,
            expected_tasks=args.expected_task_count,
            verifier=args.verifier.expanduser().resolve(),
        )
        print(
            json.dumps(
                {"status": "frozen-and-verified", "bundle": str(output)}, sort_keys=True
            )
        )
        return 0
    except (
        FreezeError,
        OSError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"freeze failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
