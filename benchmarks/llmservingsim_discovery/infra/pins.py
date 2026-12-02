"""Load and validate the checked-in simulator and campaign pins."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

INFRA_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = INFRA_ROOT.parents[2]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def expected_provenance_profile_sha256(pins: dict[str, Any]) -> dict[str, str]:
    """Derive the three stable profile identities required by the domain IR."""

    inputs = pins["simulator_inputs"]
    return {
        "model": inputs["model_config"]["sha256"],
        "hardware": _canonical_digest(
            {
                "cluster_config_sha256": inputs["cluster_config"]["sha256"],
                "upstream_cluster_config_sha256": inputs["cluster_config"][
                    "upstream_sha256"
                ],
                "profile_root": inputs["profile_root"],
                "profile_files": inputs["profile_files"],
            }
        ),
        "workload_schema": _canonical_digest(
            {
                "campaign_sha256": sha256_file(INFRA_ROOT / "campaign.json"),
                "generator_sha256": sha256_file(INFRA_ROOT / "workload.py"),
            }
        ),
    }


def load_pins(path: Path | None = None) -> dict[str, Any]:
    pins = _read_object(path or INFRA_ROOT / "pins.json")
    if pins.get("schema_version") != "evidencetree.llmservingsim-pins.v1":
        raise ValueError("unsupported simulator pins schema")
    upstream = pins.get("llmservingsim")
    container = pins.get("container")
    if not isinstance(upstream, dict) or not isinstance(container, dict):
        raise ValueError("pins must define llmservingsim and container objects")
    commit = upstream.get("commit")
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
    ):
        raise ValueError("LLMServingSim commit must be a full lowercase Git SHA")
    digest = container.get("manifest_digest")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest.removeprefix("sha256:")):
        raise ValueError("container manifest_digest must be sha256:<64 lowercase hex>")
    if f"@{digest}" not in str(container.get("singularity_uri", "")):
        raise ValueError("Singularity URI does not bind the declared container digest")
    codex = pins.get("codex")
    if not isinstance(codex, dict) or codex.get("version") != "0.148.0":
        raise ValueError("Codex CLI version must remain pinned to 0.148.0")
    if codex.get("release_tag") != f"rust-v{codex['version']}":
        raise ValueError("Codex release tag must match the pinned CLI version")
    asset = codex.get("asset")
    expected_member = "codex-package-x86_64-unknown-linux-musl"
    expected_url = (
        "https://github.com/openai/codex/releases/download/"
        f"{codex['release_tag']}/{expected_member}.tar.gz"
    )
    if (
        not isinstance(asset, dict)
        or asset.get("target") != "x86_64-unknown-linux-musl"
        or asset.get("url") != expected_url
        or not isinstance(asset.get("size_bytes"), int)
        or asset["size_bytes"] <= 0
        or not isinstance(asset.get("sha256"), str)
        or not _SHA256.fullmatch(asset["sha256"])
    ):
        raise ValueError("Codex native asset must bind the official Linux release bytes")
    files = asset.get("files")
    required_files = {
        "bin/codex",
        "bin/codex-code-mode-host",
        "codex-package.json",
        "codex-path/rg",
        "codex-resources/bwrap",
        "codex-resources/zsh/bin/zsh",
    }
    if not isinstance(files, dict) or set(files) != required_files:
        raise ValueError("Codex package must pin its executable and sandbox resources")
    for relative, record in files.items():
        path = Path(relative)
        if (
            path.is_absolute()
            or ".." in path.parts
            or not isinstance(record, dict)
            or set(record) != {"sha256", "size_bytes", "executable"}
            or not isinstance(record["sha256"], str)
            or not _SHA256.fullmatch(record["sha256"])
            or not isinstance(record["size_bytes"], int)
            or record["size_bytes"] <= 0
            or not isinstance(record["executable"], bool)
        ):
            raise ValueError("Codex package file pins are malformed")
    if files["codex-package.json"]["executable"] is not False or any(
        record["executable"] is not True
        for name, record in files.items()
        if name != "codex-package.json"
    ):
        raise ValueError("Codex package executable policy is malformed")
    uv = pins.get("uv")
    if (
        not isinstance(uv, dict)
        or uv.get("version") != "0.8.4"
        or uv.get("release_tag") != uv.get("version")
        or uv.get("version_output") != "uv 0.8.4"
    ):
        raise ValueError("uv must remain pinned to release 0.8.4")
    uv_asset = uv.get("asset")
    uv_target = "x86_64-unknown-linux-gnu"
    uv_url = (
        f"https://github.com/astral-sh/uv/releases/download/{uv['release_tag']}/"
        f"uv-{uv_target}.tar.gz"
    )
    if (
        not isinstance(uv_asset, dict)
        or uv_asset.get("target") != uv_target
        or uv_asset.get("url") != uv_url
        or uv_asset.get("archive_root") != f"uv-{uv_target}"
        or not isinstance(uv_asset.get("sha256"), str)
        or not _SHA256.fullmatch(uv_asset["sha256"])
        or not isinstance(uv_asset.get("size_bytes"), int)
        or uv_asset["size_bytes"] <= 0
    ):
        raise ValueError("uv asset must bind the official Linux release archive")
    uv_files = uv_asset.get("files")
    if not isinstance(uv_files, dict) or set(uv_files) != {"uv", "uvx"}:
        raise ValueError("uv asset must pin both official executables")
    for record in uv_files.values():
        if (
            not isinstance(record, dict)
            or set(record) != {"sha256", "size_bytes"}
            or not isinstance(record["sha256"], str)
            or not _SHA256.fullmatch(record["sha256"])
            or not isinstance(record["size_bytes"], int)
            or record["size_bytes"] <= 0
        ):
            raise ValueError("uv executable pins are malformed")
    python = pins.get("python")
    expected_python = {
        "implementation": "cpython",
        "version": "3.10.18",
        "version_output": "Python 3.10.18",
        "distribution": "astral-sh/python-build-standalone",
        "distribution_release": "20250723",
        "openssl_version": "OpenSSL 3.0.16 11 Feb 2025",
        "sqlite_version": "3.49.1",
    }
    if (
        not isinstance(python, dict)
        or set(python) != set(expected_python) | {"asset"}
        or any(python.get(field) != value for field, value in expected_python.items())
    ):
        raise ValueError("host Python must remain pinned to standalone CPython 3.10.18")
    python_asset = python.get("asset")
    python_target = "x86_64-unknown-linux-gnu"
    python_url = (
        "https://github.com/astral-sh/python-build-standalone/releases/download/"
        "20250723/cpython-3.10.18%2B20250723-x86_64-unknown-linux-gnu-"
        "install_only_stripped.tar.gz"
    )
    expected_python_asset = {
        "target": python_target,
        "url": python_url,
        "sha256": (
            "0cab2a8a9f4f9c53a6dfed3a1448848267a8db9eac6369aa507dc6f914c7689c"
        ),
        "size_bytes": 30222905,
        "archive_root": "python",
        "archive_member_count": 5373,
        "archive_regular_file_count": 4325,
        "archive_symlink_count": 1048,
        "tree_sha256": (
            "112d618fc1dff48ab2bae54c5e812c82936a64fea03ccf35551c80467f38af3d"
        ),
        "core_tree_sha256": (
            "e394455f568ce3a5482e72a67380317bed8861f9d87f33706a8ee5bb366bbb12"
        ),
        "site_packages_tree_sha256": (
            "f9d279b39329994a111c083395f6ed9f247e50a94649df213c0100d9287317fa"
        ),
        "site_packages_relative_path": "lib/python3.10/site-packages",
        "python_relative_path": "bin/python3.10",
        "python_sha256": (
            "2882757c9462a8dbbffa1f8a73ac76919f6af73457969499a697d913e9578a2e"
        ),
        "python_size_bytes": 23671104,
    }
    if (
        not isinstance(python_asset, dict)
        or python_asset != expected_python_asset
    ):
        raise ValueError("Python asset must bind the uv 0.8.4 standalone distribution")
    provenance_profiles = pins.get("simulator_inputs", {}).get("provenance_profile_sha256")
    if not isinstance(provenance_profiles, dict) or set(provenance_profiles) != {
        "model",
        "hardware",
        "workload_schema",
    }:
        raise ValueError(
            "provenance profiles must define model, hardware, and workload_schema"
        )
    if any(
        not isinstance(value, str) or not _SHA256.fullmatch(value)
        for value in provenance_profiles.values()
    ):
        raise ValueError("provenance profile hashes must be lowercase SHA-256 digests")
    expected_profiles = expected_provenance_profile_sha256(pins)
    if provenance_profiles != expected_profiles:
        raise ValueError(
            "provenance profile hashes do not match the pinned model, hardware, "
            "and workload inputs"
        )
    return pins


def load_campaign(path: Path | None = None) -> dict[str, Any]:
    campaign = _read_object(path or INFRA_ROOT / "campaign.json")
    if campaign.get("schema_version") != "evidencetree.llmservingsim-bank-plan.v1":
        raise ValueError("unsupported bank-plan schema")
    bank = campaign.get("bank")
    if not isinstance(bank, dict):
        raise ValueError("campaign bank must be an object")
    factors = bank.get("factors")
    policies = bank.get("policies")
    if not isinstance(factors, dict) or not isinstance(policies, list):
        raise ValueError("campaign bank must define factors and policies")
    cells = 1
    for name in ("prefix_reuse", "arrivals", "request_mix", "realization"):
        values = factors.get(name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"campaign factor {name!r} must be non-empty")
        cells *= len(values)
    if cells != bank.get("array_tasks") or len(policies) != bank.get("policies_per_task"):
        raise ValueError("declared bank dimensions do not match factors and policies")
    ids = [policy.get("id") for policy in policies if isinstance(policy, dict)]
    if len(ids) != len(set(ids)) or len(ids) != len(policies):
        raise ValueError("every policy must have a unique id")
    return campaign


def verify_local_config(pins: dict[str, Any] | None = None) -> str:
    pins = pins or load_pins()
    spec = pins["simulator_inputs"]["cluster_config"]
    local = PROJECT_ROOT / spec["path"]
    actual = sha256_file(local)
    expected = spec["sha256"]
    if actual != expected:
        raise ValueError(f"local power config hash {actual} does not match pin {expected}")
    return actual


def verify_upstream_checkout(root: Path, pins: dict[str, Any] | None = None) -> None:
    """Verify files whose bytes affect the simulated response bank.

    Git revisions are checked by the setup job.  This function additionally
    checks the model, profile, and power-configuration bytes after checkout.
    """

    pins = pins or load_pins()
    inputs = pins["simulator_inputs"]
    expected_files: dict[str, str] = {
        inputs["model_config"]["path"]: inputs["model_config"]["sha256"],
        inputs["cluster_config"]["upstream_path"]: inputs["cluster_config"][
            "upstream_sha256"
        ],
    }
    profile_root = Path(inputs["profile_root"])
    for relative, digest in inputs["profile_files"].items():
        expected_files[str(profile_root / relative)] = digest
    for relative, expected in expected_files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"pinned path escapes upstream checkout: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"pinned upstream file is missing: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"hash mismatch for {relative}: {actual} != {expected}")


def verify_git_checkout(root: Path, pins: dict[str, Any] | None = None) -> None:
    """Verify the release commit and every recursive submodule revision."""

    pins = pins or load_pins()

    def git(*arguments: str, cwd: Path = root) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    expected_root = pins["llmservingsim"]["commit"]
    if git("rev-parse", "HEAD") != expected_root:
        raise ValueError("LLMServingSim checkout is not at the pinned release commit")
    for relative, expected in pins["llmservingsim"]["submodules"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_dir():
            raise ValueError(f"recursive submodule is absent: {relative}")
        actual = git("rev-parse", "HEAD", cwd=path)
        if actual != expected:
            raise ValueError(f"submodule {relative} is at {actual}, expected {expected}")
