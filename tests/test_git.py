from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from evidence_tree.git import GitCheckpointError, enforce_git_policy


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repository(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "EvidenceTree Tests")
    _git(repo, "config", "user.email", "tests@example.invalid")
    (repo / "experiment.py").write_text("print('v1')\n", encoding="utf-8")
    _git(repo, "add", "experiment.py")
    _git(repo, "commit", "-qm", "initial checkpoint")
    return repo


def test_require_clean_git_checkpoint(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    checkpoint = enforce_git_policy(repo, "require-clean")
    assert checkpoint is not None
    assert checkpoint.clean
    assert len(checkpoint.commit) == 40

    (repo / "experiment.py").write_text("print('v2')\n", encoding="utf-8")
    with pytest.raises(GitCheckpointError, match="not checkpointed"):
        enforce_git_policy(repo, "require-clean")


def test_record_policy_reports_dirty_paths_without_mutating(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    (repo / "notes.txt").write_text("exploratory\n", encoding="utf-8")
    checkpoint = enforce_git_policy(repo, "record")
    assert checkpoint is not None
    assert not checkpoint.clean
    assert checkpoint.changed_paths == ("notes.txt",)
    assert (repo / "notes.txt").is_file()


def test_off_policy_does_not_require_a_repository(tmp_path: Path) -> None:
    assert enforce_git_policy(tmp_path, "off") is None


def test_ignored_ledger_paths_do_not_block_require_clean(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    ledger = repo / "runs" / "20260819T000000Z-abc" / "events-1.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text("{}\n", encoding="utf-8")

    with pytest.raises(GitCheckpointError, match="not checkpointed"):
        enforce_git_policy(repo, "require-clean")

    checkpoint = enforce_git_policy(
        repo, "require-clean", ignore_prefixes=(repo / "runs",)
    )
    assert checkpoint is not None
    assert checkpoint.clean
    assert checkpoint.changed_paths == ()
    assert checkpoint.ignored_paths == (
        "runs/20260819T000000Z-abc/events-1.jsonl",
    )


def test_ignore_prefix_does_not_hide_other_scratch(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    (repo / "runs").mkdir()
    (repo / "runs" / "events.jsonl").write_text("{}\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("exploratory\n", encoding="utf-8")

    with pytest.raises(GitCheckpointError, match="scratch.txt"):
        enforce_git_policy(repo, "require-clean", ignore_prefixes=("runs",))


def test_ignore_prefix_outside_the_repository_is_inert(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    (repo / "notes.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(GitCheckpointError, match="notes.txt"):
        enforce_git_policy(
            repo, "require-clean", ignore_prefixes=(tmp_path / "elsewhere",)
        )
