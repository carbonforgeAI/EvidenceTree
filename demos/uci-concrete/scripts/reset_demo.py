"""Reset disposable UCI demo state after its Codex/MCP process has exited."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "runs" / "evidencetree" / "concrete-v1"


def _ensure_run_is_not_live() -> None:
    lock_path = RUN_DIR / ".event-writer.lock"
    if not lock_path.exists():
        return
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "the UCI EvidenceTree MCP server is still running; exit its Codex "
                "session before resetting the demo"
            ) from None
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-generated",
        action="store_true",
        help="also remove exploratory analysis and presentation artifacts",
    )
    args = parser.parse_args()
    _ensure_run_is_not_live()
    targets = [
        RUN_DIR,
        PROJECT_ROOT / "models" / "candidates",
        PROJECT_ROOT / "analysis" / "prospectuses",
    ]
    if args.all_generated:
        targets.extend((PROJECT_ROOT / "analysis", PROJECT_ROOT / "artifacts"))
    removed = []
    for target in targets:
        if target.exists():
            shutil.rmtree(target)
            removed.append(target.relative_to(PROJECT_ROOT).as_posix())
    print("reset: " + (", ".join(removed) if removed else "already clean"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
