from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "slurm" / "llmservingsim" / "common.sh"


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the campaign's local-test run root is /private/tmp, a macOS path",
)
def test_persistent_root_helper_is_fail_closed(tmp_path: Path) -> None:
    local_root = tmp_path / "campaign"
    local_root.mkdir()

    def check(path: Path, *, allow_local: bool = False) -> subprocess.CompletedProcess[str]:
        command = f'source "{COMMON}"; require_persistent_run_root "$1"'
        env = None
        if allow_local:
            env = {**os.environ, "EVIDENCETREE_ALLOW_LOCAL_TEST_RUN_ROOT": "1"}
        return subprocess.run(
            ("bash", "-c", command, "root-check", str(path)),
            capture_output=True,
            check=False,
            env=env,
            text=True,
        )

    assert check(local_root, allow_local=True).returncode == 0
    rejected = check(local_root)
    assert rejected.returncode == 64
    assert "child of /network/scratch" in rejected.stderr
    broad = check(Path("/private/tmp"), allow_local=True)
    assert broad.returncode == 64
    home = check(Path.home(), allow_local=True)
    assert home.returncode == 64
    assert "account home" in home.stderr
