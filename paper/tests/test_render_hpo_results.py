import sys
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_ROOT))

from render_hpo_results import (  # noqa: E402
    DATA,
    REPORT_SHA256,
    UNPREVIEWED_SHA256,
    render,
)


def test_frozen_hpo_reports_render_committed_macros(tmp_path: Path) -> None:
    output = tmp_path / "hpo_metrics.tex"
    paths = {
        dataset: DATA / f"hpo_report_{dataset}.json"
        for dataset, digest in REPORT_SHA256.items()
        if digest is not None
    }
    unpreviewed = {
        dataset: DATA / f"hpo_report_{dataset}_seeds11-150.json"
        for dataset, digest in UNPREVIEWED_SHA256.items()
        if digest is not None
    }
    render(paths, output, unpreviewed=unpreviewed)
    committed = PAPER_ROOT / "tables/hpo_metrics.tex"
    assert output.read_bytes() == committed.read_bytes()
