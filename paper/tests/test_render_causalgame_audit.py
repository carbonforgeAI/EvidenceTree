import sys
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_ROOT))

from render_causalgame_audit import DEFAULT_BUNDLE, render  # noqa: E402


def test_frozen_causalgame_audit_renders_committed_macros(tmp_path: Path) -> None:
    output = tmp_path / "causalgame_audit_metrics.tex"
    render(DEFAULT_BUNDLE, output)
    committed = Path(__file__).parents[1] / "tables/causalgame_audit_metrics.tex"
    assert output.read_bytes() == committed.read_bytes()
