from pathlib import Path

from examples.resource_gated_demo import run_demo


def test_resource_gated_example_runs_to_a_replayable_result(tmp_path: Path) -> None:
    first = run_demo(tmp_path)
    second = run_demo(tmp_path)

    for result in (first, second):
        assert result["state"] in {"supported", "inconclusive"}
        assert result["provider_id"] == "demo-benchmark"
        assert result["resource_id"] == "demo/held-out-v1"
    assert len(tuple(tmp_path.iterdir())) == 2
