from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from evidence_tree import EvidenceTree
from evidence_tree.cli import build_parser, main
from evidence_tree.ir import (
    Claim,
    CompileRequest,
    MeasurementContract,
    ObservationModel,
    OneSidedHypothesis,
    VerificationProtocol,
)


def _compile_plan() -> dict[str, object]:
    claim = Claim(
        statement="The candidate has positive mean score.",
        population="fresh evaluations",
        endpoint="bounded score",
        estimand="mean",
        hypothesis=OneSidedHypothesis("greater", 0.0),
    )
    contract = MeasurementContract(
        contract_id="score-v1",
        endpoint=claim.endpoint,
        experimental_unit="one evaluation",
        observation=ObservationModel("bounded_scalar", -1.0, 1.0),
        measurement="return the bounded score",
        support_justification="the host clips the score",
        conditional_null_assumption="the conditional null mean is nonpositive",
    )
    protocol = VerificationProtocol(
        design_id="score-design-v1",
        method="prospective evaluation",
        comparison="candidate against zero",
        measurement_contract_id=contract.contract_id,
        experimental_allocation={"scheme": "sequential"},
        information_boundary="confirmatory values remain sealed until activation",
        maximum_observations=10,
    )
    return CompileRequest(claim, contract, protocol).to_dict()


def _filesystem_snapshot(root: Path) -> tuple[tuple[str, bool, bytes], ...]:
    return tuple(
        sorted(
            (
                str(path.relative_to(root)),
                path.is_dir(),
                b"" if path.is_dir() else path.read_bytes(),
            )
            for path in root.rglob("*")
        )
    )


def _compile_stdin(monkeypatch, capsys, text: str) -> tuple[int, str]:
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    code = main(["compile", "-"])
    return code, capsys.readouterr().out


def test_parser_exposes_compile_verify_and_mcp() -> None:
    assert build_parser().parse_args(["compile", "-"]).command == "compile"
    assert build_parser().parse_args(["verify", "run"]).command == "verify"
    mcp = build_parser().parse_args(["mcp", "--factory", "host:build"])
    assert mcp.command == "mcp"
    assert mcp.git_policy == "require-clean"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["demo"])


def test_verify_command_replays_a_run(tmp_path: Path, capsys) -> None:
    run = EvidenceTree.create(tmp_path, providers=[], run_id="cli-verify")
    run.finish()

    assert main(["verify", str(run.run_dir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_id"] == "cli-verify"
    assert report["verified"] is True


def test_compile_file_and_stdin_are_deterministic_and_filesystem_pure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    encoded = json.dumps(_compile_plan(), sort_keys=True)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(encoded, encoding="utf-8")
    before = _filesystem_snapshot(tmp_path)

    assert main(["compile", str(plan_path)]) == 0
    file_output = capsys.readouterr().out
    assert _filesystem_snapshot(tmp_path) == before

    stdin_code, stdin_output = _compile_stdin(monkeypatch, capsys, encoded)
    assert stdin_code == 0
    assert stdin_output == file_output
    assert json.loads(stdin_output)["ok"] is True
    assert _filesystem_snapshot(tmp_path) == before


def test_compile_reports_malformed_json_and_semantic_errors_without_writes(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    before = _filesystem_snapshot(tmp_path)

    first_code, first_output = _compile_stdin(monkeypatch, capsys, "{")
    second_code, second_output = _compile_stdin(monkeypatch, capsys, "{")
    assert first_code == second_code == 2
    assert first_output == second_output
    assert json.loads(first_output)["diagnostics"][0]["code"] == "invalid_json"
    assert _filesystem_snapshot(tmp_path) == before

    invalid_plan = _compile_plan()
    invalid_plan["measurement_contract"]["endpoint"] = "different endpoint"  # type: ignore[index]
    code, output = _compile_stdin(
        monkeypatch, capsys, json.dumps(invalid_plan, sort_keys=True)
    )
    result = json.loads(output)
    assert code == 2
    assert result["ok"] is False
    assert {item["code"] for item in result["diagnostics"]} == {"endpoint_mismatch"}
    assert _filesystem_snapshot(tmp_path) == before

    huge_number_plan = _compile_plan()
    huge_number_plan["measurement_contract"]["observation"]["upper"] = 10**1000  # type: ignore[index]
    code, output = _compile_stdin(
        monkeypatch, capsys, json.dumps(huge_number_plan, sort_keys=True)
    )
    result = json.loads(output)
    assert code == 2
    assert result["ok"] is False
    assert [item["code"] for item in result["diagnostics"]] == [
        "invalid_measurement_contract"
    ]
    assert _filesystem_snapshot(tmp_path) == before

    if hasattr(sys, "get_int_max_str_digits"):
        encoded = json.dumps(_compile_plan(), sort_keys=True)
        oversized_json_integer = "1" + "0" * 5000
        encoded = encoded.replace('"upper": 1.0', f'"upper": {oversized_json_integer}')
        code, output = _compile_stdin(monkeypatch, capsys, encoded)
        result = json.loads(output)
        assert code == 2
        assert result["ok"] is False
        assert [item["code"] for item in result["diagnostics"]] == ["invalid_json"]
        assert _filesystem_snapshot(tmp_path) == before
