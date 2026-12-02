"""Run pinned LLMServingSim while recording its exact final energy.

LLMServingSim v1.1.0 prints total energy after rounding to 0.01 kJ.  The
simulator has already computed the precise value in
``PowerModel.get_final_energy``.  This wrapper hooks that method at runtime and
writes the returned joule value to JSON without changing the upstream checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def install_energy_hook(power_model_class: type[Any], output: Path) -> Callable[..., float]:
    original = power_model_class.get_final_energy

    def exact_get_final_energy(instance: Any, end_time_ns: int) -> float:
        energy_j = float(original(instance, end_time_ns))
        if not energy_j >= 0.0:
            raise RuntimeError("LLMServingSim returned an invalid total energy")
        _atomic_json(
            output,
            {
                "schema_version": "evidencetree.llmservingsim-exact-energy.v1",
                "energy_j": energy_j,
                "end_time_ns": int(end_time_ns),
                "source": "PowerModel.get_final_energy",
            },
        )
        return energy_j

    power_model_class.get_final_energy = exact_get_final_energy
    return exact_get_final_energy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--power-json", type=Path, required=True)
    parser.add_argument("simulator_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    if not (repo_root / "serving" / "__main__.py").is_file():
        raise FileNotFoundError(f"not an LLMServingSim checkout: {repo_root}")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Import only after sys.path is bound to the pinned checkout.
    import serving.__main__ as serving_main  # type: ignore[import-not-found]

    install_energy_hook(serving_main.PowerModel, args.power_json.resolve())
    simulator_args = list(args.simulator_args)
    if simulator_args[:1] == ["--"]:
        simulator_args.pop(0)
    if not simulator_args:
        raise ValueError("simulator arguments are required after --")
    previous_argv = sys.argv
    previous_cwd = Path.cwd()
    try:
        os.chdir(repo_root)
        sys.argv = ["python -m serving", *simulator_args]
        serving_main.main()
    finally:
        sys.argv = previous_argv
        os.chdir(previous_cwd)
    if not args.power_json.is_file():
        raise RuntimeError("power modeling was not active; exact energy output is missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
