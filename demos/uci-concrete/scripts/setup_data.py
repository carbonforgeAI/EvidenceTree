"""Download the official UCI archive and create a deterministic 70/30 split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import xlrd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/165/"
    "concrete+compressive+strength.zip"
)
ARCHIVE_SHA256 = "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
# First 32 bits of ARCHIVE_SHA256. This fixes the split without outcome-dependent
# seed selection.
SPLIT_SEED = int(ARCHIVE_SHA256[:8], 16)
DISCOVERY_ROWS = 721
CONFIRMATION_SHARDS = 4
FIELDS = (
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age_days",
    "compressive_strength_mpa",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _csv_bytes(rows: list[tuple[int, list[float]]]) -> bytes:
    target = io.StringIO(newline="")
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(("uci_row_id", *FIELDS))
    for source_index, values in rows:
        writer.writerow((source_index, *(format(value, ".12g") for value in values)))
    return target.getvalue().encode("utf-8")


def _write_once(path: Path, data: bytes, *, force: bool, mode: int = 0o644) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.chmod(mode)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--archive", type=Path, help="use an already-downloaded archive")
    args = parser.parse_args()

    if args.archive:
        archive = args.archive.expanduser().read_bytes()
    else:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
            archive = response.read()
    digest = _sha256(archive)
    if digest != ARCHIVE_SHA256:
        raise ValueError(
            f"UCI archive digest mismatch: expected {ARCHIVE_SHA256}, got {digest}"
        )

    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        workbook_bytes = bundle.read("Concrete_Data.xls")
        attribution = bundle.read("Concrete_Readme.txt")
    sheet = xlrd.open_workbook(file_contents=workbook_bytes).sheet_by_index(0)
    if sheet.nrows != 1031 or sheet.ncols != 9:
        raise ValueError(f"unexpected workbook shape: {sheet.nrows} x {sheet.ncols}")
    rows = [
        (index, [float(value) for value in sheet.row_values(index)])
        for index in range(1, sheet.nrows)
    ]
    random.Random(SPLIT_SEED).shuffle(rows)
    discovery = rows[:DISCOVERY_ROWS]
    confirmation = rows[DISCOVERY_ROWS:]
    discovery_bytes = _csv_bytes(discovery)
    shard_size, extra = divmod(len(confirmation), CONFIRMATION_SHARDS)
    offset = 0
    resources = []
    shard_outputs: list[tuple[Path, bytes]] = []
    for index in range(1, CONFIRMATION_SHARDS + 1):
        size = shard_size + (1 if index <= extra else 0)
        shard = confirmation[offset : offset + size]
        offset += size
        resource_id = f"uci-concrete/heldout-v{index}"
        relative_path = Path("private") / "confirmation" / f"heldout-v{index}.csv"
        shard_bytes = _csv_bytes(shard)
        resources.append(
            {
                "path": relative_path.as_posix(),
                "resource_id": resource_id,
                "rows": len(shard),
                "sha256": _sha256(shard_bytes),
            }
        )
        shard_outputs.append((PROJECT_ROOT / relative_path, shard_bytes))
    manifest = {
        "archive_sha256": digest,
        "archive_url": ARCHIVE_URL,
        "confirmation_rows": len(confirmation),
        "confirmation_resources": resources,
        "discovery_rows": len(discovery),
        "discovery_sha256": _sha256(discovery_bytes),
        "features": list(FIELDS[:-1]),
        "source_rows": len(rows),
        "split_seed": SPLIT_SEED,
        "target": FIELDS[-1],
    }

    _write_once(
        PROJECT_ROOT / "data" / "discovery.csv",
        discovery_bytes,
        force=args.force,
    )
    if args.force:
        expected_shards = {path.resolve() for path, _ in shard_outputs}
        confirmation_dir = PROJECT_ROOT / "private" / "confirmation"
        for stale in confirmation_dir.glob("heldout-v*.csv"):
            if stale.resolve() not in expected_shards:
                stale.unlink()
    for path, shard_bytes in shard_outputs:
        _write_once(path, shard_bytes, force=args.force, mode=0o600)
    _write_once(
        PROJECT_ROOT / "private" / "Concrete_Readme.txt",
        attribution,
        force=args.force,
        mode=0o600,
    )
    _write_once(
        PROJECT_ROOT / "data" / "split-manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        force=args.force,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
