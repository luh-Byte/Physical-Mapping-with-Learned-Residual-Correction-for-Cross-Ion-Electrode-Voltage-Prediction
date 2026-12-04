from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge descriptor baseline comparison rows with PBERA strict-split references.")
    parser.add_argument("--descriptor-root", type=Path, default=Path("outputs/descriptor_baselines"))
    parser.add_argument("--pbera-reference", type=Path, default=Path("battery_crystalformer/descriptor_baselines/references/pbera_strict_reference.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/descriptor_baselines/comparison_ready_with_pbera.csv"))
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path in sorted(args.descriptor_root.glob("*/comparison_ready.csv")):
        for row in _read_csv(path):
            row = dict(row)
            row.setdefault("source", str(path.parent))
            rows.append(row)
    rows.extend(_read_csv(args.pbera_reference))
    _write_csv(args.out, rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
