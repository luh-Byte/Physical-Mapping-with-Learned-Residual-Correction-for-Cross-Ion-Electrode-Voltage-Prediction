from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data_download.pair_data import TARGET_COLUMNS
from .targets import TargetScaler


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def describe_target(rows: list[dict], target: str) -> dict:
    y = np.array([float(row[target]) for row in rows if row.get(target) is not None], dtype=np.float64)
    scaler = TargetScaler.fit(y, target)
    z = scaler.transform_values(y)
    raw_percentiles = np.percentile(y, [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100])
    scaled_percentiles = np.percentile(z, [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100])
    return {
        "target": target,
        "n": int(y.size),
        "negative_count": int(np.sum(y < 0)),
        "zero_count": int(np.sum(y == 0)),
        "positive_count": int(np.sum(y > 0)),
        "raw_mean": float(np.mean(y)),
        "raw_std": float(np.std(y)),
        "raw_min": float(np.min(y)),
        "raw_max": float(np.max(y)),
        "transform": scaler.transform,
        "robust_median_after_transform": scaler.median,
        "robust_iqr_after_transform": scaler.iqr,
        **{f"raw_p{p}": float(v) for p, v in zip(["0", "0_1", "1", "5", "25", "50", "75", "95", "99", "99_9", "100"], raw_percentiles)},
        **{f"scaled_p{p}": float(v) for p, v in zip(["0", "0_1", "1", "5", "25", "50", "75", "95", "99", "99_9", "100"], scaled_percentiles)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe target distributions and target-specific normalization ranges.")
    parser.add_argument("--pairs", type=Path, default=Path("data/crystalformer/battery_endpoint_pairs.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("reports/crystalformer_target_diagnostics.csv"))
    args = parser.parse_args()

    rows = load_rows(args.pairs)
    summaries = [describe_target(rows, target) for target in TARGET_COLUMNS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"wrote {args.out}")
    for row in summaries:
        print(
            f"{row['target']}: transform={row['transform']} "
            f"scaled_p1={row['scaled_p1']:.3g} scaled_p99={row['scaled_p99']:.3g} "
            f"scaled_min={row['scaled_p0']:.3g} scaled_max={row['scaled_p100']:.3g}"
        )


if __name__ == "__main__":
    main()
