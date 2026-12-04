from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize voltage prediction errors and extreme-voltage impact.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    frames = []
    for path in sorted(args.run_dir.glob("*_fold*/val_predictions.csv")):
        df = pd.read_csv(path)
        df["fold"] = path.parent.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No val_predictions.csv found under {args.run_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["abs_error"] = df["error"].abs()

    rows = []
    for lo, hi, label in [(-10, 40, "all"), (-2, 8, "minus2_to_8"), (-1, 7, "minus1_to_7"), (0, 6, "0_to_6"), (0, 5, "0_to_5")]:
        sub = df[(df["y_true"] >= lo) & (df["y_true"] <= hi)]
        err = sub["error"]
        rows.append(
            {
                "range": label,
                "n": int(len(sub)),
                "excluded": int(len(df) - len(sub)),
                "mae": float(err.abs().mean()),
                "rmse": float((err.pow(2).mean()) ** 0.5),
                "bias": float(err.mean()),
            }
        )
    summary = pd.DataFrame(rows)
    worst = df.sort_values("abs_error", ascending=False).head(50)

    out = args.out or (args.run_dir / "voltage_error_report")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        summary_path = out
        worst_path = out.with_name(out.stem + "_worst_50.csv")
    else:
        out.mkdir(parents=True, exist_ok=True)
        summary_path = out / "range_metrics.csv"
        worst_path = out / "worst_50.csv"
    summary.to_csv(summary_path, index=False)
    worst.to_csv(worst_path, index=False)
    print(summary.to_string(index=False))
    print(f"wrote {summary_path}")
    print(f"wrote {worst_path}")


if __name__ == "__main__":
    main()
