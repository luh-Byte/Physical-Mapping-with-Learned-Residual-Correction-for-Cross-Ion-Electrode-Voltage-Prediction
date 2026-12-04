#!/usr/bin/env python3
"""
对下载后的 insertion_electrodes 数据执行首轮 EDA。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对 MP insertion_electrodes 扁平表执行 EDA。")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="存放 insertion_electrodes_flat.parquet/csv 的目录。",
    )
    parser.add_argument("--reports-dir", type=str, default="reports", help="报告文件输出目录。")
    return parser.parse_args()


def load_table(data_dir: Path) -> pd.DataFrame:
    parquet_path = data_dir / "insertion_electrodes_flat.parquet"
    csv_path = data_dir / "insertion_electrodes_flat.csv"
    if parquet_path.exists():
        print(f"正在读取 parquet: {parquet_path}")
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        print(f"未找到 parquet，回退读取 CSV: {csv_path}")
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"在 {data_dir} 中既没有找到 parquet，也没有找到 csv")


def safe_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return pd.DataFrame()
    return df[numeric_cols].describe().T.reset_index().rename(columns={"index": "column"})


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    reports_dir = Path(args.reports_dir).resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_table(data_dir)
    n_rows, n_cols = df.shape

    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}
    missing_count = df.isna().sum()
    missing_ratio = (missing_count / n_rows) if n_rows else missing_count
    missing_df = (
        pd.DataFrame(
            {
                "column": df.columns,
                "missing_count": [int(missing_count[c]) for c in df.columns],
                "missing_ratio": [float(missing_ratio[c]) if n_rows else 0.0 for c in df.columns],
            }
        )
        .sort_values("missing_count", ascending=False)
        .reset_index(drop=True)
    )
    missing_df.to_csv(reports_dir / "missing_values.csv", index=False)

    if "working_ion" in df.columns:
        ion_counts = df["working_ion"].astype("string").fillna("<NA>").value_counts(dropna=False).rename_axis("working_ion").reset_index(name="count")
    else:
        ion_counts = pd.DataFrame(columns=["working_ion", "count"])
    ion_counts.to_csv(reports_dir / "value_counts_working_ion.csv", index=False)

    numeric_summary = safe_numeric_summary(df)
    numeric_summary.to_csv(reports_dir / "numeric_summary.csv", index=False)

    sample_rows = df.head(50)
    sample_rows.to_csv(reports_dir / "sample_rows.csv", index=False)

    distribution_targets = [
        "average_voltage",
        "capacity_grav",
        "capacity_vol",
        "energy_grav",
        "energy_vol",
        "max_delta_volume",
    ]
    distribution_summary: Dict[str, Dict[str, float]] = {}
    for col in distribution_targets:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            distribution_summary[col] = {
                "count": float(s.count()),
                "missing": float(s.isna().sum()),
                "mean": float(s.mean()) if s.count() else float("nan"),
                "std": float(s.std()) if s.count() else float("nan"),
                "min": float(s.min()) if s.count() else float("nan"),
                "p25": float(s.quantile(0.25)) if s.count() else float("nan"),
                "p50": float(s.quantile(0.5)) if s.count() else float("nan"),
                "p75": float(s.quantile(0.75)) if s.count() else float("nan"),
                "max": float(s.max()) if s.count() else float("nan"),
            }

    unique_targets = ["framework", "battery_formula", "formula_charge", "formula_discharge"]
    unique_summary: Dict[str, Dict[str, int]] = {}
    for col in unique_targets:
        if col in df.columns:
            s = df[col]
            unique_summary[col] = {
                "n_unique": int(s.nunique(dropna=True)),
                "n_non_null": int(s.notna().sum()),
            }

    schema_summary = {
        "shape": {"rows": int(n_rows), "columns": int(n_cols)},
        "columns": list(df.columns),
        "dtypes": dtypes_map,
        "distribution_summary_if_present": distribution_summary,
        "unique_summary_if_present": unique_summary,
    }
    with (reports_dir / "schema_summary.json").open("w", encoding="utf-8") as f:
        json.dump(schema_summary, f, ensure_ascii=False, indent=2)

    candidate_label_cols = [
        c
        for c in ["average_voltage", "capacity_grav", "capacity_vol", "energy_grav", "energy_vol", "max_delta_volume"]
        if c in df.columns and float((df[c].isna().sum() / n_rows) if n_rows else 1.0) < 0.4
    ]
    top_missing = missing_df.head(10)

    print("==== EDA 摘要 ====")
    print(f"行数: {n_rows}, 列数: {n_cols}")
    print("working_ion 分布:")
    if ion_counts.empty:
        print("  <缺少 working_ion 列>")
    else:
        for _, row in ion_counts.iterrows():
            print(f"  {row['working_ion']}: {int(row['count'])}")
    print("缺失最严重的前 10 个字段:")
    for _, row in top_missing.iterrows():
        print(f"  {row['column']}: 缺失数={int(row['missing_count'])}, 缺失比例={row['missing_ratio']:.4f}")
    print("适合作为建模候选标签的列:")
    if candidate_label_cols:
        print("  " + ", ".join(candidate_label_cols))
    else:
        print("  <没有缺失率满足当前阈值的候选列>")
    print(f"报告已写入: {reports_dir}")


if __name__ == "__main__":
    main()
