from __future__ import annotations

import argparse
import json
from pathlib import Path

from .split_protocols import (
    SUPPORTED_SPLITS,
    SplitConfig,
    load_records,
    make_splits,
    prepare_records,
    save_split_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MP Battery split protocols and leakage reports.")
    parser.add_argument("--pairs", type=Path, default=Path("data/crystalformer/battery_endpoint_pairs.jsonl"))
    parser.add_argument("--target", type=str, default="average_voltage")
    parser.add_argument("--split-name", choices=sorted(SUPPORTED_SPLITS), default="group_formula")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-val-size", type=int, default=1)
    parser.add_argument("--min-group-size", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/evaluation/splits"))
    parser.add_argument("--no-shuffle-groups", action="store_true")
    parser.add_argument("--allow-hard-leakage", action="store_true")
    args = parser.parse_args()

    rows = load_records(args.pairs, args.target)
    records, warnings = prepare_records(rows)
    cfg = SplitConfig(
        name=args.split_name,
        n_folds=args.n_folds,
        seed=args.seed,
        target=args.target,
        min_val_size=args.min_val_size,
        min_group_size=args.min_group_size,
        strict_leakage_check=not args.allow_hard_leakage,
        shuffle_groups=not args.no_shuffle_groups,
    )
    folds, group_meta = make_splits(records, cfg)
    paths = save_split_artifacts(records, folds, cfg, group_meta, warnings, args.out_dir)

    payload = {
        "split_name": args.split_name,
        "target": args.target,
        "n_records": len(records),
        "n_folds": len(folds),
        "artifacts": [str(path) for path in paths],
        "group_meta": group_meta,
        "normalization_warning_count": len(warnings),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
