from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from tqdm import tqdm

from .matformer_backbone import MatformerEndpointEncoder


def load_endpoints(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_cache(path: Path, endpoint_ids: list[str], embeddings: list[np.ndarray]) -> None:
    if not embeddings:
        raise RuntimeError("No Matformer embeddings were computed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, endpoint_ids=np.asarray(endpoint_ids), embeddings=np.stack(embeddings, axis=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen official Matformer endpoint embeddings.")
    parser.add_argument("--endpoint-jsonl", type=Path, default=Path("data/eform/endpoint_structures.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/matformer/endpoint_embeddings.npz"))
    parser.add_argument("--official-root", type=Path, default=Path("external/matformer"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint trained for a scalar Matformer property.")
    parser.add_argument("--output-mean", type=float, default=0.0, help="Mean used to inverse-transform checkpoint outputs.")
    parser.add_argument("--output-std", type=float, default=1.0, help="Std used to inverse-transform checkpoint outputs.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="Debug only: cache at most this many endpoints.")
    parser.add_argument("--save-every", type=int, default=25, help="Write a partial .npz every N structures; 0 disables partial saves.")
    args = parser.parse_args()

    rows = load_endpoints(args.endpoint_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError(f"No endpoints found in {args.endpoint_jsonl}")

    encoder = MatformerEndpointEncoder(
        official_root=args.official_root,
        checkpoint=args.checkpoint,
        output_mean=args.output_mean,
        output_std=args.output_std,
        device=args.device,
    )
    endpoint_ids: list[str] = []
    embeddings: list[np.ndarray] = []
    partial_out = args.out.with_suffix(".partial.npz")
    for index, row in enumerate(tqdm(rows, desc="Matformer endpoint cache"), start=1):
        structure = Structure.from_dict(row["structure"])
        embeddings.append(encoder.forward_structure(structure))
        endpoint_ids.append(str(row["endpoint_id"]))
        if args.save_every > 0 and index % args.save_every == 0:
            save_cache(partial_out, endpoint_ids, embeddings)

    save_cache(args.out, endpoint_ids, embeddings)
    print(f"saved {len(endpoint_ids)} Matformer endpoint embeddings to {args.out}")


if __name__ == "__main__":
    main()
