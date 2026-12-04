from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from tqdm import tqdm

from .alignn_backbone import ALIGNNEndpointEncoder


def load_endpoints(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_cache(path: Path, endpoint_ids: list[str], embeddings: list[np.ndarray]) -> None:
    if not embeddings:
        raise RuntimeError("No ALIGNN embeddings were computed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, endpoint_ids=np.asarray(endpoint_ids), embeddings=np.stack(embeddings, axis=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen official ALIGNN endpoint embeddings.")
    parser.add_argument("--endpoint-jsonl", type=Path, default=Path("data/eform/endpoint_structures.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/alignn/endpoint_embeddings.npz"))
    parser.add_argument("--official-root", type=Path, default=Path("external/alignn"))
    parser.add_argument("--model-name", type=str, default="mp_e_form_alignn")
    parser.add_argument("--model-zip", type=Path, default=None, help="Manual ALIGNN pretrained zip downloaded from Figshare.")
    parser.add_argument("--cutoff", type=float, default=8.0)
    parser.add_argument("--max-neighbors", type=int, default=12)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="Debug only: cache at most this many endpoints.")
    parser.add_argument("--save-every", type=int, default=25, help="Write a partial .npz every N structures; 0 disables partial saves.")
    args = parser.parse_args()

    rows = load_endpoints(args.endpoint_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError(f"No endpoints found in {args.endpoint_jsonl}")

    encoder = ALIGNNEndpointEncoder(
        official_root=args.official_root,
        model_name=args.model_name,
        model_zip=args.model_zip,
        cutoff=args.cutoff,
        max_neighbors=args.max_neighbors,
        device=args.device,
    )
    endpoint_ids: list[str] = []
    embeddings: list[np.ndarray] = []
    partial_out = args.out.with_suffix(".partial.npz")
    for index, row in enumerate(tqdm(rows, desc="ALIGNN endpoint cache"), start=1):
        structure = Structure.from_dict(row["structure"])
        embeddings.append(encoder.forward_structure(structure))
        endpoint_ids.append(str(row["endpoint_id"]))
        if args.save_every > 0 and index % args.save_every == 0:
            save_cache(partial_out, endpoint_ids, embeddings)

    save_cache(args.out, endpoint_ids, embeddings)
    print(f"saved {len(endpoint_ids)} ALIGNN endpoint embeddings to {args.out}")


if __name__ == "__main__":
    main()
