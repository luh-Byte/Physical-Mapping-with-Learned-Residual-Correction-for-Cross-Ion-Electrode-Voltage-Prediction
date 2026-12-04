from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from tqdm import tqdm

from .chgnet_backbone import CHGNetEndpointEncoder


def load_endpoints(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_cache(path: Path, endpoint_ids: list[str], embeddings: list[np.ndarray]) -> None:
    if not embeddings:
        raise RuntimeError("No CHGNet embeddings were computed.")
    np.savez_compressed(path, endpoint_ids=np.asarray(endpoint_ids), embeddings=np.stack(embeddings, axis=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen official CHGNet endpoint embeddings.")
    parser.add_argument("--endpoint-jsonl", type=Path, default=Path("data/crystalformer/endpoint_structures.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/chgnet/endpoint_embeddings.npz"))
    parser.add_argument("--official-root", type=Path, default=Path("external/chgnet"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional CHGNet checkpoint file.")
    parser.add_argument("--model-name", type=str, default="0.3.0", help="Official CHGNet.load(model_name=...) value.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="Debug only: cache at most this many endpoints.")
    parser.add_argument("--save-every", type=int, default=25, help="Write a partial .npz every N structures; 0 disables partial saves.")
    parser.add_argument("--use-installed", action="store_true", help="Use installed chgnet package if official-root is absent.")
    args = parser.parse_args()

    rows = load_endpoints(args.endpoint_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError(f"No endpoints found in {args.endpoint_jsonl}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial_out = args.out.with_suffix(".partial.npz")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    encoder = CHGNetEndpointEncoder(
        official_root=args.official_root,
        checkpoint=args.checkpoint,
        model_name=args.model_name,
        device=args.device,
        use_installed=args.use_installed,
    )

    endpoint_ids: list[str] = []
    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for index, row in enumerate(tqdm(rows, desc="CHGNet endpoint cache"), start=1):
            structure = Structure.from_dict(row["structure"])
            emb = encoder.forward_structure(structure).detach().float().cpu().numpy()
            endpoint_ids.append(str(row["endpoint_id"]))
            embeddings.append(emb)
            if args.save_every > 0 and index % args.save_every == 0:
                save_cache(partial_out, endpoint_ids, embeddings)

    save_cache(args.out, endpoint_ids, embeddings)
    print(f"saved {len(endpoint_ids)} CHGNet endpoint embeddings to {args.out}")


if __name__ == "__main__":
    main()
