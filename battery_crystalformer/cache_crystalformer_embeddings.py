from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from .crystalformer_backbone import CrystalformerEndpointEncoder, add_official_crystalformer_to_path


def load_endpoints(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class EndpointStructureDataset(Dataset):
    def __init__(self, rows: list[dict], official_root: Path) -> None:
        add_official_crystalformer_to_path(official_root)
        from dataloaders.common import CellFormat
        from dataloaders.dataset_latticeformer import make_data

        self.rows = rows
        self.cell_format = CellFormat.PRIMITIVE
        self.make_data = make_data

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        structure = Structure.from_dict(row["structure"])
        return self.make_data(
            {"structure": structure, "id": row["endpoint_id"]},
            ATOM_NUM_UPPER=98,
            cell_format=self.cell_format,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen official Crystalformer endpoint embeddings.")
    parser.add_argument("--endpoint-jsonl", type=Path, default=Path("data/crystalformer/endpoint_structures.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/crystalformer/endpoint_embeddings.npz"))
    parser.add_argument("--official-root", type=Path, default=Path("external/crystalformer"))
    parser.add_argument("--param-file", type=Path, default=Path("external/crystalformer/params/latticeformer/default.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-code", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Debug only: cache at most this many endpoints.")
    parser.add_argument("--cpu-on-oom", action="store_true", default=True, help="Switch to CPU and continue if CUDA runs out of memory.")
    parser.add_argument("--save-every", type=int, default=10, help="Write a partial .npz every N batches; 0 disables partial saves.")
    args = parser.parse_args()

    rows = load_endpoints(args.endpoint_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]
    endpoint_ids = [row["endpoint_id"] for row in rows]
    dataset = EndpointStructureDataset(rows, args.official_root)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    active_device = args.device
    encoder = CrystalformerEndpointEncoder(
        official_root=args.official_root,
        param_file=args.param_file,
        checkpoint=args.checkpoint,
        use_cuda_code=not args.no_cuda_code,
    ).to(active_device)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    embeddings = []
    cached_ids = []
    partial_out = args.out.with_suffix(".partial.npz")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Crystalformer endpoint cache")):
            start = batch_idx * args.batch_size
            stop = min(start + args.batch_size, len(endpoint_ids))
            try:
                batch = batch.to(active_device)
                emb = encoder(batch).detach().float().cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if not args.cpu_on_oom:
                    raise
                print("CUDA OOM during embedding cache; switching remaining batches to CPU.")
                torch.cuda.empty_cache()
                gc.collect()
                active_device = "cpu"
                encoder = encoder.to(active_device)
                batch = batch.to(active_device)
                emb = encoder(batch).detach().float().cpu().numpy()
            embeddings.append(emb)
            cached_ids.extend(endpoint_ids[start:stop])
            if args.save_every > 0 and (batch_idx + 1) % args.save_every == 0:
                np.savez_compressed(
                    partial_out,
                    endpoint_ids=np.array(cached_ids),
                    embeddings=np.concatenate(embeddings, axis=0),
                )

    np.savez_compressed(args.out, endpoint_ids=np.array(endpoint_ids), embeddings=np.concatenate(embeddings, axis=0))
    print(f"saved {len(endpoint_ids)} endpoint embeddings to {args.out}")


if __name__ == "__main__":
    main()
