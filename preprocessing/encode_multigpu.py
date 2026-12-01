"""Multi-GPU drop-in replacement for `dataset_tools.py encode`.

Writes the same files as the sequential tool: for entry i of the source
dataset.json, <dest>/<i:08d[:5]>/img-mean-std-<i:08d>.npy with the SD-VAE
mean/std latents, plus a final dataset.json with [fname, label] pairs. The
latents match the sequential tool's up to small floating-point differences
from encoding in batches (StabilityVAEEncoder.encode_pixels has no sampling).

Sharding: entry i is handled by GPU rank i % world. Each rank runs its own
DataLoader (CPU workers decode PNGs) and encodes in batches. Existing outputs
with the expected file size are skipped, so the script is resumable and
tolerates partial output from an interrupted sequential encode (a truncated
file has the wrong size and is re-encoded).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import PIL.Image
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader

# npy size of one float32 [8, 32, 32] mean-std latent (128B header + data)
EXPECTED_NPY_BYTES = 128 + 8 * 32 * 32 * 4


def out_fname(idx: int) -> str:
    s = f"{idx:08d}"
    return f"{s[:5]}/img-mean-std-{s}.npy"


class PngShard(Dataset):
    """The subset of (global_idx, relpath) entries this rank must encode."""

    def __init__(self, source_dir, entries):
        self.source_dir = Path(source_dir)
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        idx, relpath = self.entries[i]
        img = np.array(PIL.Image.open(self.source_dir / relpath).convert("RGB"))
        return idx, torch.from_numpy(img).permute(2, 0, 1)  # CHW uint8


def worker(rank, world, args):
    torch.cuda.set_device(rank)
    sys.path.insert(0, args.repo_preprocessing)
    from encoders import StabilityVAEEncoder

    labels = json.loads((Path(args.source) / "dataset.json").read_text())["labels"]
    dest = Path(args.dest)

    todo = []
    for idx in range(rank, len(labels), world):
        out = dest / out_fname(idx)
        if out.exists() and out.stat().st_size == EXPECTED_NPY_BYTES:
            continue
        todo.append((idx, labels[idx][0]))
    print(f"[rank {rank}] {len(todo)} images to encode "
          f"({len(labels) // world - len(todo)} already done)", flush=True)
    if not todo:
        return

    vae = StabilityVAEEncoder(vae_name=args.model_url, batch_size=args.batch)
    loader = DataLoader(PngShard(args.source, todo), batch_size=args.batch,
                        num_workers=args.workers, pin_memory=True)
    done = 0
    for idxs, imgs in loader:
        lat = vae.encode_pixels(imgs.to(f"cuda:{rank}")).cpu().numpy()
        for j, idx in enumerate(idxs.tolist()):
            out = dest / out_fname(idx)
            out.parent.mkdir(parents=True, exist_ok=True)
            # np.save appends ".npy" to bare paths -- write via a file handle
            # so the temp name is exactly what we later rename. Dot-prefixed
            # so a crashed run's leftovers never match *.npy globs.
            tmp = out.with_name(f".tmp{rank}-{out.name}")
            with open(tmp, "wb") as f:
                np.save(f, lat[j])
            tmp.rename(out)
        done += len(idxs)
        if done % (args.batch * 50) < args.batch:
            print(f"[rank {rank}] {done}/{len(todo)}", flush=True)
    print(f"[rank {rank}] finished {done} images", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="imagenet_256_vae dir (with dataset.json)")
    p.add_argument("--dest", required=True, help="vae-sd output dir")
    p.add_argument("--repo-preprocessing", required=True, help="path to repo preprocessing/ dir")
    p.add_argument("--model-url", default="stabilityai/sd-vae-ft-mse")
    p.add_argument("--gpus", type=int, default=torch.cuda.device_count())
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=12, help="dataloader workers per GPU")
    args = p.parse_args()

    labels = json.loads((Path(args.source) / "dataset.json").read_text())["labels"]
    Path(args.dest).mkdir(parents=True, exist_ok=True)
    print(f"{len(labels)} images across {args.gpus} GPUs", flush=True)

    # Warm the HF cache once so the ranks don't race the same download.
    sys.path.insert(0, args.repo_preprocessing)
    from encoders import load_stability_vae
    load_stability_vae(args.model_url)

    mp.spawn(worker, args=(args.gpus, args), nprocs=args.gpus, join=True)

    # Verify completeness, then write dataset.json exactly like the sequential tool.
    missing = [i for i in range(len(labels))
               if not (Path(args.dest) / out_fname(i)).exists()]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} latents missing (first: {missing[:5]})")
    meta = [[out_fname(i), labels[i][1]] for i in range(len(labels))]
    (Path(args.dest) / "dataset.json").write_text(
        json.dumps({"labels": meta if all(l[1] is not None for l in meta) else None}))
    print(f"Done: {len(labels)} latents + dataset.json written to {args.dest}", flush=True)


if __name__ == "__main__":
    main()
