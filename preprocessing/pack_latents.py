"""
Pack the per-image VAE latent .npy files (written by `dataset_tools.py encode`)
into one large sequential .npy array for fast access from NFS.

Output (written to --dest):
  latents.npy         (N, 8, 32, 32) float32, written via memmap; load with
                      np.load(..., mmap_mode='r') for zero-copy row access
  latents_fnames.json list of source-relative filenames; row i of latents.npy
                      corresponds to entry i, in the same sorted order that
                      dataset.CustomDataset uses for its feature files
  labels.npy          (N,) int64 labels aligned with the rows, taken from the
                      source dir's dataset.json

Reads use a thread pool: the per-file cost on NFS is dominated by round-trip
latency, not bandwidth, so concurrent reads give a near-linear speedup.
The job is resumable: progress is tracked per chunk in latents.npy.progress,
so a killed run can be restarted with the same command.

Example:
  python preprocessing/pack_latents.py \
      --source data/imagenet_vae/vae-sd \
      --dest   data/imagenet_vae \
      --workers 48
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def list_latent_files(source):
    """Relative .npy paths under source, sorted like dataset.CustomDataset."""
    fnames = {
        os.path.relpath(os.path.join(root, fname), start=source)
        for root, _dirs, files in os.walk(source)
        for fname in files
    }
    return sorted(f for f in fnames if os.path.splitext(f)[1].lower() == '.npy')


def load_labels(source, fnames):
    with open(os.path.join(source, 'dataset.json'), 'rb') as f:
        labels = dict(json.load(f)['labels'])
    return np.array([labels[f.replace('\\', '/')] for f in fnames], dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='vae-sd directory of per-image .npy files')
    parser.add_argument('--dest', required=True, help='output directory for the packed files')
    parser.add_argument('--workers', type=int, default=48, help='concurrent NFS reads')
    parser.add_argument('--chunk-size', type=int, default=8192, help='files read+written per chunk')
    parser.add_argument('--verify-samples', type=int, default=32,
                        help='random rows to compare against source files at the end')
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    out_path = os.path.join(args.dest, 'latents.npy')
    fnames_path = os.path.join(args.dest, 'latents_fnames.json')
    labels_path = os.path.join(args.dest, 'labels.npy')
    progress_path = out_path + '.progress'

    # File list: reuse the saved one on resume so indices stay stable even if
    # the source dir changes between runs.
    if os.path.exists(fnames_path):
        with open(fnames_path) as f:
            fnames = json.load(f)
        print(f'Resuming with existing file list ({len(fnames):,} files)', flush=True)
    else:
        print('Listing source files (slow on NFS, a few minutes)...', flush=True)
        fnames = list_latent_files(args.source)
        assert fnames, f'no .npy files found under {args.source}'
        with open(fnames_path, 'w') as f:
            json.dump(fnames, f)
        print(f'Found {len(fnames):,} latent files', flush=True)

    if not os.path.exists(labels_path):
        np.save(labels_path, load_labels(args.source, fnames))
        print(f'Saved labels to {labels_path}', flush=True)

    n = len(fnames)
    sample_shape = np.load(os.path.join(args.source, fnames[0])).shape
    print(f'Per-file latent shape: {sample_shape}', flush=True)

    # Create (or reopen, on resume) the output as a plain .npy backed by a memmap.
    mode = 'r+' if os.path.exists(out_path) else 'w+'
    out = np.lib.format.open_memmap(out_path, mode=mode, dtype=np.float32,
                                    shape=(n, *sample_shape))
    assert out.shape == (n, *sample_shape), \
        f'existing {out_path} has shape {out.shape}, expected {(n, *sample_shape)}; ' \
        f'delete it (and {progress_path}) to start over'

    done_chunks = set()
    if os.path.exists(progress_path):
        with open(progress_path) as f:
            done_chunks = {int(line) for line in f if line.strip()}

    def read_one(fname):
        return np.load(os.path.join(args.source, fname)).astype(np.float32)

    chunks = range(0, n, args.chunk_size)
    total_chunks = len(chunks)
    t_start = time.time()
    n_done_files = len(done_chunks) * args.chunk_size

    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
         open(progress_path, 'a') as progress:
        for chunk_idx, start in enumerate(chunks):
            if chunk_idx in done_chunks:
                continue
            stop = min(start + args.chunk_size, n)
            arrays = list(pool.map(read_one, fnames[start:stop]))
            out[start:stop] = np.stack(arrays)
            out.flush()
            progress.write(f'{chunk_idx}\n')
            progress.flush()

            n_done_files += stop - start
            elapsed = time.time() - t_start
            rate = n_done_files / max(elapsed, 1e-9)
            remaining = (n - n_done_files) / max(rate, 1e-9)
            print(f'chunk {chunk_idx + 1}/{total_chunks}  '
                  f'files {n_done_files:,}/{n:,}  '
                  f'{rate:,.0f} files/s  eta {remaining / 60:.1f} min', flush=True)

    # Verify random rows against the source files.
    print('Verifying random samples...', flush=True)
    packed = np.load(out_path, mmap_mode='r')
    rng = random.Random(0)
    for idx in rng.sample(range(n), min(args.verify_samples, n)):
        src = np.load(os.path.join(args.source, fnames[idx])).astype(np.float32)
        if not np.array_equal(packed[idx], src):
            print(f'MISMATCH at row {idx} ({fnames[idx]})', flush=True)
            sys.exit(1)
    print(f'OK: {out_path} verified against source '
          f'({min(args.verify_samples, n)} random rows). '
          f'You can now delete {progress_path}.', flush=True)


if __name__ == '__main__':
    main()
