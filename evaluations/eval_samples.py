"""
Evaluates one or more sample batches (.npz from generate.py) against a
reference batch with the ADM evaluation suite (FID, sFID, Inception Score,
precision, recall) and appends one results-plus-metadata row per batch to a
CSV. Reference activations are computed once per invocation and cached on
disk next to the reference batch, so later invocations skip them entirely.

Used by scripts/generate.sh after generation; can also be invoked directly:
    python evaluations/eval_samples.py --sample-batch <run1>.npz <run2>.npz \
        --ref-batch VIRTUAL_imagenet256_labeled.npz --csv metrics.csv \
        --meta mode=sde --meta cfg_scale=1.0
"""
import argparse
import csv
import fcntl
import os
import re

import numpy as np
import tensorflow.compat.v1 as tf

from evaluator import Evaluator

STEP_RE = re.compile(r"-step(\d+)-")


def read_ref_activations(evaluator, ref_batch):
    """Reference (pool, spatial) Inception activations, cached beside the
    reference batch after the first computation."""
    cache_path = ref_batch + ".acts.npz"
    if os.path.exists(cache_path):
        print(f"loading cached reference activations from {cache_path}")
        cached = np.load(cache_path)
        return cached["pool"], cached["spatial"]
    acts = evaluator.read_activations(ref_batch)
    np.savez(cache_path, pool=acts[0], spatial=acts[1])
    print(f"cached reference activations at {cache_path}")
    return acts


def append_row(csv_path, row):
    """Write the row to the CSV, creating it (with header) if needed. If the
    file already exists its column order is kept (new keys are appended as
    extra columns, older rows get them blank), and any existing row(s) for the
    same sample batch (``npz`` column and ``num_samples``) are replaced so
    re-evaluating a batch never leaves duplicate entries. The read-modify-write
    holds an exclusive lock on <csv>.lock, so concurrent jobs evaluating into
    the same metrics.csv cannot drop each other's rows."""
    with open(csv_path + ".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as e:  # e.g. ENOLCK on an NFS mount without a lock manager
            print(f"warning: could not lock {csv_path}.lock ({e}); writing without the lock")
            _append_row_unlocked(csv_path, row)
            return
        try:
            _append_row_unlocked(csv_path, row)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _append_row_unlocked(csv_path, row):
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    fieldnames += [k for k in row if k not in fieldnames]
    # a batch is identified by its .npz name AND its sample count: generate.py
    # names batches without the count, so a 10k and a 50k batch of the same
    # configuration share a name and must not overwrite each other's row
    def same_batch(r):
        return r.get("npz") == row.get("npz") and str(r.get("num_samples", "")) == str(row.get("num_samples", ""))
    replaced = [r for r in rows if same_batch(r)]
    if replaced:
        rows = [r for r in rows if not same_batch(r)]
        print(f"replacing {len(replaced)} existing row(s) for {row.get('npz')} "
              f"({row.get('num_samples')} samples) in {csv_path}")
    rows.append(row)

    tmp_path = csv_path + ".tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, csv_path)


def main(args):
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    evaluator = Evaluator(tf.Session(config=config))
    evaluator.warmup()

    print("computing reference batch statistics...")
    ref_acts = read_ref_activations(evaluator, args.ref_batch)
    ref_stats, ref_stats_spatial = evaluator.read_statistics(args.ref_batch, ref_acts)

    for sample_batch in args.sample_batch:
        print(f"computing sample batch statistics ({sample_batch})...")
        sample_acts = evaluator.read_activations(sample_batch)
        sample_stats, sample_stats_spatial = evaluator.read_statistics(sample_batch, sample_acts)

        m = STEP_RE.search(os.path.basename(sample_batch))
        row = {
            "step": int(m.group(1)) if m else "",
            "num_samples": sample_acts[0].shape[0],
            "fid": sample_stats.frechet_distance(ref_stats),
            "sfid": sample_stats_spatial.frechet_distance(ref_stats_spatial),
            "inception_score": evaluator.compute_inception_score(sample_acts[0]),
        }
        row["precision"], row["recall"] = evaluator.compute_prec_recall(ref_acts[0], sample_acts[0])
        for kv in args.meta:
            key, _, value = kv.partition("=")
            row[key] = value
        row["npz"] = os.path.basename(sample_batch)

        for key in ("fid", "sfid", "inception_score", "precision", "recall"):
            print(f"{key}: {row[key]}")
        append_row(args.csv, row)
        print(f"Recorded results in {args.csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-batch", type=str, required=True, nargs="+",
                        help="One or more sample .npz files written by generate.py.")
    parser.add_argument("--ref-batch", type=str, required=True,
                        help="Path to the ADM reference batch .npz.")
    parser.add_argument("--csv", type=str, required=True,
                        help="CSV to record the results row in (created if missing; an existing "
                             "row for the same .npz is replaced).")
    parser.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE",
                        help="Extra metadata column(s) to record; repeatable.")
    main(parser.parse_args())
