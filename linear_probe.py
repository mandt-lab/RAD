"""
Linear-probing evaluation of a train.py checkpoint, following REPA (App. C,
"Linear probing") and SRA (App. C): the noised ImageNet latents
x_t = alpha_t x + sigma_t eps are passed through the frozen network with the
null class label (RAD variants sample their controls from the policy, as at
inference); the patch tokens output by every probed block are average-pooled
into one feature vector per block, and a linear classifier (parameter-free
BatchNorm + Linear; Adam, cosine decay) is trained on the ImageNet-train
features and scored by top-1 accuracy on the ImageNet-val features, for every
(block, t). Defaults are REPA's (90 epochs, batch 16,384, lr 1e-3); SRA uses
--epochs 80 --batch-size 4096. Block l is the output of the l-th SiTBlock, so
for RAD variants blocks beyond encoder_depth see the injected controls.
Features are extracted once per t from the center-cropped 256x256 latents
(one noise draw per image, no crop augmentation).

Timesteps are distributed over the ranks (one t per GPU at a time); rank 0
gathers the results into a CSV and logs a block x t accuracy table.

Launch: torchrun --nproc_per_node=N linear_probe.py --ckpt <path> \
            --train-dir <packed latents dir> --val-dir <packed latents dir>
Both dirs hold the latents.npy / labels.npy written by preprocessing/pack_latents.py.
"""
import argparse
import csv
import logging
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from loss import SILoss
from models.build import load_model

logger = logging.getLogger(__name__)

LATENT_SCALE = 0.18215  # train.py's latents_scale


class PackedLatents(Dataset):
    """Contiguous batches of the packed SD-VAE moments (N, 8, 32, 32) and
    labels (N,) written by preprocessing/pack_latents.py."""

    def __init__(self, data_dir, batch_size):
        self.latents = np.load(os.path.join(data_dir, "latents.npy"), mmap_mode="r")
        self.labels = np.load(os.path.join(data_dir, "labels.npy"))
        assert len(self.latents) == len(self.labels), f"{data_dir}: latents/labels length mismatch"
        self.batch_size = batch_size

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, i):
        s, e = i * self.batch_size, min((i + 1) * self.batch_size, len(self.labels))
        return torch.from_numpy(np.ascontiguousarray(self.latents[s:e])), torch.from_numpy(self.labels[s:e])


@torch.no_grad()
def extract_features(model, data_dir, t, layers, interpolant, args, device):
    """Average-pooled outputs of the probed blocks for every image in data_dir
    at timestep t: features (N, L, D) bfloat16 on the CPU, labels (N,)."""
    ds = PackedLatents(data_dir, args.extract_batch_size)
    loader = DataLoader(ds, batch_size=None, num_workers=args.num_workers, pin_memory=True)
    feats = torch.empty(len(ds.labels), len(layers), model.hidden_size, dtype=torch.bfloat16)
    pooled = {}
    hooks = [model.blocks[l - 1].register_forward_hook(
                 lambda _m, _i, out, l=l: pooled.__setitem__(l, out.mean(dim=1)))
             for l in layers]
    alpha_t, sigma_t = (float(v) for v in interpolant(torch.tensor(t))[:2])
    n = 0
    for moments, _ in loader:
        mean, std = moments.to(device, non_blocking=True).chunk(2, dim=1)
        x = (mean + std * torch.randn_like(mean)) * LATENT_SCALE  # train.py's sample_posterior
        x_t = alpha_t * x + sigma_t * torch.randn_like(x)
        model(x_t, torch.full((len(x),), t, device=device),
              torch.full((len(x),), model.num_classes, device=device, dtype=torch.long))
        feats[n:n + len(x)] = torch.stack([pooled[l] for l in layers], dim=1).to(torch.bfloat16).cpu()
        n += len(x)
    for h in hooks:
        h.remove()
    return feats, torch.from_numpy(ds.labels)


def train_probe(tr_x, tr_y, va_x, va_y, num_classes, args, device):
    """Train one linear head (parameter-free BatchNorm + Linear) per probed
    block jointly on the train features; return the val top-1 per block."""
    N, L, D = tr_x.shape
    steps_per_epoch = N // args.batch_size
    assert steps_per_epoch > 0, f"--batch-size {args.batch_size} exceeds the {N} train features"
    bn = torch.nn.BatchNorm1d(L * D, affine=False).to(device)
    W = torch.zeros(L, D, num_classes, device=device, requires_grad=True)
    b = torch.zeros(L, num_classes, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps_per_epoch)

    def logits(x):  # (B, L, D) -> (B, L, C)
        x = bn(x.to(device, non_blocking=True).float().flatten(1)).view(-1, L, D)
        return torch.einsum("bld,ldc->blc", x, W) + b

    for epoch in range(args.epochs):
        perm = torch.randperm(N)
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch_size:(i + 1) * args.batch_size]
            out, y = logits(tr_x[idx]), tr_y[idx].to(device)
            # the heads share no parameters, so the summed CE trains them independently
            loss = F.cross_entropy(out.flatten(0, 1), y.repeat_interleave(L)) * L
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            logger.info(f"epoch {epoch + 1}/{args.epochs}: mean train CE per head {loss.item() / L:.4f}")

    bn.eval()
    with torch.no_grad():
        correct = torch.zeros(L, device=device)
        for i in range(0, len(va_y), args.batch_size):
            pred = logits(va_x[i:i + args.batch_size]).argmax(dim=-1)
            correct += (pred == va_y[i:i + args.batch_size, None].to(device)).sum(dim=0)
    return (correct / len(va_y)).tolist()


def write_csv(path, rows, key=("step", "t", "layer", "beta", "gamma")):
    """Append rows to the CSV, replacing existing rows with the same key."""
    keyf = lambda r: tuple("" if r[k] is None else str(r[k]) for k in key)
    new_keys = {keyf(r) for r in rows}
    old = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if keyf(r) not in new_keys]
    fieldnames = list(dict.fromkeys([*(old[0].keys() if old else []), *rows[0].keys()]))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(old + rows)


def log_table(rows):
    ts, layers = sorted({r["t"] for r in rows}), sorted({r["layer"] for r in rows})
    acc = {(r["layer"], r["t"]): r["top1"] for r in rows}
    lines = ["block" + "".join(f"{f't={t}':>10}" for t in ts)]
    lines += [f"{l:>5}" + "".join(f"{100 * acc[l, t]:>10.2f}" for t in ts) for l in layers]
    logger.info("val top-1 (%)\n" + "\n".join(lines))


def main(args):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    if rank != 0:
        logging.getLogger().setLevel(logging.WARNING)
    if torch.cuda.is_available():
        device = torch.device("cuda", rank % torch.cuda.device_count())
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
    torch.manual_seed(args.seed * world + rank)

    model, cfg, step = load_model(args.ckpt, beta=args.beta, gamma=args.gamma)
    if cfg.model.variant == "REG":
        raise NotImplementedError("REG denoises a cls token alongside the patches; its probe input is not defined here")
    assert model.use_cfg, "probing feeds the null class label, which needs a model trained with loss.cfg_prob > 0"
    model = model.to(device).eval()
    layers = args.layers or list(range(1, len(model.blocks) + 1))
    assert all(1 <= l <= len(model.blocks) for l in layers), f"--layers must lie in [1, {len(model.blocks)}]"
    interpolant = SILoss(path_type=cfg.loss.path_type).interpolant
    logger.info(f"Loaded {cfg.model.variant} / {cfg.model.name} from {args.ckpt} (step {step}); "
                f"probing blocks {layers} at t in {args.timesteps} on {world} rank(s)")

    rows = []
    for t in args.timesteps[rank::world]:
        tr_x, tr_y = extract_features(model, args.train_dir, t, layers, interpolant, args, device)
        va_x, va_y = extract_features(model, args.val_dir, t, layers, interpolant, args, device)
        logger.info(f"t={t}: extracted {tuple(tr_x.shape)} train / {tuple(va_x.shape)} val features")
        top1 = train_probe(tr_x, tr_y, va_x, va_y, model.num_classes, args, device)
        del tr_x, va_x
        rows += [dict(step=step, t=t, layer=l, top1=round(acc, 5),
                      beta=cfg.loss.get("beta"), gamma=cfg.loss.get("gamma"),
                      epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                      num_train=len(tr_y), num_val=len(va_y)) for l, acc in zip(layers, top1)]
    if distributed:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        rows = [r for rs in gathered for r in rs]
        dist.destroy_process_group()
    if rank == 0:
        write_csv(args.csv, rows)
        log_table(rows)
        logger.info(f"Wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=str, required=True, help="Path to a train.py checkpoint (.pt).")
    parser.add_argument("--train-dir", type=str, required=True, help="Packed ImageNet-train latents dir.")
    parser.add_argument("--val-dir", type=str, required=True, help="Packed ImageNet-val latents dir.")
    parser.add_argument("--csv", type=str, default=None,
                        help="Results CSV (default: <exp_dir>/probe/linear_probe.csv next to the checkpoints).")
    parser.add_argument("--timesteps", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75],
                        help="Noise levels t of the probe inputs x_t.")
    parser.add_argument("--layers", type=int, nargs="*", default=None,
                        help="1-indexed blocks to probe (default: all).")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=16384, help="Linear-head batch size.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--extract-batch-size", type=int, default=256, help="SiT forward batch size.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=None,
                        help="Controller-policy std for RAD variants; defaults to the training value.")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Control-normalization strength for RAD_CN_MOD_FLOW; defaults to the training value.")
    args = parser.parse_args()
    if args.csv is None:
        args.csv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt))), "probe", "linear_probe.csv")
    main(args)
