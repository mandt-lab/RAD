"""
Class-conditional sample sheets for paper figures. Same model loading and sampler
call as generate.py, but instead of random labels each class in --class-labels
gets --samples-per-class images from its own seed (global_seed * 100000 + class
id), so a sample is reproducible regardless of the number of GPUs. Classes are
split round-robin over the ranks.

Output (under --out-dir):
    <cid>_<name>/<k>.png     individual 256x256 samples, k = 0 .. N-1
    grids/<cid>_<name>.png   all N samples of the class in a grid (--grid-cols wide)
    overview.jpg             first --grid-cols samples of every class, one row per class
    manifest.json            checkpoint, sampling config, per-class seeds

The paper's XL/2 sample figures (1M checkpoint) use
    --mode ode --num-steps 50 --beta 0.8 --control-noise fixed --control-rho 0.1
    --cfg-scale 2.5 --guidance-low 0.0 --guidance-high 0.75 --cfg-controls shared
    --guide-ckpt <exp_dir>/checkpoints/0100000.pt --guide-scale 1.5 --guide-beta 0.8
    --per-proc-batch-size 64 --samples-per-class 128 --global-seed 0

Launch: torchrun --nproc_per_node=N sample_visuals.py --ckpt <path> --out-dir <dir> --class-labels 1,2,3 [options]
"""
import argparse
import json
import logging
import math
import os

import numpy as np
import torch
import torch.distributed as dist
from diffusers.models import AutoencoderKL
from PIL import Image

from models.build import load_model
from samplers import euler_sampler, euler_maruyama_sampler

logger = logging.getLogger(__name__)

samplers = {
    "ode": euler_sampler,
    "sde": euler_maruyama_sampler,
}


def class_names():
    try:
        from torchvision.models import ResNet50_Weights
        return ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    except Exception:
        return None


def tile(images, cols, pad=2, fill=255):
    """images: list of HxWx3 uint8 arrays -> one grid image."""
    h, w = images[0].shape[:2]
    rows = math.ceil(len(images) / cols)
    grid = np.full((rows * h + (rows - 1) * pad, cols * w + (cols - 1) * pad, 3), fill, dtype=np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        grid[r * (h + pad):r * (h + pad) + h, c * (w + pad):c * (w + pad) + w] = im
    return grid


def main(args):
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.set_grad_enabled(False)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = rank % torch.cuda.device_count()
    torch.cuda.set_device(device)

    model, cfg, step = load_model(args.ckpt, beta=args.beta, gamma=args.gamma)
    model = model.to(device)
    model.eval()
    if args.control_noise != "fresh":
        assert hasattr(model, "sample_control_noise") and model.sample_dist == "normal"
    cfg_active = args.cfg_scale > 1.0
    assert not cfg_active or model.use_cfg, "CFG requires a model trained with loss.cfg_prob > 0"
    if rank == 0:
        logger.info(f"Loaded {cfg.model.variant} / {cfg.model.name} from {args.ckpt} (step {step})")
    guide_model = None
    if args.guide_ckpt is not None:
        g_beta = args.beta if args.guide_beta is None else args.guide_beta
        guide_model, g_cfg, g_step = load_model(args.guide_ckpt, beta=g_beta)
        guide_model = guide_model.to(device).eval()
        assert g_cfg.data.resolution == cfg.data.resolution and g_cfg.model.num_classes == cfg.model.num_classes
        shapes = [tuple(m.sample_control_noise(1, device="cpu").shape) for m in (model, guide_model)]
        assert shapes[0] == shapes[1], f"main / guide policy-noise shapes differ: {shapes}"
        if rank == 0:
            logger.info(f"Autoguidance: weak model {g_cfg.model.name} step {g_step} (beta {g_beta}), "
                        f"scale {args.guide_scale} on t in [{args.guidance_low}, {args.guidance_high}]")
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    names = class_names()
    labels = [int(c) for c in args.class_labels.split(",")]

    def tag(c):
        name = names[c] if names is not None else "class"
        return f"{c:03d}_" + "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")

    if rank == 0:
        os.makedirs(os.path.join(args.out_dir, "grids"), exist_ok=True)
        for c in labels:
            os.makedirs(os.path.join(args.out_dir, tag(c)), exist_ok=True)
        logger.info("classes: " + ", ".join(tag(c) for c in labels))
    dist.barrier()

    sampler = samplers[args.mode]
    # correlated policy noise and autoguidance: passed only when set, as in generate.py
    sampler_kwargs = {}
    if args.control_rho != 0.0:
        sampler_kwargs["control_rho"] = args.control_rho
    if guide_model is not None:
        sampler_kwargs.update(guide_model=guide_model, guide_scale=args.guide_scale)
    latent_size = cfg.data.resolution // 8
    n, bs = args.samples_per_class, args.per_proc_batch_size
    for c in labels[rank::world]:
        torch.manual_seed(args.global_seed * 100000 + c)
        images = []
        for start in range(0, n, bs):
            m = min(bs, n - start)
            z = torch.randn(m, model.in_channels, latent_size, latent_size, device=device)
            y = torch.full((m,), c, dtype=torch.long, device=device)
            cls_z = torch.randn(m, model.z_dims[0], device=device) if cfg.model.variant == "REG" else None
            samples = sampler(
                model, z, y,
                num_steps=args.num_steps,
                heun=args.heun,
                cfg_scale=args.cfg_scale,
                cls_cfg_scale=args.cls_cfg_scale,
                guidance_low=args.guidance_low,
                guidance_high=args.guidance_high,
                path_type=cfg.loss.path_type,
                cls_latents=cls_z,
                control_noise=args.control_noise,
                cfg_controls=args.cfg_controls,
                **sampler_kwargs,
            ).to(torch.float32)
            samples = vae.decode(samples / 0.18215).sample
            samples = torch.clamp(255. * (samples + 1) / 2., 0, 255).permute(0, 2, 3, 1)
            images += list(samples.to("cpu", dtype=torch.uint8).numpy())
        for k, im in enumerate(images):
            Image.fromarray(im).save(os.path.join(args.out_dir, tag(c), f"{k:03d}.png"))
        Image.fromarray(tile(images, args.grid_cols)).save(os.path.join(args.out_dir, "grids", f"{tag(c)}.png"))
        logger.info(f"rank {rank}: {tag(c)} done ({len(images)} samples)")

    dist.barrier()
    if rank == 0:
        thumbs = []
        for c in labels:
            for k in range(min(args.grid_cols, n)):
                im = Image.open(os.path.join(args.out_dir, tag(c), f"{k:03d}.png"))
                thumbs.append(np.array(im.resize((128, 128), Image.BICUBIC)))
        Image.fromarray(tile(thumbs, min(args.grid_cols, n))).save(os.path.join(args.out_dir, "overview.jpg"), quality=92)
        manifest = dict(ckpt=args.ckpt, step=step, variant=cfg.model.variant, model=cfg.model.name,
                        guide_ckpt=args.guide_ckpt, guide_scale=args.guide_scale,
                        args=vars(args), classes={tag(c): args.global_seed * 100000 + c for c in labels})
        with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        logger.info(f"Done: {args.out_dir}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--class-labels", type=str, required=True, help="comma-separated ImageNet class ids")
    parser.add_argument("--samples-per-class", type=int, default=64)
    parser.add_argument("--grid-cols", type=int, default=8)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")
    parser.add_argument("--per-proc-batch-size", type=int, default=64)
    parser.add_argument("--mode", type=str, choices=["sde", "ode"], default="ode")
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--cls-cfg-scale", type=float, default=1.0)
    parser.add_argument("--guidance-low", type=float, default=0.)
    parser.add_argument("--guidance-high", type=float, default=1.)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--control-noise", type=str, choices=["fresh", "fixed"], default="fresh")
    parser.add_argument("--cfg-controls", type=str, choices=["shared", "independent"], default="shared")
    parser.add_argument("--control-rho", type=float, default=0.0,
                        help="cross-token correlation of the policy noise (see generate.py --control-rho)")
    parser.add_argument("--guide-ckpt", type=str, default=None, help="autoguidance weak model checkpoint")
    parser.add_argument("--guide-scale", type=float, default=1.0)
    parser.add_argument("--guide-beta", type=float, default=None, help="weak model policy std (default --beta)")
    main(parser.parse_args())
