"""
Samples a large number of images from a trained SiT checkpoint (REPA / REG /
RAD_v1) using DDP and saves a .npz file that can be used to compute FID and
other metrics via evaluations/evaluator.py (ADM evaluation suite).

The model/method configuration is read from the config embedded in the
checkpoint by train.py; only sampling options are set on the command line.

Launch: torchrun --nproc_per_node=N generate.py --ckpt <path> [options]
"""
import argparse
import hashlib
import logging
import math
import os
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from diffusers.models import AutoencoderKL
from PIL import Image
from tqdm import tqdm

from models.build import load_model
from models.sit import SiT_RAD_Flow
from samplers import euler_sampler, euler_maruyama_sampler, unipc_sampler

logger = logging.getLogger(__name__)

samplers = {
    "ode": euler_sampler,
    "sde": euler_maruyama_sampler,
    "unipc": unipc_sampler,
}

def create_npz_from_sample_folder(sample_dir, num=50_000):
    """
    Builds a single .npz file from a folder of .png samples.
    """
    samples = []
    for i in tqdm(range(num), desc="Building .npz file from samples"):
        sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    samples = np.stack(samples)
    assert samples.shape == (num, samples.shape[1], samples.shape[2], 3)
    npz_path = f"{sample_dir}.npz"
    # write under a temporary name and rename, so a job killed mid-write (spot
    # preemption, time limit) never leaves a truncated .npz that generate.sh
    # would later reuse as a finished batch
    tmp_path = f"{npz_path}.partial"
    with open(tmp_path, "wb") as f:
        np.savez(f, arr_0=samples)
    os.replace(tmp_path, npz_path)
    logger.info(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path


def shorten_folder_name(exp_name, suffix, max_len=240):
    """
    Returns exp_name + suffix, truncating exp_name (and tagging it with a short
    hash of the full name) when it exceeds max_len bytes, so that "<folder>.npz"
    stays under the 255-byte file name limit. The sampling suffix (-step.../-beta... etc.) is kept intact as
    the launch scripts and evaluations match batches on it.
    """
    if len((exp_name + suffix).encode()) <= max_len:
        return exp_name + suffix
    digest = hashlib.sha1(exp_name.encode()).hexdigest()[:8]
    keep = max_len - len(suffix.encode()) - len(digest) - 1
    assert keep > 0, f"sampling suffix too long for a file name: {suffix}"
    return f"{exp_name.encode()[:keep].decode(errors='ignore')}_{digest}{suffix}"


def main(args):
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU."
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.set_grad_enabled(False)

    # Setup DDP:
    # rank 0 builds the .npz from up to 50k .png files on a network FS after the
    # last barrier; that can exceed NCCL's default 10-min collective timeout and
    # abort the other ranks, so give the process group a generous one
    dist.init_process_group("nccl", timeout=timedelta(hours=3))
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    logger.info(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # Load checkpoint and rebuild the model from its embedded config:
    model, cfg, step = load_model(args.ckpt, beta=args.beta, gamma=args.gamma)
    model = model.to(device)
    model.eval()  # important!
    if args.control_mode != "sample":
        if not isinstance(model, SiT_RAD_Flow):
            raise ValueError("--control-mode mean needs a flow-policy RAD variant (RAD_*FLOW*); "
                             f"this checkpoint is {cfg.model.variant}")
        if args.control_k < 2:
            raise ValueError(f"--control-mode {args.control_mode} needs --control-k >= 2 (got {args.control_k}); "
                             "K=1 is plain sampling")
        # set before the samplers draw any fixed control noise: it is drawn K per sample
        model.control_mode, model.control_k = args.control_mode, args.control_k
    if args.control_noise != "fresh":
        if not hasattr(model, "sample_control_noise"):
            raise ValueError(f"--control-noise {args.control_noise} only applies to RAD variants that sample their "
                             f"controls (SiT_RAD_v1 and subclasses); this checkpoint is {cfg.model.variant}")
        if model.sample_dist != "normal":
            raise ValueError(f"--control-noise {args.control_noise} needs the Gaussian control policy "
                             f"(loss.sample_dist=normal); this checkpoint uses {model.sample_dist}")
    if args.control_rho != 0.0:
        if not 0.0 < args.control_rho <= 1.0:
            raise ValueError(f"--control-rho must be in [0, 1] (got {args.control_rho})")
        if not hasattr(model, "sample_control_noise") or model.sample_dist != "normal":
            raise ValueError("--control-rho needs a RAD variant with the Gaussian control policy "
                             f"(SiT_RAD_v1 and subclasses, loss.sample_dist=normal); this checkpoint is "
                             f"{cfg.model.variant}")
        if args.control_mode != "sample":
            raise ValueError("--control-rho is not supported with --control-mode mean")
    if (args.control_rho != 0.0 or args.guide_ckpt is not None) and args.mode == "unipc":
        raise ValueError("--control-rho / --guide-ckpt apply to the Euler samplers (--mode ode | sde), not unipc")
    # RAD controls of a CFG pair: only SiT_RAD_v1 and subclasses can share them
    cfg_shares_controls = hasattr(model, "sample_shared_cfg_controls")
    # CFG evaluates the [conditional; unconditional] pair when the velocity is guided
    cfg_active = args.cfg_scale > 1.0
    assert not cfg_active or model.use_cfg, \
        "CFG (cfg_scale > 1.0) requires a model trained with loss.cfg_prob > 0 " \
        "(no null-class embedding otherwise)"
    if cfg_active and rank == 0:
        if cfg_shares_controls:
            logger.info(f"CFG controls: {args.cfg_controls}")
        elif args.cfg_controls == "shared" and hasattr(model, "sample_controls"):
            logger.warning(f"{cfg.model.variant} cannot share controls across a CFG pair; "
                           "each half samples its own (--cfg-controls independent)")
    if rank == 0:
        logger.info(f"Loaded {cfg.model.variant} / {cfg.model.name} from {args.ckpt} (step {step})")
        logger.info(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Autoguidance: a weaker model (e.g. an early checkpoint of the same run)
    # conditioned on the same label; on top of CFG when that is active
    guide_model = None
    if args.guide_ckpt is not None:
        if cfg.model.variant == "REG":
            raise ValueError("--guide-ckpt is not wired for the REG cls token")
        if args.control_mode != "sample":
            raise ValueError("--guide-ckpt is not supported with --control-mode mean")
        g_beta = args.beta if args.guide_beta is None else args.guide_beta
        try:
            guide_model, g_cfg, g_step = load_model(args.guide_ckpt, beta=g_beta)
        except ValueError:      # non-RAD weak model (e.g. plain SiT / REPA): no policy std to set
            g_beta = None
            guide_model, g_cfg, g_step = load_model(args.guide_ckpt)
        guide_model = guide_model.to(device).eval()
        if (g_cfg.data.resolution, g_cfg.model.num_classes) != (cfg.data.resolution, cfg.model.num_classes):
            raise ValueError("--guide-ckpt must have the main model's resolution and number of classes")
        if hasattr(model, "sample_control_noise") and hasattr(guide_model, "sample_control_noise"):
            # the weak model reuses the main model's policy noise
            shapes = [tuple(m.sample_control_noise(1, device="cpu").shape) for m in (model, guide_model)]
            if shapes[0] != shapes[1]:
                raise ValueError(f"main / guide policy-noise shapes differ: {shapes}")
        if rank == 0:
            logger.info(f"Autoguidance: weak model {g_cfg.model.variant} / {g_cfg.model.name} from {args.guide_ckpt} "
                        f"(step {g_step}, beta {g_beta}), scale {args.guide_scale} on "
                        f"t in [{args.guidance_low}, {args.guidance_high}]"
                        + (", on top of CFG" if cfg_active else ""))

    # Latent normalization: train.py's SD-VAE convention (x / 0.18215) unless the
    # checkpoint carries per-channel stats (released iREPA / REPA-E checkpoints,
    # wrapped with cfg.latents = {scale, bias[, vae]}): decode x / scale + bias
    lat = cfg.get("latents")
    if guide_model is not None and g_cfg.get("latents") != lat:
        raise ValueError("--guide-ckpt must use the main model's latent normalization (cfg.latents)")
    if lat is None:
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
        unnormalize = lambda x: x / 0.18215  # exactly the old expression: older batches stay bit-reproducible
    else:
        vae = AutoencoderKL.from_pretrained(lat.get("vae") or f"stabilityai/sd-vae-ft-{args.vae}").to(device)
        latents_scale = torch.tensor(list(lat.scale), device=device).view(1, -1, 1, 1)
        latents_bias = torch.tensor(list(lat.bias), device=device).view(1, -1, 1, 1)
        unnormalize = lambda x: x / latents_scale + latents_bias
        if rank == 0:
            logger.info(f"Latent stats from the checkpoint ({lat.get('source')}); "
                        f"VAE {lat.get('vae') or 'sd-vae-ft-' + args.vae}")

    # Create folder to save samples:
    # solver segment: <mode><steps>, plus the order/variant for unipc so
    # batches drawn with different orders never alias (generate.sh keys on it)
    solver = f"{args.mode}{args.num_steps}"
    if args.mode == "unipc":
        solver += f"-o{args.unipc_order}{args.unipc_variant}"
    folder_name = (f"-step{step:07d}-{solver}"
                   f"-cfg{args.cfg_scale}-g{args.guidance_low}-{args.guidance_high}"
                   f"-seed{args.global_seed}")
    if cfg.model.variant == "REG":
        folder_name += f"-clscfg{args.cls_cfg_scale}"
    if args.control_mode != "sample":
        folder_name += f"-ctrl{args.control_mode}{args.control_k}"
    if args.beta is not None:
        folder_name += f"-beta{args.beta}"
    if args.gamma is not None:
        folder_name += f"-gamma{args.gamma}"
    if args.control_noise != "fresh":
        folder_name += f"-ctrl{args.control_noise}"
    if cfg_active and args.cfg_controls != "shared":
        folder_name += f"-cfgctrl{args.cfg_controls}"
    if args.control_rho != 0.0:
        folder_name += f"-rho{args.control_rho}"
    if guide_model is not None:
        # the weak model's checkpoint file name, e.g. -ag1.5-g0100000 (train.py names them by step)
        folder_name += f"-ag{args.guide_scale}-g{os.path.splitext(os.path.basename(args.guide_ckpt))[0]}"
    if args.balanced_labels:
        folder_name += "-bal"
    # long exp names are truncated so that "<folder>.npz" stays a valid file name
    folder_name = shorten_folder_name(cfg.exp_name, folder_name)
    sample_folder_dir = os.path.join(args.sample_dir, folder_name)
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        logger.info(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    # Figure out how many samples we need to generate on each GPU and how many iterations we need to run:
    n = args.per_proc_batch_size
    global_batch_size = n * dist.get_world_size()
    # To make things evenly-divisible, we'll sample a bit more than we need and then discard the extra samples:
    total_samples = int(math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size)
    iterations = total_samples // global_batch_size
    if rank == 0:
        logger.info(f"Total number of images that will be sampled: {total_samples}")

    sampler = samplers[args.mode]
    # solver-specific options (the Euler samplers take none)
    sampler_kwargs = {}
    if args.mode == "unipc":
        sampler_kwargs = {"order": args.unipc_order, "variant": args.unipc_variant}
    # correlated policy noise and autoguidance (Euler samplers only): passed only when set
    if args.control_rho != 0.0:
        sampler_kwargs["control_rho"] = args.control_rho
    if guide_model is not None:
        sampler_kwargs.update(guide_model=guide_model, guide_scale=args.guide_scale)
    latent_size = cfg.data.resolution // 8
    pbar = tqdm(range(iterations)) if rank == 0 else range(iterations)
    total = 0
    for _ in pbar:
        z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
        y = torch.randint(0, cfg.model.num_classes, (n,), device=device)
        if args.balanced_labels:
            # class-balanced labels (the VAR/MAR FID protocol): the sample with global index g
            # (its .png name, see below) gets class g mod num_classes, so the first
            # num_fid_samples images hold every class equally often. The random draw above is
            # kept so the noise stream is the same as with random labels.
            gidx = torch.arange(n, device=device) * dist.get_world_size() + rank + total
            y = gidx % cfg.model.num_classes
        # REG jointly denoises the encoder cls token, so it gets its own latent
        cls_z = torch.randn(n, model.z_dims[0], device=device) if cfg.model.variant == "REG" else None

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
            **sampler_kwargs,
            control_noise=args.control_noise,
            cfg_controls=args.cfg_controls,
        ).to(torch.float32)

        samples = vae.decode(unnormalize(samples)).sample
        samples = (samples + 1) / 2.
        samples = torch.clamp(
            255. * samples, 0, 255
            ).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

        # Save samples to disk as individual .png files
        for i, sample in enumerate(samples):
            index = i * dist.get_world_size() + rank + total
            Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size

    # Make sure all processes have finished saving their samples before attempting to convert to .npz
    dist.barrier()
    if rank == 0:
        create_npz_from_sample_folder(sample_folder_dir, args.num_fid_samples)
        logger.info("Done.")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to a train.py checkpoint (.pt).")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)

    # vae
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")

    # number of samples
    parser.add_argument("--per-proc-batch-size", type=int, default=64)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)

    # sampling related hyperparameters
    parser.add_argument("--mode", type=str, choices=["sde", "ode", "unipc"], default="sde",
                        help="Solver: sde = Euler-Maruyama, ode = Euler (probability-flow ODE), "
                             "unipc = UniPC multistep predictor-corrector (ODE). --num-steps is the NFE for all three.")
    parser.add_argument("--num-steps", type=int, default=250)
    parser.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False)  # only for ode
    parser.add_argument("--unipc-order", type=int, default=2,
                        help="UniPC multistep order (1-3 typical; 2 = reference default). unipc mode only.")
    parser.add_argument("--unipc-variant", type=str, choices=["bh1", "bh2"], default="bh2",
                        help="UniPC B(h) variant: bh1 = h, bh2 = exp(h)-1 (reference default). unipc mode only.")
    parser.add_argument("--cfg-scale", type=float, default=1.0, help="1.0 disables CFG.")
    parser.add_argument("--cls-cfg-scale", type=float, default=1.0, help="CFG scale of the REG cls token.")
    parser.add_argument("--guidance-low", type=float, default=0.)
    parser.add_argument("--guidance-high", type=float, default=1.)
    parser.add_argument("--beta", type=float, default=None,
                        help="Controller-policy std for RAD variants; defaults to the training value (cfg.loss.beta).")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Control-normalization mean-removal strength for RAD_CN_MOD_FLOW; "
                             "defaults to the training value (cfg.loss.gamma).")
    parser.add_argument("--control-noise", type=str, choices=["fresh", "fixed"], default="fresh",
                        help="RAD only: policy noise for the sampled controls. fresh (default) draws new noise "
                             "at every sampler step; fixed draws it once per sample and reuses it at every "
                             "step of the trajectory (and for both halves of a CFG pair). Adds -ctrlfixed "
                             "to the sample folder name.")
    parser.add_argument("--cfg-controls", type=str, choices=["shared", "independent"], default="shared",
                        help="RAD only, with --cfg-scale > 1: controls of a CFG pair. shared (default) samples them "
                             "once from the conditional policy and uses the same controls for the conditional and "
                             "unconditional predictions; independent lets each half sample from its own policy. "
                             "independent adds -cfgctrlindependent to the sample folder name.")
    parser.add_argument("--control-mode", type=str, choices=["sample", "mean"], default="sample",
                        help="RAD flow variants: how the control is drawn at each sampler step. sample: one policy "
                             "draw; mean: K draws, plain average of the K velocities (K denoiser evaluations per "
                             "step). Composes with --control-noise fixed (K noises per sample, reused at every "
                             "step) and the CFG control modes. Adds -ctrlmean<K> to the "
                             "sample folder name.")
    parser.add_argument("--control-k", type=int, default=1,
                        help="K for --control-mode mean (K denoiser passes per step: divide --per-proc-batch-size "
                             "by K).")
    parser.add_argument("--control-rho", type=float, default=0.0,
                        help="RAD only, ode/sde: cross-token correlation rho of the policy noise, "
                             "eps_i = rho * g + sqrt(1 - rho^2) * e_i with g shared by all tokens of a sample "
                             "(drawn once per trajectory with --control-noise fixed, per step with fresh). "
                             "0 (default) is the plain iid noise; a value != 0 adds -rho<r> to the sample folder name.")
    parser.add_argument("--guide-ckpt", type=str, default=None,
                        help="ode/sde: autoguidance weak model checkpoint (e.g. an early checkpoint of the same run). "
                             "On t in [--guidance-low, --guidance-high] the velocity becomes "
                             "v_weak + w (v - v_weak), or v_cfg + (w - 1)(v_cond - v_weak) on top of CFG. Adds "
                             "-ag<w>-g<ckpt file name> to the sample folder name.")
    parser.add_argument("--guide-scale", type=float, default=1.0,
                        help="Autoguidance scale w (1.0 = no autoguidance).")
    parser.add_argument("--guide-beta", type=float, default=None,
                        help="Policy std of a RAD weak model (default: --beta).")
    parser.add_argument("--balanced-labels", action="store_true",
                        help="Class-balanced labels: sample g gets class g mod num_classes, so the first "
                             "--num-fid-samples images cover every class equally (FID protocol of VAR/MAR; "
                             "random labels otherwise). Adds -bal to the sample folder name.")

    args = parser.parse_args()
    main(args)
