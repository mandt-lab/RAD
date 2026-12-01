"""
Wrap a released REPA-family SiT checkpoint (REPA / iREPA / HASTE / REPA-E train.py
format: keys ema [+ model, opt, args, steps, vae]) into this repo's checkpoint
format ({"ema", "cfg", "steps"}) so models.build.load_model / generate.py can
sample from it. The optimizer and online weights are dropped.

Differences from our REPA variant that are handled here:
  * iREPA's Conv2d projector (projectors.0.projection_layer.*) is moved out of "ema" into
    "aux_state" (sampling never uses projectors; build_model then builds none).
  * REPA-E's BatchNorm latent normalizer (bn.running_mean / running_var) is moved
    out of "ema"; its stats become cfg.latents.{scale, bias}.
  * Per-channel latent stats (iREPA / REPA-E codebases) are stored in
    cfg.latents, decode = vae.decode(x / scale + bias). Without cfg.latents the
    SD-VAE convention of train.py applies (scale 0.18215, bias 0).
Run from the repo root (--verify imports models.build), e.g. for the iREPA release:
    python scripts/baselines/wrap_baseline.py --src <download>/exps_irepa_400k/sit-xl-2-dinov2-vit-b-irepa/checkpoints/0400000.pt \
        --args-json <download>/exps_irepa_400k/sit-xl-2-dinov2-vit-b-irepa/args.json \
        --latent-stats <download>/pretrained_models/sdvae-ft-mse-f8d4-latents-stats.pt \
        --out-root RAD_results/baselines/iREPA_official --method iREPA --note "..." --verify
The iREPA / REPA-E codebases train on stabilityai/sd-vae-ft-mse latents: set cfg.latents.vae to it
(generate.py's default --vae is ema, which decodes those latents wrongly); a local directory
(RAD_results/baselines/vae/sd-vae-ft-mse) keeps compute nodes off the network.
"""
import argparse
import json
import os
import sys

import torch
from omegaconf import OmegaConf

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--args-json", default=None, help="released args.json (used when the ckpt has no args)")
p.add_argument("--out-root", required=True, help="RAD_results/baselines/<METHOD>_official")
p.add_argument("--method", required=True)
p.add_argument("--steps", type=int, default=400_000)
p.add_argument("--note", required=True)
p.add_argument("--latent-stats", default=None, help="iREPA-style *-latents-stats.pt (latents_scale / latents_bias)")
p.add_argument("--vae", default=None, help="diffusers AutoencoderKL dir or hub id to decode with (default SD-VAE)")
p.add_argument("--verify", action="store_true")
a = p.parse_args()

ckpt = torch.load(a.src, map_location="cpu", weights_only=False)
print("top-level keys:", list(ckpt.keys()))
print("ckpt steps:", ckpt.get("steps"))
ema = dict(ckpt["ema"])
args = ckpt.get("args")
if args is None and a.args_json:
    args = json.load(open(a.args_json))
if args is not None and not isinstance(args, dict):
    args = vars(args)
args = args or {}
g = lambda k, d=None: args.get(k, d)
print("released args:", {k: g(k) for k in ("model", "encoder_depth", "enc_type", "proj_coeff", "cfg_prob",
                                          "path_type", "prediction", "qk_norm", "fused_attn", "resolution",
                                          "batch_size", "learning_rate", "mixed_precision", "vae")})
if ckpt.get("steps") is not None:
    assert int(ckpt["steps"]) == a.steps, f"ckpt says {ckpt['steps']} steps, expected {a.steps}"

aux = {}
latents = None
# REPA-E: BatchNorm running stats are the latent normalizer
bn_keys = [k for k in ema if k.startswith("bn.")]
if bn_keys:
    mean, var = ema["bn.running_mean"].float(), ema["bn.running_var"].float()
    latents = {"scale": var.rsqrt().tolist(), "bias": mean.tolist(), "source": "REPA-E bn running stats"}
    for k in bn_keys:
        aux[k] = ema.pop(k)
if a.latent_stats:
    assert latents is None
    st = torch.load(a.latent_stats, map_location="cpu", weights_only=False)
    latents = {"scale": st["latents_scale"].flatten().float().tolist(),
               "bias": st["latents_bias"].flatten().float().tolist(),
               "source": os.path.basename(a.latent_stats)}
if latents is not None and a.vae:
    latents["vae"] = a.vae
# iREPA conv projector
import re  # noqa: E402
conv_keys = [k for k in ema if k.startswith("projectors.") and not re.fullmatch(r"projectors\.\d+\.[024]\.(weight|bias)", k)]
for k in conv_keys:
    aux[k] = ema.pop(k)
print("moved to aux_state:", sorted(aux))

blocks = 1 + max(int(k.split(".")[1]) for k in ema if k.startswith("blocks."))
hidden = ema["x_embedder.proj.weight"].shape[0]
patch = ema["x_embedder.proj.weight"].shape[-1]
name = {(12, 768): "SiT-B", (24, 1024): "SiT-L", (28, 1152): "SiT-XL"}[(blocks, hidden)] + f"/{patch}"
assert g("model", name) == name, (g("model"), name)
assert ema["y_embedder.embedding_table.weight"].shape[0] == 1001, "expected a CFG null-class row"
qk_norm = any(".q_norm." in k for k in ema)
assert bool(g("qk_norm", qk_norm)) == qk_norm
print(f"model {name}: {blocks} blocks, hidden {hidden}, qk_norm {qk_norm}, "
      f"projectors {sorted({k.split('.')[1] for k in ema if k.startswith('projectors.')})}")

proj_coeff = float(g("proj_coeff", 0.5))
enc_type = g("enc_type", "dinov2-vit-b")
enc_short = enc_type.replace("-vit-", "-")
exp_dir = os.path.join(a.out_root, f"{a.method}_official_linear-{enc_short}-enc{int(g('encoder_depth', 8))}"
                       f"_model-{name.replace('/', '-')}_proj{proj_coeff}_{a.steps // 1000}k")
cfg = {
    "model": {"name": name, "short_name": name.replace("/", "-"), "variant": "REPA", "num_classes": 1000,
              "encoder_depth": int(g("encoder_depth", 8)), "fused_attn": bool(g("fused_attn", True)),
              "qk_norm": qk_norm},
    "encoder": {"enc_type": enc_type, "short_name": enc_short},
    "loss": {"name": "REPA", "path_type": g("path_type", "linear"), "prediction": g("prediction", "v"),
             "weighting": g("weighting", "uniform"), "proj_coeff": proj_coeff, "proj_p": 0.0, "proj_c": 0.001,
             "cfg_prob": float(g("cfg_prob", 0.1)), "coeff_tag": f"proj{proj_coeff}_projp0.0"},
    "data": {"data_dir": "n/a (released checkpoint)", "resolution": int(g("resolution", 256)),
             "use_packed_latents": False},
    "loader": {"batch_size": int(g("batch_size", 256))},
    "optim": {"learning_rate": float(g("learning_rate", 1e-4))},
    "logging": {"report_to": "none"},
    "seed": int(g("seed", 0)),
    "exp_name": os.path.basename(exp_dir.rstrip("/")),
    "output_dir": os.path.dirname(exp_dir.rstrip("/")),
    "logging_dir": "logs",
    "resume_step": 0,
    "training": {"max_train_steps": a.steps, "mixed_precision": g("mixed_precision", "fp16"), "allow_tf32": True},
    "source": {"note": a.note, "src": os.path.abspath(a.src),
               "released_args": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                 for k, v in args.items()}},
}
if latents is not None:
    cfg["latents"] = latents
out_dir = os.path.join(exp_dir, "checkpoints")
os.makedirs(out_dir, exist_ok=True)
OmegaConf.save(cfg, os.path.join(exp_dir, "config.yaml"))
out = os.path.join(out_dir, f"{a.steps:07d}.pt")
torch.save({"ema": ema, "cfg": cfg, "steps": a.steps, "aux_state": aux}, out)
print("wrote", out, f"{os.path.getsize(out) / 1e9:.2f} GB")

if a.verify:
    sys.path.insert(0, os.getcwd())
    from models.build import load_model
    model, cfg2, step = load_model(out)
    model.eval()
    n = cfg2.data.resolution // 8
    with torch.no_grad():
        x = torch.randn(2, 4, n, n); t = torch.full((2,), 0.5); y = torch.tensor([1, 2])
        v = model(x, t, y)
        v = v[0] if isinstance(v, (tuple, list)) else v
    print(f"load_model OK: {cfg2.model.variant} {cfg2.model.name} step {step}, "
          f"{sum(q.numel() for q in model.parameters()):,} params; forward {tuple(v.shape)} "
          f"finite {bool(torch.isfinite(v).all())} |v| {v.abs().mean():.3f}")
