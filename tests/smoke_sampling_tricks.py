"""
CPU smoke test for the paper's sampling knobs in samplers.py: correlated policy
noise (ControlNoise, generate.py --control-rho) and autoguidance on top of CFG
(_autoguide, generate.py --guide-ckpt/--guide-scale), on small random
RAD_CN_MOD_FLOW models.

Run (CPU is enough):  OMP_NUM_THREADS=8 python -u tests/smoke_sampling_tricks.py
Optional: SAMPLERS_REF=<path to another samplers.py> (e.g. the xl400k sweep
code that produced the paper FIDs, or this file's pre-port version) adds a
bit-identity check of every case that reference supports.
"""
import importlib.util
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import samplers as S  # noqa: E402
from models.sit import SiT_RAD_CNModFlow  # noqa: E402

N, C, HW, L, D = 3, 4, 8, 16, 32
KW = dict(depth=4, hidden_size=64, decoder_hidden_size=64, patch_size=2, num_heads=4, input_size=HW,
          num_classes=10, use_cfg=True, class_dropout_prob=0.1, z_dims=[D], encoder_depth=2, projector_dim=64,
          combine_scheme="modulate_patches", sample_dist="normal", beta=0.8, num_control_tokens=1,
          num_encoder_tokens=L, path_type="linear", gamma=0.6, flow_depth=2, flow_hidden=32, flow_ctx_dim=16,
          fused_attn=False, qk_norm=False)


def make_model(seed):
    torch.manual_seed(seed)
    m = SiT_RAD_CNModFlow(**KW)
    with torch.no_grad():  # zero-init outputs (final layer, gates, flow couplings) would make every check vacuous
        for p in m.parameters():
            if p.requires_grad and torch.count_nonzero(p) == 0:
                p.normal_(0, 0.05)
    return m.eval()


def section(s):
    print(f"\n=== {s} ===", flush=True)


torch.set_grad_enabled(False)
model, weak = make_model(0), make_model(1)
g = torch.Generator().manual_seed(1)
z = torch.randn(N, C, HW, HW, generator=g)
y = torch.randint(0, 10, (N,), generator=g)
SAMPLERS = {"ode": "euler_sampler", "sde": "euler_maruyama_sampler"}


def run(mod, mode, seed=7, **kw):
    """One sampler call from a fixed RNG state; returns the samples and the next draw of the stream."""
    torch.manual_seed(seed)
    out = getattr(mod, SAMPLERS[mode])(model, z, y, num_steps=8, **kw)
    return out, torch.randn(4)


def same(a, b):
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


CFG = dict(cfg_scale=2.5, guidance_low=0.0, guidance_high=0.75)

# ---------------------------------------------------------------------------
section("1. ControlNoise: rho = 0 is the plain policy noise, rho > 0 mixes in one draw shared by all tokens")
for cn in ("fixed", "fresh"):
    torch.manual_seed(3); ref = S._draw_control_noise(model, z, cn)
    torch.manual_seed(3); noise = S.ControlNoise(model, z, cn, 0.0)
    assert (ref is None and noise(0.5) is None) or torch.equal(ref, noise(0.5)), cn
torch.manual_seed(3)
e = model.sample_control_noise(N)
gs = torch.randn_like(e[:, :1])
torch.manual_seed(3)
noise = S.ControlNoise(model, z, "fixed", 0.3)
eps = noise(0.9)
assert torch.equal(eps, 0.3 * gs + math.sqrt(1 - 0.3 ** 2) * e)
assert torch.equal(eps, noise(0.1)), "fixed noise must not change across steps"
shared = eps - math.sqrt(1 - 0.3 ** 2) * e                              # rho * g, identical for every token
assert torch.allclose(shared, shared[:, :1].expand_as(shared), atol=1e-6)
fresh = S.ControlNoise(model, z, "fresh", 0.3)
assert not torch.equal(fresh(0.5), fresh(0.5)), "fresh noise is redrawn at every evaluation"
for bad in (-0.1, 1.5):
    try:
        S.ControlNoise(model, z, "fixed", bad)
        raise AssertionError(f"rho {bad} accepted")
    except ValueError:
        pass
model.control_mode, model.control_k = "mean", 2
try:
    S.ControlNoise(model, z, "fixed", 0.1)
    raise AssertionError("rho accepted with control averaging")
except ValueError:
    pass
model.control_mode, model.control_k = "sample", 1
print("OK")

# ---------------------------------------------------------------------------
section("2. defaults: rho 0 / no guide / w = 1 leave every sampler call unchanged")
for mode in SAMPLERS:
    for cn in ("fixed", "fresh"):
        for cfg in (dict(), CFG):
            ref = run(S, mode, control_noise=cn, **cfg)
            assert same(ref, run(S, mode, control_noise=cn, control_rho=0.0, **cfg)), (mode, cn, cfg)
            assert same(ref, run(S, mode, control_noise=cn, guide_model=weak, guide_scale=1.0, **cfg)), (mode, cn, cfg)
print("OK")

# ---------------------------------------------------------------------------
section("3. autoguidance: self-guidance is a no-op (same noise), a weak model moves the samples, CFG + AG combine")
for mode in SAMPLERS:
    for cfg in (dict(guidance_high=0.75), CFG):
        base = run(S, mode, control_noise="fixed", control_rho=0.1, **cfg)
        selfg = run(S, mode, control_noise="fixed", control_rho=0.1, guide_model=model, guide_scale=2.0, **cfg)
        assert (base[0] - selfg[0]).abs().max() < 1e-4, (mode, cfg)   # CFG pair vs single batch: float32 round-off
        ag = run(S, mode, control_noise="fixed", control_rho=0.1, guide_model=weak, guide_scale=1.5, **cfg)
        assert (ag[0] - base[0]).abs().max() > 1e-4, (mode, cfg)
    rho = run(S, mode, control_noise="fixed", control_rho=0.1, **CFG)
    assert (rho[0] - run(S, mode, control_noise="fixed", **CFG)[0]).abs().max() > 1e-4, mode
# one evaluation by hand: v = v_cfg + (w - 1) (v_cond - v_weak)
x64, t0, w = z.double(), 0.5, 1.5
eps = model.sample_control_noise(N)
v_cfg, _, v_cond = S._forward_with_cfg(model, x64, t0, y, cfg_scale=2.5, control_eps=eps, return_cond=True)
v_weak, _ = S._forward_with_cfg(weak, x64, t0, y, control_eps=eps)
v = S._autoguide(weak, w, x64, t0, y, 0.0, 0.75, torch.float32, eps, v_cfg, v_cond)
assert torch.allclose(v, v_cfg + (w - 1) * (v_cond - v_weak))
assert torch.equal(S._autoguide(weak, w, x64, 0.9, y, 0.0, 0.75, torch.float32, eps, v_cfg, v_cond), v_cfg)
v_plain = S._autoguide(weak, w, x64, t0, y, 0.0, 0.75, torch.float32, eps, v_cond, None)
assert torch.allclose(v_plain, v_weak + w * (v_cond - v_weak))
print("OK")

# ---------------------------------------------------------------------------
ref_path = os.environ.get("SAMPLERS_REF")
if ref_path:
    section(f"4. bit-identity against {ref_path}")
    spec = importlib.util.spec_from_file_location("samplers_ref", ref_path)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    ref_kw = set(R.euler_sampler.__code__.co_varnames)
    cases = [dict(control_noise=cn, **cfg) for cn in ("fixed", "fresh") for cfg in (dict(), CFG)]
    if "control_rho" in ref_kw:
        cases += [dict(control_noise=cn, control_rho=0.1, **CFG) for cn in ("fixed", "fresh")]
    if "guide_model" in ref_kw:
        cases += [dict(control_noise=cn, control_rho=0.1, guide_model=weak, guide_scale=1.5, **cfg)
                  for cn in ("fixed", "fresh") for cfg in (dict(guidance_high=0.75), CFG)]
        cases += [dict(heun=True, control_noise="fixed", control_rho=0.1, guide_model=weak, guide_scale=1.5, **CFG)]
    n = 0
    for mode in SAMPLERS:
        for kw in cases:
            if mode == "sde" and kw.get("heun"):
                continue
            assert same(run(R, mode, **kw), run(S, mode, **kw)), (mode, {k: v for k, v in kw.items() if k != "guide_model"})
            n += 1
    print(f"OK ({n} cases bit-identical, incl. the RNG state after sampling)")
print("\nALL PASSED")
