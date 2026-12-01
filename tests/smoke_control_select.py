"""
CPU smoke test for inference-time control averaging in SiT_RAD_Flow
(control_mode sample | mean; generate.py --control-mode/-k)
and its composition with the other sampling options: fixed control noise
(--control-noise fixed), shared / independent CFG controls (--cfg-controls)
and every sampler (ode | sde | unipc).

Run (CPU is enough):  OMP_NUM_THREADS=8 python -u tests/smoke_control_select.py
Optional: SIT_PREPORT=<path to a models/sit.py from before the port> adds a
bit-identity check of sample mode against that file.
"""
import importlib.util
import itertools
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import registry  # noqa: E402
import samplers as S  # noqa: E402
from models.sit import SiT_RAD_CNModFlow  # noqa: E402

N, C, HW, L, D, K = 3, 4, 8, 16, 32, 4
KW = dict(depth=4, hidden_size=64, decoder_hidden_size=64, patch_size=2, num_heads=4, input_size=HW,
          num_classes=10, use_cfg=True, class_dropout_prob=0.1, z_dims=[D], encoder_depth=2, projector_dim=64,
          combine_scheme="modulate_patches", sample_dist="normal", beta=1.0, num_control_tokens=1,
          num_encoder_tokens=L, path_type="linear", gamma=0.6, flow_depth=2, flow_hidden=32, flow_ctx_dim=16,
          fused_attn=False, qk_norm=False)


def perturb(m):
    with torch.no_grad():  # zero-init outputs (final layer, gates, flow couplings) would make every check vacuous
        for p in m.parameters():
            if p.requires_grad and torch.count_nonzero(p) == 0:
                p.normal_(0, 0.05)
    return m.eval()


def make_model(cls=SiT_RAD_CNModFlow, kw=KW, seed=0):
    torch.manual_seed(seed)
    return perturb(cls(**kw))


def set_mode(m, mode, k=K):
    m.control_mode, m.control_k = mode, k


def close(a, b, tol=1e-5):
    return torch.allclose(a, b, atol=tol, rtol=tol)


def section(s):
    print(f"\n=== {s} ===", flush=True)


model = make_model()
g = torch.Generator().manual_seed(1)
x = torch.randn(N, C, HW, HW, generator=g)
t = torch.rand(N, generator=g) * 0.8 + 0.1
y = torch.randint(0, 10, (N,), generator=g)
# a CFG pair [conditional; unconditional], as samplers._forward_with_cfg builds it
xx, tt, yy = torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, 10)])
torch.set_grad_enabled(False)

# ---------------------------------------------------------------------------
section("1. sample mode / K=1 is the plain forward (also under fixed noise)")
for m in (model,):
    set_mode(m, "sample", 1)
    eps1 = m.sample_control_noise(N)
    assert eps1.shape[0] == N and eps1.dim() == 3
    cases = [dict(), dict(control_eps=eps1)]
    for kw in cases:
        torch.manual_seed(11); ref = m(x, t, y, **kw)
        for mode, k in [("mean", 1), ("sample", K)]:
            set_mode(m, mode, k)
            torch.manual_seed(11); out = m(x, t, y, **kw)
            assert torch.equal(out[0], ref[0]), (type(m).__name__, mode, k, kw)
        set_mode(m, "sample", 1)
print("OK")

# ---------------------------------------------------------------------------
section("2. sample_controls_k: pre-drawn eps (N, K, L, D) reproduces sample_controls per candidate")
set_mode(model, "mean", K)
h = model(x, t, y)[1]                                                   # projected features h_phi_t
eps = model.sample_control_noise(N)
assert eps.shape == (N, K, L, D), eps.shape
u = model.sample_controls_k(h, t, K, eps=eps)
assert u.shape == (K, N, L, D)
for k in range(K):
    assert close(u[k], model.sample_controls(h, t, eps=eps[:, k]))
assert (u[0] - u[1]).abs().max() > 1e-3
print("OK")


def per_candidate(m, k_eps, xty, **kw):
    """Sample-mode velocities, one pass per candidate k with its noise k_eps[:, k]: (K, B, C, H, W)."""
    mode = (m.control_mode, m.control_k)
    set_mode(m, "sample", 1)
    v = torch.stack([m(*xty, control_eps=k_eps[:, k], **kw)[0] for k in range(k_eps.shape[1])])
    set_mode(m, *mode)
    return v


# ---------------------------------------------------------------------------
section("3. fixed noise: mean equals the average of K sample-mode passes")
for m, name in ((model, "RAD_CN_MOD_FLOW"),):
    set_mode(m, "mean", K)
    eps = m.sample_control_noise(N)                                     # (N, K, L, D)
    v_k = per_candidate(m, eps, (x, t, y))                              # (K, N, C, H, W)
    assert close(m(x, t, y, control_eps=eps)[0], v_k.mean(0)), name
    assert not close(v_k.mean(0), v_k[0], 1e-3), "candidates too similar"
    print(f"{name}: OK")

# ---------------------------------------------------------------------------
section("4. fresh noise: replaying the RNG through control_eps gives the same velocity")
for m in (model,):
    set_mode(m, "mean", K)
    tok = m.sample_control_noise(1).shape[2:]                           # (L, D)
    # fresh draws one (K*N, L, D) tensor, k-major; pre-drawn noise is laid out (N, K, L, D)
    torch.manual_seed(9); v_fresh = m(x, t, y)[0]
    torch.manual_seed(9); raw = torch.randn(K * N, *tok)
    v_replay = m(x, t, y, control_eps=raw.view(K, N, *tok).transpose(0, 1))[0]
    assert close(v_fresh, v_replay), type(m).__name__
print("OK")

# ---------------------------------------------------------------------------
section("5. shared CFG: both halves get the same K candidates from the conditional policy")
for m, name in ((model, "RAD_CN_MOD_FLOW"),):
    set_mode(m, "mean", K)
    eps = m.sample_control_noise(N)
    eps2 = torch.cat([eps, eps])                                         # what _forward_with_cfg passes
    kw = dict(share_cfg_controls=True)
    v_k = per_candidate(m, eps2, (xx, tt, yy), **kw)                    # (K, 2N, ...)
    set_mode(m, "mean", K)
    assert close(m(xx, tt, yy, control_eps=eps2, **kw)[0], v_k.mean(0)), name
    # independent CFG controls: each half draws its own candidates from its own policy
    set_mode(m, "mean", K)
    v_k = per_candidate(m, eps2, (xx, tt, yy))
    assert close(m(xx, tt, yy, control_eps=eps2)[0], v_k.mean(0)), name
print("OK")

# ---------------------------------------------------------------------------
section("6. samplers end to end: ode / sde / unipc x modes x noise x CFG controls")
fails, runs = [], 0
z = torch.randn(N, C, HW, HW, generator=g)
smp = {"ode": S.euler_sampler, "sde": S.euler_maruyama_sampler, "unipc": S.unipc_sampler}
for m in (model,):
    for (sname, fn), mode, noise, (cfg, ctrls) in itertools.product(
            smp.items(), ("mean",), ("fresh", "fixed"),
            [(1.0, "shared"), (2.0, "shared"), (2.0, "independent")]):
        set_mode(m, mode, K)
        kw = dict(num_steps=4, cfg_scale=cfg, cfg_controls=ctrls, control_noise=noise)
        try:
            torch.manual_seed(1); a = fn(m, z.clone(), y, **kw)
            runs += 1
            if not torch.isfinite(a).all():
                fails.append((type(m).__name__, sname, mode, noise, cfg, ctrls, "non-finite"))
            if noise == "fixed" and sname != "sde":
                torch.manual_seed(1); b = fn(m, z.clone(), y, **kw)
                if not torch.equal(a, b):
                    fails.append((type(m).__name__, sname, mode, noise, cfg, ctrls, "not reproducible"))
        except Exception as e:  # noqa: BLE001
            fails.append((type(m).__name__, sname, mode, noise, cfg, ctrls, repr(e)))
for f in fails:
    print("FAIL", f)
assert not fails
print(f"{runs} sampler runs OK")

# ---------------------------------------------------------------------------
section("7. sample-folder suffix (generate.py) == find_npz tag (generate.sh), and find_npz picks only its own batch")
src = open(os.path.join(ROOT, "generate.py")).read()
sh = open(os.path.join(ROOT, "scripts", "generate.sh")).read()
order = ['folder_name += f"-clscfg', 'folder_name += f"-ctrl{args.control_mode}', 'folder_name += f"-beta{args.beta}"',
         'folder_name += f"-gamma{args.gamma}"', 'folder_name += f"-ctrl{args.control_noise}"',
         'folder_name += f"-cfgctrl']
assert all(o in src for o in order) and [src.index(o) for o in order] == sorted(src.index(o) for o in order)
assert sh.index('tag="-gamma${gamma}${tag}"') < sh.index('tag="-beta${beta}${tag}"') < sh.index('tag="${ctrl_tag}${tag}"') \
    < sh.index('tag="${tag}-ctrl${control_noise}"')


def name(mode, k, beta, noise):
    s_ = "RAD_X-step0400000-ode50-cfg1.0-g0.0-1.0-seed0"
    if mode != "sample":
        s_ += f"-ctrl{mode}{k}"
    if beta is not None:
        s_ += f"-beta{beta}"
    if noise != "fresh":
        s_ += f"-ctrl{noise}"
    return s_


grid = list(itertools.product(("sample", "mean"), (2, 4), (None, "0.7"), ("fresh", "fixed")))
grid = [c for c in grid if not (c[0] == "sample" and c[1] == 4)]
fn_src = sh[sh.index("find_npz() {"):]
fn_src = fn_src[:fn_src.index("\n}\n") + 3]
tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"ctrlsel_{os.getpid()}")
os.makedirs(tmp, exist_ok=True)
for c in grid:
    open(os.path.join(tmp, name(*c) + ".npz"), "w").close()
script = ["cfg_scale=1.0; guidance_low=0.0; guidance_high=1.0; global_seed=0; cls_cfg_scale=1.0", fn_src]
for mode, k, beta, noise in grid:
    ctrl = "" if mode == "sample" else f"-ctrl{mode}{k}"
    tag = (f"-beta{beta}" if beta else "")
    tag = ctrl + tag + (f"-ctrl{noise}" if noise != "fresh" else "")
    script.append(f'echo "$(basename "$(find_npz {tmp} 0400000 ode50 "{tag}")")"')
out = subprocess.run(["bash", "-c", "\n".join(script)], capture_output=True, text=True, check=True).stdout.split("\n")
for c, got in zip(grid, out):
    assert got == name(*c) + ".npz", (c, got)
subprocess.run(["rm", "-rf", tmp], check=True)
print(f"{len(grid)} batches: every tag finds exactly its own file. OK")

# ---------------------------------------------------------------------------
section("8. generate.py guards")
assert "isinstance(model, SiT_RAD_Flow)" in src and "args.control_k < 2" in src
assert 'choices=["sample", "mean"]' in src
assert src.index("model.control_mode, model.control_k") < src.index("samples = sampler(")
print("OK")

# ---------------------------------------------------------------------------
pre = os.environ.get("SIT_PREPORT")
if pre:
    section("9. sample mode is bit-identical to the pre-port models/sit.py")
    saved = registry._REGISTRY
    registry._REGISTRY = {}
    try:
        spec = importlib.util.spec_from_file_location("sit_preport", pre)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
    finally:
        registry._REGISTRY = saved
    for new_m, old_cls, kw in ((model, old.SiT_RAD_CNModFlow, KW),):
        set_mode(new_m, "sample", 1)
        o = old_cls(**kw).eval()
        o.load_state_dict(new_m.state_dict())
        eps1 = new_m.sample_control_noise(N)
        for args_, kw_ in [((x, t, y), dict(control_eps=eps1)), ((xx, tt, yy), dict(control_eps=torch.cat([eps1, eps1]),
                           share_cfg_controls=True))]:
            a, b = new_m(*args_, **kw_), o(*args_, **kw_)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), type(new_m).__name__
        uu_ = torch.randn(N, L, D)
        assert torch.equal(new_m(x, t, y, u=uu_)[0], o(x, t, y, u=uu_)[0])    # training path (u given)
        torch.manual_seed(3); a = new_m(x, t, y)[0]
        torch.manual_seed(3); b = o(x, t, y)[0]
        assert torch.equal(a, b)
    print("OK")

print("\nALL CONTROL-SELECT SMOKE TESTS PASSED")
