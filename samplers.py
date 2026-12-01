import math

import numpy as np
import torch


def expand_t_like_x(t, x_cur):
    """Function to reshape time t to broadcastable dimension of x
    Args:
      t: [batch_dim,], time vector
      x: [batch_dim,...], data point
    """
    dims = [1] * (len(x_cur.size()) - 1)
    t = t.view(t.size(0), *dims)
    return t


def get_score_from_velocity(vt, xt, t, path_type="linear"):
    """Wrapper function: transfrom velocity prediction model to score
    Args:
        velocity: [batch_dim, ...] shaped tensor; velocity model output
        x: [batch_dim, ...] shaped tensor; x_t data point
        t: [batch_dim,] time tensor
    """
    t = expand_t_like_x(t, xt)
    if path_type == "linear":
        alpha_t, d_alpha_t = 1 - t, torch.ones_like(xt, device=xt.device) * -1
        sigma_t, d_sigma_t = t, torch.ones_like(xt, device=xt.device)
    elif path_type == "cosine":
        alpha_t = torch.cos(t * np.pi / 2)
        sigma_t = torch.sin(t * np.pi / 2)
        d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
        d_sigma_t =  np.pi / 2 * torch.cos(t * np.pi / 2)
    else:
        raise NotImplementedError

    mean = xt
    reverse_alpha_ratio = alpha_t / d_alpha_t
    var = sigma_t**2 - reverse_alpha_ratio * d_sigma_t * sigma_t
    score = (reverse_alpha_ratio * vt - mean) / var

    return score


def _forward_with_cfg(model, x, t_cur, y, cls_x=None, cfg_scale=1.0, cls_cfg_scale=1.0,
                      guidance_low=0.0, guidance_high=1.0, dtype=torch.float32,
                      control_eps=None, cfg_controls="shared", return_cond=False):
    """
    One model evaluation at time t_cur with classifier-free guidance applied to the
    velocity. All SiT variants return the patch velocity first (REPA: (out, zs),
    REG: (out, zs, cls_out), RAD_v1: (out, h, u)); RAD_v1 samples its controls
    internally when u is not passed, drawing fresh policy noise at every call unless
    control_eps (a pre-drawn (N, T, z_dim) noise tensor from
    model.sample_control_noise) is given; under CFG both halves of the pair get the
    same control_eps. cfg_controls picks the RAD controls of a CFG pair: "shared"
    (default) samples them once from the conditional policy and feeds the same
    controls to both halves (SiT_RAD_v1.sample_shared_cfg_controls); "independent"
    lets each half sample from its own policy. Returns (v, cls_v) in float64; cls_v
    is None unless cls_x is given (REG). A non-positive cls_cfg_scale keeps the
    conditional cls velocity. return_cond=True also returns the conditional half
    of the CFG pair, (v, cls_v, v_cond), with v_cond None when no pair was
    evaluated at this step (autoguidance adds its term relative to it).
    """
    if cfg_controls not in ("shared", "independent"):
        raise ValueError(f"cfg_controls must be 'shared' or 'independent' (got {cfg_controls!r})")
    # The pair [conditional; unconditional] is evaluated when the velocity is
    # guided (cfg_scale > 1)
    use_cfg = cfg_scale > 1.0 and guidance_low <= t_cur <= guidance_high
    if use_cfg:
        x_in = torch.cat([x] * 2)
        cls_in = torch.cat([cls_x] * 2) if cls_x is not None else None
        y_in = torch.cat([y, torch.full_like(y, model.num_classes)])
        eps_in = torch.cat([control_eps] * 2) if control_eps is not None else None
    else:
        x_in, cls_in, y_in, eps_in = x, cls_x, y, control_eps
    t_in = torch.full((x_in.size(0),), t_cur, device=x.device, dtype=dtype)

    kwargs = {"cls_token": cls_in.to(dtype)} if cls_in is not None else {}
    if eps_in is not None:
        kwargs["control_eps"] = eps_in
    if use_cfg and cfg_controls != "independent":
        if hasattr(model, "sample_shared_cfg_controls"):
            kwargs["share_cfg_controls"] = True
    out = model(x_in.to(dtype), t_in, y_in, **kwargs)

    def guide(v, scale):
        v = v.to(torch.float64)
        if not use_cfg:
            return v
        v_cond, v_uncond = v.chunk(2)
        return v_uncond + scale * (v_cond - v_uncond) if scale > 0 and scale != 1.0 else v_cond

    v = guide(out[0], cfg_scale)
    cls_v = guide(out[2], cls_cfg_scale) if cls_x is not None else None
    if return_cond:
        return v, cls_v, (out[0].to(torch.float64).chunk(2)[0] if use_cfg else None)
    return v, cls_v


def _draw_control_noise(model, latents, control_noise):
    """Policy noise for the RAD controls, drawn once per batch. "fresh" returns
    None (the model draws new noise at every forward call, i.e. every sampler
    step); "fixed" returns one (N, T, z_dim) draw that every step of the
    trajectory (and both halves of a CFG pair) reuses, so the controls change
    across steps only through the projected features and the interpolant. With
    control averaging over K draws (SiT_RAD_Flow.control_mode mean), the draw
    is (N, K, T, z_dim): K noises per sample, all reused at every step."""
    if control_noise == "fresh":
        return None
    if control_noise != "fixed":
        raise ValueError(f"control_noise must be 'fresh' or 'fixed' (got {control_noise!r})")
    if not hasattr(model, "sample_control_noise"):
        raise ValueError("control_noise='fixed' needs a RAD model with sample_control_noise "
                         f"(SiT_RAD_v1 and subclasses); got {type(model).__name__}")
    return model.sample_control_noise(latents.size(0), device=latents.device, dtype=latents.dtype)


class ControlNoise:
    """Policy noise of the RAD controls for one batch, with an optional
    cross-token correlation rho. Each token's noise is
        eps_i = rho * g + sqrt(1 - rho^2) * e_i,   g ~ N(0, I_D) shared by all tokens,
    so every token keeps the N(0, I) marginal the per-token policy was trained on
    and only the joint across tokens changes: the shared part survives the token
    compressor, the iid part mostly averages out. control_noise "fixed" draws e
    and g once per trajectory, "fresh" redraws both at every model evaluation.
    rho = 0 is the plain policy noise of _draw_control_noise (same RNG calls):
    None for fresh (the model draws its own), the fixed draw otherwise."""
    def __init__(self, model, latents, control_noise, rho=0.0):
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"control_rho must be in [0, 1] (got {rho})")
        if rho > 0:
            if not hasattr(model, "sample_control_noise"):
                raise ValueError("control_rho needs a RAD model with sample_control_noise "
                                 f"(SiT_RAD_v1 and subclasses); got {type(model).__name__}")
            if getattr(model, "selects_controls", False):
                raise ValueError("control_rho is not supported with control averaging (control_mode mean)")
        self.model, self.latents, self.rho = model, latents, rho
        self.fixed = control_noise == "fixed"
        self.e = _draw_control_noise(model, latents, control_noise)    # None when fresh
        self.g = torch.randn_like(self.e[:, :1]) if (self.fixed and rho > 0) else None

    def __call__(self, t_cur):
        """The control_eps for a model evaluation at t_cur (None: the model draws fresh noise)."""
        if self.rho <= 0:
            return self.e
        if self.fixed:
            e, g = self.e, self.g
        else:
            e = self.model.sample_control_noise(self.latents.size(0), device=self.latents.device,
                                                dtype=self.latents.dtype)
            g = torch.randn_like(e[:, :1])
        return self.rho * g + math.sqrt(1.0 - self.rho ** 2) * e


def _autoguide(guide_model, guide_scale, x, t_cur, y, guidance_low, guidance_high, dtype,
               control_eps, v_main, v_cond):
    """Autoguidance (Karras et al. 2024) with a weaker model of the same label:
        v = v_weak + w * (v_main - v_weak),   w = guide_scale,
    on t in [guidance_low, guidance_high]; outside the window (or with w = 1) the
    main velocity is returned as is. With CFG active at this step v_main is the
    CFG velocity and v_cond its conditional half, and the autoguidance term is
    added on top: v = v_main + (w - 1) * (v_cond - v_weak), which is the formula
    above when CFG is off (v_cond = None stands for v_main). A RAD weak model gets
    the same control_eps as the main model, so both predictions condition on
    controls from one noise realization."""
    if guide_model is None or guide_scale == 1.0 or not (guidance_low <= t_cur <= guidance_high):
        return v_main
    rad_guide = hasattr(guide_model, "sample_control_noise")
    v_weak, _ = _forward_with_cfg(guide_model, x, t_cur, y, dtype=dtype,
                                  control_eps=control_eps if rad_guide else None)
    if v_cond is None:
        return v_weak + guide_scale * (v_main - v_weak)
    return v_main + (guide_scale - 1.0) * (v_cond - v_weak)


def euler_sampler(
        model,
        latents,
        y,
        num_steps=50,
        heun=False,
        cfg_scale=1.0,
        cls_cfg_scale=1.0,
        guidance_low=0.0,
        guidance_high=1.0,
        path_type="linear",
        cls_latents=None,
        control_noise="fresh",
        cfg_controls="shared",
        control_rho=0.0,
        guide_model=None,
        guide_scale=1.0,
        ):
    """Deterministic Euler (optionally Heun) sampler for the probability-flow ODE,
    on the uniform time grid from t = 1 (noise) to t = 0 (data).
    control_noise (RAD only): "fresh" samples the controls with new policy noise at
    every step, "fixed" draws the policy noise once and reuses it at every step
    (see _draw_control_noise). cfg_controls (RAD only): "shared" or "independent"
    controls for the two halves of a CFG pair (see _forward_with_cfg). control_rho
    (RAD only): cross-token correlation of the policy noise (see ControlNoise).
    guide_model/guide_scale: autoguidance with a weaker model on the CFG window,
    on top of CFG when that is active (see _autoguide)."""
    dtype = latents.dtype
    x = latents.to(torch.float64)
    cls_x = cls_latents.to(torch.float64) if cls_latents is not None else None
    t_steps = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    noise = ControlNoise(model, latents, control_noise, control_rho)

    def forward(x_cur, cls_cur, t_cur):
        control_eps = noise(t_cur)
        v, cls_v, v_cond = _forward_with_cfg(
            model, x_cur, t_cur, y, cls_x=cls_cur, cfg_scale=cfg_scale,
            cls_cfg_scale=cls_cfg_scale, guidance_low=guidance_low,
            guidance_high=guidance_high, dtype=dtype, control_eps=control_eps,
            cfg_controls=cfg_controls, return_cond=True,
        )
        v = _autoguide(guide_model, guide_scale, x_cur, t_cur, y, guidance_low, guidance_high, dtype,
                       control_eps, v, v_cond)
        return v, cls_v

    with torch.no_grad():
        for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
            t_cur, dt = t_cur.item(), (t_next - t_cur).item()
            v, cls_v = forward(x, cls_x, t_cur)
            x_next = x + dt * v
            cls_next = cls_x + dt * cls_v if cls_x is not None else None
            if heun and t_next > 0:
                v2, cls_v2 = forward(x_next, cls_next, t_next.item())
                x_next = x + dt * 0.5 * (v + v2)
                if cls_x is not None:
                    cls_next = cls_x + dt * 0.5 * (cls_v + cls_v2)
            x, cls_x = x_next, cls_next
    return x


def euler_maruyama_sampler(
        model,
        latents,
        y,
        num_steps=50,
        heun=False,  # not used, just for compatability
        cfg_scale=1.0,
        cls_cfg_scale=1.0,
        guidance_low=0.0,
        guidance_high=1.0,
        path_type="linear",
        cls_latents=None,
        control_noise="fresh",
        cfg_controls="shared",
        control_rho=0.0,
        guide_model=None,
        guide_scale=1.0,
        ):
    """Euler-Maruyama sampler for the reverse SDE; the last step (to t=0) is a
    deterministic mean step. control_noise (RAD only): "fresh" samples the
    controls with new policy noise at every step, "fixed" draws the policy noise
    once and reuses it at every step (see _draw_control_noise). cfg_controls (RAD
    only): "shared" or "independent" controls for the two halves of a CFG pair
    (see _forward_with_cfg). control_rho and guide_model/guide_scale: as in
    euler_sampler."""
    dtype = latents.dtype
    device = latents.device
    x = latents.to(torch.float64)
    cls_x = cls_latents.to(torch.float64) if cls_latents is not None else None
    t_steps = torch.cat([
        torch.linspace(1.0, 0.04, num_steps, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
    ])
    noise = ControlNoise(model, latents, control_noise, control_rho)

    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            t_cur, dt = t_cur.item(), (t_next - t_cur).item()
            diffusion = 2 * t_cur
            noise_scale = 0.0 if i == num_steps - 1 else math.sqrt(diffusion * abs(dt))

            control_eps = noise(t_cur)
            v, cls_v, v_cond = _forward_with_cfg(
                model, x, t_cur, y, cls_x=cls_x, cfg_scale=cfg_scale,
                cls_cfg_scale=cls_cfg_scale, guidance_low=guidance_low,
                guidance_high=guidance_high, dtype=dtype, control_eps=control_eps,
                cfg_controls=cfg_controls, return_cond=True,
            )
            v = _autoguide(guide_model, guide_scale, x, t_cur, y, guidance_low, guidance_high, dtype,
                           control_eps, v, v_cond)
            t_vec = torch.full((x.size(0),), t_cur, device=device, dtype=torch.float64)

            d = v - 0.5 * diffusion * get_score_from_velocity(v, x, t_vec, path_type=path_type)
            x = x + d * dt + noise_scale * torch.randn_like(x)
            if cls_x is not None:
                cls_d = cls_v - 0.5 * diffusion * get_score_from_velocity(
                    cls_v, cls_x, t_vec, path_type=path_type
                )
                cls_x = cls_x + cls_d * dt + noise_scale * torch.randn_like(cls_x)
    return x


#################################################################################
# UniPC (Zhao et al. 2023, arXiv 2302.04867): unified predictor-corrector
# multistep solver, data-prediction ("x0") formulation, for the flow-matching
# probability-flow ODE. Ported from the reference implementation
# (github.com/wl-zhao/UniPC, multistep_uni_pc_bh_update with predict_x0=True)
# to the interpolant used here, x_t = alpha_t x0 + sigma_t eps with t=1 noise,
# where the model predicts the velocity v = alpha'_t x0 + sigma'_t eps.
#################################################################################

def _path_coeffs(t, path_type="linear"):
    """alpha_t, sigma_t and their t-derivatives (python floats) of the interpolant."""
    if path_type == "linear":
        return 1.0 - t, t, -1.0, 1.0
    if path_type == "cosine":
        a, s = math.cos(t * math.pi / 2), math.sin(t * math.pi / 2)
        return a, s, -math.pi / 2 * s, math.pi / 2 * a
    raise NotImplementedError(path_type)


def _log_snr_half(t, path_type="linear"):
    """lambda_t = log(alpha_t / sigma_t); +inf at t=0 (pure data), -inf at t=1 (pure noise)."""
    alpha_t, sigma_t, _, _ = _path_coeffs(t, path_type)
    if sigma_t <= 0:
        return math.inf
    if alpha_t <= 0:
        return -math.inf
    return math.log(alpha_t) - math.log(sigma_t)


def _x0_from_velocity(v, x, t, path_type="linear"):
    """Data prediction x0 = (sigma'_t x_t - sigma_t v) / (alpha_t sigma'_t - alpha'_t sigma_t)."""
    alpha_t, sigma_t, d_alpha_t, d_sigma_t = _path_coeffs(t, path_type)
    return (d_sigma_t * x - sigma_t * v) / (alpha_t * d_sigma_t - d_alpha_t * sigma_t)


def _unipc_coeffs(lambdas_prev, lambda_t, order, variant):
    """
    Per-step UniPC quantities for a step from lambda_prev_0 = lambdas_prev[-1]
    to lambda_t using the last `order` model outputs: the normalised lambda
    offsets rks (last entry 1), the Vandermonde-like system R x = b whose
    solution gives the predictor/corrector weights, h phi_1(h) and B(h).
    """
    lambda_prev_0 = lambdas_prev[-1]
    h = lambda_t - lambda_prev_0
    rks = [(lambdas_prev[-(i + 1)] - lambda_prev_0) / h for i in range(1, order)] + [1.0]
    rks = torch.tensor(rks, dtype=torch.float64)

    hh = -h  # data-prediction formulation integrates in -lambda
    h_phi_1 = math.expm1(hh)  # h phi_1(h) = e^h - 1
    h_phi_k = h_phi_1 / hh - 1
    B_h = hh if variant == "bh1" else math.expm1(hh)

    R, b = [], []
    factorial_i = 1
    for i in range(1, order + 1):
        R.append(rks ** (i - 1))
        b.append(h_phi_k * factorial_i / B_h)
        factorial_i *= (i + 1)
        h_phi_k = h_phi_k / hh - 1 / factorial_i
    return rks, torch.stack(R), torch.tensor(b, dtype=torch.float64), h_phi_1, B_h


def _unipc_update(x, m_prev, alpha_t, sigma_t, sigma_prev_0, rks, R, b, h_phi_1, B_h, model_t=None):
    """
    One UniPC update of the state x from t_prev_0 to t. m_prev holds the data
    predictions at the previous `order` times (oldest first); model_t=None runs
    the predictor (UniP), otherwise the corrector (UniC) with model_t the data
    prediction at the predicted state.
    """
    order = len(m_prev)
    m0 = m_prev[-1]
    D1s = [(m_prev[-(i + 1)] - m0) / rks[i - 1].item() for i in range(1, order)]
    x_t_ = sigma_t / sigma_prev_0 * x - alpha_t * h_phi_1 * m0
    if model_t is None:
        if not D1s:
            return x_t_
        rhos_p = torch.tensor([0.5], dtype=torch.float64) if order == 2 \
            else torch.linalg.solve(R[:-1, :-1], b[:-1])
        pred_res = sum(r.item() * d for r, d in zip(rhos_p, D1s))
        return x_t_ - alpha_t * B_h * pred_res
    rhos_c = torch.tensor([0.5], dtype=torch.float64) if order == 1 else torch.linalg.solve(R, b)
    corr_res = sum(r.item() * d for r, d in zip(rhos_c[:-1], D1s)) if D1s else 0.0
    D1_t = model_t - m0
    return x_t_ - alpha_t * (B_h * (corr_res + rhos_c[-1].item() * D1_t))


def unipc_sampler(
        model,
        latents,
        y,
        num_steps=50,
        heun=False,  # not used, just for compatibility
        cfg_scale=1.0,
        cls_cfg_scale=1.0,
        guidance_low=0.0,
        guidance_high=1.0,
        path_type="linear",
        cls_latents=None,
        order=2,
        variant="bh2",
        t_start=1.0 - 1e-3,
        control_noise="fresh",
        cfg_controls="shared",
        ):
    """
    UniPC multistep predictor-corrector sampler for the probability-flow ODE.
    num_steps is the number of model evaluations (NFE): one at t_start plus one
    corrector evaluation per step except the last, whose evaluation is reused
    as the next step's predictor input. The time grid is uniform in t like
    euler_sampler's, from t_start (just below 1, since lambda_t = log(alpha/sigma)
    is -inf at t=1) down to 0; the last step is first order and lands exactly on
    the data prediction. The first `order-1` steps warm up at lower order and
    the final steps step down again (lower_order_final). variant: 'bh1'
    (B(h) = h) or 'bh2' (B(h) = e^h - 1; the reference default). REG's cls
    latent is integrated with the same scheme. control_noise and cfg_controls
    (RAD only): as in euler_sampler.
    """
    assert order >= 1 and num_steps >= 1
    assert variant in ("bh1", "bh2"), variant
    dtype = latents.dtype
    x = latents.to(torch.float64)
    cls_x = cls_latents.to(torch.float64) if cls_latents is not None else None
    t_grid = torch.linspace(t_start, 0.0, num_steps + 1, dtype=torch.float64).tolist()
    control_eps = _draw_control_noise(model, latents, control_noise)

    def model_fn(x_cur, cls_cur, t_cur):
        """Data predictions (x0) for the patch latent and, if present, the cls latent."""
        v, cls_v = _forward_with_cfg(
            model, x_cur, t_cur, y, cls_x=cls_cur, cfg_scale=cfg_scale,
            cls_cfg_scale=cls_cfg_scale, guidance_low=guidance_low,
            guidance_high=guidance_high, dtype=dtype, control_eps=control_eps,
            cfg_controls=cfg_controls,
        )
        m = _x0_from_velocity(v, x_cur, t_cur, path_type)
        m_cls = _x0_from_velocity(cls_v, cls_cur, t_cur, path_type) if cls_cur is not None else None
        return m, m_cls

    with torch.no_grad():
        t_prev = t_grid[0]
        m, m_cls = model_fn(x, cls_x, t_prev)
        m_hist, cls_hist = [m], [m_cls]
        lambda_hist = [_log_snr_half(t_prev, path_type)]

        for step in range(1, num_steps + 1):
            t = t_grid[step]
            # warm-up at increasing order, then step down so the last step is
            # first order (lower_order_final); the last step runs no corrector
            step_order = step if step < order else min(order, num_steps + 1 - step)
            use_corrector = step < num_steps

            alpha_t, sigma_t, _, _ = _path_coeffs(t, path_type)
            _, sigma_prev_0, _, _ = _path_coeffs(t_prev, path_type)
            lambda_t = _log_snr_half(t, path_type)
            coeffs = _unipc_coeffs(lambda_hist[-step_order:], lambda_t, step_order, variant)
            common = (alpha_t, sigma_t, sigma_prev_0, *coeffs)

            x_pred = _unipc_update(x, m_hist[-step_order:], *common)
            cls_pred = _unipc_update(cls_x, cls_hist[-step_order:], *common) if cls_x is not None else None
            if use_corrector:
                m_t, m_cls_t = model_fn(x_pred, cls_pred, t)
                x = _unipc_update(x, m_hist[-step_order:], *common, model_t=m_t)
                if cls_x is not None:
                    cls_x = _unipc_update(cls_x, cls_hist[-step_order:], *common, model_t=m_cls_t)
                m_hist.append(m_t)
                cls_hist.append(m_cls_t)
            else:
                x, cls_x = x_pred, cls_pred
            lambda_hist.append(lambda_t)
            t_prev = t
            # only the last `order` entries are ever used
            m_hist, cls_hist, lambda_hist = m_hist[-order:], cls_hist[-order:], lambda_hist[-order:]
    return x
