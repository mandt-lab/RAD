import logging
import torch
import numpy as np
import torch.nn.functional as F

from registry import register_module


logger = logging.getLogger(__name__)


def mean_flat(x):
    """
    Take the mean over all non-batch dimensions.
    """
    return torch.mean(x, dim=list(range(1, len(x.size()))))


def adaptive_proj_weight(sq_err, p, c):
    """MeanFlow-style adaptive weighting (arXiv 2505.13447, Sec. 4.3; ECT)
    for the projection loss: sg(w) * err with w = 1/(err + c)^p is
    equivalent (up to scale) to minimizing err^(1-p), so p interpolates from
    the plain squared error (p=0, exact no-op) through Pseudo-Huber-like
    (p=0.5) to a normalized/relative error (p=1).

    sq_err: (B,) per-sample squared projection error. For cosine losses pass
    the squared error of the normalized features, 2 + 2*negcos, which has
    the same gradient direction as negcos itself.
    """
    if p == 0:
        return torch.ones_like(sq_err)
    return (sq_err.detach() + c) ** (-p)


#################################################################################
# Stochastic interpolant denoising loss for the vanilla SiT model
#################################################################################

@register_module("losses", "SI")
class SILoss:
    def __init__(self, prediction='v', path_type="linear", weighting="uniform"):
        self.prediction = prediction
        self.weighting = weighting
        self.path_type = path_type

    def log_params(self):
        """Log all loss parameters (own and inherited) in an aligned block."""
        params = "\n".join(f"  {name:<12} = {value}" for name, value in vars(self).items())
        logger.info(f"Initialized {type(self).__name__} with:\n{params}")

    def interpolant(self, t):
        if self.path_type == "linear":
            alpha_t = 1 - t
            sigma_t = t
            d_alpha_t = -1
            d_sigma_t =  1
        elif self.path_type == "cosine":
            alpha_t = torch.cos(t * np.pi / 2)
            sigma_t = torch.sin(t * np.pi / 2)
            d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
            d_sigma_t =  np.pi / 2 * torch.cos(t * np.pi / 2)
        else:
            raise NotImplementedError()

        return alpha_t, sigma_t, d_alpha_t, d_sigma_t

    def get_time_schedule(self, batch_size, device, dtype):
        # sample timesteps
        if self.weighting == "uniform":
            time_input = torch.rand((batch_size, 1, 1, 1))
        elif self.weighting == "lognormal":
            # sample timestep according to log-normal distribution of sigmas following EDM
            rnd_normal = torch.randn((batch_size, 1 ,1, 1))
            sigma = rnd_normal.exp()
            if self.path_type == "linear":
                time_input = sigma / (1 + sigma)
            elif self.path_type == "cosine":
                time_input = 2 / np.pi * torch.atan(sigma)
        else:
            raise NotImplementedError()

        return time_input.to(device=device, dtype=dtype)

    def sample_inputs(self, x, time_input=None, noises=None):
        """
        Sample timesteps/noise (unless given) and return the noised input
        and the prediction target, along with the sampled t and noise.
        """
        if time_input is None:
            time_input = self.get_time_schedule(x.shape[0], x.device, x.dtype)
        time_input = time_input.to(device=x.device, dtype=x.dtype)

        if noises is None:
            noises = torch.randn_like(x)
        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(time_input)

        # Forward interpolant (add noise)
        model_input = alpha_t * x + sigma_t * noises

        # Compute target
        if self.prediction == 'v':
            model_target = d_alpha_t * x + d_sigma_t * noises
        else:
            raise NotImplementedError() # TODO: add x or eps prediction

        return model_input, model_target, time_input, noises

    def __call__(self, model, images, model_kwargs=None):
        if model_kwargs is None:
            model_kwargs = {}

        model_input, model_target, time_input, _ = self.sample_inputs(images)

        # Output from the SiT model
        model_output = model(model_input, time_input.flatten(), **model_kwargs)
        denoising_loss = mean_flat((model_output - model_target) ** 2)
        return denoising_loss


#################################################################################
# Loss for the REPA model: https://arxiv.org/abs/2410.06940
#################################################################################

@register_module("losses", "REPA")
class REPASILoss(SILoss):
    """
    SILoss plus the REPA projection loss between the model's projected
    features (zs_tilde) and pretrained encoder features (zs).
    """
    def __init__(self, proj_coeff=0.5, proj_p=0.0, proj_c=1e-3, **kwargs):
        super().__init__(**kwargs)
        self.proj_coeff = proj_coeff
        self.proj_p = proj_p
        self.proj_c = proj_c
        if type(self) is REPASILoss:  # subclasses log once their own params are set
            self.log_params()

    def projection_loss(self, zs, zs_tilde):
        # per-sample negative cosine similarity, averaged over encoders: (B,)
        proj_loss = 0.
        for z, z_tilde in zip(zs, zs_tilde):
            z = F.normalize(z, dim=-1)
            z_tilde = F.normalize(z_tilde, dim=-1)
            proj_loss = proj_loss - (z * z_tilde).sum(dim=-1).mean(dim=-1)
        proj_loss = proj_loss / len(zs)
        # ||z - z_tilde||^2 = 2 + 2*negcos for unit vectors
        w = adaptive_proj_weight(2. + 2. * proj_loss, self.proj_p, self.proj_c)
        return (w * proj_loss).mean()

    def __call__(self, model, images, model_kwargs=None, zs=None):
        if model_kwargs is None:
            model_kwargs = {}

        model_input, model_target, time_input, _ = self.sample_inputs(images)

        model_output, zs_tilde = model(model_input, time_input.flatten(), **model_kwargs)
        denoising_loss = mean_flat((model_output - model_target) ** 2).mean()
        proj_loss = self.projection_loss(zs, zs_tilde) * self.proj_coeff

        loss = denoising_loss + proj_loss
        logs = {"loss_mean": denoising_loss.detach(), "proj_loss": proj_loss.detach()}
        return loss, logs


#################################################################################
# Loss for the RADv1 model
#################################################################################

@register_module("losses", "RAD_v1")
class RADv1SILoss(SILoss):
    """
    SILoss plus the REPA projection loss between the model's projected
    features (zs_tilde) and pretrained encoder features (zs).
    """
    def __init__(self, sample_dist="normal", proj_coeff=0.5, beta=1.0,
                 proj_p=0.0, proj_c=1e-3, **kwargs):
        super().__init__(**kwargs)

        if sample_dist != "normal":
            raise ValueError(f"Invalid sample_dist: {sample_dist}. Must be 'normal'.")
        self.sample_dist = sample_dist
        self.proj_coeff = proj_coeff
        self.beta = beta
        self.proj_p = proj_p
        self.proj_c = proj_c

        self.log_params()

    def gaussian_projection_loss(self, z, z_tilde):
        return mean_flat((z - z_tilde) ** 2)

    def adaptive_proj_weight(self, proj_loss):
        """Per-sample adaptive weight from the raw projection loss (B,), the
        squared error of the Gaussian loss."""
        return adaptive_proj_weight(proj_loss, self.proj_p, self.proj_c)

    def sample_controls(self, feats, t):
        alpha_t, sigma_t, _, _ = self.interpolant(t.squeeze(-1))  # B x 1 x 1
        if self.sample_dist == 'normal':
            ut = alpha_t * feats + self.beta * sigma_t * torch.randn_like(feats)
        else:
            raise NotImplementedError(f"Distribution {self.sample_dist} not implemented.")
        assert feats.shape == ut.shape, f"Shape mismatch: feats {feats.shape}, ut {ut.shape}"
        return ut

    def get_proj_weighting(self, t):
        alpha_t, sigma_t, _, _ = self.interpolant(t.flatten())
        snr = (alpha_t ** 2) / ((self.beta * sigma_t) ** 2 + 1)  # Add 1 to avoid exploding snr when sigma_t is very small
        return snr

    def __call__(self, model, images, model_kwargs=None, zs=None):
        assert zs is not None, "zs must be provided for RADv1SILoss"

        if len(zs) > 1:
            raise NotImplementedError("RADv1SILoss currently only supports a single encoder feature set.")

        ref_features = zs[0]

        if model_kwargs is None:
            model_kwargs = {}

        model_input, model_target, time_input, _ = self.sample_inputs(images)

        # Sample controls from the feature noising policy
        ut = self.sample_controls(ref_features, time_input)

        model_kwargs['u'] = ut

        # Compute the model output and the projected features
        model_output, z_tilde, _ = model(model_input, time_input.flatten(), **model_kwargs)
        assert z_tilde.shape == ref_features.shape

        # Compute the denoising loss
        assert model_output.shape == model_target.shape
        denoising_loss = mean_flat((model_output - model_target) ** 2).mean()

        # Compute the projection loss
        proj_loss = self.gaussian_projection_loss(ref_features, z_tilde)

        w_adapt = self.adaptive_proj_weight(proj_loss)
        w_t = self.get_proj_weighting(time_input)
        proj_loss = (proj_loss * self.proj_coeff * w_t * w_adapt).mean()

        loss = denoising_loss + proj_loss
        logs = {"loss_mean": denoising_loss.detach(), "proj_loss": proj_loss.detach(),
                "proj_w_adapt": w_adapt.mean().detach()}
        return loss, logs


@register_module("losses", "RAD_FLOW")
class RADFlowLoss(RADv1SILoss):
    """
    RAD_v1 loss (denoising + SNR-weighted projection loss) plus
    maximum-likelihood training of the flow control policy (SiT_RAD_Flow):
    the model's flow scores the training-time controls (noised encoder
    features) conditioned on its own projected features. h is not detached in
    the NLL, so it also trains the projector/backbone (an SNR-weighted
    regression of alpha_t*h onto u). The NLL is weighted by the policy's
    variance share, which vanishes at t=0 where the policy is deterministic
    and the likelihood degenerates.
    """
    def __init__(self, flow_coeff=1.0, sigma_min=1e-3, **kwargs):
        self.flow_coeff = flow_coeff
        self.sigma_min = sigma_min
        super().__init__(**kwargs)
        assert self.sample_dist == "normal", "RAD_FLOW only supports sample_dist='normal'"

    def get_flow_weighting(self, t):
        alpha_t, sigma_t, _, _ = self.interpolant(t.flatten())
        var = (self.beta * sigma_t) ** 2
        return var / (var + alpha_t ** 2)

    def get_proj_weighting(self, t):
        alpha_t, sigma_t, _, _ = self.interpolant(t.flatten())
        var = (self.beta * sigma_t) ** 2
        return (alpha_t ** 2) / (var + alpha_t ** 2)

    def control_space(self, model, feats):
        """Map token-level features (N, L, D) to the space the controls are
        sampled and scored in. Identity (token-level controls)."""
        return feats

    def control_nll(self, flow, u, h, t):
        """Per-dim NLL -log p_phi(u | xt) of target controls u, (N,).
        h stays attached: the base-energy term is ~ SNR * ||z_ref - h||^2 in
        expectation, so the NLL also trains the projector/backbone alongside
        the explicit projection loss. Computed in fp32 (the whitened residual
        is large at small t, where 1/sigma_t overflows fp16). Terms constant
        in phi are dropped."""
        with torch.autocast(device_type=u.device.type, enabled=False):
            u, h, t = u.float(), h.float(), t.float()
            alpha_t, sigma_t, _, _ = self.interpolant(t.view(-1, 1, 1))
            sigma = (self.beta * sigma_t).clamp(min=self.sigma_min)
            eps = (u - alpha_t * h) / sigma
            nll = flow.nll(eps, h)  # (N, L)
        return nll.mean(dim=1) / u.shape[-1]

    def __call__(self, model, images, model_kwargs=None, zs=None):
        assert zs is not None and len(zs) == 1, \
            "RADFlowLoss currently only supports a single encoder feature set."
        ref_features = zs[0]
        model_kwargs = dict(model_kwargs or {})

        model_input, model_target, time_input, _ = self.sample_inputs(images)

        # model may be DDP-wrapped / compiled; attribute access falls through
        # the compile wrapper, so only .module needs stripping
        raw_model = getattr(model, "module", model)

        # Sample controls from the (Gaussian) feature noising policy; the
        # model's flow is trained to model their distribution given h_phi_t
        ut = self.sample_controls(self.control_space(raw_model, ref_features), time_input)
        model_kwargs['u'] = ut

        model_output, z_tilde, _ = model(model_input, time_input.flatten(), **model_kwargs)
        assert z_tilde.shape == ref_features.shape
        assert model_output.shape == model_target.shape

        denoising_loss = mean_flat((model_output - model_target) ** 2).mean()

        w_t = self.get_proj_weighting(time_input)
        proj_loss = self.gaussian_projection_loss(ref_features, z_tilde)
        w_adapt = self.adaptive_proj_weight(proj_loss)
        proj_loss = (proj_loss * self.proj_coeff * w_t * w_adapt).mean()

        # grads for the flow params are produced in the same backward, so DDP
        # still syncs them
        flow_nll = self.control_nll(raw_model.control_flow, ut,
                                    self.control_space(raw_model, z_tilde), time_input)
        flow_loss = (flow_nll * self.get_flow_weighting(time_input)).mean() * self.flow_coeff

        loss = denoising_loss + proj_loss + flow_loss
        logs = {
            "loss_mean": denoising_loss.detach(),
            "proj_loss": proj_loss.detach(),
            "flow_loss": flow_loss.detach(),
            "proj_w_adapt": w_adapt.mean().detach()
        }
        return loss, logs


# RAD_CN_MOD_FLOW distills and scores the raw controls exactly like RAD_FLOW;
# the control normalization and the scale-shift modulation live in the model
# (SiT_RAD_CNModFlow).
register_module("losses", "RAD_CN_MOD_FLOW")(RADFlowLoss)


#################################################################################
# Loss for the REG model: https://arxiv.org/abs/2507.01467
#################################################################################

@register_module("losses", "REG")
class REGSILoss(REPASILoss):
    """
    REPASILoss plus joint denoising of the encoder cls token (REG).
    """
    def __init__(self, cls_coeff=0.03, **kwargs):
        super().__init__(**kwargs)
        self.cls_coeff = cls_coeff
        self.log_params()

    def __call__(self, model, images, model_kwargs=None, zs=None, cls_token=None,
                 time_input=None, noises=None):
        if model_kwargs is None:
            model_kwargs = {}

        model_input, model_target, time_input, noises = self.sample_inputs(images, time_input, noises)
        # cls token shares the image timesteps; reshape t to broadcast over (N, D)
        cls_input, cls_target, _, _ = self.sample_inputs(cls_token, time_input.view(-1, 1))

        model_output, zs_tilde, cls_output = model(model_input, time_input.flatten(), **model_kwargs,
                                                   cls_token=cls_input)

        denoising_loss = mean_flat((model_output - model_target) ** 2).mean()
        denoising_loss_cls = mean_flat((cls_output - cls_target) ** 2).mean() * self.cls_coeff
        proj_loss = self.projection_loss(zs, zs_tilde) * self.proj_coeff

        loss = denoising_loss + proj_loss + denoising_loss_cls
        logs = {"loss_mean": denoising_loss.detach(), "proj_loss": proj_loss.detach(),
                "loss_mean_cls": denoising_loss_cls.detach()}
        return loss, logs
