"""
Rebuild a SiT variant from a train.py checkpoint (shared by generate.py and
linear_probe.py). The pretrained alignment encoders are never loaded: the
encoder-dependent sizes (z_dims, control token count) are inferred from the
EMA weights.
"""
import re

import torch
from omegaconf import OmegaConf

from models.sit import SiT_models  # importing also registers the SiT variants
from registry import get_module

# RAD variants with control normalization (SiT_RAD_CN.process_controls),
# i.e. the ones with a gamma knob
CN_VARIANTS = ("RAD_CN_MOD_FLOW",)


def build_model(cfg, state_dict):
    """
    Rebuild the SiT variant exactly as train.py composed it and load state_dict.
    """
    # `.4.bias` is the MLP projector's last Linear, of shape (z_dim,)
    proj_keys = [k for k in state_dict if re.fullmatch(r"projectors\.\d+\.4\.bias", k)]
    z_dims = [state_dict[k].shape[0] for k in sorted(proj_keys, key=lambda k: int(k.split(".")[1]))]

    block_kwargs = {"fused_attn": cfg.model.fused_attn, "qk_norm": cfg.model.qk_norm}
    if cfg.model.variant.startswith("RAD"):
        tc_weight = state_dict.get("token_compressor.mlp.0.weight")
        block_kwargs.update(
            combine_scheme=cfg.loss.combine_scheme,
            sample_dist=cfg.loss.sample_dist,
            beta=cfg.loss.beta,
            num_control_tokens=cfg.loss.num_control_tokens,
            # None without a TokenCompressor (M = null)
            num_encoder_tokens=tc_weight.shape[1] if tc_weight is not None else None,
            path_type=cfg.loss.path_type,  # the policy noises controls with the training interpolant
        )
        if cfg.model.variant in CN_VARIANTS:
            # control-normalization strength
            block_kwargs.update(gamma=cfg.loss.gamma)
        if cfg.model.variant in ("RAD_FLOW", "RAD_CN_MOD_FLOW"):
            # coupling-flow policy architecture (SiT_RAD_Flow / ControlFlow)
            block_kwargs.update(
                flow_depth=cfg.loss.flow_depth,
                flow_hidden=cfg.loss.flow_hidden,
                flow_ctx_dim=cfg.loss.flow_ctx_dim,
                flow_type=cfg.loss.get("flow_type", "affine"),
            )

    model = SiT_models[cfg.model.name](
        model_cls=get_module("sit_variants", cfg.model.variant),
        input_size=cfg.data.resolution // 8,
        num_classes=cfg.model.num_classes,
        use_cfg=(cfg.loss.cfg_prob > 0),
        class_dropout_prob=cfg.loss.cfg_prob,
        z_dims=z_dims,
        encoder_depth=cfg.model.encoder_depth,
        **block_kwargs,
    )
    model.load_state_dict(state_dict)
    return model


def load_model(ckpt_path, beta=None, gamma=None):
    """
    Load a train.py checkpoint and rebuild its EMA model on the CPU. beta / gamma
    override the RAD controller-policy std / RAD_CN_MOD_FLOW control-normalization
    strength stored in the checkpoint config. Returns (model, cfg, training step).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["cfg"])
    if beta is not None:
        if not cfg.model.variant.startswith("RAD"):
            raise ValueError("--beta only applies to RAD variants; this checkpoint is " + cfg.model.variant)
        cfg.loss.beta = beta
    if gamma is not None:
        if cfg.model.variant not in CN_VARIANTS:
            raise ValueError("--gamma only applies to control-normalized RAD variants "
                             f"{CN_VARIANTS}; this checkpoint is {cfg.model.variant}")
        cfg.loss.gamma = gamma
    return build_model(cfg, ckpt["ema"]), cfg, ckpt["steps"]
