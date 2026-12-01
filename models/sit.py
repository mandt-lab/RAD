# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# SiT: https://github.com/willisma/SiT/blob/main/models.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np
import math
import logging
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp

from registry import register_module
from models.flows import ControlFlow


logger = logging.getLogger(__name__)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

def _basic_init(module):
    if isinstance(module, nn.Linear):
        torch.nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)

#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def positional_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.positional_embedding(t, dim=self.frequency_embedding_size).to(t.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core SiT Model                                #
#################################################################################

class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=block_kwargs["qk_norm"]
            )
        if "fused_attn" in block_kwargs:
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0
            )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        return x


class FinalLayer(nn.Module):
    """
    The final layer of SiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


#################################################################################
# Core SiT model from the original SiT paper: https://arxiv.org/abs/2401.08740
#################################################################################

class SiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        path_type='linear',
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        decoder_hidden_size=768,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        use_cfg=False,
        **block_kwargs # fused_attn
    ):
        super().__init__()
        self.path_type = path_type
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.decoder_hidden_size = decoder_hidden_size
        self.num_heads = num_heads
        self.use_cfg = use_cfg
        self.num_classes = num_classes

        self.x_embedder = PatchEmbed(
            input_size, patch_size, in_channels, hidden_size, bias=True
            )
        self.t_embedder = TimestepEmbedder(hidden_size) # timestep embedding type
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(decoder_hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5)
            )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in SiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        self.initialize_final_layer()

    def initialize_final_layer(self):
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, C, H, W)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, w * p))
        return imgs

    def embed(self, x, t, y):
        """
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        Returns patch tokens (N, T, D) and conditioning (N, D).
        """
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        c = self.t_embedder(t) + self.y_embedder(y, self.training)  # (N, D)
        return x, c

    def forward(self, x, t, y):
        """
        Forward pass of SiT.
        """
        x, c = self.embed(x, t, y)
        for block in self.blocks:
            x = block(x, c)                      # (N, T, D)
        x = self.final_layer(x, c)               # (N, T, patch_size ** 2 * out_channels)
        return self.unpatchify(x)                # (N, out_channels, H, W)


#################################################################################
# SiT model from the REPA paper: https://arxiv.org/abs/2410.06940
#################################################################################

def build_mlp(hidden_size, projector_dim, z_dim):
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )


@register_module("sit_variants", "REPA")
class SiT_REPA(SiT):
    """
    SiT with projectors for REPresentation Alignment (REPA).
    """
    def __init__(self, encoder_depth=8, z_dims=[768], projector_dim=2048, **kwargs):
        super().__init__(**kwargs)
        self.encoder_depth = encoder_depth
        self.z_dims = z_dims
        self.projectors = nn.ModuleList([
            build_mlp(self.hidden_size, projector_dim, z_dim) for z_dim in z_dims
            ])
        self.projectors.apply(_basic_init)

    def forward_blocks(self, x, c):
        N, T, D = x.shape
        for i, block in enumerate(self.blocks):
            x = block(x, c)                      # (N, T, D)
            if (i + 1) == self.encoder_depth:
                zs = [projector(x.reshape(-1, D)).reshape(N, T, -1) for projector in self.projectors]
        return x, zs

    def forward(self, x, t, y):
        """
        Forward pass of SiT-REPA.
        """
        x, c = self.embed(x, t, y)
        x, zs = self.forward_blocks(x, c)
        x = self.final_layer(x, c)
        return self.unpatchify(x), zs


#################################################################################
# SiT model from the REG paper: https://arxiv.org/abs/2507.01467
#################################################################################

class FinalLayerREG(FinalLayer):
    """
    FinalLayer that additionally decodes the leading cls token to `cls_token_dim`.
    """
    def __init__(self, hidden_size, patch_size, out_channels, cls_token_dim):
        super().__init__(hidden_size, patch_size, out_channels)
        self.linear_cls = nn.Linear(hidden_size, cls_token_dim, bias=True)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x[:, 1:]), self.linear_cls(x[:, 0])


@register_module("sit_variants", "REG")
class SiT_REG(SiT_REPA):
    """
    SiT-REPA with a denoised cls token prepended to the patch sequence (REG).
    """
    def __init__(self, z_dims=[768], **kwargs):
        super().__init__(z_dims=z_dims, **kwargs)
        cls_token_dim = z_dims[0]
        # the cls token joins the patch sequence, so pos_embed gets one extra slot
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.x_embedder.num_patches + 1, self.hidden_size), requires_grad=False
            )
        self.final_layer = FinalLayerREG(
            self.decoder_hidden_size, self.patch_size, self.out_channels, cls_token_dim
            )
        self.cls_projectors2 = nn.Linear(in_features=cls_token_dim, out_features=self.hidden_size, bias=True)
        self.wg_norm = nn.LayerNorm(self.hidden_size, elementwise_affine=True, eps=1e-6)
        self.initialize_reg_weights()

    def initialize_reg_weights(self):
        # re-init the pos_embed and final layer that replaced the ones from SiT.initialize_weights
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5), cls_token=True, extra_tokens=1
            )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        self.initialize_final_layer()
        nn.init.constant_(self.final_layer.linear_cls.weight, 0)
        nn.init.constant_(self.final_layer.linear_cls.bias, 0)
        self.cls_projectors2.apply(_basic_init)

    def forward(self, x, t, y, cls_token=None):
        """
        Forward pass of SiT-REG.
        cls_token: (N, cls_token_dim) noised cls token, denoised jointly with the patches.
        """
        assert cls_token is not None, "SiT_REG requires a cls_token input"
        x = self.x_embedder(x)                   # (N, T, D)
        cls_token = self.wg_norm(self.cls_projectors2(cls_token)).unsqueeze(1)  # (N, 1, D)
        x = torch.cat((cls_token, x), dim=1) + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y, self.training)

        x, zs = self.forward_blocks(x, c)
        x, cls_token = self.final_layer(x, c)
        return self.unpatchify(x), zs, cls_token


#################################################################################
# SiT model for RADv1
#################################################################################

class TokenCompressor(nn.Module):
    """
    Compress a token sequence (N, L, D) to (N, M, D) with a simple MLP
    (Linear + SiLU) that mixes across the token dimension. L is fixed at init.
    """
    def __init__(self, num_tokens_in, num_tokens_out, hidden_tokens=None):
        super().__init__()
        hidden_tokens = hidden_tokens or num_tokens_in
        self.mlp = nn.Sequential(
            nn.Linear(num_tokens_in, hidden_tokens),
            nn.SiLU(),
            nn.Linear(hidden_tokens, num_tokens_out),
        )

    def forward(self, u):
        return self.mlp(u.transpose(1, 2)).transpose(1, 2)  # (N, L, D) -> (N, M, D)


@register_module("sit_variants", "RAD_v1")
class SiT_RAD_v1(SiT_REPA):
    """
    SiT with projectors for REPresentation Alignment (REPA).
    """
    # Schemes this variant can actually run; modulate_patches needs the
    # scale/shift produced by SiT_RAD_Mod, which overrides this
    SUPPORTED_SCHEMES = ("add",)

    def __init__(self, combine_scheme="add", beta=1.0, sample_dist="normal", num_control_tokens=1,
                 num_encoder_tokens=None, **kwargs):
        super().__init__(**kwargs)
        assert combine_scheme in self.SUPPORTED_SCHEMES, \
            f"{type(self).__name__} supports combine_scheme in {self.SUPPORTED_SCHEMES}, got '{combine_scheme}'"
        self.combine_scheme = combine_scheme
        self.sample_dist = sample_dist
        self.beta = beta
        self.projector = self.projectors[-1]  # We never have more than one encoders for RAD for now

        # Controls live in the encoder feature space (z_dim); map them to the
        # backbone width before combining when the two differ (e.g. SiT-L/XL)
        control_dim = self.z_dims[-1]
        if control_dim != self.hidden_size:
            self.control_proj = nn.Linear(control_dim, self.hidden_size)
            self.control_proj.apply(_basic_init)
        else:
            self.control_proj = nn.Identity()

        # M: compress the control tokens from (N, num_encoder_tokens, D) to (N, M, D);
        # None keeps all tokens. The controls are noised encoder patch tokens (no cls),
        # so num_encoder_tokens is the encoder patch-token count.
        if num_control_tokens is not None:
            assert num_encoder_tokens is not None, \
                "num_encoder_tokens is required when compressing controls"
            self.token_compressor = TokenCompressor(num_encoder_tokens, num_control_tokens)
            self.token_compressor.apply(_basic_init)
        else:
            self.token_compressor = None
        logger.info(f"SiT_RAD_v1 initialized with combine_scheme={combine_scheme}, "
                    f"sample_dist={sample_dist}, num_control_tokens={num_control_tokens}, "
                    f"num_encoder_tokens={num_encoder_tokens}")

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

    def sample_control_noise(self, n, device=None, dtype=None):
        """Draw the policy noise eps ~ N(0, I) for n samples, shaped like the
        projected features h_phi_t and the controls: (n, T, z_dim). The
        samplers call this once per batch (control_noise="fixed") and pass the
        result to every forward call as control_eps, so the controls at every
        sampling step share one noise realization; by default sample_controls
        draws fresh noise at every call."""
        return self.base_control_noise(n, device=device, dtype=dtype)

    def base_control_noise(self, n, device=None, dtype=None):
        """n draws of the policy noise, shaped like one sample's controls
        (variants whose policy lives in another space override this)."""
        if self.sample_dist != 'normal':
            raise NotImplementedError(f"pre-drawn control noise is not supported for sample_dist='{self.sample_dist}'")
        return torch.randn(n, self.x_embedder.num_patches, self.z_dims[-1], device=device, dtype=dtype)

    def sample_controls(self, z, t, eps=None):
        # t: (N,) -> (N, 1, 1) to broadcast over the (N, L, D) tokens.
        # eps: optional pre-drawn policy noise (N, L, D); None draws fresh noise.
        alpha_t, sigma_t, _, _ = self.interpolant(t.view(-1, 1, 1))
        if self.sample_dist == 'normal':
            if eps is None:
                eps = torch.randn_like(z)
            assert eps.shape == z.shape, f"Shape mismatch: eps {eps.shape}, z {z.shape}"
            u = alpha_t * z + self.beta * sigma_t * eps
        else:
            raise NotImplementedError(f"Distribution {self.sample_dist} not implemented.")
        assert z.shape == u.shape, f"Shape mismatch: z {z.shape}, u {u.shape}"
        return u

    def combine_fn(self, x, ut, c, scale=None, shift=None):
        # ut: (N, M, D) sequence of control tokens
        if self.combine_scheme == "add":
            x = x + ut  # Add controls to the sequence; needs M == T (or M == 1 to broadcast)
        elif self.combine_scheme == "modulate_patches":
            if scale is None or shift is None:
                raise ValueError(f'scale or shift cannot be None for combine_scheme={self.combine_scheme}')
            ut = ut * (1 + scale) + shift
            x = x + ut
        else:
            raise ValueError(f"Unknown combine scheme: {self.combine_scheme}")
        return x, c

    def process_controls(self, u):
        """Hook applied to the controls (sampled or provided) before
        compression; identity here, overridden by subclasses (e.g. RAD_CN)."""
        return u

    def project_features(self, x):
        """Project the backbone tokens (N, T, D) into the encoder feature
        space (N, T, z_dim) with the per-token MLP projector."""
        N, T, D = x.shape
        return self.projector(x.reshape(-1, D)).reshape(N, T, -1)

    def sample_shared_cfg_controls(self, h_phi_t, t, eps=None):
        """Controls for a CFG pair: the batch is [conditional; unconditional]
        halves of the same x_t. The controls are sampled once, from the
        conditional policy, and the same ut is handed to both halves, so the
        guided velocity v(xt, null, ut) + s * (v(xt, y, ut) - v(xt, null, ut))
        holds the controls fixed and only the label changes (the unconditional
        half's features are unused)."""
        assert h_phi_t.size(0) % 2 == 0, f"a CFG pair needs an even batch (got {h_phi_t.size(0)})"
        n = h_phi_t.size(0) // 2
        h = h_phi_t[:n]
        u = self.sample_controls(h, t[:n], eps=None if eps is None else eps[:n])
        return torch.cat([u, u])

    def forward_blocks(self, x, c, t, u=None, control_eps=None, share_cfg_controls=False):
        N, T, D = x.shape
        for i, block in enumerate(self.blocks):
            x = block(x, c)                      # (N, T, D)
            if (i + 1) == self.encoder_depth:
                # 1. Project the patches to a lower dimensional space
                h_phi_t = self.project_features(x)

                # 2. Sample the controls from the policy (during inference)
                # or use a pre-computed control (during training). Either way
                # they pass through the same process_controls hook.
                if u is None:
                    # Sample from the policy q_phi(ut | u>t, xt, y); control_eps
                    # (optional) fixes the policy noise, see sample_control_noise.
                    # Under CFG (share_cfg_controls) both halves of the pair get
                    # the same controls, drawn from the conditional policy
                    if share_cfg_controls:
                        u = self.sample_shared_cfg_controls(h_phi_t, t, eps=control_eps)
                    else:
                        u = self.sample_controls(h_phi_t, t, eps=control_eps)
                # 3./4. normalize, compress and inject the controls
                x, c, u = self.inject_controls(x, c, u)
        return x, c, h_phi_t, u

    def inject_controls(self, x, c, u):
        """Normalize (process_controls), compress (N, L, D) -> (N, M, D) and
        combine the controls into the token stream. Returns the updated (x, c)
        and the compressed controls (still in the encoder feature space)."""
        u = self.process_controls(u)
        if self.token_compressor is not None:
            u = self.token_compressor(u)
        x, c = self.combine_fn(x, self.control_proj(u), c)
        return x, c, u

    def forward(self, x, t, y, u=None, return_logvar=False, control_eps=None, share_cfg_controls=False):
        """
        Forward pass of SiT-RAD. control_eps: optional pre-drawn policy noise
        (N, T, z_dim) used instead of fresh noise when the controls are sampled
        (u is None); see sample_control_noise. share_cfg_controls: the batch is
        a CFG pair [conditional; unconditional] and both halves get the same
        controls, sampled from the conditional policy; see
        sample_shared_cfg_controls.
        """
        x, c = self.embed(x, t, y)  # x: (N, T, D)  c: (N, D)  u: (N, T + 1, D)
        x, c, h_phi_t, u = self.forward_blocks(x, c, t, u=u, control_eps=control_eps,
                                               share_cfg_controls=share_cfg_controls)
        x = self.final_layer(x, c)
        return self.unpatchify(x), h_phi_t, u


class SiT_RAD_CN(SiT_RAD_v1):
    """
    SiT-RAD with spatial normalization applied to the control pathway
    only: the projections (h_phi_t) are still distilled against the raw
    encoder features (so pooled-probe representation quality is preserved),
    but the controls are spatially normalized after sampling, before the
    TokenCompressor and injection. Normalizing the *noised* controls gives the
    injected tokens stationary unit per-dim scale at every t.
    """
    def __init__(self, gamma=0.6, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        logger.info(f"SiT_RAD_CN control normalization with gamma={gamma}")

    def process_controls(self, u):
        # Spatial normalization across the token axis
        return (u - self.gamma * u.mean(dim=1, keepdim=True)) / (u.std(dim=1, keepdim=True) + 1e-6)


class SiT_RAD_Mod(SiT_RAD_v1):
    """
    SiT-RAD where the injected controls are scale-shift modulated (adaLN
    style): an MLP on the conditioning c produces per-channel (scale, shift)
    that combine_fn applies to the control tokens (ut * (1 + scale) + shift)
    before they enter the token stream (combine_scheme modulate_patches). The modulation is
    zero-initialized, so the combine reduces to plain addition at init.
    The loss is unchanged from RAD_v1.
    """
    SUPPORTED_SCHEMES = ("modulate_patches",)

    def __init__(self, combine_scheme="modulate_patches", **kwargs):
        super().__init__(combine_scheme=combine_scheme, **kwargs)
        self.control_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_size, 2 * self.hidden_size, bias=True),
        )
        nn.init.constant_(self.control_modulation[-1].weight, 0)
        nn.init.constant_(self.control_modulation[-1].bias, 0)
        logger.info(f"SiT_RAD_Mod scale-shift control modulation with combine_scheme={self.combine_scheme}")

    def combine_fn(self, x, ut, c, scale=None, shift=None):
        if scale is None and shift is None:
            scale, shift = self.control_modulation(c).chunk(2, dim=-1)  # (N, D) each
        # ut stays (N, M, D); broadcast the modulation over the M tokens
        scale, shift = scale.unsqueeze(1), shift.unsqueeze(1)
        return super().combine_fn(x, ut, c, scale=scale, shift=shift)


class SiT_RAD_CNMod(SiT_RAD_Mod, SiT_RAD_CN):
    """
    RAD_MOD on top of RAD_CN: the controls are first spatially normalized
    (SiT_RAD_CN.process_controls, strength gamma), then scale-shift modulated
    and combined (SiT_RAD_Mod.combine_fn). Everything comes from the two
    parents via the MRO (Mod -> CN -> v1); the loss is unchanged from RAD_v1.
    """
    pass


@register_module("sit_variants", "RAD_FLOW")
class SiT_RAD_Flow(SiT_RAD_v1):
    """
    SiT-RAD with a learned control policy: the policy noise comes from a
    conditional affine-coupling flow instead of a standard normal,
        u_t = alpha_t * h + beta * sigma_t * f_phi(eps; h),  eps ~ N(0, I),
    where h (the projected features) is already a function of x_t, t and y,
    so the policy is p_phi(u | x, t, y). f_phi is the identity at init
    (zero-initialized couplings), so the policy starts exactly at the RAD_v1
    Gaussian policy and learns deviations from it. The flow is trained by
    maximum likelihood (RADFlowLoss.control_nll) on the training-time
    controls (noised encoder features) conditioned on the model's own
    projected features, which also closes the train/inference gap (training
    controls come from z, inference controls from h_phi_t).

    Base: N(0, (\beta\sigma_t)**2)
    Target: p_phi(u | x, t, y)
    """
    def __init__(self, flow_depth=4, flow_hidden=512, flow_ctx_dim=256,
                 flow_type="affine", **kwargs):
        super().__init__(**kwargs)
        assert self.sample_dist == "normal", "RAD_FLOW only supports sample_dist='normal'"
        self.control_flow = ControlFlow(
            self.z_dims[-1], ctx_dim=flow_ctx_dim, hidden=flow_hidden, depth=flow_depth,
            flow_type=flow_type
        )
        self.control_flow.apply(_basic_init)
        self.control_flow.init_identity()
        logger.info(f"SiT_RAD_Flow policy flow ({flow_type}) with depth={flow_depth}, "
                    f"hidden={flow_hidden}, ctx_dim={flow_ctx_dim}")

        # Inference-time control averaging (generate.py --control-mode/-k):
        #   sample:   one draw from the policy (training behaviour)
        #   mean:     draw K controls, run the denoiser on each, return the plain
        #             average of the K velocities
        # The K draws compose with the other sampling options: fixed control noise
        # pre-draws K noises per sample (sample_control_noise), and shared CFG
        # draws the K candidates once from the conditional policy for both
        # halves of the pair.
        self.control_mode = "sample"
        self.control_k = 1

    def sample_controls(self, h, t, eps=None):
        # eps: optional pre-drawn base noise (N, L, D) for the flow; None draws fresh noise
        alpha_t, sigma_t, _, _ = self.interpolant(t.view(-1, 1, 1))
        if eps is None:
            eps = torch.randn_like(h)
        assert eps.shape == h.shape, f"Shape mismatch: eps {eps.shape}, h {h.shape}"
        return alpha_t * h + self.beta * sigma_t * self.control_flow(eps, h)

    @property
    def selects_controls(self):
        """True when averaging over K > 1 policy draws (control_mode mean) is active."""
        return self.control_mode != "sample" and self.control_k > 1

    def sample_control_noise(self, n, device=None, dtype=None):
        """As SiT_RAD_v1.sample_control_noise; with control averaging active,
        K noises per sample: (n, K, L, D) (sample-major, so a CFG pair
        is still formed by concatenating along dim 0)."""
        if not self.selects_controls:
            return self.base_control_noise(n, device=device, dtype=dtype)
        eps = self.base_control_noise(n * self.control_k, device=device, dtype=dtype)
        return eps.view(n, self.control_k, *eps.shape[1:])

    def sample_controls_k(self, h, t, k, eps=None):
        """k policy draws per sample: u (k, N, L, D). eps: optional pre-drawn
        base noise (N, k, L, D); None draws fresh noise."""
        N, L, D = h.shape
        alpha_t, sigma_t, _, _ = self.interpolant(t.view(-1, 1, 1))
        hk = h.unsqueeze(0).expand(k, N, L, D).reshape(k * N, L, D)
        if eps is None:
            eps = torch.randn_like(hk)
        else:
            assert eps.shape == (N, k, L, D), f"Shape mismatch: eps {tuple(eps.shape)}, expected {(N, k, L, D)}"
            eps = eps.transpose(0, 1).reshape(k * N, L, D)
        g = self.control_flow(eps, hk)                                       # policy noise
        return alpha_t * h + self.beta * sigma_t * g.view(k, N, L, D)

    def policy_context(self, h_phi_t):
        """The features the policy is centred on (the projected patch features)."""
        return h_phi_t

    def candidate_controls(self, h_phi_t, t, control_eps=None, share_cfg_controls=False):
        """K = control_k candidate controls (K, B, L, D) for the batch. Under
        shared CFG (share_cfg_controls) the batch is a [conditional; unconditional]
        pair: the candidates are drawn once from the conditional policy (see
        sample_shared_cfg_controls) and both halves get the same candidates."""
        K = self.control_k
        h = self.policy_context(h_phi_t)
        if not share_cfg_controls:
            return self.sample_controls_k(h, t, K, eps=control_eps)
        assert h.size(0) % 2 == 0, f"a CFG pair needs an even batch (got {h.size(0)})"
        n = h.size(0) // 2
        h = h[:n]
        u = self.sample_controls_k(h, t[:n], K, eps=None if control_eps is None else control_eps[:n])
        return torch.cat([u, u], dim=1)

    def forward(self, x, t, y, u=None, return_logvar=False, control_eps=None, share_cfg_controls=False):
        """SiT_RAD_v1.forward, plus the plain average of the velocities over K
        policy draws with control_mode mean (generate.py --control-mode)."""
        if u is not None or not self.selects_controls:
            return super().forward(x, t, y, u=u, return_logvar=return_logvar, control_eps=control_eps,
                                   share_cfg_controls=share_cfg_controls)
        assert t.ndim == 1, "control averaging needs one timestep per sample"
        K, B = self.control_k, x.shape[0]
        # the blocks before the injection point run once
        x, c = self.embed(x, t, y)
        for block in self.blocks[:self.encoder_depth]:
            x = block(x, c)
        h_phi_t = self.project_features(x)
        if self.control_mode != "mean":
            raise ValueError(f"unknown control_mode {self.control_mode!r} (sample | mean)")
        u = self.candidate_controls(h_phi_t, t, control_eps=control_eps,
                                    share_cfg_controls=share_cfg_controls)             # (K, B, L, D)
        # the rest runs K times, batched along dim 0
        rep = lambda z: z.repeat((K,) + (1,) * (z.dim() - 1))
        x, c, u = self.inject_controls(rep(x), rep(c), u.flatten(0, 1))
        for block in self.blocks[self.encoder_depth:]:
            x = block(x, c)
        v = self.unpatchify(self.final_layer(x, c))                          # (K*B, C, H, W)
        v = v.view(K, B, *v.shape[1:]).mean(dim=0)
        return v, h_phi_t, u.view(K, B, *u.shape[1:])                        # controls of all K candidates


@register_module("sit_variants", "RAD_CN_MOD_FLOW")
class SiT_RAD_CNModFlow(SiT_RAD_Flow, SiT_RAD_CNMod):
    """
    RAD_FLOW on top of RAD_CN_MOD: controls come from the coupling-flow
    policy (SiT_RAD_Flow.sample_controls), are spatially normalized
    (SiT_RAD_CN.process_controls, strength gamma), then scale-shift modulated
    and combined (SiT_RAD_Mod.combine_fn, combine_scheme=modulate_patches).
    Everything comes from the parents via the MRO
    (Flow -> CNMod -> Mod -> CN -> v1); the loss is unchanged from RAD_FLOW
    (the NLL scores the raw controls).
    """
    pass


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   SiT Configs                                  #
#################################################################################
# The registry builds the REG variant used by train.py / generate.py; pass a
# different `model_cls` (SiT, SiT_REPA) to select another variant.

def SiT_XL_2(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def SiT_XL_4(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def SiT_XL_8(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def SiT_L_2(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def SiT_L_4(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def SiT_L_8(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def SiT_B_2(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def SiT_B_4(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def SiT_B_8(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def SiT_S_2(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def SiT_S_4(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def SiT_S_8(model_cls=SiT_REG, **kwargs):
    return model_cls(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=8, num_heads=6, **kwargs)


SiT_models = {
    'SiT-XL/2': SiT_XL_2,  'SiT-XL/4': SiT_XL_4,  'SiT-XL/8': SiT_XL_8,
    'SiT-L/2':  SiT_L_2,   'SiT-L/4':  SiT_L_4,   'SiT-L/8':  SiT_L_8,
    'SiT-B/2':  SiT_B_2,   'SiT-B/4':  SiT_B_4,   'SiT-B/8':  SiT_B_8,
    'SiT-S/2':  SiT_S_2,   'SiT-S/4':  SiT_S_4,   'SiT-S/8':  SiT_S_8,
}
