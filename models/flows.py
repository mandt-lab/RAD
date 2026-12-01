"""
Lightweight conditional normalizing flow for the RAD control policy.

A stack of affine coupling layers (RealNVP-style) acting on the per-token
policy noise, conditioned on the model's projected features (themselves
already a function of x_t, t and y). Both directions are a single
forward pass: sampling uses `forward` (base noise -> policy noise) and
maximum-likelihood training uses `nll` (inverse + log-det). All layers are
zero-initialized into the identity map via `init_identity`, so a policy built
on top of this flow starts exactly at the Gaussian policy it replaces.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AffineCoupling(nn.Module):
    """
    One conditional affine coupling layer: one half of the dims passes through
    unchanged, the other half gets an elementwise affine map whose log-scale
    and shift are predicted from the kept half and the context. `swap`
    alternates which half is kept across layers. The log-scale is tanh-bounded
    for stability.
    """
    def __init__(self, dim, ctx_dim, hidden, swap=False):
        super().__init__()
        self.swap = swap
        self.d1, self.d2 = dim // 2, dim - dim // 2
        keep_dim, trans_dim = (self.d2, self.d1) if swap else (self.d1, self.d2)
        self.net = nn.Sequential(
            nn.Linear(keep_dim + ctx_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * trans_dim),
        )

    def _scale_shift(self, keep, ctx):
        s, shift = self.net(torch.cat([keep, ctx], dim=-1)).chunk(2, dim=-1)
        return torch.tanh(s), shift

    def forward(self, x, ctx):
        a, b = x.split([self.d1, self.d2], dim=-1)
        keep, trans = (b, a) if self.swap else (a, b)
        s, shift = self._scale_shift(keep, ctx)
        trans = trans * torch.exp(s) + shift
        a, b = (trans, keep) if self.swap else (keep, trans)
        return torch.cat([a, b], dim=-1), s.sum(dim=-1)

    def inverse(self, y, ctx):
        a, b = y.split([self.d1, self.d2], dim=-1)
        keep, trans = (b, a) if self.swap else (a, b)
        s, shift = self._scale_shift(keep, ctx)
        trans = (trans - shift) * torch.exp(-s)
        a, b = (trans, keep) if self.swap else (keep, trans)
        return torch.cat([a, b], dim=-1), -s.sum(dim=-1)


class ControlFlow(nn.Module):
    """
    Conditional affine coupling flow f(eps; z) on the per-token policy noise.
    z: (N, L, D) conditioning features; the flow is shared across the
    L tokens. The context is projected once and shared by all coupling
    layers.
    """
    def __init__(self, dim, ctx_dim=256, hidden=512, depth=4, flow_type="affine"):
        super().__init__()
        self.ctx_proj = nn.Linear(dim, ctx_dim)
        if flow_type == "affine":
            make = lambda i: AffineCoupling(dim, ctx_dim, hidden, swap=bool(i % 2))
        else:
            raise ValueError(f"Unknown flow_type: {flow_type} (only 'affine' is supported)")
        self.couplings = nn.ModuleList([make(i) for i in range(depth)])

    def init_identity(self):
        """Zero the coupling outputs so the flow is the identity map."""
        for coupling in self.couplings:
            nn.init.constant_(coupling.net[-1].weight, 0)
            nn.init.constant_(coupling.net[-1].bias, 0)

    def context(self, z):
        return F.silu(self.ctx_proj(z))     # (N, L, C)

    def forward(self, eps, z):
        """Sample direction: base noise -> policy noise, (N, L, D)."""
        ctx = self.context(z)
        for coupling in self.couplings:
            eps, _ = coupling(eps, ctx)
        return eps

    def nll(self, eps, z):
        """-log density of policy noise eps under the flow (standard-normal
        base), up to additive constants; (N, L)."""
        ctx = self.context(z)
        logdet = 0.
        for coupling in reversed(self.couplings):
            eps, ld = coupling.inverse(eps, ctx)
            logdet = logdet + ld
        return 0.5 * (eps ** 2).sum(dim=-1) - logdet
