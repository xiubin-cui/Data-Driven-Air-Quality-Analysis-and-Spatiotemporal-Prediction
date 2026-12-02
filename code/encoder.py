"""Pointwise neural parameterizations for sub-grid diffusivity K and source/sink S.

Rather than replacing the physical advection-diffusion PDE, these networks
learn only the unresolved local closures from 6 local features (blh, t2m, d2m,
ssrd, wind, lsm) and per-grid-cell learnable scales, while enforcing physical
sign constraints (K > 0, L > 0, 0 < lambda < 0.5 / dt).
See docs/theory-cxb.md (Section 3) and docs/project-report.md (Section 2.1).
"""

import torch
from torch import nn


def mlp(in_features, out_features, width=256, hidden_layers=3):
    """Build a pointwise MLP with SiLU activations and a linear readout.

    Because PyTorch nn.Linear acts on the last tensor dimension, applying this
    MLP to a (241, 480, 6) grid runs the exact same weights independently at
    every (lat, lon) node in one batched GPU/CPU pass.
    """
    layers = []
    size = in_features
    for _ in range(hidden_layers):
        # SiLU(z) = z * sigmoid(z) is smooth (C^infty), avoiding ReLU dead-neuron kinks.
        layers.extend((nn.Linear(size, width), nn.SiLU()))
        size = width
    layers.append(nn.Linear(size, out_features))
    return nn.Sequential(*layers)


def features(blh, t2m, d2m, ssrd, wind, lsm):
    """Stack six (241, 480) local fields into a (241, 480, 6) feature tensor."""
    return torch.stack((blh, t2m, d2m, ssrd, wind, lsm), dim=-1)


class SourceSink(nn.Module):
    """Structured production-removal closure: S = L - lambda * C (ug/m^3/s).

    Decomposing S into non-negative emission/production L > 0 and bounded
    first-order removal lambda in (0, 0.5 / dt) prevents unphysical negative
    concentrations from unconstrained sink predictions.
    """

    def __init__(self, source_scale=None, lambda_scale=None):
        super().__init__()
        # Per-node (241, 480) spatial scales allow local geographic tuning on top
        # of the globally shared MLP; zero-init starts the model near pure transport.
        if source_scale is None:
            source_scale = torch.zeros(241, 480)
        if not isinstance(source_scale, nn.Parameter):
            source_scale = nn.Parameter(
                torch.as_tensor(source_scale, dtype=torch.float32).detach().clone()
            )
        self.source_scale = source_scale
        if lambda_scale is None:
            lambda_scale = torch.zeros(241, 480)
        if not isinstance(lambda_scale, nn.Parameter):
            lambda_scale = nn.Parameter(
                torch.as_tensor(lambda_scale, dtype=torch.float32).detach().clone()
            )
        self.lambda_scale = lambda_scale
        self.step = 10800.0  # 3-hour step (dt) in seconds
        self.raw_bias = 4.0  # Shifts initial softplus(-4) and sigmoid(-4) to ~0.018
        self.max_removal = 0.5  # Caps single-step decay fraction lambda * dt < 0.5
        self.encoder = mlp(6, 2)  # Outputs two scalar heads (y_L, y_lam) per node

    def forward(self, pm2p5, blh, t2m, d2m, ssrd, wind, lsm):
        x = features(blh, t2m, d2m, ssrd, wind, lsm)
        # Passing a tensor to .to(weight) matches both device (CPU/GPU) and dtype (float32).
        x = x.to(self.encoder[0].weight)
        y_L, y_lam = self.encoder(x).unbind(-1)
        # L is μg/m³/s. The shift keeps a fresh run near zero. λ stays
        # below half a step, so explicit removal cannot cross zero by itself.
        raw_L = self.source_scale * y_L - self.raw_bias
        raw_lam = self.lambda_scale * y_lam - self.raw_bias
        L = torch.nn.functional.softplus(raw_L) / self.step
        lam = torch.sigmoid(raw_lam) * (self.max_removal / self.step)
        return L - lam * pm2p5


class Diffusivity(nn.Module):
    """Positive isotropic horizontal eddy diffusivity K > 0 (m^2/s).

    Strict positivity (via softplus) is required for parabolic well-posedness:
    negative diffusivity would reverse diffusion and cause numerical blow-up.
    At zero-init k_scale, K starts at softplus(0) = ln(2) ~= 0.693 m^2/s.
    """

    def __init__(self, k_scale=None):
        super().__init__()
        if k_scale is None:
            k_scale = torch.zeros(241, 480)
        if not isinstance(k_scale, nn.Parameter):
            k_scale = nn.Parameter(
                torch.as_tensor(k_scale, dtype=torch.float32).detach().clone()
            )
        self.k_scale = k_scale
        self.encoder = mlp(6, 1)

    def forward(self, blh, t2m, d2m, ssrd, wind, lsm):
        x = features(blh, t2m, d2m, ssrd, wind, lsm)
        x = x.to(self.encoder[0].weight)
        return torch.nn.functional.softplus(self.k_scale * self.encoder(x).squeeze(-1))
