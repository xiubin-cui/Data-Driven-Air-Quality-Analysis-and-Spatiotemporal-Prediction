import torch
from torch import nn


def mlp(in_features, out_features, width=256, hidden_layers=3):
    layers = []
    size = in_features
    for _ in range(hidden_layers):
        layers.extend((nn.Linear(size, width), nn.SiLU()))
        size = width
    layers.append(nn.Linear(size, out_features))
    return nn.Sequential(*layers)


def features(blh, t2m, d2m, ssrd, wind, lsm):
    return torch.stack((blh, t2m, d2m, ssrd, wind, lsm), dim=-1)


class SourceSink(nn.Module):
    def __init__(self, source_scale=None, lambda_scale=None):
        super().__init__()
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
        self.step = 10800.0
        self.raw_bias = 4.0
        self.max_removal = 0.5
        self.encoder = mlp(6, 2)

    def forward(self, pm2p5, blh, t2m, d2m, ssrd, wind, lsm):
        x = features(blh, t2m, d2m, ssrd, wind, lsm)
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
