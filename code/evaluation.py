"""Continuous spherical PDE norms (L2, H1) and area-weighted ML metrics.

Evaluating a global 0.75-degree grid without surface-area weights would let
tiny polar cells dominate equatorial cells. All metrics here weight by true
spherical surface area (via edge-midpoint quadrature or lumped mass) in float64.
See docs/project-report.md (Section 2.1 & 3.1).
"""

import torch

from model import R_EARTH, Model


def _midpoint_integral(e_A, e_B, e_C, w_AB, w_mid):
    """P1 values at the edge midpoints, weighted by the spherical area."""
    e_AB = (e_A + e_B) / 2
    e_BC = (e_B + e_C) / 2
    e_CA = (e_C + e_A) / 2
    return w_AB * e_AB**2 + w_mid * (e_BC**2 + e_CA**2)


def _gradient_integral(e_A, e_B, e_C, gap, delta_theta, alpha, beta):
    """∫_T |∇_S e|^2 dA. B is one longitude east of A; gap = φ_C - φ_base.

    The derivatives of a P1 function are constant, so the edge-midpoint
    rule collapses to alpha (∂e/∂θ)^2 + beta (∂e/∂φ)^2. R has cancelled.
    """
    de_dtheta = (e_B - e_A) / delta_theta
    # North-based triangles (gap < 0) have C above/south of A; south-based (gap > 0) have C above B.
    de_dphi = torch.where(gap < 0, (e_C - e_A) / gap, (e_C - e_B) / gap)
    return alpha * de_dtheta.square() + beta * de_dphi.square()


class L2Norm:
    """Global continuous L2 norm: sqrt(∫_{S^2_R} |C|^2 dA)."""

    def __init__(self, model: Model):
        self.model = model
        theta = model.grid.theta
        self.delta_theta = float(theta[0, 1] - theta[0, 0])
        # Column shape (latitude, 1) broadcasts across longitude.
        phi = model.grid.phi[:, :1]
        north, south = phi[:-1], phi[1:]
        self.w_north, self.w_mid = self._edge_weights(south, north)
        self.w_south, _ = self._edge_weights(north, south)

    def _edge_weights(self, vertex_lat, base_lat):
        """Spherical quadrature weights W_T * cos(phi) for base AB and midpoints BC, CA."""
        delta_phi = (vertex_lat - base_lat).abs()
        weight = R_EARTH**2 * self.delta_theta * delta_phi / 6
        w_base = weight * torch.cos(base_lat)
        w_mid = weight * torch.cos((vertex_lat + base_lat) / 2)
        return w_base, w_mid

    def l2_element(self, e_A, e_B, e_C, vertex_lat, base_lat):
        """Integral of e_h^2 over one triangle. A and B lie on base_lat."""
        w_AB, w_mid = self._edge_weights(vertex_lat, base_lat)
        return _midpoint_integral(e_A, e_B, e_C, w_AB, w_mid)

    def l2_norm(self, C):
        """Global L2 norm of a nodal field."""
        C = C.to(dtype=torch.float64)
        w_north = self.w_north.to(device=C.device)
        w_south = self.w_south.to(device=C.device)
        w_mid = self.w_mid.to(device=C.device)

        # Periodic east neighbor for every column; slice each cell into NW and SE triangles.
        east = torch.roll(C, shifts=-1, dims=-1)
        nw, sw = C[..., :-1, :], C[..., 1:, :]
        ne, se = east[..., :-1, :], east[..., 1:, :]
        # NW has its base on the northern edge, SE on the southern edge.
        upper = _midpoint_integral(nw, ne, sw, w_north, w_mid)
        lower = _midpoint_integral(se, sw, ne, w_south, w_mid)
        return (upper + lower).sum(dim=(-2, -1)).sqrt()

    def l2_error(self, C_predict, C_reference):
        """L2 norm of C_predict - C_reference."""
        predict = C_predict.to(dtype=torch.float64)
        reference = C_reference.to(dtype=torch.float64, device=predict.device)
        return self.l2_norm(predict - reference)


class H1Seminorm:
    """Global continuous H1 seminorm: sqrt(∫_{S^2_R} |grad_S C|^2 dA), measuring gradient sharpness."""

    def __init__(self, model: Model):
        self.model = model
        theta = model.grid.theta
        self.delta_theta = float(theta[0, 1] - theta[0, 0])
        phi = model.grid.phi[:, :1]
        north, south = phi[:-1], phi[1:]
        # NW: third vertex is south of A. SE: third vertex is north of B.
        self.gap_north = south - north
        self.gap_south = north - south
        self.alpha_north, self.beta_north = self._grad_weights(south, north)
        self.alpha_south, self.beta_south = self._grad_weights(north, south)

    def _grad_weights(self, vertex_lat, base_lat):
        """Edge-midpoint samples of (1/cos φ) and cos φ. No factor of R."""
        delta_phi = (vertex_lat - base_lat).abs()
        weight = self.delta_theta * delta_phi / 6
        cos_base = torch.cos(base_lat)
        cos_mid = torch.cos((vertex_lat + base_lat) / 2)
        # A base on the pole has cos φ = 0, same triangles the diffusion matrix skips.
        safe = cos_base.abs() > 1e-8
        cos_safe = torch.where(safe, cos_base, torch.ones_like(cos_base))
        alpha = weight * (1.0 / cos_safe + 2.0 / cos_mid)
        beta = weight * (cos_base + 2.0 * cos_mid)
        zero = torch.zeros_like(alpha)
        return torch.where(safe, alpha, zero), torch.where(safe, beta, zero)

    def h1_element(self, e_A, e_B, e_C, vertex_lat, base_lat):
        """∫_T |∇_S e|^2 dA. B is one longitude east of A."""
        e_A = torch.as_tensor(e_A, dtype=torch.float64)
        alpha, beta = self._grad_weights(vertex_lat, base_lat)
        gap = torch.as_tensor(
            vertex_lat - base_lat, dtype=torch.float64, device=e_A.device
        )
        alpha = alpha.to(device=e_A.device)
        beta = beta.to(device=e_A.device)
        return _gradient_integral(e_A, e_B, e_C, gap, self.delta_theta, alpha, beta)

    def h1_seminorm(self, C):
        """Global H1 seminorm of a nodal field."""
        C = C.to(dtype=torch.float64)
        device = C.device
        alpha_n = self.alpha_north.to(device=device)
        beta_n = self.beta_north.to(device=device)
        alpha_s = self.alpha_south.to(device=device)
        beta_s = self.beta_south.to(device=device)
        gap_n = self.gap_north.to(device=device)
        gap_s = self.gap_south.to(device=device)

        east = torch.roll(C, shifts=-1, dims=-1)
        nw, sw = C[..., :-1, :], C[..., 1:, :]
        ne, se = east[..., :-1, :], east[..., 1:, :]
        upper = _gradient_integral(nw, ne, sw, gap_n, self.delta_theta, alpha_n, beta_n)
        lower = _gradient_integral(sw, se, ne, gap_s, self.delta_theta, alpha_s, beta_s)
        return (upper + lower).sum(dim=(-2, -1)).sqrt()

    def h1_error(self, C_predict, C_reference):
        """H1 seminorm of C_predict - C_reference."""
        predict = C_predict.to(dtype=torch.float64)
        reference = C_reference.to(dtype=torch.float64, device=predict.device)
        return self.h1_seminorm(predict - reference)


class ml_errors:
    """Area-weighted RMSE, MAE, NMB, and R²."""

    def __init__(self, model: Model):
        # Normalized lumped node areas: sum(weight) == 1.0 over the entire globe.
        mass = model.mass.detach().to(dtype=torch.float64)
        self.weight = mass / mass.sum()

    def __call__(self, C_predict, C_reference):
        predict = C_predict.to(dtype=torch.float64)
        reference = C_reference.to(dtype=torch.float64, device=predict.device)
        w = self.weight.to(device=predict.device)

        error = predict - reference
        mse = (w * error.square()).sum()
        mean = (w * reference).sum()
        variance = (w * (reference - mean).square()).sum()

        return {
            "rmse": mse.sqrt(),
            "mae": (w * error.abs()).sum(),
            # Normalized Mean Bias (%) measures systematic over/under-prediction.
            "nmb": 100 * (w * error).sum() / mean,
            "r2": 1 - mse / variance,
        }
