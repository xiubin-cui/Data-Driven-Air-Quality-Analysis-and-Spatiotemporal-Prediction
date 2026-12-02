"""Spherical finite-element PDE solver and hybrid forward-Euler model.

Discretizes the global PM2.5 advection-diffusion-reaction equation in weak form
over a 0.75-degree (241 x 480) triangulated sphere of radius R = 6.371e6 m,
coupling resolved ERA5 wind advection with neural sub-grid closures (encoder.py).
See docs/theory-cxb.md (Sections 1, 2, 4, 5) and docs/project-report.md (Section 2.1).
"""

import torch
import torch.nn as nn
import torch.functional as F
import xarray as xr
import math
import numpy as np
from encoder import SourceSink, Diffusivity

R_EARTH = 6.371e6  # Mean Earth radius in meters (m)
d_lat = 0.75       # Meridional grid spacing in degrees
d_lon = 0.75       # Zonal grid spacing in degrees
d_t = 10800        # 3-hourly time step in seconds (Δt = 3 h)


class EarthGrid(nn.Module):
    """Spherical 0.75-degree lat-lon mesh and triangulated surface geometry."""

    def __init__(self):
        super().__init__()
        self.nlat = 241  # +90° (North Pole) down to -90° (South Pole)
        self.nlon = 480  # 0° to 359.25° East (periodic at 360° == 0°)

        # Use float64 for spatial coordinates and metric factors to avoid spherical cancellation errors.
        lat = 90 - d_lat * torch.arange(self.nlat, dtype=torch.float64)
        lon = d_lon * torch.arange(self.nlon, dtype=torch.float64)

        lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")

        # Parametric spherical angles: latitude phi in [-pi/2, pi/2], longitude theta in [0, 2*pi).
        phi = torch.deg2rad(lat_grid)
        theta = torch.deg2rad(lon_grid)

        # 3D Cartesian embedding on S^2_R: x = R cos(phi) cos(theta), y = R cos(phi) sin(theta), z = R sin(phi).
        x = R_EARTH * torch.cos(phi) * torch.cos(theta)
        y = R_EARTH * torch.cos(phi) * torch.sin(theta)
        z = R_EARTH * torch.sin(phi)

        # Clamp exact pole coordinates so cos(±pi/2) floating-point noise doesn't shift poles off the z-axis.
        x[0, :] = x[-1, :] = 0.0
        y[0, :] = y[-1, :] = 0.0
        z[0, :] = R_EARTH
        z[-1, :] = -R_EARTH

        # register_buffer stores non-trainable tensors so .to(device) and state_dict() handle them automatically.
        self.register_buffer("x", x)
        self.register_buffer("y", y)
        self.register_buffer("z", z)

        self.register_buffer("lon_grid", lon_grid)
        self.register_buffer("phi", phi)
        self.register_buffer("theta", theta)

    def triangle_area(self, vertex_lat, base_lat):
        """Exact spherical surface area of a right parametric triangle.

        Integrates dA = R^2 cos(phi) dtheta dphi over a triangle whose zonal
        width tapers linearly from d_lon at base_lat to 0 at vertex_lat.
        See docs/theory-cxb.md (Section 4.1).
        """
        h = vertex_lat - base_lat
        dlon = math.radians(d_lon)
        return (
            R_EARTH**2
            * dlon
            * (torch.cos(base_lat) - torch.cos(vertex_lat) - h * torch.sin(base_lat))
            / h.abs()
        )

    def triangles(self):
        """Split each lat-lon cell into a north-based and south-based triangle."""
        # One latitude band at a time. Longitude stays in the tensor, so this
        # does not walk the globe cell by cell.
        nlon = self.nlon
        nband = self.nlat - 1
        j = torch.arange(nlon, device=self.x.device)
        # Periodic eastward wrap-around: column 479 connects back to column 0.
        je = (j + 1) % nlon
        point_1 = self.x.new_empty(nband * nlon * 2, 3)
        point_2 = self.x.new_empty(nband * nlon * 2, 3)
        point_3 = self.x.new_empty(nband * nlon * 2, 3)
        area = self.x.new_empty(nband * nlon * 2)
        for i in range(nband):
            sl = slice(i * nlon * 2, (i + 1) * nlon * 2)
            area_n = self.triangle_area(self.phi[i + 1, 0], self.phi[i, 0])
            area_s = self.triangle_area(self.phi[i, 0], self.phi[i + 1, 0])
            north_1 = torch.stack((self.x[i, j], self.y[i, j], self.z[i, j]), -1)
            north_2 = torch.stack(
                (self.x[i + 1, j], self.y[i + 1, j], self.z[i + 1, j]), -1
            )
            north_3 = torch.stack((self.x[i, je], self.y[i, je], self.z[i, je]), -1)
            south_2 = torch.stack(
                (self.x[i + 1, je], self.y[i + 1, je], self.z[i + 1, je]), -1
            )
            point_1[sl] = torch.stack((north_1, north_2), 1).reshape(nlon * 2, 3)
            point_2[sl] = torch.stack((north_2, south_2), 1).reshape(nlon * 2, 3)
            point_3[sl] = torch.stack((north_3, north_3), 1).reshape(nlon * 2, 3)
            area[sl] = torch.stack(
                (area_n.expand(nlon), area_s.expand(nlon)), 1
            ).reshape(nlon * 2)
        self.register_buffer("point_1", point_1)
        self.register_buffer("point_2", point_2)
        self.register_buffer("point_3", point_3)
        self.register_buffer("Area", area)
        return (self.point_1, self.point_2, self.point_3), self.Area


class weak_pde(nn.Module):
    """P1 finite-element basis functions and single-triangle weak-form operators."""

    def __init__(self):
        super().__init__()
        self.grid = EarthGrid()
        (self.point_1, self.point_2, self.point_3), self.Area = self.grid.triangles()

    def test_function(self, vertex_lat, base_lat):
        """Return P1 edge-midpoint values N (3x3) and constant parametric gradients grad (3x2)."""
        # this is N=2, p=3 weak-form test function
        gap = float(vertex_lat) - float(base_lat)  # Signed h_phi = -dphi (north) or +dphi (south)
        dtheta = math.radians(d_lon)
        q = int(gap > 0)  # Orientation indicator chi: 0 for north-based T1, 1 for south-based T2

        # Rows correspond to edge midpoints (BC, CA, AB); columns to basis functions (N_A, N_B, N_C).
        N = self.grid.phi.new_tensor(
            [
                [0.0, 0.5, 0.5],  # BC midpoint
                [0.5, 0.0, 0.5],  # CA midpoint
                [0.5, 0.5, 0.0],  # AB midpoint
            ],
            dtype=torch.float64,
        )

        # Constant parametric partial derivatives [dN_i/dtheta, dN_i/dphi] for i in {A, B, C}.
        # Note: columns sum to 0 because N_A + N_B + N_C == 1 everywhere.
        grad = N.new_tensor(
            [
                [-1 / dtheta, (q - 1) / gap],
                [1 / dtheta, -q / gap],
                [0.0, 1 / gap],
            ]
        )
        return N, grad

    def lumped_mass(self, vertex_lat, base_lat):
        """Row-sum lumped mass diagonal (M_A, M_B, M_C) in m^2 for one triangle."""
        # Lumped mass (M_A, M_B, M_C) on one right triangle, M_i = ∫ N_i dA.
        # A and B lie on base_lat, C on vertex_lat. Edge-midpoint quadrature.
        delta_theta = math.radians(d_lon)
        delta_phi = (vertex_lat - base_lat).abs()
        # Parametric 3-point quadrature weight w_T = |T_hat| / 3 = (dtheta * dphi) / 6.
        weight = delta_theta * delta_phi / 6
        mid = (vertex_lat + base_lat) / 2
        cos_mid = torch.cos(mid)
        cos_base = torch.cos(base_lat)
        factor = weight * R_EARTH**2  # Spherical-area quadrature weight W_T = R^2 * w_T
        mass_ab = factor * 0.5 * (cos_mid + cos_base)
        mass_c = factor * cos_mid
        return torch.stack((mass_ab, mass_ab, mass_c))

    def advection_matrix(self, vertex_lat, base_lat, u, v):
        """Single-triangle 3x3 advection matrix A_ij = ∫ N_i (u · grad_S N_j) dA."""
        vertex_lat = torch.as_tensor(
            vertex_lat, dtype=torch.float64, device=self.device
        )
        base_lat = torch.as_tensor(base_lat, dtype=torch.float64, device=self.device)
        u = torch.as_tensor(u, dtype=torch.float64, device=self.device)
        v = torch.as_tensor(v, dtype=torch.float64, device=self.device)

        delta_theta = math.radians(d_lon)
        weight = delta_theta * (vertex_lat - base_lat).abs() / 6

        cos_mid = torch.cos((vertex_lat + base_lat) / 2)
        cos_base = torch.cos(base_lat)
        cos_edge = torch.stack((cos_mid, cos_mid, cos_base))

        value, grad = self.test_function(vertex_lat, base_lat)
        g_theta = grad[:, 0]
        g_phi = grad[:, 1]

        # Interpolate nodal wind onto edge midpoints (BC, CA, AB) by pairwise averaging.
        u_A, u_B, u_C = u.unbind(dim=-1)
        v_A, v_B, v_C = v.unbind(dim=-1)
        u_mid = torch.stack((u_B + u_C, u_C + u_A, u_A + u_B), dim=-1) / 2
        v_mid = torch.stack((v_B + v_C, v_C + v_A, v_A + v_B), dim=-1) / 2

        # R cancels one 1/R from grad_S; cos_phi cancels in the zonal term u * dN/dtheta.
        speed = R_EARTH * (
            u_mid.unsqueeze(-1) * g_theta + (v_mid * cos_edge).unsqueeze(-1) * g_phi
        )
        speed_BC, speed_CA, speed_AB = speed.unbind(dim=-2)

        # N_i equals 0.5 on the two edges touching vertex i and 0 on the opposite edge.
        row_A = weight * (speed_CA + speed_AB) / 2
        row_B = weight * (speed_BC + speed_AB) / 2
        row_C = weight * (speed_BC + speed_CA) / 2

        return torch.stack((row_A, row_B, row_C), dim=-2)

    def diffusion_matrix(self, vertex_lat, base_lat, K):
        """Single-triangle 3x3 symmetric diffusion matrix D = alpha g_theta g_theta^T + beta g_phi g_phi^T."""
        value, grad = self.test_function(vertex_lat, base_lat)

        vertex_lat = torch.as_tensor(vertex_lat, dtype=grad.dtype, device=grad.device)
        base_lat = torch.as_tensor(base_lat, dtype=grad.dtype, device=grad.device)
        K = torch.as_tensor(K, dtype=grad.dtype, device=grad.device)
        K_A, K_B, K_C = K.unbind(dim=-1)

        K_AB = (K_A + K_B) / 2
        K_BC = (K_B + K_C) / 2
        K_CA = (K_C + K_A) / 2

        cos_base = torch.cos(base_lat)
        cos_mid = torch.cos((vertex_lat + base_lat) / 2)
        weight = math.radians(d_lon) * abs(vertex_lat - base_lat) / 6

        # Integrated directional stiffness weights: R^2 cancels between dA and (grad_S)^2.
        # 1/cos(phi) amplifies zonal diffusion as meridians converge near the poles.
        alpha = weight * (K_AB / cos_base + (K_BC + K_CA) / cos_mid)
        beta = weight * (K_AB * cos_base + (K_BC + K_CA) * cos_mid)

        g_theta = grad[:, 0]
        g_phi = grad[:, 1]

        Diffusion = alpha * g_theta.unsqueeze(-1) * g_theta.unsqueeze(
            -2
        ) + beta * g_phi.unsqueeze(-1) * g_phi.unsqueeze(-2)
        return Diffusion


class assemble(nn.Module):
    """Matrix-free global FEM assembly, frame-level device transfer, and Euler step."""

    def __init__(self, pm2p5, u, v, wind, blh, t2m, d2m, ssrd, lsm, SUPG=False):
        super().__init__()
        # Store multi-month forcing tensors as plain attributes (in CPU RAM) rather than
        # buffers so model.to(cuda) does not try to copy the entire multi-month dataset to VRAM.
        self.pm2p5 = pm2p5
        self.u = u
        self.v = v
        self.wind = wind
        self.blh = blh
        self.t2m = t2m
        self.d2m = d2m
        self.ssrd = ssrd
        self.lsm = lsm
        self.grid = EarthGrid()
        self.diffusivity = Diffusivity()
        self.source = SourceSink()
        self.weak_pde = weak_pde()
        self.SUPG = SUPG
        if SUPG:
            from SUPG import SUPG as SUPGLayer

            self.supg = SUPGLayer(self)
        # Mass depends only on the grid, so build it once.
        self.register_buffer("mass", self._build_mass())

    def _frame(self, value, t):
        """Extract 2D frame t and move it to the model's device (non-blocking)."""
        if not torch.is_tensor(value):
            if hasattr(value, "values") and not callable(getattr(value, "values")):
                value = value.values
            value = torch.as_tensor(value)
        if value.ndim >= 3:
            value = value[t]
        # The full series stays in system RAM. One frame follows the network.
        device = self.mass.device
        if value.device != device:
            value = value.to(device, non_blocking=True)
        return value

    def _build_mass(self):
        """Assemble the global lumped mass vector (241, 480) in m^2.

        Omits the two degenerate polar-base triangle strips (i=0 for north-based,
        i=nlat-2 for south-based) whose bases collapse to a point at ±90°;
        polar nodes still receive positive mass from adjacent triangle apexes C.
        """
        nlat, nlon = self.grid.nlat, self.grid.nlon
        phi = self.grid.phi[:, 0]
        m = torch.zeros(nlat, nlon, dtype=phi.dtype, device=phi.device)

        for i in range(nlat - 1):
            # North-based triangle T1: base (A, B) on row i, apex C on row i+1.
            if i > 0:
                m_A, m_B, m_C = self.weak_pde.lumped_mass(phi[i + 1], phi[i])
                m[i, :] = m[i, :] + m_A + m_B
                m[i + 1, :] = m[i + 1, :] + m_C
            # South-based triangle T2: base (A, B) on row i+1, apex C on row i.
            if i < nlat - 2:
                m_A, m_B, m_C = self.weak_pde.lumped_mass(phi[i], phi[i + 1])
                m[i + 1, :] = m[i + 1, :] + m_A + m_B
                m[i, :] = m[i, :] + m_C
        return m

    def mass_vector(self):
        return self.mass

    def residual_vector(self, C, u, v, K, h=d_t):
        """Compute matrix-free spatial transport residual r(C) = -(A + D [+ SUPG]) C.

        Evaluates all 239 active latitude bands x 480 longitudes in two batched
        tensor passes (north-based and south-based triangles) in float64, then
        scatters element contributions back to the (241, 480) nodal grid.
        """
        # Latitude spacing is uniform, so each orientation has one gradient.
        # All longitudes and latitude bands are one batched matmul.
        pde = self.weak_pde
        phi = pde.grid.phi[:, 0]
        nlat = C.shape[0]
        _, grad_north = pde.test_function(phi[2], phi[1])
        _, grad_south = pde.test_function(phi[0], phi[1])

        def nodes(row_a, row_c):
            # A and B lie on row_a; B is one longitude east. C is on row_c.
            # roll(..., -1, -1) shifts column j+1 into position j with periodic wrap-around.
            return torch.stack((row_a, torch.roll(row_a, -1, -1), row_c), -1)

        def local(vertex, base, grad, uu, vv, kk, cc):
            # uu, vv, kk, cc: (band, longitude, 3 vertices)
            weight = math.radians(d_lon) * abs(float(vertex[0]) - float(base[0])) / 6
            uu, vv, kk, cc = (x.to(torch.float64) for x in (uu, vv, kk, cc))
            cos_mid = torch.cos((vertex + base) / 2)
            cos_base = torch.cos(base)
            cos_edge = torch.stack((cos_mid, cos_mid, cos_base), -1).unsqueeze(1)
            g_theta, g_phi = grad[:, 0], grad[:, 1]

            uA, uB, uC = uu.unbind(-1)
            vA, vB, vC = vv.unbind(-1)
            u_mid = torch.stack((uB + uC, uC + uA, uA + uB), -1) / 2
            v_mid = torch.stack((vB + vC, vC + vA, vA + vB), -1) / 2
            speed = R_EARTH * (
                u_mid.unsqueeze(-1) * g_theta + (v_mid * cos_edge).unsqueeze(-1) * g_phi
            )
            sBC, sCA, sAB = speed.unbind(-2)
            # Batched 3x3 element advection matrices: shape (239, 480, 3, 3)
            adv = torch.stack(
                (
                    weight * (sCA + sAB) / 2,
                    weight * (sBC + sAB) / 2,
                    weight * (sBC + sCA) / 2,
                ),
                -2,
            )

            kA, kB, kC = kk.unbind(-1)
            kAB, kBC, kCA = (kA + kB) / 2, (kB + kC) / 2, (kC + kA) / 2
            alpha = weight * (kAB / cos_base[:, None] + (kBC + kCA) / cos_mid[:, None])
            beta = weight * (kAB * cos_base[:, None] + (kBC + kCA) * cos_mid[:, None])
            # Batched 3x3 element diffusion matrices: shape (239, 480, 3, 3)
            diff = (
                alpha[:, :, None, None]
                * g_theta[None, None, :, None]
                * g_theta[None, None, None, :]
                + beta[:, :, None, None]
                * g_phi[None, None, :, None]
                * g_phi[None, None, None, :]
            )
            op = adv + diff
            if self.SUPG:
                # All latitude bands in one call, like adv and diff above.
                op = op + self.supg.SUPG_matrix(uu, vv, kk, vertex, base, h)
            # Negative sign moves (A + D) C to the RHS: r = -(A + D) C.
            return (-op @ cc.unsqueeze(-1)).squeeze(-1)

        def place(acc, start, values):
            # Scatter-add band rows `start .. start + values.shape[0] - 1` into global accumulator.
            index = torch.arange(start, start + values.shape[0], device=acc.device)
            return torch.index_add(acc, 0, index, values)

        # North-based triangles (bands 1..239): base (A,B) on row i, apex C on row i+1.
        north = local(
            phi[2:nlat],
            phi[1 : nlat - 1],
            grad_north,
            nodes(u[1 : nlat - 1], u[2:nlat]),
            nodes(v[1 : nlat - 1], v[2:nlat]),
            nodes(K[1 : nlat - 1], K[2:nlat]),
            nodes(C[1 : nlat - 1], C[2:nlat]),
        )
        # South triangle: A,B on the southern row, C one longitude east on the northern row.
        south = local(
            phi[0 : nlat - 2],
            phi[1 : nlat - 1],
            grad_south,
            nodes(u[1 : nlat - 1], torch.roll(u[0 : nlat - 2], -1, -1)),
            nodes(v[1 : nlat - 1], torch.roll(v[0 : nlat - 2], -1, -1)),
            nodes(K[1 : nlat - 1], torch.roll(K[0 : nlat - 2], -1, -1)),
            nodes(C[1 : nlat - 1], torch.roll(C[0 : nlat - 2], -1, -1)),
        )
        acc = torch.zeros(nlat, C.shape[1], dtype=torch.float64, device=C.device)
        # Vertex B (and south C) was shifted from j+1 during gather, so roll(+1) returns it to column j+1.
        acc = place(acc, 1, north[:, :, 0] + torch.roll(north[:, :, 1], 1, -1))
        acc = place(acc, 2, north[:, :, 2])
        acc = place(acc, 1, south[:, :, 0] + torch.roll(south[:, :, 1], 1, -1))
        acc = place(acc, 0, torch.roll(south[:, :, 2], 1, -1))
        return acc.to(dtype=C.dtype)

    def forward_step(self, h, t=0):
        """Compute one explicit forward-Euler increment dt * (S + M^-1 * r) from frame t."""
        pm2p5 = self._frame(self.pm2p5, t)
        u = self._frame(self.u, t)
        v = self._frame(self.v, t)
        wind = self._frame(self.wind, t)
        blh = self._frame(self.blh, t)
        t2m = self._frame(self.t2m, t)
        d2m = self._frame(self.d2m, t)
        ssrd = self._frame(self.ssrd, t)
        lsm = self._frame(self.lsm, t)
        K = self.diffusivity(blh, t2m, d2m, ssrd, wind, lsm)
        S = self.source(pm2p5, blh, t2m, d2m, ssrd, wind, lsm)
        return h * (S + self.residual_vector(pm2p5, u, v, K, h) / self.mass_vector())


class Model(assemble):
    """Top-level hybrid physics-ML model exposing single-step C_predict."""

    def C_predict(self, h, t=0):
        """Advance observed PM2.5 at frame t by h seconds, clamping negatives to 0."""
        return (self._frame(self.pm2p5, t) + self.forward_step(h, t)).clamp_min(0)
