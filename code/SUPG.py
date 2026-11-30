import torch
import torch.nn as nn
from model import R_EARTH


class SUPG(nn.Module):
    def __init__(self, model):
        super(SUPG, self).__init__()
        # Keep the parent as a plain reference. Registering it would loop .to().
        object.__setattr__(self, "model", model)
        grid = model.weak_pde.grid
        self.d_theta = float(grid.theta[0, 1] - grid.theta[0, 0])
        self.delta_phi = float((grid.phi[0, 0] - grid.phi[1, 0]).abs())
        self.arc = self.d_theta * R_EARTH
        self.metric = R_EARTH**2 * self.d_theta * self.delta_phi / 6
        _, grad_north = model.weak_pde.test_function(grid.phi[0, 0], grid.phi[1, 0])
        _, grad_south = model.weak_pde.test_function(grid.phi[1, 0], grid.phi[0, 0])
        self.register_buffer("grad_north", grad_north)
        self.register_buffer("grad_south", grad_south)

    def _cos_edge(self, vertex_lat, base_lat):
        # cos φ at edge midpoints AB, BC, CA: (..., 3).
        cos_mid = torch.cos((vertex_lat + base_lat) / 2)
        cos_base = torch.cos(base_lat)
        return torch.stack((cos_base, cos_mid, cos_mid), -1)

    def tau(self, u, v, K, vertex_lat, base_lat, d_t):
        phi_h = (2 * base_lat + vertex_lat) / 3
        h_T = (self.arc * torch.cos(phi_h)).unsqueeze(-1)
        u_mean = u.mean(dim=-1)
        v_mean = v.mean(dim=-1)
        K_mean = K.mean(dim=-1)
        speed_sq = u_mean.square() + v_mean.square()
        return (
            4 / d_t**2 + 4 * speed_sq / h_T.square() + 16 * K_mean.square() / h_T.pow(4)
        ).pow(-0.5)

    def gradient_matrix(self, u, v, vertex_lat, base_lat):
        # q at edge midpoints AB, BC, CA. Last axis is basis A, B, C.
        north = (vertex_lat > base_lat)[..., None, None]
        grad = torch.where(north, self.grad_north, self.grad_south)
        g_theta = grad[..., None, None, :, 0]
        g_phi = grad[..., None, None, :, 1]
        u_A, u_B, u_C = u.unbind(-1)
        v_A, v_B, v_C = v.unbind(-1)
        u_edge = torch.stack((u_A + u_B, u_B + u_C, u_C + u_A), -1) / 2
        v_edge = torch.stack((v_A + v_B, v_B + v_C, v_C + v_A), -1) / 2
        cos_edge = self._cos_edge(vertex_lat, base_lat)[..., None, :, None]
        return (
            u_edge.unsqueeze(-1) * g_theta / (R_EARTH * cos_edge)
            + v_edge.unsqueeze(-1) * g_phi / R_EARTH
        )

    def SUPG_matrix(self, u, v, K, vertex_lat, base_lat, d_t):
        q = self.gradient_matrix(u, v, vertex_lat, base_lat)
        cos_edge = self._cos_edge(vertex_lat, base_lat)[..., None, :, None, None]
        quad = (cos_edge * q.unsqueeze(-1) * q.unsqueeze(-2)).sum(-3)
        scale = self.tau(u, v, K, vertex_lat, base_lat, d_t) * self.metric
        return scale.unsqueeze(-1).unsqueeze(-1) * quad
