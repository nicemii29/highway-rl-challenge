"""Q network for merge-v0.

Dueling residual Q network with merge-specific input features.
Extracted from merge-v0.ipynb (Step 2) without changing its behaviour.
"""

import math

import torch
import torch.nn as nn


class DiscreteQ(nn.Module):
    """Dueling residual Q network with merge-specific features."""

    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth):
        super().__init__()
        dim = self.features(torch.zeros(1, obs_dim)).shape[1]
        layers = []
        for _ in range(hidden_depth):
            layers += [nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()]
            dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.value = nn.Linear(hidden_dim, 1)
        self.advantage = nn.Linear(hidden_dim, action_dim)

    @staticmethod
    def features(obs):
        f = obs[:, :25].reshape(-1, 5, 5)
        x, y, vx, vy, heading = f.unbind(dim=2)
        ego_x, merge_x = x[:, :1], x[:, 4:5]
        remain = 370.0 - ego_x                 # distance left to the end line
        rel = x[:, 1:] - ego_x                 # relative distance to other vehicles
        phase = 2 * math.pi * remain / 20.0

        # Next lane-change decision time of the other vehicles (16-frame period), and their
        # predicted positions at the first decision after crossing a road boundary (230 m, 310 m).
        period, speed = 16 / 15, vx[:, 1:].clamp(min=1.0)
        t_next = (torch.floor((1.0 - obs[:, 31:35]) * 15 + 1e-3).clamp(min=-1) + 1) / 15
        timing = [torch.sin(2 * math.pi * t_next / period), torch.cos(2 * math.pi * t_next / period), t_next]
        for boundary in (230.0, 310.0):
            t_cross = ((boundary - x[:, 1:]) / speed).clamp(min=0.0)
            t_check = t_next + period * torch.ceil((t_cross - t_next) / period).clamp(min=0.0)
            ego_gap = ego_x + vx[:, :1] * t_check - (boundary - 5.0)    # > 0: the other vehicle sees the ego vehicle
            other = x[:, 1:] + speed * t_check - boundary
            timing += [torch.tanh(ego_gap / 4), torch.tanh(ego_gap / 20), torch.tanh(other / 5), torch.tanh(t_check / 2)]
        return torch.cat([
            ego_x / 185 - 1, remain / 160 - 1,
            torch.tanh((remain - 30) / 15), torch.tanh((remain - 10) / 10),
            torch.sin(phase), torch.cos(phase),
            (y - 4) / 4, (vx - 22) / 4, vy / 2, heading * 8,
            rel / 50, torch.tanh(rel / 8), torch.tanh((rel - 15) / 10), torch.tanh((rel + 15) / 10),
            (merge_x - 230) / 40, torch.tanh((merge_x - 230) / 10), torch.tanh((merge_x - 310) / 10),
            torch.tanh((ego_x - 230) / 20), torch.tanh((ego_x - 310) / 20),
            (x[:, 1:4] - merge_x) / 30,
            obs[:, 25:30], obs[:, 30:31] / 8 - 1, *timing,
        ], dim=1)

    def forward(self, obs):
        z = self.trunk(self.features(obs))
        adv = self.advantage(z)
        base = 0.889 * (370.0 - obs[:, :1]) / 20.0
        return base + self.value(z) + adv - adv.mean(dim=1, keepdim=True)
