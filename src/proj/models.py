# World model pieces. They all work on a state vector z, which is either the true state
# (r1) or normalized V-JEPA features (r2).

from pathlib import Path

import torch
from torch import nn


def mlp(in_dim, out_dim, hidden, layers):
    mods, d = [], in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class Dynamics(nn.Module):
    # predicts the change: z' = z + f(z, a)
    def __init__(self, z_dim, a_dim=1, hidden=512, layers=3):
        super().__init__()
        self.net = mlp(z_dim + a_dim, z_dim, hidden, layers)

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


class RewardHead(nn.Module):
    def __init__(self, z_dim, a_dim=1, hidden=256, layers=2):
        super().__init__()
        self.net = mlp(z_dim + a_dim, 1, hidden, layers)

    def forward(self, z, a):
        return self.net(torch.cat([z, a], -1)).squeeze(-1)


class ValueHead(nn.Module):
    # returns are in the hundreds, so scale the output up instead of making the net do it
    def __init__(self, z_dim, hidden=256, layers=2, scale=100.0):
        super().__init__()
        self.net = mlp(z_dim, 1, hidden, layers)
        self.scale = scale

    def forward(self, z):
        return self.scale * self.net(z).squeeze(-1)


class WorldModel(nn.Module):
    def __init__(self, z_dim, z_mean, z_std, hidden):
        super().__init__()
        self.dynamics = Dynamics(z_dim, hidden=hidden)
        self.reward = RewardHead(z_dim)
        self.value = ValueHead(z_dim)
        # normalization stats are saved with the model
        self.register_buffer("z_mean", z_mean.float())
        self.register_buffer("z_std", z_std.float())

    def normalize(self, z_raw):
        return (z_raw - self.z_mean) / self.z_std

    def denormalize(self, z):
        return z * self.z_std + self.z_mean

    def step(self, z, a):
        return self.dynamics(z, a), self.reward(z, a)


# checkpoints are one file: {"meta": dict, <name>: state_dict, ...}


def save_checkpoint(path, meta, **modules):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, **{k: m.state_dict() for k, m in modules.items()}}, path)


def load_checkpoint(path, device):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found, need to train it first")
    return torch.load(path, map_location=device)


def restore(module, state_dict, device):
    module.load_state_dict(state_dict)
    return module.to(device).eval().requires_grad_(False)


def world_model_from(ckpt, device):
    z_dim = ckpt["meta"]["z_dim"]
    wm = WorldModel(z_dim, torch.zeros(z_dim), torch.ones(z_dim), ckpt["meta"]["hidden"])
    return restore(wm, ckpt["state_dict"], device)
