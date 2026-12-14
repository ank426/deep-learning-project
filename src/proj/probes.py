# Closed-form ridge regression probes.
# The features stay on the cpu (grid features are fp16 and huge), and X^T X is built up
# in chunks on the gpu.

from dataclasses import dataclass

import numpy as np
import torch

from proj.device import DEVICE

CHUNK = 4096
STATE_TARGETS = ("cos θ", "sin θ", "θ̇")


@dataclass
class RidgeProbe:
    x_mean: torch.Tensor
    x_std: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor

    @torch.no_grad()
    def __call__(self, x):
        dev = self.weight.device
        out = [
            ((c.to(dev).float() - self.x_mean) / self.x_std) @ self.weight + self.bias
            for c in x.split(CHUNK)
        ]
        return torch.cat(out)


@torch.no_grad()
def normal_equations(x, y, device):
    x_mean = sum(c.to(device).float().sum(0) for c in x.split(CHUNK)) / len(x)
    x_var = sum(((c.to(device).float() - x_mean) ** 2).sum(0) for c in x.split(CHUNK))
    x_std = (x_var / (len(x) - 1)).sqrt().clamp_min(1e-6)
    y = y.to(device)
    y_mean = y.mean(0)

    d = x.shape[1]
    xtx = torch.zeros(d, d, device=device)
    xty = torch.zeros(d, y.shape[1], device=device)
    for c, yc in zip(x.split(CHUNK), y.split(CHUNK), strict=True):
        xs = (c.to(device).float() - x_mean) / x_std
        xtx += xs.T @ xs
        xty += xs.T @ (yc - y_mean)
    return x_mean, x_std, y_mean, xtx, xty


def r2_score(pred, y):
    y = y.to(pred.device)
    ss_res = ((y - pred) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ss_res / ss_tot


@torch.no_grad()
def fit_ridge_cv(x_train, y_train, x_val, y_val, alphas=(1e-1, 1e1, 1e3, 1e4), device=DEVICE):
    # try a few alphas and keep the one with the best mean val R^2
    x_mean, x_std, y_mean, xtx, xty = normal_equations(x_train, y_train, device)
    eye = torch.eye(xtx.shape[0], device=device)
    best = None
    for alpha in alphas:
        probe = RidgeProbe(x_mean, x_std, torch.linalg.solve(xtx + alpha * eye, xty), y_mean)
        r2 = r2_score(probe(x_val), y_val)
        if best is None or r2.mean() > best[2].mean():
            best = (probe, alpha, r2)
    return best  # (probe, alpha, val r2)


def state_targets(states):
    # predict (cos, sin, theta_dot) instead of theta so there's no wrap-around
    th, thdot = states[..., 0], states[..., 1]
    return np.stack([np.cos(th), np.sin(th), thdot], -1)


def targets_to_state(pred):
    return torch.stack([torch.atan2(pred[..., 1], pred[..., 0]), pred[..., 2]], -1)


def angle_error(a, b):
    return (torch.remainder(a - b + np.pi, 2 * np.pi) - np.pi).abs()


def fit_state_probe(z_raw, states, device=DEVICE):
    # probe from features (E, T+1, D) to the true state. uses labels, so only for analysis
    from proj.data import split_episodes

    train, val = split_episodes(len(states))
    x = torch.from_numpy(np.ascontiguousarray(z_raw))
    y = torch.tensor(state_targets(states), dtype=torch.float32)
    probe, *_ = fit_ridge_cv(
        x[train].flatten(0, 1),
        y[train].flatten(0, 1),
        x[val].flatten(0, 1),
        y[val].flatten(0, 1),
        device=device,
    )
    return probe
