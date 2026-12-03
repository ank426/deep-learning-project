# How far off the world models get when rolled forward k steps on validation episodes.
# Both are decoded to (theta, theta_dot) so they're comparable (r2 goes through a linear
# probe, which adds a bit of error on its own). "persistence" = predict nothing changes.
#   uv run python scripts/rollout_error.py   (< 1 min)

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from proj.data import load_transitions, split_episodes
from proj.envs import MAX_SPEED
from proj.probes import angle_error
from proj.representations import make_representation

HORIZONS = (1, 5, 10, 20)


def mean_deg(a, b):
    return float(np.degrees(angle_error(a, b).mean().item()))


@torch.no_grad()
def rollout_errors(name, states, actions, val):
    rep = make_representation(name)
    wm, dev = rep.wm, rep.device
    z = rep.dataset_z()[torch.from_numpy(val).to(dev)]
    a = torch.from_numpy(actions[val]).float().to(dev)
    true = torch.from_numpy(states[val]).float().to(dev)
    n_starts = a.shape[1] - max(HORIZONS) + 1

    out = {}
    zk = z[:, :n_starts]  # roll out from every start step at once
    for k in range(1, max(HORIZONS) + 1):
        zk = wm.dynamics(zk, a[:, k - 1 : k - 1 + n_starts])
        if k not in HORIZONS:
            continue
        target = true[:, k : k + n_starts]
        pred = rep.state(zk)
        persist = true[:, :n_starts]
        z_target = z[:, k : k + n_starts]
        out[k] = {
            "latent_l1": (zk - z_target).abs().mean().item(),
            "latent_l1_persistence": (z[:, :n_starts] - z_target).abs().mean().item(),
            "angle_deg": mean_deg(pred[..., 0], target[..., 0]),
            "angle_deg_persistence": mean_deg(persist[..., 0], target[..., 0]),
            "velocity": (pred[..., 1] - target[..., 1]).abs().mean().item(),
            "velocity_persistence": (persist[..., 1] - target[..., 1]).abs().mean().item(),
        }
    return out


def main():
    data = load_transitions()
    states, actions = data["states"], data["actions"]
    _, val = split_episodes(len(states))
    results = {name: rollout_errors(name, states, actions, val) for name in ("r1", "r2")}
    Path("results/rollout_error.json").write_text(json.dumps(results, indent=2))

    labels = {"r1": "R1 true state", "r2": "R2 V-JEPA 2"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    plots = [("angle_deg", "angle error (deg)"), ("velocity", "velocity error (rad/s)")]
    for ax, (key, ylabel) in zip(axes, plots, strict=True):
        for name, style in (("r1", "o-"), ("r2", "s-")):
            ax.plot(HORIZONS, [results[name][k][key] for k in HORIZONS], style, label=labels[name])
        baseline = [results["r1"][k][f"{key}_persistence"] for k in HORIZONS]
        ax.plot(HORIZONS, baseline, "k--", label="no change (baseline)")
        ax.set(xlabel="prediction steps", ylabel=ylabel, xticks=HORIZONS)
        if key == "velocity":
            ax.set_ylim(0, MAX_SPEED)
    axes[0].legend()
    fig.suptitle("Open-loop prediction error (validation episodes)")
    fig.tight_layout()
    fig.savefig("results/rollout_error.png", dpi=120)

    for name in results:
        print(name, {k: {m: round(v, 3) for m, v in d.items()} for k, d in results[name].items()})


if __name__ == "__main__":
    main()
