# Distance to the goal (upright, at rest) over a grid of (theta, theta_dot), in different spaces.
# Also a profile at rest from hanging to upright: if the distance goes up as the pendulum
# leaves hanging, then hanging is a trap for goal-distance planning.
#   uv run python scripts/landscape.py   (~1 min)

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from proj.envs import MAX_SPEED, UPRIGHT_STATE, clips_at
from proj.goals import make_goal_metric
from proj.representations import make_representation

N_GRID = 64
BATCH = 64
SPACES = {
    "vjepa_mean": "V-JEPA 2 (mean-pooled)",
    "vjepa_mean_std": "V-JEPA 2 (mean-pooled, standardized dims)",
    "vjepa_mean_cos": "V-JEPA 2 (mean-pooled, cosine distance)",
    "vjepa_mean_white": "V-JEPA 2 (mean-pooled, PCA-whitened)",
    "vjepa_grid": "V-JEPA 2 (4×4 grid)",
    "vjepa_learned": "V-JEPA 2 + learned goal distance",
    "cnn_latent": "scratch CNN latent (R3, trained with reward)",
    "pixels": "raw pixels (current frame)",
    "trig": "true state: (cos θ, sin θ, θ̇/8)",
    "angle": "true state: (θ/π, θ̇/8)",
}
HEATMAPS = ("vjepa_mean", "vjepa_learned", "cnn_latent", "pixels", "trig", "angle")
# spaces that use the planner's own goal metrics: space -> (representation, metric)
PLANNER_METRICS = {
    "vjepa_mean": ("r2", "vjepa"),
    "vjepa_mean_white": ("r2", "vjepa_white"),
    "vjepa_learned": ("r2", "learned"),
    "cnn_latent": ("r3", "latent"),
    "trig": ("r1", "trig"),
    "angle": ("r1", "angle"),
}


class Landscape:
    def __init__(self):
        self.reps = {name: make_representation(name) for name in ("r1", "r2", "r3")}
        self.metrics = {
            space: make_goal_metric(self.reps[rep], metric)
            for space, (rep, metric) in PLANNER_METRICS.items()
        }
        goal_clip = clips_at([UPRIGHT_STATE])
        self.goal_features = self.reps["r2"].encoder.encode(goal_clip)
        self.goal_z2 = self.reps["r2"].goal_z()
        self.goal_frame = torch.from_numpy(goal_clip[0, 1]).float()

    @torch.no_grad()
    def distances(self, states):
        out = {k: [] for k in SPACES}
        r1, r2, r3 = self.reps["r1"], self.reps["r2"], self.reps["r3"]
        for j in range(0, len(states), BATCH):
            batch = states[j : j + BATCH]
            clips = clips_at(batch)  # render in batches, all of them at once is too much memory
            f = r2.encoder.encode(clips)
            z = {
                "r1": r1.embed_states(batch),
                "r2": r2.wm.normalize(f["mean"]),
                "r3": r3.encode(clips),
            }

            for space, (rep, _) in PLANNER_METRICS.items():
                out[space].append(self.metrics[space](z[rep][:, None])[:, 0])
            out["vjepa_mean_std"].append((z["r2"] - self.goal_z2).abs().sum(-1))
            cos = torch.nn.functional.cosine_similarity(f["mean"], self.goal_features["mean"])
            out["vjepa_mean_cos"].append(1 - cos)
            out["vjepa_grid"].append((f["grid"] - self.goal_features["grid"]).abs().sum((-1, -2)))
            frames = torch.from_numpy(clips[:, 1]).float()
            out["pixels"].append((frames - self.goal_frame).abs().mean((1, 2, 3)))
        return {k: torch.cat([x.cpu() for x in v]).numpy() for k, v in out.items()}


def plot_heatmaps(heat, path):
    fig, axes = plt.subplots(1, len(HEATMAPS), figsize=(4.4 * len(HEATMAPS), 4.2))
    for ax, space in zip(axes, HEATMAPS, strict=True):
        im = ax.imshow(
            heat[space] / heat[space].max(),
            origin="lower",
            aspect="auto",
            extent=[-np.pi, np.pi, -MAX_SPEED, MAX_SPEED],
            cmap="viridis",
        )
        ax.plot(0, 0, "r*", ms=12, label="goal")
        ax.plot([-np.pi, np.pi], [0, 0], "wo", ms=6, label="hanging")
        ax.set(xlabel="θ (rad, 0 = upright)")
        ax.set_title(textwrap.fill(SPACES[space], 26), fontsize=10)
    axes[0].set_ylabel("θ̇ (rad/s)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.colorbar(im, ax=axes, label="distance to goal (normalized)")
    fig.savefig(path, dpi=120, bbox_inches="tight")


def plot_profile(deg, prof, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for space, label in SPACES.items():
        ax.plot(deg, prof[space] / prof[space][0], label=label)
    ax.axhline(1, color="gray", lw=0.8, ls="--")
    ax.set_yscale("log")  # cosine goes up ~19x, hard to see the rest on a linear scale
    ax.set(
        xlabel="θ (deg from upright), pendulum at rest",
        ylabel="distance / distance at hanging (log)",
        ylim=(0.05, 40),
        title="Goal distance along the way up (above 1 = trap)",
    )
    ax.invert_xaxis()
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=120, bbox_inches="tight")


def main():
    landscape = Landscape()

    thetas = np.linspace(-np.pi, np.pi, N_GRID)
    thdots = np.linspace(-MAX_SPEED, MAX_SPEED, N_GRID)
    th_g, thd_g = np.meshgrid(thetas, thdots)
    grid_dist = landscape.distances(np.stack([th_g.ravel(), thd_g.ravel()], -1))
    heat = {k: v.reshape(N_GRID, N_GRID) for k, v in grid_dist.items()}
    plot_heatmaps(heat, "results/landscape.png")

    prof_th = np.linspace(np.pi, 0, 91)
    prof = landscape.distances(np.stack([prof_th, np.zeros_like(prof_th)], -1))
    deg = np.degrees(prof_th)
    plot_profile(deg, prof, "results/landscape_profile.png")

    # trap depth = how high the distance gets above its value at hanging
    summary = {}
    for space in SPACES:
        p = prof[space]
        summary[space] = {
            "max_rise_over_hanging": float(p.max() / p[0]),
            "argmax_deg": float(deg[np.argmax(p)]),
            "monotone_decreasing": bool(np.all(np.diff(p) <= 1e-6 * p[0])),
        }
    Path("results/landscape.json").write_text(json.dumps(summary, indent=2))
    np.savez(
        "results/landscape.npz",
        thetas=thetas,
        thdots=thdots,
        profile_theta=prof_th,
        **{f"heat_{k}": v for k, v in heat.items()},
        **{f"profile_{k}": v for k, v in prof.items()},
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
