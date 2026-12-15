# Trap check for MountainCar: does the distance to the goal picture go up on the way to
# the flag? The path that works first backs up the left hill, so a planner that scores
# by this distance would have to make its score worse before it gets better.
#
# Distances to the goal (car parked at the flag), along the rocking controller's path
# from the valley and along a sweep of positions at rest:
#   vjepa    L1 on the raw V-JEPA mean features (what V-JEPA 2-AC uses)
#   pixels   mean abs pixel difference
#   state    L1 on the true (position, velocity), both scaled to [-1, 1]
#   learned  the learned goal distance on r2, if it's been trained
# Trap depth = biggest distance before reaching the flag / distance at the start.
#
#   uv run python scripts/landscape_mountaincar.py   (~1-2 min)

import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from proj import mountaincar as mc
from proj.tasks import get_task
from proj.vjepa import VJEPAEncoder

BATCH = 32
N_SWEEP = 91


def rocking_path(steps=mc.EPISODE_STEPS):
    env = mc.make_env(seed=0)
    mc.set_state(env, *mc.VALLEY_STATE)
    states = [mc.get_state(env)]
    while not mc.at_goal(states[-1][0]) and len(states) <= steps:
        mc.env_step(env, mc.rock_action(*states[-1]))
        states.append(mc.get_state(env))
    env.close()
    return np.array(states)


def load_learned():
    # only if train_distance.py --env mountaincar has been run
    from proj.goals import make_goal_metric
    from proj.representations import make_representation

    try:
        rep = make_representation("r2", env="mountaincar")
        return rep, make_goal_metric(rep, "learned")
    except FileNotFoundError:
        return None


class Distances:
    def __init__(self):
        self.task = get_task("mountaincar")
        self.encoder = VJEPAEncoder()
        goal_clip = mc.clips_at([mc.GOAL_STATE])
        self.goal_vjepa = self.encoder.encode(goal_clip)["mean"]
        self.goal_frame = torch.from_numpy(goal_clip[0, 1]).float()
        self.goal_state = mc.state_features(torch.tensor(mc.GOAL_STATE))
        self.learned = load_learned()

    @torch.no_grad()
    def __call__(self, states):
        out = {"vjepa": [], "pixels": [], "state": []}
        if self.learned:
            out["learned"] = []
        for j in range(0, len(states), BATCH):
            batch = states[j : j + BATCH]
            clips = mc.clips_at(batch)
            f = self.encoder.encode(clips)["mean"]
            out["vjepa"].append((f - self.goal_vjepa).abs().sum(-1).cpu())
            frames = torch.from_numpy(clips[:, 1]).float()
            out["pixels"].append((frames - self.goal_frame).abs().mean((1, 2, 3)))
            s = mc.state_features(torch.from_numpy(batch).float())
            out["state"].append((s - self.goal_state).abs().sum(-1))
            if self.learned:
                rep, metric = self.learned
                z = rep.wm.normalize(f.to(rep.device))
                out["learned"].append(metric(z[:, None])[:, 0].cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}


def main():
    dist = Distances()
    path = rocking_path()
    positions = np.linspace(mc.MIN_POSITION, mc.GOAL_POSITION, N_SWEEP)
    sweep = np.stack([positions, np.zeros(N_SWEEP)], -1)
    on_path, at_rest = dist(path), dist(sweep)

    summary = {
        "path_steps": len(path) - 1,
        "path_min_position": float(path[:, 0].min()),
        "trap_depth": {k: float(v[:-1].max() / v[0]) for k, v in on_path.items()},
        "peak_step": {k: int(v[:-1].argmax()) for k, v in on_path.items()},
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"wspace": 0.4})
    for k, v in on_path.items():
        ax1.plot(v / v[0], label=k)
    ax1.axhline(1, color="gray", lw=0.8, ls="--")
    ax1.set(
        xlabel="step of the rocking path",
        ylabel="distance / distance at start",
        title="Along the successful path (above 1 = trap)",
    )
    ax1b = ax1.twinx()
    ax1b.plot(path[:, 0], color="black", lw=0.8, ls=":", label="position")
    ax1b.set_ylabel("position (dotted)")

    valley = np.argmin(np.abs(sweep[:, 0] - mc.VALLEY_POSITION))
    for k, v in at_rest.items():
        ax2.plot(sweep[:, 0], v / v[valley], label=k)
    ax2.axvline(mc.VALLEY_POSITION, color="gray", lw=0.8, ls="--")
    ax2.set(
        xlabel="position (car at rest)",
        ylabel="distance / distance at valley",
        title="At rest, left wall to flag",
    )
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)

    out = dist.task.results_dir
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "landscape.png", dpi=120, bbox_inches="tight")
    (out / "landscape.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
