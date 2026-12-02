# Collect pendulum episodes with frames.
#   uv run python scripts/collect.py
#   uv run python scripts/collect.py --plot-only   (just redraw the coverage plot)

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from tqdm import tqdm

from proj.data import DATA_DIR, episode_paths, load_episode, save_episode
from proj.envs import MAX_SPEED, angle_normalize, clip_at, frame_at, get_state, make_pendulum
from proj.policies import make_policy


def collect_episode(env, rng, steps):
    # 30% start near hanging (that's where we evaluate from), the rest anywhere
    if rng.random() < 0.3:
        theta0, thdot0 = np.pi + rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)
    else:
        theta0, thdot0 = rng.uniform(-np.pi, np.pi), rng.uniform(-MAX_SPEED, MAX_SPEED)
    policy_name, policy = make_policy(rng)

    frames = list(clip_at(env, theta0, thdot0))
    states, actions, rewards = [get_state(env)], [], []
    for _ in range(steps):
        u = np.array([policy(*states[-1])], dtype=np.float32)
        _, r, *_ = env.step(u)
        s = get_state(env)
        frames.append(frame_at(env, *s))
        states.append(s)
        actions.append(u)
        rewards.append(r)

    return {
        "frames": np.stack(frames),
        "states": np.stack(states),
        "actions": np.stack(actions),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "policy": np.asarray(policy_name),
    }


def plot_coverage(data_dir, out):
    states = np.concatenate(
        [load_episode(p, frames=False)["states"] for p in episode_paths(data_dir)]
    )
    th, thdot = angle_normalize(states[:, 0]), states[:, 1]
    upright = (np.abs(th) < 0.3).mean()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    extent = [[-np.pi, np.pi], [-MAX_SPEED, MAX_SPEED]]
    h = ax.hist2d(th, thdot, bins=[48, 48], range=extent, cmin=1, norm=LogNorm())
    fig.colorbar(h[3], ax=ax, label="visits")
    ax.set(xlabel="theta (rad, 0 = upright)", ylabel="theta_dot (rad/s)")
    ax.set_title(f"State coverage ({len(states)} states)")
    ax.text(0.02, 0.97, f"upright: {upright:.1%}", transform=ax.transAxes, va="top")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved {out}, {upright:.1%} upright")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=DATA_DIR)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    if not args.plot_only:
        env = make_pendulum(seed=args.seed)
        rng = np.random.default_rng(args.seed)
        counts = {}
        for i in tqdm(range(args.episodes)):
            ep = collect_episode(env, rng, args.steps)
            name = str(ep["policy"])
            counts[name] = counts.get(name, 0) + 1
            save_episode(args.out / f"ep_{i:04d}.npz", **ep)
        env.close()

        meta = {k: str(v) for k, v in vars(args).items()}
        meta["policies"] = counts
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(counts)

    plot_coverage(args.out, Path("results/coverage.png"))


if __name__ == "__main__":
    main()
