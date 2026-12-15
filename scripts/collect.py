# Collect episodes with frames.
#   uv run python scripts/collect.py                     (pendulum, ~2 min)
#   uv run python scripts/collect.py --env mountaincar   (~3 min)
#   uv run python scripts/collect.py --plot-only         (just redraw the coverage plot)

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from tqdm import tqdm

from proj.data import episode_paths, load_episode, save_episode
from proj.tasks import TASKS, get_task


def collect_episode(task, env, rng, steps):
    s0 = task.sample_start(rng)
    policy_name, policy = task.make_policy(rng)

    frames = list(task.clip_at(env, *s0))
    states, actions, rewards = [task.get_state(env)], [], []
    for _ in range(steps):
        u = np.array([policy(*states[-1])], dtype=np.float32)
        r = task.env_step(env, float(u[0]))
        s = task.get_state(env)
        frames.append(task.frame_at(env, *s))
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


def plot_coverage(task, data_dir, out):
    states = np.concatenate(
        [load_episode(p, frames=False)["states"] for p in episode_paths(data_dir)]
    )
    x, y = task.display_states(states).T
    goal = task.at_goal(states).mean()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    h = ax.hist2d(x, y, bins=[48, 48], range=task.state_box, cmin=1, norm=LogNorm())
    fig.colorbar(h[3], ax=ax, label="visits")
    ax.set(xlabel=task.state_labels[0], ylabel=task.state_labels[1])
    ax.set_title(f"State coverage ({len(states)} states)")
    ax.text(0.02, 0.97, f"at goal: {goal:.1%}", transform=ax.transAxes, va="top")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved {out}, {goal:.1%} at the goal")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(TASKS), default="pendulum")
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--steps", type=int, help="defaults to the task's episode length")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    task = get_task(args.env)
    args.steps = args.steps or task.data_steps
    args.out = args.out or task.data_dir

    if not args.plot_only:
        env = task.make_env(seed=args.seed)
        rng = np.random.default_rng(args.seed)
        counts = {}
        for i in tqdm(range(args.episodes)):
            ep = collect_episode(task, env, rng, args.steps)
            name = str(ep["policy"])
            counts[name] = counts.get(name, 0) + 1
            save_episode(args.out / f"ep_{i:04d}.npz", **ep)
        env.close()

        meta = {k: str(v) for k, v in vars(args).items()}
        meta["policies"] = counts
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(counts)

    plot_coverage(task, args.out, task.results_dir / "coverage.png")


if __name__ == "__main__":
    main()
