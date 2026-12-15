# Run every state in the dataset through V-JEPA 2 and save the features.
# The input for state i is the clip frames[i:i+2].
#   uv run python scripts/encode.py                     (~6 min on a 4060)
#   uv run python scripts/encode.py --env mountaincar   (~14 min on an M5 Pro)

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from proj.data import episode_paths, load_episode, open_feature
from proj.tasks import TASKS, get_task
from proj.vjepa import POOL_GRID, VJEPAEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(TASKS), default="pendulum")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    task = get_task(args.env)
    args.data = args.data or task.data_dir
    args.out = args.out or task.features_dir

    enc = VJEPAEncoder()
    paths = episode_paths(args.data)
    n_states = len(load_episode(paths[0], frames=False)["states"])
    mean = open_feature("mean", (len(paths), n_states, enc.dim), np.float32, args.out)
    grid = open_feature("grid", (len(paths), n_states, POOL_GRID**2, enc.dim), np.float16, args.out)

    for e, path in enumerate(tqdm(paths)):
        frames = load_episode(path)["frames"]
        clips = np.stack([frames[i : i + 2] for i in range(n_states)])
        for j in range(0, n_states, args.batch):
            out = enc.encode(clips[j : j + args.batch])
            mean[e, j : j + args.batch] = out["mean"].cpu().numpy()
            grid[e, j : j + args.batch] = out["grid"].cpu().numpy()

    mean.flush()
    grid.flush()
    print(f"saved to {args.out}: mean {mean.shape}, grid {grid.shape}")


if __name__ == "__main__":
    main()
