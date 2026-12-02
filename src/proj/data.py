# Each episode is saved as one .npz with:
#   frames  (T+2, S, S, 3) uint8   frames[0] is one step before the start, so the clip for
#                                  state i is frames[i:i+2]
#   states  (T+1, 2)  (theta, theta_dot)
#   actions (T, 1)
#   rewards (T,)

from pathlib import Path

import numpy as np

DATA_DIR = Path("data/pendulum")


def save_episode(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def episode_paths(data_dir=DATA_DIR):
    return sorted(Path(data_dir).glob("ep_*.npz"))


def load_episode(path, frames=True):
    with np.load(path) as f:
        return {k: f[k] for k in f.files if frames or k != "frames"}


def load_transitions(data_dir=DATA_DIR):
    # everything except frames, stacked over episodes
    eps = [load_episode(p, frames=False) for p in episode_paths(data_dir)]
    return {k: np.stack([e[k] for e in eps]) for k in ("states", "actions", "rewards")}
