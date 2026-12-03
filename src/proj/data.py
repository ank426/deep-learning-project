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


# V-JEPA features are stored as one .npy per array and memory-mapped, since the grid
# features are too big to load into RAM all at once
FEATURES_DIR = Path("data/features/vjepa_k2")


def split_episodes(n, val_frac=0.1, seed=0):
    # split by episode, not by step, so val episodes are never seen in training
    idx = np.random.default_rng(seed).permutation(n)
    n_val = max(1, int(n * val_frac))
    return np.sort(idx[n_val:]), np.sort(idx[:n_val])


def open_feature(name, shape, dtype, root=FEATURES_DIR):
    root.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(root / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)


def load_features(keys=("mean",), root=FEATURES_DIR):
    return {k: np.load(root / f"{k}.npy", mmap_mode="r") for k in keys}
