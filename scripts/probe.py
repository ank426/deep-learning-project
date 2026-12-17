# Linear probes from the V-JEPA features to the true state (cos, sin, theta_dot),
# for both the mean-pooled and the 4x4 grid features.
#   uv run python scripts/probe.py   (~1 min)

import json
from pathlib import Path

import numpy as np
import torch

from proj.data import load_features, load_transitions, split_episodes
from proj.device import DEVICE
from proj.probes import STATE_TARGETS, angle_error, fit_ridge_cv, state_targets, targets_to_state


def main():
    states = load_transitions()["states"]
    feats = load_features(keys=("mean", "grid"))
    train, val = split_episodes(len(states))
    y = torch.tensor(state_targets(states), dtype=torch.float32)
    y_tr, y_val = y[train].flatten(0, 1), y[val].flatten(0, 1)

    results = {}
    for name in ("mean", "grid"):
        x = feats[name].reshape(*states.shape[:2], -1)
        x_tr = torch.from_numpy(x[train].reshape(-1, x.shape[-1]))
        x_val = torch.from_numpy(x[val].reshape(-1, x.shape[-1]))
        probe, alpha, r2 = fit_ridge_cv(x_tr, y_tr, x_val, y_val)

        pred = targets_to_state(probe(x_val).cpu())
        true = targets_to_state(y_val)
        angle_mae = np.degrees(angle_error(pred[:, 0], true[:, 0]).mean().item())
        results[name] = {
            "dim": x.shape[-1],
            "alpha": alpha,
            "r2": dict(zip(STATE_TARGETS, r2.tolist(), strict=True)),
            "angle_mae_deg": float(angle_mae),
            "velocity_mae": (pred[:, 1] - true[:, 1]).abs().mean().item(),
        }
        print(name, json.dumps(results[name], ensure_ascii=False))
        del x, x_tr, x_val, probe
        # the grid probe uses a lot of memory
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        elif DEVICE == "mps":
            torch.mps.empty_cache()

    out = Path("results/probes.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
