# Train a world model (dynamics + reward + value).
#   uv run python scripts/train.py --repr r1   (~1 min)
#   uv run python scripts/train.py --repr r2   (~2 min on gpu)
#   uv run python scripts/train.py --repr r3   (~4 min on gpu, trains the CNN too)
#   uv run python scripts/train.py --repr r2 --env mountaincar   (r1 / r2 only)
# Saves <results dir>/models/<name>.pt and a .json with the validation losses.

import argparse
import json
from dataclasses import asdict

import numpy as np
import torch

from proj.cnn import PixelEncoder, load_pixels, train_pixel_world_model
from proj.data import load_transitions, split_episodes
from proj.device import DEVICE
from proj.models import WorldModel, save_checkpoint
from proj.representations import raw_dataset_z
from proj.tasks import TASKS, get_task
from proj.training import TrainConfig, train_world_model

HIDDEN = {"r1": 256, "r2": 1024, "r3": 512}
CNN = {"z_dim": 128, "width": 32}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(TASKS), default="pendulum")
    p.add_argument("--repr", choices=list(HIDDEN), required=True)
    p.add_argument("--features", choices=["mean", "grid"], default="mean")
    p.add_argument("--steps", type=int, default=TrainConfig.steps)
    p.add_argument("--name", help="checkpoint name, defaults to the repr name")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    name = args.name or args.repr
    task = get_task(args.env)
    if args.repr == "r3" and task.name != "pendulum":
        p.error("r3 (scratch CNN) only works on pendulum")
    torch.manual_seed(args.seed)

    data = load_transitions(task.data_dir)
    a = torch.from_numpy(data["actions"]).float().to(DEVICE)
    r = torch.from_numpy(data["rewards"]).float().to(DEVICE)
    train_eps, val_eps = (torch.from_numpy(i) for i in split_episodes(len(a)))
    cfg = TrainConfig(steps=args.steps)
    meta = {"repr": args.repr, "env": task.name, "hidden": HIDDEN[args.repr], "config": asdict(cfg)}

    if args.repr == "r3":
        # the CNN is trained jointly, its latent is already normalized
        enc = PixelEncoder(**CNN).to(DEVICE)
        z_dim = CNN["z_dim"]
        model = WorldModel(z_dim, torch.zeros(z_dim), torch.ones(z_dim), HIDDEN["r3"]).to(DEVICE)
        pixels = torch.from_numpy(np.array(load_pixels())).to(DEVICE)
        out = train_pixel_world_model(
            enc, model, pixels, a, r, train_eps, val_eps, cfg, seed=args.seed
        )
        modules = {"state_dict": model, "encoder": enc}
        meta["cnn"] = CNN
    else:
        # normalize with stats from the training episodes only
        z_raw = torch.from_numpy(raw_dataset_z(args.repr, args.features, task))
        flat_train = z_raw[train_eps].flatten(0, 1)
        z_mean, z_std = flat_train.mean(0), flat_train.std(0).clamp_min(1e-6)
        z_dim = z_raw.shape[-1]
        model = WorldModel(z_dim, z_mean, z_std, hidden=HIDDEN[args.repr]).to(DEVICE)
        z = model.normalize(z_raw.to(DEVICE))
        out = train_world_model(model, z, a, r, train_eps, val_eps, cfg, seed=args.seed)
        modules = {"state_dict": model}
        if args.repr == "r2":
            meta["features"] = args.features

    meta["z_dim"] = int(z_dim)
    meta["n_params"] = sum(p.numel() for p in model.parameters())
    save_checkpoint(task.models_dir / f"{name}.pt", meta, **modules)
    (task.models_dir / f"{name}.json").write_text(json.dumps({**meta, **out}, indent=2))
    print(f"saved {task.models_dir / name}.pt ({meta['n_params'] / 1e6:.2f}M params)")


if __name__ == "__main__":
    main()
