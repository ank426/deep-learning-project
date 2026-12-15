# Train the learned goal distance d(z, g) for a representation (goal metric "learned").
# Only uses the order of observations in each episode (goals are states that were actually
# reached later), no rewards, actions or true states.
#   uv run python scripts/train_distance.py --repr r1   (~30 s)
#   uv run python scripts/train_distance.py --repr r2   (~1 min on gpu)
#   uv run python scripts/train_distance.py --repr r3   (~1 min on gpu)
#   uv run python scripts/train_distance.py --repr r2 --env mountaincar

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from proj.data import split_episodes
from proj.models import GoalDistance, save_checkpoint
from proj.representations import make_representation
from proj.tasks import TASKS
from proj.training import DistanceConfig, train_goal_distance

NET = {"hidden": 512, "layers": 3}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(TASKS), default="pendulum")
    p.add_argument("--repr", choices=["r1", "r2", "r3"], required=True)
    p.add_argument("--ckpt", type=Path, help="world model checkpoint, defaults to <repr>.pt")
    p.add_argument("--steps", type=int, default=DistanceConfig.steps)
    p.add_argument("--expectile", type=float, default=DistanceConfig.expectile)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    # uses the world model's normalized z so it works on imagined states too
    rep = make_representation(args.repr, args.ckpt, args.env)
    z = rep.dataset_z()
    train_eps, val_eps = (torch.from_numpy(i) for i in split_episodes(len(z)))

    net = GoalDistance(z.shape[-1], **NET).to(rep.device)
    cfg = DistanceConfig(steps=args.steps, expectile=args.expectile)
    out = train_goal_distance(net, z, train_eps, val_eps, cfg, seed=args.seed)

    meta = {"repr": args.repr, "env": rep.task.name, "z_dim": int(z.shape[-1]), "net": NET}
    meta["config"] = asdict(cfg)
    save_checkpoint(rep.distance_ckpt, meta, state_dict=net)
    rep.distance_ckpt.with_suffix(".json").write_text(json.dumps({**meta, **out}, indent=2))
    print(f"saved {rep.distance_ckpt}")


if __name__ == "__main__":
    main()
