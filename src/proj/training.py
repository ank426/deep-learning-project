# Training on episode arrays: z (E, T+1, D), a (E, T, 1), r (E, T).
# Batches are random (episode, start step) windows.

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TrainConfig:
    steps: int = 10_000
    batch: int = 256
    lr: float = 3e-4
    rollout: int = 5  # dynamics loss is averaged over 1..rollout steps
    gamma: float = 0.97
    tau: float = 0.005  # target network update rate
    eval_every: int = 1000


def sample_windows(episodes, n_steps, length, batch, gen):
    # random (episode, start) with start + length <= n_steps
    dev = gen.device
    e = episodes[torch.randint(len(episodes), (batch,), generator=gen, device=dev)]
    t = torch.randint(n_steps - length + 1, (batch,), generator=gen, device=dev)
    return e, t


def window(x, e, t, length):
    # x[e, t:t+length] for each pair -> (B, length, ...)
    return x[e[:, None], t[:, None] + torch.arange(length, device=t.device)]


def make_optimizer(params, cfg):
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)


@torch.no_grad()
def polyak_update(target, source, rate):
    for tp, p in zip(target.parameters(), source.parameters(), strict=True):
        tp.lerp_(p, rate)


def dynamics_loss(model, z0, actions, targets):
    # roll forward open loop and compare every step (step 1 is just teacher forcing)
    zk, losses = z0, []
    for k in range(actions.shape[1]):
        zk = model.dynamics(zk, actions[:, k])
        losses.append(F.l1_loss(zk, targets[:, k]))
    return torch.stack(losses).mean()


def reward_loss(model, z, a, r):
    return F.mse_loss(model.reward(z, a), r)


def value_loss(model, target, z, r, z_next, gamma):
    # TD(0) on the data policy. episodes are cut off by time, not terminated, so always bootstrap
    with torch.no_grad():
        y = r + gamma * target.value(z_next)
    return F.mse_loss(model.value(z), y) / model.value.scale**2


def world_model_losses(model, target, z, a, r, windows, steps, cfg):
    # windows are for the dynamics rollout, steps are single transitions for reward/value
    (e, t), (e1, t1) = windows, steps
    zw = window(z, e, t, cfg.rollout + 1)
    return {
        "dyn": dynamics_loss(model, zw[:, 0], window(a, e, t, cfg.rollout), zw[:, 1:]),
        "rew": reward_loss(model, z[e1, t1], a[e1, t1], r[e1, t1]),
        "val": value_loss(model, target, z[e1, t1], r[e1, t1], z[e1, t1 + 1], cfg.gamma),
    }


def train_world_model(model, z, a, r, train_eps, val_eps, cfg, log=print, seed=0):
    gen = torch.Generator(device=z.device).manual_seed(seed)
    train_eps, val_eps = train_eps.to(z.device), val_eps.to(z.device)
    opt, sched = make_optimizer(model.parameters(), cfg)
    target = copy.deepcopy(model).requires_grad_(False)
    n_steps = a.shape[1]
    history = []

    for step in range(1, cfg.steps + 1):
        model.train()
        windows = sample_windows(train_eps, n_steps, cfg.rollout, cfg.batch, gen)
        steps = sample_windows(train_eps, n_steps, 1, cfg.batch, gen)
        losses = world_model_losses(model, target, z, a, r, windows, steps, cfg)
        opt.zero_grad(set_to_none=True)
        sum(losses.values()).backward()
        opt.step()
        sched.step()
        polyak_update(target.value, model.value, cfg.tau)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            val = evaluate_losses(model, target, z, a, r, val_eps, cfg)
            history.append({"step": step, **{f"val_{k}": v for k, v in val.items()}})
            log(f"step {step:6d} " + " ".join(f"val_{k}={v:.4f}" for k, v in val.items()))
    return {"history": history}


@torch.no_grad()
def evaluate_losses(model, target, z, a, r, val_eps, cfg):
    model.eval()

    def every_window(length):
        n_starts = a.shape[1] - length + 1
        t = torch.arange(n_starts, device=val_eps.device).repeat(len(val_eps))
        return val_eps.repeat_interleave(n_starts), t

    losses = world_model_losses(
        model, target, z, a, r, every_window(cfg.rollout), every_window(1), cfg
    )
    return {k: v.item() for k, v in losses.items()}
