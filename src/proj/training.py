# Training on episode arrays: z (E, T+1, D), a (E, T, 1), r (E, T).
# Batches are random (episode, start step) windows.

import copy
import math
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


# learned goal distance. only uses the sequence of observations, no rewards or labels


@dataclass
class DistanceConfig:
    steps: int = 20_000
    batch: int = 1024
    lr: float = 3e-4
    gamma: float = 0.98  # 1 / (1 - gamma) = 50 is the max distance ("unreachable")
    expectile: float = 0.9  # > 0.5 so it learns the shortest path in the data, not the average
    tau: float = 0.005
    # goal mix like HIQL: the state itself, a later state in the same episode, or a random state
    p_current: float = 0.2
    p_future: float = 0.5
    eval_every: int = 2000


def sample_goals(e, t, episodes, n_states, cfg, gen):
    # hindsight goals (episode, step) for the transitions (e, t) -> (e, t + 1)
    dev, b = e.device, len(e)
    u = torch.rand(b, generator=gen, device=dev)
    geom = torch.log(torch.rand(b, generator=gen, device=dev).clamp_min(1e-12))
    future = (t + 1 + (geom / math.log(cfg.gamma)).long()).clamp_max(n_states - 1)
    e_rand = episodes[torch.randint(len(episodes), (b,), generator=gen, device=dev)]
    t_rand = torch.randint(n_states, (b,), generator=gen, device=dev)

    cur = u < cfg.p_current
    fut = u < cfg.p_current + cfg.p_future
    ge = torch.where(fut, e, e_rand)
    gt = torch.where(cur, t, torch.where(fut, future, t_rand))
    return ge, gt


def distance_loss(net, target, z, e, t, ge, gt, cfg):
    # expectile TD: V(s, g) <- -1 + gamma * V'(s', g), and V = 0 once we're at the goal
    reached = ((ge == e) & (gt == t)).float()
    g = z[ge, gt]
    with torch.no_grad():
        y = (1 - reached) * (-1 + cfg.gamma * target(z[e, t + 1], g))
    adv = y - net(z[e, t], g)
    weight = torch.where(adv > 0, cfg.expectile, 1 - cfg.expectile)
    return (weight * adv**2).mean() / net.scale**2


def train_goal_distance(net, z, train_eps, val_eps, cfg, log=print, seed=0):
    gen = torch.Generator(device=z.device).manual_seed(seed)
    train_eps, val_eps = train_eps.to(z.device), val_eps.to(z.device)
    opt, sched = make_optimizer(net.parameters(), cfg)
    target = copy.deepcopy(net).requires_grad_(False)
    n_states = z.shape[1]
    history = []

    def loss_on(episodes, batch):
        e, t = sample_windows(episodes, n_states - 1, 1, batch, gen)
        goals = sample_goals(e, t, episodes, n_states, cfg, gen)
        return distance_loss(net, target, z, e, t, *goals, cfg)

    for step in range(1, cfg.steps + 1):
        net.train()
        loss = loss_on(train_eps, cfg.batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        polyak_update(target, net, cfg.tau)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            net.eval()
            with torch.no_grad():
                val = loss_on(val_eps, 8192).item()
            history.append({"step": step, "val_td": val})
            log(f"step {step:6d} val_td={val:.5f}")
    return {"history": history}
