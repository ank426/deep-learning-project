# MPC with CEM. The planner doesn't care what the state is, it just needs
# step_fn(z, a) -> (z_next, reward) and cost_fn(states, rewards) -> cost (lower is better).

from dataclasses import dataclass

import torch


@torch.no_grad()
def rollout(step_fn, z0, actions):
    # actions: (N, H, A) -> states (N, H+1, D), rewards (N, H)
    n, horizon, _ = actions.shape
    z = z0.expand(n, -1)
    states, rewards = [z], []
    for t in range(horizon):
        z, r = step_fn(z, actions[:, t])
        states.append(z)
        rewards.append(r)
    return torch.stack(states, 1), torch.stack(rewards, 1)


def goal_distance_cost(metric, reduce="final"):
    # "final" only scores the last imagined state (what V-JEPA 2-AC does).
    # "sum" / "min" score every imagined step (skip the start, it's the same for every plan)
    def cost(states, rewards):
        horizon = rewards.shape[1]
        if reduce == "final":
            return metric(states[:, -1:], first_step=horizon)[:, 0]
        dist = metric(states[:, 1:])
        if reduce == "sum":
            return dist.sum(-1)
        if reduce == "min":
            return dist.min(-1).values
        raise ValueError(reduce)

    return cost


def reward_cost(states, rewards):
    return -rewards.sum(-1)


def value_cost(value_fn, gamma):
    # discounted rewards + value at the end, so it can see past the horizon
    def cost(states, rewards):
        horizon = rewards.shape[1]
        disc = gamma ** torch.arange(horizon, device=rewards.device, dtype=rewards.dtype)
        return -((rewards * disc).sum(-1) + gamma**horizon * value_fn(states[:, -1]))

    return cost


@dataclass
class CEMConfig:
    horizon: int = 25
    n_samples: int = 500
    n_iters: int = 5
    n_elites: int = 50
    init_std: float = 1.0
    action_low: float = -2.0
    action_high: float = 2.0
    action_dim: int = 1


class CEMPlanner:
    def __init__(self, cfg, step_fn, cost_fn, device="cpu", seed=0):
        self.cfg = cfg
        self.step_fn = step_fn
        self.cost_fn = cost_fn
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.reset()

    def reset(self):
        self.mean = torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)

    @torch.no_grad()
    def plan(self, z0):
        c = self.cfg
        mean = self.mean
        std = torch.full_like(mean, c.init_std)
        for _ in range(c.n_iters):
            noise = torch.randn((c.n_samples, *mean.shape), generator=self.gen, device=self.device)
            actions = (mean + std * noise).clamp(c.action_low, c.action_high)
            actions[0] = mean  # always try the current mean too
            states, rewards = rollout(self.step_fn, z0, actions)
            costs = self.cost_fn(states, rewards)
            elites = actions[costs.topk(c.n_elites, largest=False).indices]
            mean, std = elites.mean(0), elites.std(0)
        # take the first action and shift the rest of the plan to warm start next time
        self.mean = torch.cat([mean[1:], torch.zeros_like(mean[:1])])
        return mean[0]
