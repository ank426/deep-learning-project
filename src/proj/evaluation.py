# Run the MPC agent in the real environment and score the episodes.

import time

import numpy as np
import torch

from proj.envs import (
    EPISODE_STEPS,
    HANGING_STATE,
    NEAR_TOP_STATE,
    angle_normalize,
    get_state,
    make_pendulum,
    set_state,
)
from proj.goals import make_goal_metric
from proj.planning import CEMConfig, CEMPlanner, goal_distance_cost, reward_cost, value_cost
from proj.training import TrainConfig

COSTS = {
    "A": "final goal distance",  # what V-JEPA 2-AC does
    "A_sum": "summed goal distance",
    "A_min": "closest approach to the goal",
    "B": "reward",
    "C": "reward + value",
}
GOAL_REDUCE = {"A": "final", "A_sum": "sum", "A_min": "min"}
FIXED_STARTS = {"hanging": HANGING_STATE, "near_top": NEAR_TOP_STATE}
STARTS = (*FIXED_STARTS, "random")  # random = gymnasium's normal reset
UPRIGHT_TOL = 0.3
SUCCESS_WINDOW = 50  # has to stay upright for the last 50 steps
VALUE_GAMMA = TrainConfig.gamma


class Controller:
    def __init__(self, rep, cost, horizon, metric=None, seed=0):
        self.rep = rep
        # goal costs default to the representation's first goal space
        self.metric_name = None
        if cost in GOAL_REDUCE:
            self.metric_name = metric or next(iter(rep.goal_spaces))
        self.metric = make_goal_metric(rep, self.metric_name) if self.metric_name else None
        cost_fn = make_cost(cost, rep, self.metric)
        cfg = CEMConfig(horizon=horizon)
        self.planner = CEMPlanner(cfg, rep.step, cost_fn, device=rep.device, seed=seed)

    def reset(self, env):
        self.rep.reset(env)
        self.planner.reset()
        if self.metric is not None:
            self.metric.reset()

    def act(self, env):
        z = self.rep.observe(env)
        if self.metric is not None:
            self.metric.update(z)
        return self.planner.plan(z)


def make_cost(name, rep, metric):
    if name in GOAL_REDUCE:
        return goal_distance_cost(metric, GOAL_REDUCE[name])
    if name == "B":
        return reward_cost
    if name == "C":
        return value_cost(rep.value, VALUE_GAMMA)
    raise ValueError(name)


def run_episode(ctrl, start, seed, record=False):
    env = make_pendulum(seed=seed)
    if start in FIXED_STARTS:
        set_state(env, *FIXED_STARTS[start])
    ctrl.reset(env)

    states, plan_times, frames = [], [], []
    ret = 0.0
    for _ in range(EPISODE_STEPS):
        states.append(get_state(env))
        if record:
            frames.append(env.render())
        t0 = time.perf_counter()
        a = ctrl.act(env)
        plan_times.append(time.perf_counter() - t0)
        _, r, *_ = env.step(a.cpu().numpy().astype(np.float32))
        ret += float(r)
    env.close()

    thetas = angle_normalize(np.array(states)[:, 0])
    upright = np.abs(thetas) < UPRIGHT_TOL
    never_falls = np.flip(np.cumprod(np.flip(upright)))  # upright from this step to the end
    out = {
        "return": ret,
        "success": bool(upright[-SUCCESS_WINDOW:].all()),
        "swing_up_step": int(np.argmax(never_falls)) if never_falls.any() else None,
        "step_ms": 1000 * float(np.mean(plan_times)),
        "max_height": float(np.max(np.cos(thetas))),
        "thetas": np.round(thetas, 3).tolist(),
    }
    if record:
        out["frames"] = np.stack(frames)
    return out


def summarize(episodes):
    out = {}
    for k in ("return", "step_ms", "max_height"):
        out[f"{k}_mean"] = float(np.mean([e[k] for e in episodes]))
    out["return_std"] = float(np.std([e["return"] for e in episodes]))
    out["success_rate"] = float(np.mean([e["success"] for e in episodes]))
    return out


@torch.no_grad()
def evaluate(rep, cost, horizon, start, episodes, metric=None):
    ctrl = Controller(rep, cost, horizon, metric)
    eps = [run_episode(ctrl, start, seed) for seed in range(episodes)]
    return {
        "cost": cost,
        "horizon": horizon,
        "start": start,
        "metric": ctrl.metric_name,
        **summarize(eps),
        "episodes": eps,
    }
