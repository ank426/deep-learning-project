# Run the MPC agent in the real environment and score the episodes.
# Starts, episode length and what counts as success come from the task.

import time

import numpy as np
import torch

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
RANDOM_START = "random"  # gymnasium's normal reset, the other starts come from the task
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
        high = rep.task.action_high
        cfg = CEMConfig(horizon=horizon, action_low=-high, action_high=high, init_std=high / 2)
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


def starts(task):
    return (*task.starts, RANDOM_START)


def run_episode(ctrl, start, seed, record=False):
    task = ctrl.rep.task
    env = task.make_env(seed=seed)
    if start != RANDOM_START:
        task.set_state(env, *task.starts[start])
    ctrl.reset(env)

    states, plan_times, frames = [], [], []
    ret = 0.0
    for _ in range(task.episode_steps):
        states.append(task.get_state(env))
        if record:
            frames.append(env.render())
        t0 = time.perf_counter()
        a = ctrl.act(env)
        plan_times.append(time.perf_counter() - t0)
        ret += task.env_step(env, float(a.cpu()[0]))
    env.close()

    out = {
        "return": ret,
        "step_ms": 1000 * float(np.mean(plan_times)),
        **task.episode_stats(np.array(states)),
    }
    if record:
        out["frames"] = np.stack(frames)
    return out


def summarize(episodes, progress_key="max_height"):
    out = {}
    for k in ("return", "step_ms", progress_key):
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
        **summarize(eps, rep.task.progress_key),
        "episodes": eps,
    }
