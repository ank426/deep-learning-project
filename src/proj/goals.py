# Goal metrics: how the planner measures distance to the goal for the A costs.
# metric(future (N, K, D), first_step) -> distances (N, K). first_step is which imagined
# step future[:, 0] is, which only matters for demo tracking.
#
# names (the --metric argument):
#   <space>       L1 in one of the representation's goal spaces, e.g. "vjepa" or "angle"
#   learned       the learned goal distance (scripts/train_distance.py)
#   demo:<space>  follow a demo video in <space> instead of a single goal image (pendulum only)

from functools import cache, partial

import numpy as np
import torch

from proj.envs import EPISODE_STEPS, HANGING_STATE, make_pendulum, set_state
from proj.models import goal_distance_from, load_checkpoint
from proj.policies import swing_up_action


class GoalMetric:
    def reset(self):
        pass

    def update(self, z):
        pass

    def __call__(self, future, first_step=1):
        raise NotImplementedError


class FeatureL1(GoalMetric):
    def __init__(self, features, goal):
        self.features = features
        self.goal = goal

    def __call__(self, future, first_step=1):
        return (self.features(future) - self.goal).abs().sum(-1)


class LearnedDistance(GoalMetric):
    def __init__(self, net, goal_z):
        self.distance = net.distance_to(goal_z)

    def __call__(self, future, first_step=1):
        return self.distance(future)


class DemoTracking(GoalMetric):
    # Follow a demo trajectory. update() moves our progress forward to the closest demo frame,
    # but only looks `window` frames ahead (the demo swings back and forth, so a global nearest
    # neighbor would jump around). Imagined step k is compared to demo frame progress + k.

    def __init__(self, features, demo, window=10):
        self.features = features
        self.demo = features(demo)
        self.window = window
        self.reset()

    def reset(self):
        self.progress = 0

    def update(self, z):
        ahead = self.demo[self.progress : self.progress + self.window]
        self.progress += int((self.features(z) - ahead).abs().sum(-1).argmin())

    def __call__(self, future, first_step=1):
        steps = torch.arange(future.shape[1], device=self.demo.device) + first_step
        targets = self.demo[(steps + self.progress).clamp_max(len(self.demo) - 1)]
        return (self.features(future) - targets).abs().sum(-1)


@cache
def demo_states(steps=EPISODE_STEPS):
    # one demo: the swing-up controller starting from hanging
    env = make_pendulum(seed=0)
    set_state(env, *HANGING_STATE)
    states = [env.unwrapped.state.copy()]
    for _ in range(steps):
        env.step(np.array([swing_up_action(*states[-1])], np.float32))
        states.append(env.unwrapped.state.copy())
    env.close()
    return np.array(states)


def make_goal_metric(rep, name):
    if name == "learned":
        net = goal_distance_from(load_checkpoint(rep.distance_ckpt, rep.device), rep.device)
        return LearnedDistance(net, rep.goal_z())
    if name.startswith("demo:"):
        if rep.task.name != "pendulum":
            raise ValueError("demo tracking only has a pendulum demo")
        features = partial(rep.goal_features, space=name.removeprefix("demo:"))
        return DemoTracking(features, rep.embed_states(demo_states()))
    return FeatureL1(partial(rep.goal_features, space=name), rep.goal(name).to(rep.device))
