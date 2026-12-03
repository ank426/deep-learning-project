# Goal metrics: how the planner measures distance to the goal for the A costs.
# metric(future (N, K, D), first_step) -> distances (N, K)

from functools import partial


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


def make_goal_metric(rep, name):
    # name is one of the representation's goal spaces, e.g. "vjepa" or "angle"
    return FeatureL1(partial(rep.goal_features, space=name), rep.goal(name).to(rep.device))
