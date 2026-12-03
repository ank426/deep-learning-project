import torch

from proj.goals import FeatureL1
from proj.planning import goal_distance_cost


def test_feature_l1_metric_in_goal_cost():
    metric = FeatureL1(lambda z: z, torch.tensor([0.0]))
    states = torch.tensor([[[5.0], [1.0], [3.0]]])
    assert goal_distance_cost(metric, "final")(states, torch.zeros(1, 2)).item() == 3.0
