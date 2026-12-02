import torch

from proj.planning import CEMConfig, CEMPlanner, goal_distance_cost, reward_cost


def l1_to(goal):
    goal = torch.tensor(goal)

    def metric(z, first_step=1):
        return (z - goal).abs().sum(-1)

    return metric


def integrator(z, a):
    # 1d point mass: z' = z + a, reward = -z^2
    return z + a, -(z**2).squeeze(-1)


def test_cem_reaches_goal():
    cfg = CEMConfig(horizon=3, n_samples=200, n_iters=5, n_elites=20)
    planner = CEMPlanner(cfg, integrator, goal_distance_cost(l1_to([3.0])))
    z = torch.tensor([0.0])
    for _ in range(4):
        z, _ = integrator(z, planner.plan(z))
    assert abs(z.item() - 3.0) < 0.3


def test_cem_reward_cost_drives_to_origin():
    cfg = CEMConfig(horizon=5, n_samples=200, n_iters=5, n_elites=20)
    planner = CEMPlanner(cfg, integrator, reward_cost)
    a = planner.plan(torch.tensor([1.5]))
    assert a.item() < -1.0


def test_goal_distance_reductions():
    goal = l1_to([0.0])
    states = torch.tensor([[[5.0], [1.0], [3.0]], [[5.0], [2.0], [2.0]]])  # (2 plans, 3 steps, 1)
    rewards = torch.zeros(2, 2)
    assert goal_distance_cost(goal, "final")(states, rewards).tolist() == [3.0, 2.0]
    assert goal_distance_cost(goal, "sum")(states, rewards).tolist() == [4.0, 4.0]
    assert goal_distance_cost(goal, "min")(states, rewards).tolist() == [1.0, 2.0]
