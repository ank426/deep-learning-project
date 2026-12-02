import numpy as np
import torch

from proj.envs import (
    get_state,
    make_pendulum,
    pendulum_step,
    render_frame,
    set_state,
    state_features,
)


def test_render_ignores_last_action():
    env = make_pendulum(seed=0)
    env.step(np.array([2.0], np.float32))  # this would normally draw the torque arrow
    s = get_state(env)
    after_step = render_frame(env)
    set_state(env, *s)
    assert after_step.shape == (500, 500, 3) and after_step.dtype == np.uint8
    assert np.array_equal(after_step, render_frame(env))


def test_torch_dynamics_match_gymnasium():
    env = make_pendulum(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        s = get_state(env)
        u = rng.uniform(-3, 3, size=1).astype(np.float32)  # some out of range on purpose
        _, r, *_ = env.step(u)
        s_next, r_t = pendulum_step(torch.tensor(s), torch.tensor(u, dtype=torch.float64))
        np.testing.assert_allclose(s_next.numpy(), get_state(env), atol=1e-6)
        np.testing.assert_allclose(r_t.item(), r, atol=1e-5)


def test_angle_distance_is_monotone_but_trig_is_not():
    thetas = torch.linspace(np.pi, 0, 50, dtype=torch.float64)
    states = torch.stack([thetas, torch.zeros_like(thetas)], -1)
    for space, monotone in [("angle", True), ("trig", False)]:
        goal = state_features(torch.zeros(2, dtype=torch.float64), space)
        dist = (state_features(states, space) - goal).abs().sum(-1)
        assert bool((dist.diff() <= 1e-9).all()) == monotone
