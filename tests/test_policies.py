import numpy as np
import torch

from proj.envs import (
    HANGING_STATE,
    angle_normalize,
    get_state,
    make_pendulum,
    pendulum_step,
    set_state,
)
from proj.policies import energy, swing_up_action


def test_energy_roughly_conserved_without_torque():
    s = torch.tensor([2.0, 1.0], dtype=torch.float64)
    e0 = energy(*s.tolist())
    for _ in range(20):
        s, _ = pendulum_step(s, torch.zeros(1, dtype=torch.float64))
    assert abs(energy(*s.tolist()) - e0) < 0.5


def test_swing_up_from_hanging():
    env = make_pendulum(seed=0)
    set_state(env, *HANGING_STATE)
    thetas = []
    for _ in range(200):
        env.step(np.array([swing_up_action(*get_state(env))], np.float32))
        thetas.append(angle_normalize(get_state(env)[0]))
    assert np.all(np.abs(thetas[-50:]) < 0.3)
