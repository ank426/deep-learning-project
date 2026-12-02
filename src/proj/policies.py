# Controllers used to collect training data (they cheat and use the true state).
# Random actions explore, pumping gets to high energy, and catching gives data near the top.

import numpy as np

from proj.envs import MAX_TORQUE, G, L, angle_normalize

GRAV = 3 * G / (2 * L)  # theta_ddot = GRAV * sin(theta) + 3 * u


def energy(theta, theta_dot):
    # 0 when upright and still, -2 * GRAV when hanging
    return 0.5 * theta_dot**2 + GRAV * (np.cos(theta) - 1)


def swing_up_action(theta, theta_dot, catch_angle=0.5, catch=True):
    th = angle_normalize(theta)
    if catch and abs(th) < catch_angle:
        # PD controller near the top
        u = -(2 * GRAV * th + 3 * theta_dot) / 3
    else:
        # pump energy in until we're at the energy of upright
        u = MAX_TORQUE * np.sign(-energy(theta, theta_dot) * theta_dot)
    return float(np.clip(u, -MAX_TORQUE, MAX_TORQUE))


class RandomPolicy:
    # random torque held for a few steps (pure noise just averages out and doesn't go anywhere)

    def __init__(self, rng, max_hold=10):
        self.rng = rng
        self.max_hold = max_hold
        self.u = 0.0
        self.left = 0

    def __call__(self, theta, theta_dot):
        if self.left == 0:
            self.u = float(self.rng.uniform(-MAX_TORQUE, MAX_TORQUE))
            self.left = int(self.rng.integers(1, self.max_hold + 1))
        self.left -= 1
        return self.u


class NoisySwingUp:
    def __init__(self, rng, noise_std, catch=True, eps=0.1):
        self.rng = rng
        self.noise_std = noise_std
        self.catch = catch
        self.eps = eps

    def __call__(self, theta, theta_dot):
        if self.rng.random() < self.eps:
            return float(self.rng.uniform(-MAX_TORQUE, MAX_TORQUE))
        u = swing_up_action(theta, theta_dot, catch=self.catch) + self.noise_std * self.rng.normal()
        return float(np.clip(u, -MAX_TORQUE, MAX_TORQUE))


def make_policy(rng):
    # 30% random, the rest swing-up with or without catching
    if rng.random() < 0.3:
        return "random", RandomPolicy(rng)
    noise_std = float(rng.choice([0.2, 0.5, 1.0]))
    catch = bool(rng.random() < 0.5)
    name = f"{'swing_up' if catch else 'pump'}_{noise_std}"
    return name, NoisySwingUp(rng, noise_std, catch=catch)
