# MountainCarContinuous-v0 helpers, same idea as envs.py for the pendulum.
# State is (position, velocity). The car starts in the valley and has to get to the flag
# at 0.45, but the engine is weaker than gravity on the slope, so it has to rock back and
# forth to build up speed first.
#
# Unlike gymnasium, the episode doesn't end at the flag: the car just parks there. That
# keeps episodes the same length and means the goal picture is a real state in the data.

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

from proj.envs import FRAME_SIZE

# constants from gymnasium's continuous_mountain_car.py
MIN_POSITION, MAX_POSITION = -1.2, 0.6
MAX_SPEED, MAX_FORCE = 0.07, 1.0
POWER, GRAVITY = 0.0015, 0.0025
GOAL_POSITION = 0.45
GOAL_REWARD = 100.0
VALLEY_POSITION = -np.pi / 6  # lowest point of the track
EPISODE_STEPS = 200  # full-force rocking gets to the flag in ~106 steps

GOAL_STATE = (GOAL_POSITION, 0.0)
VALLEY_STATE = (VALLEY_POSITION, 0.0)
CENTER = (MIN_POSITION + MAX_POSITION) / 2
HALF = (MAX_POSITION - MIN_POSITION) / 2


def make_env(seed=None):
    env = gym.make("MountainCarContinuous-v0", render_mode="rgb_array")
    env.reset(seed=seed)
    return env


def set_state(env, position, velocity):
    env.unwrapped.state = np.array([position, velocity], dtype=np.float64)


def get_state(env):
    return np.asarray(env.unwrapped.state, dtype=np.float64).copy()


def at_goal(position):
    return position >= GOAL_POSITION


def env_step(env, u):
    # once at the flag the car stops and stays there with 0 reward
    if at_goal(get_state(env)[0]):
        return 0.0
    _, reward, terminated, *_ = env.unwrapped.step(np.array([u], dtype=np.float32))
    if terminated:
        set_state(env, get_state(env)[0], 0.0)
    return float(reward)


def render_obs(env):
    # resize the 600x400 frame instead of cropping it, otherwise the flag gets cut off
    img = Image.fromarray(env.render()).resize((FRAME_SIZE, FRAME_SIZE), Image.BILINEAR)
    return np.asarray(img)


def frame_at(env, position, velocity):
    set_state(env, position, velocity)
    return render_obs(env)


def clip_at(env, position, velocity):
    # previous position is position - velocity (exact unless it hit the left wall)
    prev = frame_at(env, max(position - velocity, MIN_POSITION), velocity)
    return np.stack([prev, frame_at(env, position, velocity)])


def clips_at(states):
    env = make_env()
    clips = np.stack([clip_at(env, p, v) for p, v in states])
    env.close()
    return clips


def mountaincar_step(state, u):
    # batched version of env_step. like gymnasium, the action cost uses the unclipped action
    p, v = state[..., 0], state[..., 1]
    raw = u[..., 0]
    u = raw.clamp(-MAX_FORCE, MAX_FORCE)
    done = p >= GOAL_POSITION

    v2 = (v + u * POWER - GRAVITY * torch.cos(3 * p)).clamp(-MAX_SPEED, MAX_SPEED)
    p2 = (p + v2).clamp(MIN_POSITION, MAX_POSITION)
    v2 = torch.where((p2 == MIN_POSITION) & (v2 < 0), 0.0, v2)  # hit the left wall
    reached = (p2 >= GOAL_POSITION) & (v2 >= 0)
    reward = torch.where(done, 0.0, GOAL_REWARD * reached - 0.1 * raw**2)
    v2 = torch.where(reached | done, 0.0, v2)
    p2 = torch.where(done, p, p2)
    return torch.stack([p2, v2], -1), reward


def state_features(state):
    # position and velocity both scaled to [-1, 1]
    return torch.stack([(state[..., 0] - CENTER) / HALF, state[..., 1] / MAX_SPEED], -1)


def features_to_state(features):
    return torch.stack([features[..., 0] * HALF + CENTER, features[..., 1] * MAX_SPEED], -1)


# data collection controllers


def rock_action(position, velocity):
    # push in the direction the car is already moving
    return MAX_FORCE if velocity >= 0 else -MAX_FORCE


class RandomPolicy:
    def __init__(self, rng, max_hold=20):
        self.rng = rng
        self.max_hold = max_hold
        self.u = 0.0
        self.left = 0

    def __call__(self, position, velocity):
        if self.left == 0:
            self.u = float(self.rng.uniform(-MAX_FORCE, MAX_FORCE))
            self.left = int(self.rng.integers(1, self.max_hold + 1))
        self.left -= 1
        return self.u


class NoisyRocking:
    # weaker rocking takes longer to get there (or doesn't), so we get more in-between speeds
    def __init__(self, rng, noise_std, strength, eps=0.1):
        self.rng = rng
        self.noise_std = noise_std
        self.strength = strength
        self.eps = eps

    def __call__(self, position, velocity):
        if self.rng.random() < self.eps:
            return float(self.rng.uniform(-MAX_FORCE, MAX_FORCE))
        u = self.strength * rock_action(position, velocity) + self.noise_std * self.rng.normal()
        return float(np.clip(u, -MAX_FORCE, MAX_FORCE))


def make_policy(rng):
    # 30% random, the rest rocking at full or partial strength
    if rng.random() < 0.3:
        return "random", RandomPolicy(rng)
    noise_std = float(rng.choice([0.2, 0.5, 1.0]))
    strength = float(rng.choice([0.6, 1.0]))
    return f"rock_{strength}_{noise_std}", NoisyRocking(rng, noise_std, strength)


def sample_start(rng):
    # 30% near the valley at rest (where we evaluate from), the rest anywhere before the flag
    if rng.random() < 0.3:
        return VALLEY_POSITION + rng.uniform(-0.1, 0.1), 0.0
    return rng.uniform(MIN_POSITION, GOAL_POSITION), rng.uniform(-MAX_SPEED, MAX_SPEED)
