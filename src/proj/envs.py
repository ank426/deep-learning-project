# Pendulum-v1 helpers: rendering, setting the state directly, and the physics in torch.
# State is (theta, theta_dot) like in gymnasium, theta = 0 is upright.

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

# constants from gymnasium's pendulum.py
G, M, L, DT = 10.0, 1.0, 1.0, 0.05
MAX_SPEED, MAX_TORQUE = 8.0, 2.0
EPISODE_STEPS = 200
FRAME_SIZE = 256

UPRIGHT_STATE = (0.0, 0.0)
HANGING_STATE = (np.pi, 0.0)
NEAR_TOP_STATE = (np.radians(20.0), 0.0)


def make_pendulum(seed=None):
    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    env.reset(seed=seed)
    return env


def set_state(env, theta, theta_dot):
    env.unwrapped.state = np.array([theta, theta_dot], dtype=np.float64)


def get_state(env):
    return np.asarray(env.unwrapped.state, dtype=np.float64).copy()


def render_frame(env):
    # gymnasium draws an arrow for the last torque, clear it so the frame only depends on the state
    env.unwrapped.last_u = None
    return env.render()


def render_obs(env):
    # resize instead of crop so nothing gets cut off
    img = Image.fromarray(render_frame(env)).resize((FRAME_SIZE, FRAME_SIZE), Image.BILINEAR)
    return np.asarray(img)


def frame_at(env, theta, theta_dot):
    set_state(env, theta, theta_dot)
    return render_obs(env)


def clip_at(env, theta, theta_dot):
    # 2-frame clip: previous frame + current frame.
    # previous angle is exactly theta - theta_dot * DT with pendulum's integrator
    prev = frame_at(env, theta - theta_dot * DT, theta_dot)
    return np.stack([prev, frame_at(env, theta, theta_dot)])


def clips_at(states):
    env = make_pendulum()
    clips = np.stack([clip_at(env, th, thd) for th, thd in states])
    env.close()
    return clips


def angle_normalize(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi


def pendulum_step(state, u):
    # batched version of gymnasium's step, reward is computed on the state before the step
    th, thdot = state[..., 0], state[..., 1]
    u = u[..., 0].clamp(-MAX_TORQUE, MAX_TORQUE)
    reward = -(angle_normalize(th) ** 2 + 0.1 * thdot**2 + 0.001 * u**2)
    new_thdot = thdot + (3 * G / (2 * L) * torch.sin(th) + 3.0 / (M * L**2) * u) * DT
    new_thdot = new_thdot.clamp(-MAX_SPEED, MAX_SPEED)
    new_th = th + new_thdot * DT
    return torch.stack([new_th, new_thdot], dim=-1), reward


def state_features(state, space="trig"):
    # trig: (cos, sin, speed), angle: (angle / pi, speed). everything ends up in [-1, 1].
    # note: in trig space L1 distance to upright actually goes up between hanging and ~135 deg
    th, thdot = state[..., 0], state[..., 1]
    if space == "trig":
        return torch.stack([torch.cos(th), torch.sin(th), thdot / MAX_SPEED], dim=-1)
    if space == "angle":
        return torch.stack([angle_normalize(th) / np.pi, thdot / MAX_SPEED], dim=-1)
    raise ValueError(space)


def trig_to_state(trig):
    theta = torch.atan2(trig[..., 1], trig[..., 0])
    return torch.stack([theta, trig[..., 2] * MAX_SPEED], -1)
