# Pendulum and MountainCar behind the same interface, so every script can run on either
# (pick with --env, default is pendulum).

from pathlib import Path

import numpy as np

from proj import envs, policies
from proj import mountaincar as mc
from proj.data import DATA_DIR, FEATURES_DIR


class Task:
    name = ""
    data_dir = Path()
    features_dir = Path()
    results_dir = Path()
    data_steps = 100  # steps per collected episode
    episode_steps = 200  # steps per evaluation episode
    action_high = 1.0
    goal_state = (0.0, 0.0)
    starts = {}  # evaluation starts, all at rest
    progress_key = ""  # per-episode stat that gets averaged in the results
    state_labels = ("", "")
    state_box = ((0.0, 0.0), (0.0, 0.0))  # plot range for each state dimension

    @property
    def models_dir(self):
        return self.results_dir / "models"

    @property
    def default_start(self):
        return next(iter(self.starts))

    def display_states(self, states):
        return states


class PendulumTask(Task):
    name = "pendulum"
    data_dir = DATA_DIR
    features_dir = FEATURES_DIR
    results_dir = Path("results")
    data_steps = 100
    episode_steps = envs.EPISODE_STEPS
    action_high = envs.MAX_TORQUE
    goal_state = envs.UPRIGHT_STATE
    starts = {"hanging": envs.HANGING_STATE, "near_top": envs.NEAR_TOP_STATE}
    progress_key = "max_height"
    state_labels = ("θ (rad, 0 = upright)", "θ̇ (rad/s)")
    state_box = ((-np.pi, np.pi), (-envs.MAX_SPEED, envs.MAX_SPEED))
    UPRIGHT_TOL = 0.3
    SUCCESS_WINDOW = 50  # has to stay upright for the last 50 steps

    def make_env(self, seed=None):
        return envs.make_pendulum(seed)

    def env_step(self, env, u):
        _, r, *_ = env.step(np.array([u], dtype=np.float32))
        return float(r)

    def torch_step(self, state, u):
        return envs.pendulum_step(state, u)

    def set_state(self, env, s0, s1):
        envs.set_state(env, s0, s1)

    def get_state(self, env):
        return envs.get_state(env)

    def render_obs(self, env):
        return envs.render_obs(env)

    def frame_at(self, env, s0, s1):
        return envs.frame_at(env, s0, s1)

    def clip_at(self, env, s0, s1):
        return envs.clip_at(env, s0, s1)

    def clips_at(self, states):
        return envs.clips_at(states)

    def state_features(self, state):
        return envs.state_features(state, "trig")

    def features_to_state(self, features):
        return envs.trig_to_state(features)

    def goal_spaces(self):
        return {sp: lambda s, sp=sp: envs.state_features(s, sp) for sp in ("trig", "angle")}

    def display_states(self, states):
        return np.stack([envs.angle_normalize(states[..., 0]), states[..., 1]], -1)

    def at_goal(self, states):
        return np.abs(envs.angle_normalize(states[..., 0])) < self.UPRIGHT_TOL

    def episode_stats(self, states):
        thetas = envs.angle_normalize(states[:, 0])
        upright = self.at_goal(states)
        never_falls = np.flip(np.cumprod(np.flip(upright)))  # upright from this step to the end
        return {
            "success": bool(upright[-self.SUCCESS_WINDOW :].all()),
            "swing_up_step": int(np.argmax(never_falls)) if never_falls.any() else None,
            "max_height": float(np.max(np.cos(thetas))),
            "thetas": np.round(thetas, 3).tolist(),
        }

    def make_policy(self, rng):
        return policies.make_policy(rng)

    def sample_start(self, rng):
        # 30% start near hanging (that's where we evaluate from), the rest anywhere
        if rng.random() < 0.3:
            return np.pi + rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)
        return rng.uniform(-np.pi, np.pi), rng.uniform(-envs.MAX_SPEED, envs.MAX_SPEED)


class MountainCarTask(Task):
    name = "mountaincar"
    data_dir = Path("data/mountaincar")
    features_dir = Path("data/features/mountaincar_vjepa_k2")
    results_dir = Path("results/mountaincar")
    data_steps = 150
    episode_steps = mc.EPISODE_STEPS
    action_high = mc.MAX_FORCE
    goal_state = mc.GOAL_STATE
    starts = {"valley": mc.VALLEY_STATE}
    progress_key = "max_position"
    state_labels = ("position (flag at 0.45)", "velocity")
    state_box = ((mc.MIN_POSITION, mc.MAX_POSITION), (-mc.MAX_SPEED, mc.MAX_SPEED))

    def make_env(self, seed=None):
        return mc.make_env(seed)

    def env_step(self, env, u):
        return mc.env_step(env, u)

    def torch_step(self, state, u):
        return mc.mountaincar_step(state, u)

    def set_state(self, env, s0, s1):
        mc.set_state(env, s0, s1)

    def get_state(self, env):
        return mc.get_state(env)

    def render_obs(self, env):
        return mc.render_obs(env)

    def frame_at(self, env, s0, s1):
        return mc.frame_at(env, s0, s1)

    def clip_at(self, env, s0, s1):
        return mc.clip_at(env, s0, s1)

    def clips_at(self, states):
        return mc.clips_at(states)

    def state_features(self, state):
        return mc.state_features(state)

    def features_to_state(self, features):
        return mc.features_to_state(features)

    def goal_spaces(self):
        return {"state": mc.state_features}

    def at_goal(self, states):
        return mc.at_goal(states[..., 0])

    def episode_stats(self, states):
        reached = self.at_goal(states)
        return {
            "success": bool(reached[-1]),  # the car stays parked once it gets there
            "goal_step": int(np.argmax(reached)) if reached.any() else None,
            "max_position": float(states[:, 0].max()),
            "positions": np.round(states[:, 0], 3).tolist(),
        }

    def make_policy(self, rng):
        return mc.make_policy(rng)

    def sample_start(self, rng):
        return mc.sample_start(rng)


TASKS = {t.name: t for t in (PendulumTask(), MountainCarTask())}


def get_task(name="pendulum"):
    return TASKS[name]
