import numpy as np
import pytest
import torch

from proj import mountaincar as mc
from proj.tasks import TASKS


def test_torch_dynamics_match_gymnasium():
    env = mc.make_env(seed=0)
    rng = np.random.default_rng(0)
    mc.set_state(env, *mc.VALLEY_STATE)
    for _ in range(300):
        s = mc.get_state(env)
        u = float(mc.rock_action(*s) + rng.normal(0, 0.5))  # some out of range on purpose
        r = mc.env_step(env, u)
        s_next, r_t = mc.mountaincar_step(torch.tensor(s), torch.tensor([u], dtype=torch.float64))
        np.testing.assert_allclose(s_next.numpy(), mc.get_state(env), atol=1e-6)
        np.testing.assert_allclose(r_t.item(), r, atol=1e-5)
    assert mc.at_goal(mc.get_state(env)[0])  # got there and stayed


def test_rocking_reaches_flag_but_pushing_right_does_not():
    env = mc.make_env(seed=0)
    for policy, reaches in [(mc.rock_action, True), (lambda p, v: mc.MAX_FORCE, False)]:
        mc.set_state(env, *mc.VALLEY_STATE)
        for _ in range(mc.EPISODE_STEPS):
            mc.env_step(env, policy(*mc.get_state(env)))
        assert mc.at_goal(mc.get_state(env)[0]) == reaches


def test_clip_frames_show_motion():
    clip = mc.clips_at([(mc.VALLEY_POSITION, 0.05), mc.GOAL_STATE])
    assert clip.shape == (2, 2, 256, 256, 3) and clip.dtype == np.uint8
    assert not np.array_equal(clip[0, 0], clip[0, 1])  # moving, so the frames differ
    assert np.array_equal(clip[1, 0], clip[1, 1])  # parked at the flag


@pytest.mark.parametrize("name", list(TASKS))
def test_state_features_round_trip(name):
    task = TASKS[name]
    states = torch.tensor([task.goal_state, task.starts[task.default_start]])
    feats = task.state_features(states)
    assert feats.abs().max() <= 1 + 1e-6
    torch.testing.assert_close(task.state_features(task.features_to_state(feats)), feats)
