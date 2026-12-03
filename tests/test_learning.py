import torch

from proj.envs import state_features, trig_to_state
from proj.models import WorldModel
from proj.planning import value_cost
from proj.probes import fit_ridge_cv
from proj.training import TrainConfig, sample_windows, train_world_model


def test_ridge_recovers_linear_map():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2000, 20, generator=gen).half()
    w = torch.randn(20, 2, generator=gen)
    y = x.float() @ w
    _, _, r2 = fit_ridge_cv(x[:1500], y[:1500], x[1500:], y[1500:], alphas=(1e-3,), device="cpu")
    assert (r2 > 0.999).all()


def test_sample_windows_stay_in_bounds():
    gen = torch.Generator().manual_seed(0)
    e, t = sample_windows(torch.tensor([3, 7]), n_steps=10, length=4, batch=1000, gen=gen)
    assert set(e.tolist()) == {3, 7}
    assert t.min() >= 0 and t.max() <= 6


def test_value_cost():
    cost = value_cost(lambda z: z[:, 0], gamma=0.5)
    states = torch.tensor([[[0.0], [0.0], [8.0]]])
    rewards = torch.tensor([[1.0, 2.0]])
    assert cost(states, rewards).item() == -(1.0 + 0.5 * 2.0 + 0.25 * 8.0)


def test_trig_roundtrip():
    s = torch.tensor([[3.0, -2.5], [-0.4, 7.0]])
    assert torch.allclose(trig_to_state(state_features(s, "trig")), s, atol=1e-6)


def test_world_model_learns_linear_system():
    # z' = 0.9 z + 0.1 a, r = -z^2
    e, t = 20, 30
    z = torch.zeros(e, t + 1, 1)
    a = torch.rand(e, t, 1) * 2 - 1
    z[:, 0] = torch.rand(e, 1) * 2 - 1
    for i in range(t):
        z[:, i + 1] = 0.9 * z[:, i] + 0.1 * a[:, i]
    r = -(z[:, :-1, 0] ** 2)
    model = WorldModel(1, torch.zeros(1), torch.ones(1), hidden=32)
    cfg = TrainConfig(steps=800, batch=64, lr=3e-3, eval_every=800)
    out = train_world_model(
        model, z, a, r, torch.arange(16), torch.arange(16, 20), cfg, log=lambda _: None
    )
    assert out["history"][-1]["val_dyn"] < 0.02
