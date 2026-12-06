import torch

from proj.cnn import SIZE, PixelEncoder, downsample, window_clips
from proj.goals import DemoTracking, FeatureL1
from proj.models import GoalDistance
from proj.planning import goal_distance_cost
from proj.training import DistanceConfig, sample_goals, train_goal_distance


def test_feature_l1_metric_in_goal_cost():
    metric = FeatureL1(lambda z: z, torch.tensor([0.0]))
    states = torch.tensor([[[5.0], [1.0], [3.0]]])
    assert goal_distance_cost(metric, "final")(states, torch.zeros(1, 2)).item() == 3.0


def test_demo_tracking_targets_move_with_progress():
    demo = torch.arange(10.0)[:, None]  # demo frames 0..9 in 1d
    metric = DemoTracking(lambda z: z, demo, window=3)
    metric.update(torch.tensor([1.9]))  # closest in frames 0..2 is frame 2
    assert metric.progress == 2
    future = torch.tensor([[[3.0], [4.0], [9.0]]])  # compared to frames 3, 4, 5
    assert metric(future).tolist() == [[0.0, 0.0, 4.0]]
    metric.update(torch.tensor([100.0]))  # can only move `window` frames ahead
    assert metric.progress == 4


def test_sample_goals_mix():
    cfg = DistanceConfig()
    gen = torch.Generator().manual_seed(0)
    e, t = torch.full((4000,), 3), torch.full((4000,), 5)
    ge, gt = sample_goals(e, t, torch.tensor([3, 7]), n_states=11, cfg=cfg, gen=gen)
    reached = (ge == 3) & (gt == 5)
    assert abs(reached.float().mean() - cfg.p_current) < 0.05
    same_ep_later = (ge == 3) & (gt > 5)
    assert (gt <= 10).all() and same_ep_later.float().mean() > cfg.p_future - 0.05


def test_goal_distance_learns_chain():
    # states on a line one step apart, so distance should grow with the gap
    z = torch.linspace(-1, 1, 21)[None, :, None].repeat(8, 1, 1)
    net = GoalDistance(1, hidden=64, layers=2)
    cfg = DistanceConfig(steps=1500, batch=256, lr=3e-3, eval_every=1500)
    train_goal_distance(net, z, torch.arange(6), torch.arange(6, 8), cfg, log=lambda _: None)
    d = net.distance(z[0], z[0, -1:]).detach()
    assert d[0] > d[10] > d[18]


def test_pixel_encoder_shapes():
    frames = torch.randint(0, 255, (2, 7, 256, 256, 3), dtype=torch.uint8)
    pixels = downsample(frames)
    assert pixels.shape == (2, 7, SIZE, SIZE, 3) and pixels.dtype == torch.uint8
    clips = window_clips(pixels, torch.tensor([0, 1]), torch.tensor([0, 2]), length=3)
    assert clips.shape == (2, 4, 2, SIZE, SIZE, 3)
    assert torch.equal(clips[1, 2, 0], pixels[1, 4])  # clip for state t+2 starts at frame t+2
    assert PixelEncoder(z_dim=16, width=8)(clips[:, 0]).shape == (2, 16)
