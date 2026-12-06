# r3: small CNN trained from scratch, as a baseline for the frozen V-JEPA features.
# Same 2-frame clips as r2 but downsampled to 64x64. The encoder is trained together with
# the world model, TD-MPC style: the dynamics predict an EMA copy of the encoder on the
# next clips, and the reward/value losses also shape the latent. No reconstruction.

import copy

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from proj.data import FEATURES_DIR, episode_paths, load_episode, open_feature
from proj.envs import FRAME_SIZE
from proj.training import (
    dynamics_loss,
    make_optimizer,
    polyak_update,
    reward_loss,
    sample_windows,
    value_loss,
    window,
)

SIZE = 64
PIXELS_PATH = FEATURES_DIR.parent / "pixels64"


def downsample(frames):
    # average pool uint8 frames (..., 256, 256, 3) down to (..., 64, 64, 3)
    x = torch.as_tensor(frames)
    lead = x.shape[:-3]
    x = x.reshape(-1, FRAME_SIZE, FRAME_SIZE, 3).permute(0, 3, 1, 2).float()
    x = nn.functional.avg_pool2d(x, FRAME_SIZE // SIZE).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).reshape(*lead, SIZE, SIZE, 3)


def load_pixels():
    # downsampled frames for every episode, built from the dataset the first time (~1 min)
    path = PIXELS_PATH / "frames.npy"
    if not path.exists():
        paths = episode_paths()
        n_frames = len(load_episode(paths[0])["frames"])
        out = open_feature("frames", (len(paths), n_frames, SIZE, SIZE, 3), np.uint8, PIXELS_PATH)
        for e, p in enumerate(tqdm(paths, desc="downsampling")):
            out[e] = downsample(load_episode(p)["frames"]).numpy()
        out.flush()
    return np.load(path, mmap_mode="r")


class PixelEncoder(nn.Module):
    # clip (B, 2, 64, 64, 3) -> z (B, z_dim). the two frames get stacked as channels

    def __init__(self, z_dim=128, width=32):
        super().__init__()
        chans = [6, width, 2 * width, 4 * width, 8 * width]  # 64 -> 32 -> 16 -> 8 -> 4
        layers = []
        for c_in, c_out in zip(chans[:-1], chans[1:], strict=True):
            layers += [nn.Conv2d(c_in, c_out, 4, stride=2, padding=1), nn.GELU()]
        self.conv = nn.Sequential(*layers, nn.Flatten())
        # layernorm without affine keeps the latent scale fixed
        self.head = nn.Sequential(
            nn.Linear(chans[-1] * 16, z_dim), nn.LayerNorm(z_dim, elementwise_affine=False)
        )

    def forward(self, clips):
        x = clips.permute(0, 1, 4, 2, 3).flatten(1, 2).float() / 127.5 - 1
        return self.head(self.conv(x))


def clips_of(frames):
    # overlapping 2-frame clips along dim 1: (B, F, S, S, 3) -> (B, F-1, 2, S, S, 3)
    return frames.unfold(1, 2, 1).permute(0, 1, 5, 2, 3, 4)


def window_clips(pixels, e, t, length):
    # clips for states t..t+length, which needs frames t..t+length+1
    return clips_of(window(pixels, e, t, length + 2))


def pixel_losses(enc, wm, target_enc, target_wm, pixels, a, r, e, t, cfg):
    # same losses as training.py, but z comes from the encoder
    # (online encoder for the start, EMA encoder for the targets)
    clips = window_clips(pixels, e, t, cfg.rollout)
    z0 = enc(clips[:, 0])
    with torch.no_grad():
        z_next = target_enc(clips[:, 1:].flatten(0, 1)).view(len(e), cfg.rollout, -1)
    return {
        "dyn": dynamics_loss(wm, z0, window(a, e, t, cfg.rollout), z_next),
        "rew": reward_loss(wm, z0, a[e, t], r[e, t]),
        "val": value_loss(wm, target_wm, z0, r[e, t], z_next[:, 0], cfg.gamma),
    }


def train_pixel_world_model(
    enc, wm, pixels, a, r, train_eps, val_eps, cfg, log=print, seed=0, ema=0.01, val_batch=512
):
    gen = torch.Generator(device=pixels.device).manual_seed(seed)
    train_eps, val_eps = train_eps.to(pixels.device), val_eps.to(pixels.device)
    opt, sched = make_optimizer([*enc.parameters(), *wm.parameters()], cfg)
    target_enc = copy.deepcopy(enc).requires_grad_(False)
    target_wm = copy.deepcopy(wm).requires_grad_(False)
    n_steps = a.shape[1]
    history = []

    for step in range(1, cfg.steps + 1):
        enc.train()
        wm.train()
        e, t = sample_windows(train_eps, n_steps, cfg.rollout, cfg.batch, gen)
        losses = pixel_losses(enc, wm, target_enc, target_wm, pixels, a, r, e, t, cfg)
        opt.zero_grad(set_to_none=True)
        sum(losses.values()).backward()
        opt.step()
        sched.step()
        polyak_update(target_enc, enc, ema)
        polyak_update(target_wm.value, wm.value, cfg.tau)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            enc.eval()
            wm.eval()
            with torch.no_grad():
                e, t = sample_windows(val_eps, n_steps, cfg.rollout, val_batch, gen)
                val = pixel_losses(enc, wm, target_enc, target_wm, pixels, a, r, e, t, cfg)
            val = {k: v.item() for k, v in val.items()}
            history.append({"step": step, **{f"val_{k}": v for k, v in val.items()}})
            log(f"step {step:6d} " + " ".join(f"val_{k}={v:.4f}" for k, v in val.items()))
    return {"history": history}


@torch.no_grad()
def encode_pixels(enc, pixels, device):
    # z for every state in the dataset, (E, T+1, z_dim)
    out = [enc(clips_of(torch.from_numpy(np.array(ep))[None].to(device))[0]) for ep in pixels]
    return torch.stack(out)
