# Pick the device: cuda, then mps (apple silicon), then cpu.
# Can override with PROJ_DEVICE, e.g. PROJ_DEVICE=cpu uv run python scripts/train.py ...

import os

import torch

AVAILABLE = {
    "cuda": torch.cuda.is_available,
    "mps": torch.backends.mps.is_available,
    "cpu": lambda: True,
}


def pick_device(requested=None):
    requested = requested or os.environ.get("PROJ_DEVICE")
    if requested:
        if requested not in AVAILABLE:
            raise ValueError(f"PROJ_DEVICE={requested!r}, should be one of {list(AVAILABLE)}")
        if not AVAILABLE[requested]():
            raise RuntimeError(f"{requested} isn't available on this machine")
        return requested
    return next(name for name, ok in AVAILABLE.items() if ok())


DEVICE = pick_device()
