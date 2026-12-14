# Frozen V-JEPA 2 encoder (ViT-L, 256px), only used for inference.
# We skip the HF processor because its center crop cuts off part of non-square frames.

import torch
from transformers import AutoModel

from proj.device import DEVICE

MODEL_NAME = "facebook/vjepa2-vitl-fpc64-256"
PATCH_GRID = 16  # 256px / 16px patches
POOL_GRID = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VJEPAEncoder:
    def __init__(self, device=DEVICE):
        self.device = device
        self.model = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.float16).to(device).eval()
        self.model.requires_grad_(False)
        self.dim = self.model.config.hidden_size
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)

    def preprocess(self, clips):
        # uint8 (B, T, H, W, 3) -> normalized fp16 (B, T, 3, H, W)
        x = torch.from_numpy(clips).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0
        return ((x - self.mean) / self.std).half()

    @torch.inference_mode()
    def encode(self, clips):
        # returns "mean": average of all patch tokens (B, D)
        # and "grid": tokens averaged into a 4x4 grid (B, 16, D)
        tokens = self.model.get_vision_features(self.preprocess(clips)).float()
        b, _, d = tokens.shape
        tokens = tokens.view(b, -1, PATCH_GRID, PATCH_GRID, d).mean(1)  # average over time
        block = PATCH_GRID // POOL_GRID
        grid = tokens.view(b, POOL_GRID, block, POOL_GRID, block, d).mean((2, 4))
        return {"mean": tokens.mean((1, 2)), "grid": grid.reshape(b, POOL_GRID**2, d)}
