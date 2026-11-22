"""ResNet-18 Image2GPS regressor with fixed local coordinate units."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


# Fixed reference near Penn. One model unit is approximately 100 m east or north.
ORIGIN = (39.952, -75.192)
DEGREES_PER_100_M = (100 * 180 / (math.pi * 6_371_000),
                     100 * 180 / (math.pi * 6_371_000 * math.cos(math.radians(ORIGIN[0]))))


def encode_coordinates(degrees):
    return (degrees - degrees.new_tensor(ORIGIN)) / degrees.new_tensor(DEGREES_PER_100_M)


def decode_coordinates(offsets):
    offsets = offsets.to(torch.float64)
    return offsets * offsets.new_tensor(DEGREES_PER_100_M) + offsets.new_tensor(ORIGIN)


class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)
        if weights_path is not None and Path(weights_path).is_file():
            self.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"))
        self.eval()

    def forward(self, images):
        return decode_coordinates(self.backbone(images))

    @torch.inference_mode()
    def predict(self, batch):
        images = batch if isinstance(batch, torch.Tensor) else torch.stack(list(batch))
        device = self.backbone.conv1.weight.device
        return self(images.to(device)).cpu().tolist()


def get_model():
    return Model()
