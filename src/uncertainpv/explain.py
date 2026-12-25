"""Grad-CAM heat maps (SPEC Section 13).

They show which image regions push the model's output up. They do not prove where a
defect is: ELPV has no pixel-level ground truth.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from torch import nn


def last_conv_stage(model: nn.Module, backbone: str) -> nn.Module:
    """The final convolutional stage of a backbone."""
    if backbone.startswith("resnet"):
        return model.layer4[-1]
    return model.blocks[-1]  # EfficientNet and MobileNetV3


def severity_target(head: str):
    """What the heat map explains.

    CORAL: the sum of the three threshold logits, which rises with expected severity.
    Other heads: the logit of the predicted level.
    """
    if head == "coral":
        return lambda output: output.sum()
    return lambda output: output.max()


def grad_cam(models: list[nn.Module], backbone: str, head: str, image: torch.Tensor) -> np.ndarray:
    """Mean heat map of the models for one input (1, 1, H, W). Values 0 to 1, shape (H, W).

    Each map is scaled to its own maximum, so colours cannot be compared between cells.
    """
    maps = []
    for model in models:
        with GradCAM(model=model, target_layers=[last_conv_stage(model, backbone)]) as cam:
            maps.append(cam(input_tensor=image, targets=[severity_target(head)])[0])
    mean = np.mean(maps, axis=0)
    return mean / mean.max() if mean.max() > 0 else mean


def overlay(cell: np.ndarray, heat: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Draw a heat map over a gray cell image. Returns RGB; regions with no heat stay gray."""
    height, width = cell.shape
    heat = np.clip(cv2.resize(heat.astype(np.float32), (width, height)), 0, 1)
    colours = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    colours = cv2.cvtColor(colours, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = np.repeat(cell[..., None], 3, axis=2).astype(np.float32)
    weight = strength * heat[..., None]
    return (gray * (1 - weight) + colours * weight).round().astype(np.uint8)
