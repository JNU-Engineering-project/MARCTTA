#!/usr/bin/env python3
"""Label-free deterministic image transformations for pressure manifests."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage


def _to_tensor(image_path: str) -> torch.Tensor:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    tensor = (image / 255.0).transpose(2, 0, 1) * 2.0 - 1.0
    _, height, width = tensor.shape
    tensor = ndimage.zoom(tensor, [1, 320 / height, 320 / width], order=2)
    return torch.from_numpy(np.ascontiguousarray(tensor.astype(np.float32))).unsqueeze(0)


def _style(x: torch.Tensor, severity: str) -> torch.Tensor:
    unit = ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    if severity == "moderate_style":
        gamma, contrast, bias, blur = 0.78, 1.18, 0.03, 0.35
    elif severity == "severe_style":
        gamma, contrast, bias, blur = 0.58, 1.35, 0.07, 1.00
    else:
        return x
    unit = unit.pow(gamma)
    unit = (unit - 0.5) * contrast + 0.5 + bias
    if blur > 0:
        array = unit.squeeze(0).cpu().numpy()
        array = ndimage.gaussian_filter(array, sigma=(0, blur, blur))
        unit = torch.from_numpy(array).to(unit.device, dtype=unit.dtype).unsqueeze(0)
    return unit.clamp(0.0, 1.0) * 2.0 - 1.0


def _gradual(x: torch.Tensor, index: int) -> torch.Tensor:
    level = max(0, min(9, int(index)))
    if level == 0:
        return x
    alpha = level / 9.0
    unit = ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    gamma = 1.0 - 0.42 * alpha
    contrast = 1.0 + 0.30 * alpha
    bias = 0.07 * alpha
    unit = unit.pow(gamma)
    unit = (unit - 0.5) * contrast + 0.5 + bias
    return unit.clamp(0.0, 1.0) * 2.0 - 1.0


def load_image(row: dict) -> torch.Tensor:
    """Load image and apply only the manifest transform; never reads labels."""
    tensor = _to_tensor(row["image"])
    transform = str(row.get("transform", "clean"))
    if transform in {"clean", ""}:
        return tensor
    if transform in {"moderate_style", "severe_style"}:
        return _style(tensor, transform)
    if transform.startswith("gradual_style_"):
        return _gradual(tensor, int(transform.rsplit("_", 1)[1]))
    raise ValueError(f"unknown pressure transform: {transform}")


def compare_transform(clean_row: dict, transformed_row: dict) -> dict:
    clean = load_image({**clean_row, "transform": "clean"})
    changed = load_image(transformed_row)
    delta = float(torch.mean(torch.abs(clean - changed)).item())
    return {"mean_abs_delta": delta,
            "finite": bool(torch.isfinite(changed).all().item()),
            "shape": list(changed.shape)}

