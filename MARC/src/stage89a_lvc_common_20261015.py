#!/usr/bin/env python3
"""GT-free primitives for Stage89A Local Verified Commit."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage


SEED = 20261015


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode())
    digest.update(str(arr.shape).encode())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def entropy(prob):
    return -np.sum(prob * np.log(np.clip(prob, 1e-7, 1.0)), axis=0)


def confidence(prob):
    return np.max(prob, axis=0)


def margin(prob):
    ordered = np.partition(prob, -2, axis=0)
    return ordered[-1] - ordered[-2]


def js_divergence(a, b):
    mix = .5 * (a + b)
    return .5 * np.sum(a * (np.log(np.clip(a, 1e-7, 1.0)) -
                            np.log(np.clip(mix, 1e-7, 1.0))), axis=0) + \
           .5 * np.sum(b * (np.log(np.clip(b, 1e-7, 1.0)) -
                            np.log(np.clip(mix, 1e-7, 1.0))), axis=0)


def anatomy_partition(candidate_hard, radius=3):
    """Five disjoint, candidate-predicted anatomy regions; no GT."""
    disc, cup = candidate_hard > 0, candidate_hard == 2
    structure = ndimage.generate_binary_structure(2, 1)
    disc_boundary = (ndimage.binary_dilation(disc, structure=structure, iterations=radius) ^
                     ndimage.binary_erosion(disc, structure=structure, iterations=radius))
    cup_boundary = (ndimage.binary_dilation(cup, structure=structure, iterations=radius) ^
                    ndimage.binary_erosion(cup, structure=structure, iterations=radius))
    assigned = np.zeros(candidate_hard.shape, bool)
    regions = []
    for name, raw in (
        ("cup_boundary", cup_boundary),
        ("disc_boundary", disc_boundary),
        ("cup_interior", cup),
        ("full_disc_interior", disc & ~cup),
        ("predicted_background", ~disc),
    ):
        mask = raw & ~assigned
        assigned |= mask
        if mask.any():
            regions.append((name, mask))
    if not assigned.all():
        regions.append(("predicted_background_residual", ~assigned))
    return regions


def grid_regions(shape, grid_shape):
    h, w = shape
    gh, gw = grid_shape
    ys = np.linspace(0, h, gh + 1).round().astype(int)
    xs = np.linspace(0, w, gw + 1).round().astype(int)
    rows = []
    for iy in range(gh):
        for ix in range(gw):
            mask = np.zeros(shape, bool)
            mask[ys[iy]:ys[iy+1], xs[ix]:xs[ix+1]] = True
            rows.append((f"grid_{iy}_{ix}", mask))
    return rows


def disagreement_components(source_hard, candidate_hard, min_pixels=16):
    disagreement = source_hard != candidate_hard
    structure = np.ones((3, 3), bool)
    cleaned = ndimage.binary_closing(disagreement, structure=structure, iterations=1)
    labels, count = ndimage.label(cleaned, structure=structure)
    large, small_union = [], np.zeros(disagreement.shape, bool)
    for index in range(1, count + 1):
        mask = labels == index
        # Actions are restricted back to actual disagreement pixels.
        mask &= disagreement
        if not mask.any():
            continue
        if int(mask.sum()) < min_pixels:
            small_union |= mask
        else:
            large.append((f"component_{index}", mask))
    large.sort(key=lambda item: (-int(item[1].sum()), item[0]))
    if small_union.any():
        large.append(("small_component_union", small_union))
    return disagreement, cleaned, large


def mask_rle(mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    starts = [int(indices[0])]
    lengths = []
    previous = int(indices[0])
    length = 1
    for raw in indices[1:]:
        value = int(raw)
        if value == previous + 1:
            length += 1
        else:
            lengths.append(length)
            starts.append(value)
            length = 1
        previous = value
    lengths.append(length)
    return [[start, size] for start, size in zip(starts, lengths)]


def rle_mask(rle, shape):
    flat = np.zeros(int(np.prod(shape)), bool)
    for start, length in rle:
        flat[start:start+length] = True
    return flat.reshape(shape)


def validate_partition(regions, shape, require_cover=False):
    count = np.zeros(shape, np.uint8)
    for _name, mask in regions:
        if mask.shape != shape:
            raise ValueError("region shape mismatch")
        count += mask.astype(np.uint8)
    if np.any(count > 1):
        raise ValueError("regions overlap")
    if require_cover and np.any(count != 1):
        raise ValueError("regions do not cover image")


def anatomy_values(hard):
    disc, cup = hard > 0, hard == 2
    disc_area, cup_area = int(disc.sum()), int(cup.sum())
    if not disc_area or not cup_area:
        return {"cup_disc_ratio": 0.0, "center_distance": 1.0,
                "disc_components": int(ndimage.label(disc)[1]),
                "cup_components": int(ndimage.label(cup)[1]),
                "disc_area": disc_area, "cup_area": cup_area}
    dc = np.asarray(ndimage.center_of_mass(disc))
    cc = np.asarray(ndimage.center_of_mass(cup))
    radius = np.sqrt(disc_area / np.pi)
    return {"cup_disc_ratio": cup_area / disc_area,
            "center_distance": float(np.linalg.norm(dc-cc) / max(radius, 1e-8)),
            "disc_components": int(ndimage.label(disc)[1]),
            "cup_components": int(ndimage.label(cup)[1]),
            "disc_area": disc_area, "cup_area": cup_area}


def anatomy_score(hard, shape_stats):
    values = anatomy_values(hard)
    if not values["disc_area"] or not values["cup_area"]:
        return 0.0
    aliases = {"cup_disc_ratio": "cup_disc_ratio", "center_distance": "center_distance_norm"}
    scores = []
    for local, formal in aliases.items():
        bounds = shape_stats["admission_bounds"][formal]
        value, low, high = values[local], float(bounds["low"]), float(bounds["high"])
        if low <= value <= high:
            scores.append(1.0)
        else:
            span = max(high-low, 1e-6)
            distance = low-value if value < low else value-high
            scores.append(max(0.0, 1.0-distance/span))
    for key in ("disc_components", "cup_components"):
        scores.append(1.0 if values[key] == 1 else 0.0)
    return float(min(scores))


def boundary_smoothness(hard):
    structure = ndimage.generate_binary_structure(2, 1)
    score = 0.0
    for mask in (hard > 0, hard == 2):
        area = max(1, int(mask.sum()))
        perimeter = int(np.logical_xor(mask, ndimage.binary_erosion(mask, structure)).sum())
        score += perimeter / np.sqrt(area)
    return -score
