"""CAM candidate representations and features used by the frozen gain evaluator."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

import stage90_structure_wise_memory_pro_v1 as s90
from stage90_structure_memory_common import soft_organ_embeddings
from stage90b_decoupled_sff_common import decoupled_sff_mix
from stage90c_gcsr_common import global_conditioned_rerank, stable_descending
from stage90d_cam_swap_common import canonical_global_pool, enumerate_single_swaps

V2 = "V2_DECOUPLED_GLOBAL_SFF"
EPS = 1e-7
STRUCTURE = ndimage.generate_binary_structure(2, 1)


def as_numpy(probability: torch.Tensor) -> np.ndarray:
    return probability[0].detach().float().cpu().numpy()


def safe_mean(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else 0.0


def rank_map(values: torch.Tensor) -> dict[int, int]:
    return {int(index): rank + 1 for rank, index in enumerate(stable_descending(values).cpu().tolist())}


def set_statistics(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, float)
    return {f"{prefix}_mean": float(values.mean()), f"{prefix}_min": float(values.min()),
            f"{prefix}_max": float(values.max()), f"{prefix}_std": float(values.std())}


def static_swap_features(pool, action: dict, global_similarity: torch.Tensor,
                         disc_similarity: torch.Tensor, cup_similarity: torch.Tensor,
                         base_selected: torch.Tensor) -> dict[str, float]:
    outgoing, incoming = int(action["outgoing"]), int(action["incoming"])
    global_values = global_similarity.detach().cpu().numpy()
    disc_values = disc_similarity.detach().cpu().numpy()
    cup_values = cup_similarity.detach().cpu().numpy()
    quality = pool.quality_bank.detach().cpu().numpy()
    age = pool.age_bank.detach().cpu().numpy()
    diversity = pool._incumbent_novelty().detach().cpu().numpy()
    global_ranks, disc_ranks, cup_ranks = (rank_map(global_similarity), rank_map(disc_similarity),
                                           rank_map(cup_similarity))
    occurrence = list(getattr(pool, "occurrence_counts", [1] * len(quality)))
    result = {}
    for label, index in (("incoming", incoming), ("outgoing", outgoing)):
        result.update({
            f"{label}_global_cosine": float(global_values[index]),
            f"{label}_disc_cosine": float(disc_values[index]),
            f"{label}_cup_cosine": float(cup_values[index]),
            f"{label}_quality": float(quality[index]),
            f"{label}_diversity": float(diversity[index]),
            f"{label}_age": float(age[index]),
            f"{label}_recency": float(1.0 - min(age[index] / float(pool.age_horizon), 1.0)),
            f"{label}_global_rank": float(global_ranks[index]),
            f"{label}_disc_rank": float(disc_ranks[index]),
            f"{label}_cup_rank": float(cup_ranks[index]),
            f"{label}_occurrence_count": float(occurrence[index]),
        })
    for name in ("global_cosine", "disc_cosine", "cup_cosine", "quality", "diversity",
                 "age", "recency", "global_rank", "disc_rank", "cup_rank",
                 "occurrence_count"):
        result[f"delta_{name}"] = result[f"incoming_{name}"] - result[f"outgoing_{name}"]
    before_indices = [int(x) for x in base_selected.cpu().tolist()]
    after_indices = list(action["selected"])
    before = set_statistics(global_values[before_indices], "set_before_global")
    after = set_statistics(global_values[after_indices], "set_after_global")
    result.update(before); result.update(after)
    for stat_name in ("mean", "min", "max", "std"):
        result[f"set_delta_global_{stat_name}"] = (
            result[f"set_after_global_{stat_name}"] - result[f"set_before_global_{stat_name}"])
    result["base_mean_disc_cosine"] = safe_mean(disc_values[before_indices])
    result["swap_mean_disc_cosine"] = safe_mean(disc_values[after_indices])
    result["set_delta_disc_cosine"] = result["swap_mean_disc_cosine"] - result["base_mean_disc_cosine"]
    result["base_mean_cup_cosine"] = safe_mean(cup_values[before_indices])
    result["swap_mean_cup_cosine"] = safe_mean(cup_values[after_indices])
    result["set_delta_cup_cosine"] = result["swap_mean_cup_cosine"] - result["base_mean_cup_cosine"]
    result["base_mean_quality"] = safe_mean(quality[before_indices])
    result["swap_mean_quality"] = safe_mean(quality[after_indices])
    result["set_delta_quality"] = result["swap_mean_quality"] - result["base_mean_quality"]
    result["base_mean_age"] = safe_mean(age[before_indices])
    result["swap_mean_age"] = safe_mean(age[after_indices])
    result["set_delta_age"] = result["swap_mean_age"] - result["base_mean_age"]
    return result


def binary_shape(mask: np.ndarray) -> dict[str, float]:
    mask = np.asarray(mask, bool)
    total = float(mask.size)
    labels, count = ndimage.label(mask, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel())[1:] if count else np.empty(0, dtype=int)
    area = float(mask.sum())
    lcc = float(sizes.max() / area) if area and sizes.size else 0.0
    if area:
        center = ndimage.center_of_mass(mask)
        cy, cx = float(center[0] / max(1, mask.shape[0] - 1)), float(center[1] / max(1, mask.shape[1] - 1))
    else:
        cy = cx = .5
    perimeter = float(np.logical_xor(mask, ndimage.binary_erosion(mask, STRUCTURE)).sum())
    compactness = float(4.0 * math.pi * area / max(perimeter * perimeter, 1.0))
    small_threshold = max(4, int(round(total * .001)))
    small = int(np.sum(sizes <= small_threshold)) if sizes.size else 0
    holes = np.logical_and(ndimage.binary_fill_holes(mask), ~mask)
    hole_count = int(ndimage.label(holes, structure=STRUCTURE)[1])
    return {"area": area / total, "center_y": cy, "center_x": cx,
            "lcc_ratio": lcc, "components": float(count), "perimeter": perimeter / total,
            "compactness": compactness, "small_components": float(small),
            "holes": float(hole_count)}


def anatomy_state(probability: np.ndarray) -> dict[str, float]:
    hard = np.asarray(probability).argmax(0)
    disc, cup = hard > 0, hard == 2
    ds, cs = binary_shape(disc), binary_shape(cup)
    radius = math.sqrt(max(ds["area"], EPS) / math.pi)
    center_distance = math.hypot(ds["center_y"] - cs["center_y"],
                                 ds["center_x"] - cs["center_x"])
    result = {f"disc_{key}": value for key, value in ds.items()}
    result.update({f"cup_{key}": value for key, value in cs.items()})
    result.update({"cup_disc_ratio": cs["area"] / max(ds["area"], EPS),
                   "cup_to_disc_center_distance": center_distance / max(radius, EPS),
                   "component_count": ds["components"] + cs["components"],
                   "boundary_length": ds["perimeter"] + cs["perimeter"]})
    return result


def probability_state(probability: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probability, float), EPS, 1.0)
    ordered = np.sort(p, axis=0)
    return {"mean_entropy": float((-p * np.log(p)).sum(0).mean()),
            "mean_confidence": float(p.max(0).mean()),
            "mean_margin": float((ordered[-1] - ordered[-2]).mean()),
            "ring_confidence": float(p[1].mean()), "cup_confidence": float(p[2].mean()),
            "disc_confidence": float((p[1] + p[2]).mean())}


def js_mean(left: np.ndarray, right: np.ndarray) -> float:
    p, q = np.clip(left, EPS, 1.0), np.clip(right, EPS, 1.0)
    m = .5 * (p + q)
    return float(.5 * ((p * (np.log(p) - np.log(m))).sum(0) +
                         (q * (np.log(q) - np.log(m))).sum(0)).mean())


def source_consistency(probability: np.ndarray, source: np.ndarray) -> dict[str, float]:
    return {"js_to_source": js_mean(probability, source),
            "argmax_disagreement_source": float(np.mean(probability.argmax(0) != source.argmax(0))),
            "probability_l1_source": float(np.abs(probability - source).mean())}


def consequence_features(base: np.ndarray, swap: np.ndarray, source: np.ndarray,
                         base_candidate: np.ndarray, swap_candidate: np.ndarray,
                         base_anatomy_score: float, swap_anatomy_score: float,
                         base_anchor_weight: float, swap_anchor_weight: float,
                         base_mean_similarity: float, swap_mean_similarity: float) -> dict[str, float]:
    before_shape, after_shape = anatomy_state(base), anatomy_state(swap)
    before_prob, after_prob = probability_state(base), probability_state(swap)
    before_source, after_source = source_consistency(base, source), source_consistency(swap, source)
    result = {}
    anatomy_names = ("disc_area", "cup_area", "cup_disc_ratio", "disc_lcc_ratio",
                     "cup_lcc_ratio", "component_count", "cup_to_disc_center_distance",
                     "disc_perimeter", "cup_perimeter", "disc_compactness", "cup_compactness",
                     "boundary_length", "disc_small_components", "cup_small_components",
                     "disc_holes", "cup_holes")
    for name in anatomy_names:
        result[f"delta_{name}"] = after_shape[name] - before_shape[name]
    result["disc_center_change"] = math.hypot(after_shape["disc_center_y"] - before_shape["disc_center_y"],
                                               after_shape["disc_center_x"] - before_shape["disc_center_x"])
    result["cup_center_change"] = math.hypot(after_shape["cup_center_y"] - before_shape["cup_center_y"],
                                              after_shape["cup_center_x"] - before_shape["cup_center_x"])
    for name in before_prob:
        result[f"delta_{name}"] = after_prob[name] - before_prob[name]
    for name in before_source:
        result[f"before_{name}"] = before_source[name]
        result[f"after_{name}"] = after_source[name]
        result[f"delta_{name}"] = after_source[name] - before_source[name]
    base_hard, swap_hard = base.argmax(0), swap.argmax(0)
    changed = base_hard != swap_hard
    result.update({
        "base_swap_mean_js": js_mean(base, swap),
        "base_swap_mean_absolute_probability_change": float(np.abs(base - swap).mean()),
        "changed_pixel_ratio": float(changed.mean()),
        "ring_changed_pixel_ratio": float(np.mean(changed & ((base_hard == 1) | (swap_hard == 1)))),
        "cup_changed_pixel_ratio": float(np.mean(changed & ((base_hard == 2) | (swap_hard == 2)))),
        "disc_changed_pixel_ratio": float(np.mean(changed & ((base_hard > 0) | (swap_hard > 0)))),
        "before_anatomy_score": float(base_anatomy_score),
        "after_anatomy_score": float(swap_anatomy_score),
        "delta_anatomy_score": float(swap_anatomy_score - base_anatomy_score),
        "before_source_anchor_weight": float(base_anchor_weight),
        "after_source_anchor_weight": float(swap_anchor_weight),
        "delta_source_anchor_weight": float(swap_anchor_weight - base_anchor_weight),
        "before_memory_mean_similarity": float(base_mean_similarity),
        "after_memory_mean_similarity": float(swap_mean_similarity),
        "delta_memory_mean_similarity": float(swap_mean_similarity - base_mean_similarity),
        "before_candidate_source_disagreement": float(np.mean(base_candidate.argmax(0) != source.argmax(0))),
        "after_candidate_source_disagreement": float(np.mean(swap_candidate.argmax(0) != source.argmax(0))),
    })
    result["delta_candidate_source_disagreement"] = (result["after_candidate_source_disagreement"] -
                                                        result["before_candidate_source_disagreement"])
    if not all(np.isfinite(value) for value in result.values()):
        raise RuntimeError("nonfinite consequence feature")
    return result


class CAMSwapAdapter(s90.StructureWiseAdapter):
    """Frozen ARC stream state with counterfactual single-swap decodes."""

    @staticmethod
    def _choice(flat, pool, selected, global_similarity):
        if selected is None or selected.numel() == 0:
            empty = torch.empty(0, device=flat.device)
            return {"selected": None, "similarities": empty, "mixed": flat,
                    "images": None, "mean_similarity": 0.0}
        similarities = global_similarity[selected]
        mixed, alpha, _weights = s90.sff_mix_from_selection(
            flat, pool.feature_bank, selected, similarities)
        return {"selected": selected.clone(), "similarities": similarities.clone(),
                "mixed": mixed.clone(), "images": pool.image_bank[selected].clone(),
                "mean_similarity": alpha}
