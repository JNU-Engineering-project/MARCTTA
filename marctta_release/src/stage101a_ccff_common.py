"""Pure, auditable helpers for Stage101A consequence-calibrated fusion."""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch

EPS = 1e-7


def ccff_beta(mean_similarity: float, reliability: float) -> float:
    """Attenuate canonical SFF; amplification is impossible by construction."""
    s_bar = float(np.clip(mean_similarity, 0.0, 1.0))
    r = float(np.clip(reliability, 0.0, 1.0))
    return s_bar * r


def ccff_mix(query: torch.Tensor, memory_aggregate: torch.Tensor,
             mean_similarity: float, reliability: float) -> tuple[torch.Tensor, float]:
    beta = ccff_beta(mean_similarity, reliability)
    return query * (1.0 - beta) + memory_aggregate * beta, beta


def memory_aggregate_from_canonical(query: torch.Tensor, mixed: torch.Tensor,
                                    mean_similarity: float) -> torch.Tensor:
    """Recover the softmax-only aggregate from canonical SFF intermediates."""
    s_bar = float(mean_similarity)
    if abs(s_bar) <= 1e-12:
        return query.clone()
    return (mixed - query * (1.0 - s_bar)) / s_bar


def binary_fusion_label(memory_macro: float, source_macro: float) -> tuple[float, int]:
    delta = float(memory_macro) - float(source_macro)
    return delta, int(delta > 0.0)


def stable_softmax_statistics(similarities) -> dict[str, float]:
    values = np.asarray(similarities, dtype=np.float64).reshape(-1)
    if not values.size:
        return {
            "retrieval_count": 0.0, "top1_similarity": 0.0,
            "top2_similarity": 0.0, "top5_similarity_mean": 0.0,
            "top5_similarity_std": 0.0, "top5_similarity_min": 0.0,
            "top5_similarity_max": 0.0, "top1_top2_margin": 0.0,
            "top1_top5_margin": 0.0, "s_bar": 0.0,
            "retrieval_entropy": 0.0, "effective_memories": 0.0,
        }
    shifted = values - values.max()
    weights = np.exp(shifted); weights /= weights.sum()
    entropy = float(-(weights * np.log(np.clip(weights, EPS, 1.0))).sum())
    top1 = float(values[0]); top2 = float(values[1] if values.size > 1 else values[0])
    return {
        "retrieval_count": float(values.size), "top1_similarity": top1,
        "top2_similarity": top2, "top5_similarity_mean": float(values.mean()),
        "top5_similarity_std": float(values.std()), "top5_similarity_min": float(values.min()),
        "top5_similarity_max": float(values.max()), "top1_top2_margin": top1 - top2,
        "top1_top5_margin": top1 - float(values[-1]), "s_bar": float(values.mean()),
        "retrieval_entropy": entropy, "effective_memories": float(math.exp(entropy)),
    }


def probability_change_features(source: np.ndarray, memory: np.ndarray,
                                source_state: Mapping[str, float],
                                memory_state: Mapping[str, float]) -> dict[str, float]:
    """GT-free immediate output consequence of canonical SFF."""
    p0, p1 = np.asarray(source, float), np.asarray(memory, float)
    h0, h1 = p0.argmax(0), p1.argmax(0)
    out = {}
    for name in ("mean_confidence", "mean_entropy", "ring_confidence", "cup_confidence",
                 "disc_confidence", "mean_margin"):
        out[f"fusion_delta_{name}"] = float(memory_state[name] - source_state[name])
    for name in ("cup_area", "disc_area", "cup_disc_ratio", "cup_to_disc_center_distance",
                 "disc_lcc_ratio", "cup_lcc_ratio", "component_count"):
        out[f"fusion_delta_{name}"] = float(memory_state[name] - source_state[name])
    out.update({
        "source_memory_probability_l1": float(np.abs(p1 - p0).mean()),
        "source_memory_probability_l2": float(np.sqrt(np.square(p1 - p0).mean())),
        "pixel_disagreement_rate": float(np.mean(h0 != h1)),
        "ring_disagreement_rate": float(np.mean((h0 != h1) & ((h0 == 1) | (h1 == 1)))),
        "cup_disagreement_rate": float(np.mean((h0 != h1) & ((h0 == 2) | (h1 == 2)))),
    })
    return out


def assert_finite_features(row: Mapping[str, float]) -> None:
    bad = [key for key, value in row.items()
           if isinstance(value, (int, float, np.number)) and not np.isfinite(float(value))]
    if bad:
        raise ValueError("nonfinite CCFF features: " + ",".join(bad))
