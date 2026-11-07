#!/usr/bin/env python3
"""GT-free primitives for Stage90 structure-wise memory retrieval."""
from __future__ import annotations

import torch
import torch.nn.functional as F


EPS = 1e-7
CUP_FALLBACK_SUM = 1e-6


def soft_organ_embeddings(
    feature: torch.Tensor,
    source_probability: torch.Tensor,
    cup_fallback_sum: float = CUP_FALLBACK_SUM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Return normalized global/disc/cup embeddings without using labels.

    ``feature`` is the frozen ARC ``med`` spatial map [1,C,H,W].  The source
    probability is the frozen source-anchor prediction [1,3,h,w].
    """
    if feature.ndim != 4 or feature.shape[0] != 1:
        raise ValueError("feature must have shape [1,C,H,W]")
    if source_probability.ndim != 4 or source_probability.shape[:2] != (1, 3):
        raise ValueError("source_probability must have shape [1,3,H,W]")
    weights = F.interpolate(
        source_probability.float(), size=feature.shape[-2:],
        mode="bilinear", align_corners=False,
    )
    disc_weight = weights[:, 1:2] + weights[:, 2:3]
    cup_weight = weights[:, 2:3]
    global_embedding = F.normalize(feature.flatten(1), dim=1, eps=EPS)

    def pool(weight: torch.Tensor) -> torch.Tensor:
        numerator = (feature * weight).sum(dim=(-2, -1))
        denominator = weight.sum(dim=(-2, -1)).clamp_min(EPS)
        return F.normalize(numerator / denominator, dim=1, eps=EPS)

    disc_embedding = pool(disc_weight)
    fallback = bool(float(cup_weight.sum().item()) < float(cup_fallback_sum))
    cup_embedding = global_embedding if fallback else pool(cup_weight)
    return global_embedding, disc_embedding, cup_embedding, fallback


def deterministic_topk(
    query: torch.Tensor, bank: torch.Tensor, top_k: int = 5,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Stable cosine Top-K; lower memory index wins an exact tie."""
    if bank.numel() == 0:
        return None, torch.empty(0, device=query.device)
    if query.ndim != 2 or query.shape[0] != 1 or bank.ndim != 2:
        raise ValueError("query/bank must have shapes [1,D] and [N,D]")
    similarities = F.cosine_similarity(query, bank, dim=1)
    # stable=True preserves ascending resident index for equal similarities.
    order = torch.argsort(similarities, descending=True, stable=True)
    selected = order[: min(int(top_k), int(bank.shape[0]))]
    return selected, similarities[selected]


def sff_mix_from_selection(
    global_query: torch.Tensor,
    global_bank: torch.Tensor,
    selected: torch.Tensor | None,
    selected_similarity: torch.Tensor,
) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Original Stage9 SFF algebra using a preselected structure-wise Top-K."""
    if selected is None or selected.numel() == 0:
        return global_query, 0.0, torch.empty(0, device=global_query.device)
    mean_similarity = selected_similarity.mean()
    weights = mean_similarity * torch.softmax(selected_similarity, dim=0)
    mixed = global_query * (1.0 - mean_similarity)
    for position, memory_index in enumerate(selected):
        mixed = mixed + global_bank[memory_index].unsqueeze(0) * weights[position]
    return mixed, float(mean_similarity.item()), weights


def reconstruct_structure_probability(
    disc_probability: torch.Tensor,
    cup_probability: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    """Recompose nested background/ring/cup probabilities."""
    if disc_probability.shape != cup_probability.shape:
        raise ValueError("branch probability shapes differ")
    if disc_probability.ndim != 4 or disc_probability.shape[1] != 3:
        raise ValueError("probabilities must have shape [B,3,H,W]")
    disc = disc_probability[:, 1] + disc_probability[:, 2]
    cup = torch.minimum(cup_probability[:, 2], disc)
    result = torch.stack((1.0 - disc, disc - cup, cup), dim=1)
    result = result.clamp_min(float(eps))
    result = result / result.sum(dim=1, keepdim=True).clamp_min(float(eps))
    if not torch.isfinite(result).all():
        raise RuntimeError("nonfinite reconstructed probability")
    if (result < 0).any():
        raise RuntimeError("negative reconstructed probability")
    return result


def topk_overlap(left: list[str], right: list[str]) -> dict[str, float | str]:
    a, b = set(left), set(right)
    intersection = len(a & b)
    union = len(a | b)
    return {
        "overlap": float(intersection),
        "jaccard": float(intersection / union) if union else 1.0,
        "relation": ("exact_same" if left == right else
                     "fully_different" if intersection == 0 else "partial"),
    }
