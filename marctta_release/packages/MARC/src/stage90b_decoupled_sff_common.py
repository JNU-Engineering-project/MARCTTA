#!/usr/bin/env python3
"""GT-free SFF score decoupling primitives for Stage90B."""
from __future__ import annotations

import torch
import torch.nn.functional as F


SFF_VERSIONS = ("V1_STAGE90_COUPLED", "V2_DECOUPLED_GLOBAL_SFF", "V3_GLOBAL_ALPHA_ONLY")


def selected_global_similarity(
    global_query: torch.Tensor,
    global_bank: torch.Tensor,
    selected: torch.Tensor | None,
) -> torch.Tensor:
    """Global cosine for an already selected (possibly organ-ranked) Top-K."""
    if selected is None or selected.numel() == 0:
        return torch.empty(0, device=global_query.device)
    return F.cosine_similarity(global_query, global_bank[selected], dim=1)


def decoupled_sff_mix(
    global_query: torch.Tensor,
    global_bank: torch.Tensor,
    selected: torch.Tensor | None,
    organ_similarity: torch.Tensor,
    version: str,
) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """Mix selected memories while independently choosing rank/weight/alpha scores.

    Top-K identities are inputs, so all versions necessarily preserve organ ranking.
    Returns mixed feature, actual alpha, normalized within-memory weights, and the
    selected memories' global similarities.
    """
    if version not in SFF_VERSIONS:
        raise ValueError(f"unknown SFF version: {version}")
    global_similarity = selected_global_similarity(global_query, global_bank, selected)
    if selected is None or selected.numel() == 0:
        return global_query, 0.0, torch.empty(0, device=global_query.device), global_similarity
    if organ_similarity.numel() != selected.numel():
        raise ValueError("organ similarity and selected identity count differ")
    if version == "V1_STAGE90_COUPLED":
        weight_score, alpha_score = organ_similarity, organ_similarity
    elif version == "V2_DECOUPLED_GLOBAL_SFF":
        weight_score, alpha_score = global_similarity, global_similarity
    else:
        weight_score, alpha_score = organ_similarity, global_similarity
    alpha = alpha_score.mean()
    normalized_weights = torch.softmax(weight_score, dim=0)
    memory_aggregate = torch.sum(
        global_bank[selected] * normalized_weights.unsqueeze(1), dim=0, keepdim=True)
    mixed = (1.0 - alpha) * global_query + alpha * memory_aggregate
    return mixed, float(alpha.item()), normalized_weights, global_similarity
