#!/usr/bin/env python3
"""GT-free global-conditioned structure reranking primitives for Stage90C."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def stable_descending(values: torch.Tensor) -> torch.Tensor:
    """Descending indices with resident memory index as deterministic tie break."""
    return torch.argsort(values, descending=True, stable=True)


def global_conditioned_rerank(
    global_query: torch.Tensor,
    global_bank: torch.Tensor,
    organ_query: torch.Tensor,
    organ_bank: torch.Tensor,
    shortlist_size: int = 10,
    top_k: int = 5,
) -> dict[str, torch.Tensor | None]:
    """Global shortlist followed by organ-only reranking inside that shortlist."""
    if global_bank.numel() == 0:
        empty = torch.empty(0, device=global_query.device)
        return {"selected": None, "shortlist": None, "global_similarity": empty,
                "organ_similarity": empty, "selected_global": empty,
                "selected_organ": empty}
    if shortlist_size < top_k:
        raise ValueError("shortlist_size must be >= top_k")
    if global_bank.shape[0] != organ_bank.shape[0]:
        raise ValueError("global and organ banks are not synchronized")
    global_similarity = F.cosine_similarity(global_query, global_bank, dim=1)
    organ_similarity = F.cosine_similarity(organ_query, organ_bank, dim=1)
    global_order = stable_descending(global_similarity)
    shortlist = global_order[:min(int(shortlist_size), int(global_bank.shape[0]))]
    local_order = stable_descending(organ_similarity[shortlist])
    selected = shortlist[local_order[:min(int(top_k), int(shortlist.numel()))]]
    return {
        "selected": selected,
        "shortlist": shortlist,
        "global_similarity": global_similarity,
        "organ_similarity": organ_similarity,
        "selected_global": global_similarity[selected],
        "selected_organ": organ_similarity[selected],
    }


def pure_organ_topk(
    organ_query: torch.Tensor,
    organ_bank: torch.Tensor,
    global_query: torch.Tensor,
    global_bank: torch.Tensor,
    top_k: int = 5,
) -> dict[str, torch.Tensor | None]:
    """Stage90B V2 retrieval arm: pure organ rank, global SFF scores."""
    if organ_bank.numel() == 0:
        empty = torch.empty(0, device=organ_query.device)
        return {"selected": None, "shortlist": None, "global_similarity": empty,
                "organ_similarity": empty, "selected_global": empty,
                "selected_organ": empty}
    organ_similarity = F.cosine_similarity(organ_query, organ_bank, dim=1)
    global_similarity = F.cosine_similarity(global_query, global_bank, dim=1)
    selected = stable_descending(organ_similarity)[:min(int(top_k), int(organ_bank.shape[0]))]
    return {"selected": selected, "shortlist": stable_descending(global_similarity),
            "global_similarity": global_similarity, "organ_similarity": organ_similarity,
            "selected_global": global_similarity[selected],
            "selected_organ": organ_similarity[selected]}
