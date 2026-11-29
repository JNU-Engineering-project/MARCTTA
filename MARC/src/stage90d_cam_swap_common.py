"""Canonical retrieval shortlist and single-swap actions for CAM."""
from __future__ import annotations

import torch


def canonical_global_pool(global_similarity: torch.Tensor, shortlist_size: int = 10,
                          top_k: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Return canonical ARC Top5 and its Global Top10 candidate pool."""
    if shortlist_size < top_k:
        raise ValueError("shortlist_size must be >= top_k")
    order = torch.argsort(global_similarity, descending=True, stable=True)
    shortlist = order[:min(int(shortlist_size), int(order.numel()))]
    return shortlist[:min(int(top_k), int(shortlist.numel()))], shortlist


def enumerate_single_swaps(canonical: torch.Tensor, shortlist: torch.Tensor) -> list[dict]:
    """Enumerate only K0 - {a} + {b}; output sets remain deterministically ordered."""
    base = [int(x) for x in canonical.detach().cpu().tolist()]
    incoming = [int(x) for x in shortlist.detach().cpu().tolist() if int(x) not in set(base)]
    actions = []
    for out_position, outgoing in enumerate(base):
        for in_position, member in enumerate(incoming):
            selected = [x for x in base if x != outgoing] + [member]
            actions.append({
                "outgoing": outgoing,
                "incoming": member,
                "outgoing_rank": out_position + 1,
                "incoming_rank": len(base) + in_position + 1,
                "selected": selected,
            })
    return actions
