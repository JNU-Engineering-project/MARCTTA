#!/usr/bin/env python3
"""Pure primitives for Stage91C demand-aware admission."""
from __future__ import annotations

import numpy as np


def checked_probability(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("p_exp must be finite and in [0, 1]")
    return value


def centered_demand(p_exp: float) -> float:
    """Map an exposure probability to the preregistered [-1, 1] demand prior."""
    return 2.0 * checked_probability(p_exp) - 1.0


def adjusted_new_utility(canonical_new_utility: float, p_exp: float,
                         lam: float = 0.10, centered: bool = True) -> float:
    signal = centered_demand(p_exp) if centered else checked_probability(p_exp)
    return float(canonical_new_utility) + float(lam) * signal


def replacement_action(arc_gate: bool, pool_size: int, capacity: int,
                       duplicate: bool, canonical_action: str,
                       victim_index: int, canonical_new_utility: float | None,
                       canonical_victim_utility: float | None,
                       p_exp: float | None = None, lam: float = 0.10,
                       policy: str = "DAA") -> tuple[str, int, float | None]:
    """Apply only the new-entry demand prior; never alter the canonical victim."""
    if not arc_gate:
        return "GATE_REJECT", -1, None
    if duplicate or canonical_action == "DUPLICATE_SUPPRESSED":
        return "DUPLICATE_SUPPRESSED", -1, None
    if int(pool_size) < int(capacity):
        return canonical_action, int(victim_index), canonical_new_utility
    if canonical_new_utility is None or canonical_victim_utility is None or p_exp is None:
        raise ValueError("full-pool replacement requires utilities and p_exp")
    if policy == "ARC_CANONICAL":
        return canonical_action, int(victim_index), float(canonical_new_utility)
    if policy == "HARD_EXPOSURE_GATE":
        raise ValueError("hard gate requires hard_gate_action")
    if policy == "UNCENTERED_EXPOSURE_BONUS":
        adjusted = adjusted_new_utility(canonical_new_utility, p_exp, lam, centered=False)
    elif policy == "DAA":
        adjusted = adjusted_new_utility(canonical_new_utility, p_exp, lam, centered=True)
    else:
        raise ValueError(f"unknown policy: {policy}")
    action = "REPLACE" if adjusted > float(canonical_victim_utility) else "NO_UPDATE"
    return action, int(victim_index), adjusted


def hard_gate_action(canonical_action: str, victim_index: int,
                     p_exp: float, tau: float) -> tuple[str, int]:
    checked_probability(p_exp)
    if canonical_action != "REPLACE":
        return canonical_action, int(victim_index)
    return ("REPLACE", int(victim_index)) if float(p_exp) > float(tau) else ("NO_UPDATE", int(victim_index))


def demand_bin(p_exp: float) -> str:
    value = checked_probability(p_exp)
    if value < .2: return "[0,0.2)"
    if value < .4: return "[0.2,0.4)"
    if value < .6: return "[0.4,0.6)"
    if value < .8: return "[0.6,0.8)"
    return "[0.8,1.0]"


def pairwise_similarity(features) -> float:
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or len(values) < 2:
        return 0.0
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    z = values / np.maximum(norm, 1e-12)
    matrix = z @ z.T
    return float(matrix[np.triu_indices(len(values), 1)].mean())
