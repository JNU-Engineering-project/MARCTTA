#!/usr/bin/env python3
"""Leakage-safe primitives for Stage90D consequence-aware memory swaps."""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
import torch


EPS = 1e-12
KEY_COLUMNS = ("action_id", "occurrence_id", "order", "stream_index", "case_id", "case_group")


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


def keep_selection(canonical: torch.Tensor) -> list[int]:
    return [int(x) for x in canonical.detach().cpu().tolist()]


def offline_action_utility(swap_macro: float, base_macro: float) -> float:
    """The only helper allowed to construct the offline GT-derived label."""
    return float(swap_macro - base_macro)


def deterministic_group_folds(groups, n_splits: int = 5, seed: int = 20261015) -> dict[str, int]:
    """Assign each canonical group to exactly one balanced deterministic fold."""
    unique = sorted({str(x) for x in groups})
    decorated = []
    for group in unique:
        digest = hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
        decorated.append((digest, group))
    decorated.sort()
    return {group: position % int(n_splits) for position, (_digest, group) in enumerate(decorated)}


def inner_calibration_groups(train_groups, outer_fold: int, fraction: float = .2,
                             seed: int = 20261015) -> tuple[set[str], set[str]]:
    """Split outer-training groups; outer-test groups are never accepted here."""
    groups = sorted({str(x) for x in train_groups})
    decorated = sorted((hashlib.sha256(f"{seed}:{outer_fold}:cal:{g}".encode()).hexdigest(), g)
                       for g in groups)
    count = max(1, int(round(len(groups) * float(fraction))))
    calibration = {group for _digest, group in decorated[:count]}
    inner_train = set(groups) - calibration
    if not inner_train or not calibration or inner_train & calibration:
        raise RuntimeError("invalid inner calibration split")
    return inner_train, calibration


def select_commit_threshold(calibration_rows: list[dict], thresholds: list[float],
                            epsilon: float = EPS) -> dict:
    """Select tau using calibration labels only with the preregistered tie break."""
    grouped = defaultdict(list)
    for row in calibration_rows:
        grouped[row["occurrence_id"]].append(row)
    candidates = []
    for tau in thresholds:
        utilities, committed = [], []
        for rows in grouped.values():
            best = max(rows, key=lambda r: (float(r["prediction"]), str(r["action_id"])))
            do_swap = float(best["prediction"]) > float(tau)
            utility = float(best["true_utility"]) if do_swap else 0.0
            utilities.append(utility)
            if do_swap:
                committed.append(utility)
        coverage = len(committed) / max(1, len(grouped))
        harmful_rate = (sum(x < -epsilon for x in committed) / len(committed)) if committed else 0.0
        mean_gain = float(np.mean(utilities)) if utilities else 0.0
        candidates.append({"tau": float(tau), "calibration_mean_gain": mean_gain,
                           "harmful_swap_rate": harmful_rate, "action_coverage": coverage,
                           "calibration_cases": len(grouped)})
    # maximize gain, then minimize harm, minimize coverage, prefer higher tau
    selected = max(candidates, key=lambda x: (x["calibration_mean_gain"],
                                               -x["harmful_swap_rate"],
                                               -x["action_coverage"], x["tau"]))
    return {"selected_tau": selected["tau"], "selected": selected, "grid": candidates}


def probability_is_valid(probability: np.ndarray, atol: float = 1e-5) -> bool:
    p = np.asarray(probability)
    return bool(p.ndim == 3 and p.shape[0] == 3 and np.isfinite(p).all() and
                (p >= 0).all() and np.allclose(p.sum(0), 1.0, atol=atol))


def assert_feature_discipline(columns) -> None:
    forbidden = {"gt", "target", "oracle", "dice", "label"}
    bad = []
    for name in columns:
        lower = str(name).lower()
        tokens = set(lower.split("_"))
        if tokens & forbidden or "ground_truth" in lower or "true_utility" in lower:
            bad.append(name)
    if bad:
        raise ValueError("forbidden supervised feature names: " + ",".join(bad))


def leakage_audit(fold_rows: list[dict], threshold_rows: list[dict]) -> dict:
    case_folds = defaultdict(set)
    for row in fold_rows:
        case_folds[row["case_group"]].add(int(row["outer_fold"]))
    case_leakage = any(len(values) != 1 for values in case_folds.values())
    threshold_leakage = any(bool(row.get("outer_test_used", False)) for row in threshold_rows)
    return {"CASE_GROUP_LEAKAGE": "YES" if case_leakage else "NO",
            "THRESHOLD_SELECTION_LEAKAGE": "YES" if threshold_leakage else "NO"}
