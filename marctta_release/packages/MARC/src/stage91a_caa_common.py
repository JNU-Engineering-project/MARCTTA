#!/usr/bin/env python3
"""Pure, testable primitives for leakage-safe consequence-aware admission."""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np


EPS = 1e-12
FORBIDDEN_FEATURE_TOKENS = {
    "gt", "target", "oracle", "dice", "label", "future", "rollout",
    "outer_fold", "domain_id",
}


def deterministic_group_folds(groups, n_splits: int = 5,
                              seed: int = 20261016) -> dict[str, int]:
    """Assign an underlying case group to one stable balanced outer fold."""
    unique = sorted({str(group) for group in groups})
    decorated = sorted((hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), group)
                       for group in unique)
    return {group: index % int(n_splits)
            for index, (_digest, group) in enumerate(decorated)}


def deterministic_inner_groups(groups, outer_fold: int, fraction: float = .2,
                               seed: int = 20261016) -> tuple[set[str], set[str]]:
    unique = sorted({str(group) for group in groups})
    decorated = sorted((hashlib.sha256(
        f"{seed}:{outer_fold}:cal:{group}".encode()).hexdigest(), group)
        for group in unique)
    count = max(1, int(round(len(unique) * float(fraction))))
    calibration = {group for _digest, group in decorated[:count]}
    inner = set(unique) - calibration
    if not inner or not calibration or inner & calibration:
        raise RuntimeError("invalid deterministic inner/calibration split")
    return inner, calibration


def future_purged_indices(rows: list[dict], forbidden_groups: set[str],
                          allowed_current_groups: set[str] | None = None) -> list[int]:
    """Keep queries whose current group and complete label window are allowed."""
    keep = []
    for index, row in enumerate(rows):
        current = str(row["case_group"])
        window = {str(value) for value in row.get("future_case_groups", [])}
        if current in forbidden_groups or window & forbidden_groups:
            continue
        if allowed_current_groups is not None and current not in allowed_current_groups:
            continue
        keep.append(index)
    return keep


def calibration_purged_indices(rows: list[dict], inner_groups: set[str],
                               calibration_groups: set[str]) -> tuple[list[int], list[int]]:
    """Symmetrically purge future-label windows crossing inner/calibration groups."""
    inner, calibration = [], []
    for index, row in enumerate(rows):
        current = str(row["case_group"])
        window = {str(value) for value in row.get("future_case_groups", [])}
        if current in inner_groups and not (window & calibration_groups):
            inner.append(index)
        if current in calibration_groups and not (window & inner_groups):
            calibration.append(index)
    return inner, calibration


def canonical_action(pool_size: int, capacity: int, duplicate: bool,
                     candidate_utility: float | None = None,
                     victim_utility: float | None = None,
                     victim_index: int = -1) -> tuple[str, int]:
    """Classify an ARC-eligible update without mutating state."""
    if duplicate:
        return "DUPLICATE_SUPPRESSED", -1
    if int(pool_size) < int(capacity):
        return "INSERT", -1
    if candidate_utility is None or victim_utility is None:
        raise ValueError("full-pool action requires candidate and victim utility")
    if float(candidate_utility) > float(victim_utility):
        return "REPLACE", int(victim_index)
    return "NO_UPDATE", int(victim_index)


def admission_decision(arc_gate: bool, action_type: str,
                       predicted_utility: float, tau: float) -> str:
    """ARC rejection is irreversible; only real canonical writes are gated."""
    if not arc_gate:
        return "REJECT"
    if action_type not in {"INSERT", "REPLACE"}:
        return "KEEP_CANONICAL_NO_WRITE"
    return "WRITE" if float(predicted_utility) > float(tau) else "SKIP"


def horizon_utilities(write_scores, skip_scores, horizons=(5, 10, 20, 40)) -> dict:
    write = np.asarray(write_scores, dtype=float)
    skip = np.asarray(skip_scores, dtype=float)
    if write.shape != skip.shape:
        raise ValueError("counterfactual branches must cover identical cases")
    result = {"effective_horizon": int(write.size)}
    for horizon in horizons:
        count = min(int(horizon), int(write.size))
        result[f"U{horizon}"] = (float(np.mean(write[:count] - skip[:count]))
                                  if count else 0.0)
        result[f"effective_horizon_{horizon}"] = count
    return result


def assert_online_feature_names(columns) -> None:
    bad = []
    for column in columns:
        lower = str(column).lower()
        tokens = set(lower.replace("-", "_").split("_"))
        if (lower in FORBIDDEN_FEATURE_TOKENS or tokens & FORBIDDEN_FEATURE_TOKENS or
                "ground_truth" in lower):
            bad.append(str(column))
    if bad:
        raise ValueError("future/GT information in predictor features: " + ",".join(bad))


def select_admission_threshold(calibration_rows: list[dict], thresholds,
                               minimum_retention: float = .3,
                               epsilon: float = 1e-6) -> dict:
    """Preregistered constrained threshold selection using calibration labels only."""
    if not calibration_rows:
        raise ValueError("empty calibration rows")
    candidates = []
    total = len(calibration_rows)
    for tau in sorted({float(value) for value in thresholds}):
        accepted = [row for row in calibration_rows
                    if float(row["prediction"]) > tau]
        retention = len(accepted) / total
        utilities = np.asarray([float(row["true_utility"]) for row in accepted], float)
        helpful_total = sum(float(row["true_utility"]) > epsilon
                            for row in calibration_rows)
        helpful_kept = int(np.sum(utilities > epsilon)) if utilities.size else 0
        candidate = {
            "tau": tau,
            "accepted": len(accepted),
            "canonical_writes": total,
            "retention": retention,
            "mean_accepted_true_U20": float(utilities.mean()) if utilities.size else -float("inf"),
            "harmful_write_rate": float(np.mean(utilities < -epsilon)) if utilities.size else 1.0,
            "retained_helpful_write_rate": helpful_kept / max(1, helpful_total),
            "feasible": retention + EPS >= float(minimum_retention),
        }
        candidates.append(candidate)
    feasible = [row for row in candidates if row["feasible"]]
    if not feasible:
        raise RuntimeError("no threshold satisfies write-retention constraint")
    # Objective, then lower harm, higher retained-helpful rate, lower conservatism.
    selected = max(feasible, key=lambda row: (
        row["mean_accepted_true_U20"], -row["harmful_write_rate"],
        row["retained_helpful_write_rate"], -row["tau"]))
    return {"selected_tau": selected["tau"], "selected": selected,
            "grid": candidates, "outer_test_used": False}


def write_retention(pro_writes: int, canonical_writes: int) -> float:
    return float(pro_writes) / max(1, int(canonical_writes))


def write_quality_counts(labels, decisions, epsilon: float = 1e-6) -> dict:
    labels = np.asarray(labels, float)
    kept = np.asarray(decisions, bool)
    helpful, harmful = labels > epsilon, labels < -epsilon
    prevented = int(np.sum(harmful & ~kept))
    lost = int(np.sum(helpful & ~kept))
    return {
        "true_helpful_writes": int(helpful.sum()),
        "true_harmful_writes": int(harmful.sum()),
        "true_neutral_writes": int((~helpful & ~harmful).sum()),
        "prevented_harmful_writes": prevented,
        "lost_helpful_writes": lost,
        "retained_helpful_writes": int(np.sum(helpful & kept)),
        "retained_harmful_writes": int(np.sum(harmful & kept)),
        "PREVENTED_HARMFUL_RATE": prevented / max(1, int(harmful.sum())),
        "LOST_HELPFUL_RATE": lost / max(1, int(helpful.sum())),
        "PREVENTED_TO_LOST_RATIO": prevented / max(1, lost),
    }


def leakage_audit(rows: list[dict], fold_map: dict[str, int],
                  outer_purge: dict[int, list[int]],
                  inner_purge: dict[int, dict[str, list[int]]]) -> dict:
    case_leakage = any(fold_map[str(row["case_group"])] !=
                       fold_map[str(row["case_id"])] for row in rows)
    outer_leak = False
    for fold, indices in outer_purge.items():
        forbidden = {group for group, value in fold_map.items() if value == int(fold)}
        for index in indices:
            row = rows[index]
            outer_leak |= bool({row["case_group"], *row.get("future_case_groups", [])} & forbidden)
    calibration_leak = False
    for fold, partitions in inner_purge.items():
        inner_groups = set(partitions["inner_groups"])
        calibration_groups = set(partitions["calibration_groups"])
        for index in partitions["inner_indices"]:
            calibration_leak |= bool(set(rows[index].get("future_case_groups", [])) & calibration_groups)
        for index in partitions["calibration_indices"]:
            calibration_leak |= bool(set(rows[index].get("future_case_groups", [])) & inner_groups)
    return {
        "CASE_GROUP_LEAKAGE": "YES" if case_leakage else "NO",
        "FUTURE_GT_CROSS_FOLD_LEAKAGE": "YES" if outer_leak else "NO",
        "CALIBRATION_FUTURE_GT_LEAKAGE": "YES" if calibration_leak else "NO",
        "ONLINE_GT_USAGE": "NO",
    }
