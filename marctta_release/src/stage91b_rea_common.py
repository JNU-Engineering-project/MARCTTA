#!/usr/bin/env python3
"""Pure Stage91B lifecycle, temporal split, and inference-mask primitives."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


def entry_uid(flow: str, step: int, case_id: str) -> str:
    safe = str(case_id).replace("/", "_").replace(".png", "")
    return f"{flow}_step{int(step):04d}_{safe}"


def full400_fold_map(c_ids, d_ids, block_size: int = 80) -> dict[str, int]:
    c_ids, d_ids = list(c_ids), list(d_ids)
    if len(c_ids) != 400 or len(d_ids) != 400:
        raise ValueError("FULL400 fold map requires exactly C400 and D400")
    if len(set(c_ids + d_ids)) != 800:
        raise ValueError("canonical FULL400 cases must be unique")
    result = {}
    for ids in (c_ids, d_ids):
        for index, case_id in enumerate(ids):
            result[str(case_id)] = min(4, index // int(block_size))
    return result


def label_window(case_ids, step: int, horizon: int = 40) -> list[str]:
    return [str(value) for value in case_ids[step + 1:min(len(case_ids), step + 1 + horizon)]]


def purged_outer_indices(rows: list[dict], fold_map: dict[str, int],
                         test_fold: int) -> tuple[list[int], dict]:
    forbidden = {group for group, fold in fold_map.items() if int(fold) == int(test_fold)}
    raw, kept = [], []
    for index, row in enumerate(rows):
        if fold_map[str(row["case_group"])] == int(test_fold):
            continue
        raw.append(index)
        if not (set(map(str, row["future_case_groups"])) & forbidden):
            kept.append(index)
    return kept, {"raw_train_events": len(raw), "purged_events": len(raw) - len(kept),
                  "remaining_events": len(kept)}


def purged_inner_indices(rows: list[dict], fold_map: dict[str, int],
                         outer_fold: int) -> tuple[list[int], list[int], dict]:
    """Use one full temporal fold for calibration and H40-embargo both ways."""
    calibration_fold = (int(outer_fold) + 1) % 5
    inner_folds = set(range(5)) - {int(outer_fold), calibration_fold}
    calibration_groups = {g for g, f in fold_map.items() if f == calibration_fold}
    inner_groups = {g for g, f in fold_map.items() if f in inner_folds}
    inner, calibration, raw_inner, raw_calibration = [], [], 0, 0
    for index, row in enumerate(rows):
        current_fold = fold_map[str(row["case_group"])]
        window = set(map(str, row["future_case_groups"]))
        if current_fold in inner_folds:
            raw_inner += 1
            if not window & calibration_groups:
                inner.append(index)
        elif current_fold == calibration_fold:
            raw_calibration += 1
            if not window & inner_groups:
                calibration.append(index)
    return inner, calibration, {
        "calibration_fold": calibration_fold,
        "raw_inner": raw_inner, "inner_remaining": len(inner),
        "raw_calibration": raw_calibration,
        "calibration_remaining": len(calibration),
    }


def lifecycle_summary(alive_by_step, retrieval_ranks, utilities,
                      horizon: int = 40) -> dict:
    alive = list(bool(x) for x in alive_by_step[:horizon])
    ranks = list(int(x) for x in retrieval_ranks[:horizon] if x is not None)
    values = np.asarray(list(float(x) for x in utilities[:horizon]), float)
    return {
        "survival_steps": int(sum(alive)),
        "retrieval_count": len(ranks),
        "ever_retrieved": int(bool(ranks)),
        "first_retrieval_delay": (next((i + 1 for i, value in enumerate(retrieval_ranks[:horizon])
                                         if value is not None), None)),
        "mean_retrieval_rank": float(np.mean(ranks)) if ranks else None,
        "min_retrieval_rank": int(min(ranks)) if ranks else None,
        "mean_use_utility": float(values.mean()) if values.size else None,
        "total_use_utility": float(values.sum()) if values.size else 0.0,
        "positive_use_count": int(np.sum(values > 1e-6)),
        "negative_use_count": int(np.sum(values < -1e-6)),
        "useful_exposure_rate": float(np.mean(values > 1e-6)) if values.size else None,
    }


def select_without_target(similarities, target_index: int, top_k: int = 5):
    values = np.asarray(similarities, float)
    order = np.argsort(-values, kind="stable")
    selected = [int(index) for index in order if int(index) != int(target_index)]
    return selected[:min(int(top_k), max(0, len(values) - 1))]


def retrieval_utility(with_macro: float, without_macro: float) -> float:
    return float(with_macro - without_macro)


def exposed_training_indices(rows: list[dict], indices) -> list[int]:
    return [int(index) for index in indices if int(rows[int(index)]["retrieval_count_40"]) > 0]


def admission_score(pred_count_log: float, pred_mean_utility: float) -> float:
    return max(math.expm1(float(pred_count_log)), 0.0) * float(pred_mean_utility)


def context_indices(step: int, window: int) -> list[int]:
    """Past-only indices; current and future steps are never returned."""
    return list(range(max(0, int(step) - int(window)), int(step)))


def overlap_stability(topk_history, limit: int = 5) -> float:
    history = list(topk_history[-int(limit):])
    if len(history) < 2:
        return 1.0
    values = []
    for left, right in zip(history[:-1], history[1:]):
        a, b = set(left), set(right)
        values.append(len(a & b) / max(1, len(a | b)))
    return float(np.mean(values))


def exposure_bucket(count: int) -> str:
    count = int(count)
    return "Never" if count == 0 else "Once" if count == 1 else "2-3" if count <= 3 else ">=4"


def validate_probability(probability, atol=1e-5) -> bool:
    p = np.asarray(probability)
    return bool(p.ndim == 3 and p.shape[0] == 3 and np.isfinite(p).all() and
                (p >= 0).all() and np.allclose(p.sum(0), 1.0, atol=atol))


def stream_contract(cd_rows, dc_rows) -> None:
    cd, dc = [str(row["case_id"]) for row in cd_rows], [str(row["case_id"]) for row in dc_rows]
    if len(cd) != 800 or len(dc) != 800:
        raise RuntimeError("FULL400_STREAM_LENGTH_FAIL")
    if not (all(x.startswith("C/") for x in cd[:400]) and all(x.startswith("D/") for x in cd[400:])):
        raise RuntimeError("CD_NOT_C400_D400")
    if not (all(x.startswith("D/") for x in dc[:400]) and all(x.startswith("C/") for x in dc[400:])):
        raise RuntimeError("DC_NOT_D400_C400")
    if set(cd) != set(dc) or len(set(cd)) != 800:
        raise RuntimeError("FULL400_CASE_GROUP_MISMATCH")


def filtering_counts(total_utilities, writes, epsilon=1e-6):
    values, kept = np.asarray(total_utilities, float), np.asarray(writes, bool)
    useful, harmful = values > epsilon, values < -epsilon
    return Counter({
        "prevented_harmful_entries": int(np.sum(harmful & ~kept)),
        "lost_useful_entries": int(np.sum(useful & ~kept)),
        "retained_harmful_entries": int(np.sum(harmful & kept)),
        "retained_useful_entries": int(np.sum(useful & kept)),
    })
