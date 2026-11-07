"""Auditable source-only outcome labels for unchanged MAR/LVC runtime features.

This module contains small pure functions and fail-closed record validation.
It does not load images, train a model, access C/D, or mutate ARC-TTA state.
The stream runner must freeze GT-free features and candidate definitions before
calling the label functions on isolated copies of the decision-time state.
"""
from __future__ import annotations

import hashlib
import json
from typing import Iterable

import numpy as np

FORBIDDEN_FEATURE_TOKENS = (
    "gt", "ground_truth", "target_mask", "dice", "iou", "assd", "oracle",
    "gain", "utility", "beneficial", "label", "mask_path", "target_path",
)
ALLOWED_DOMAINS = {"A", "B"}
MEMORY_ACTIONS = {"KEEP", "SWAP"}
# Stage89/92 produces separate "source" and "candidate" local-edit feature
# rows; p(commit) > fixed threshold commits that branch, otherwise rollback.
LVC_ACTIONS = {"source", "candidate"}


def normalize_oof_probability(probability: np.ndarray) -> np.ndarray:
    """Restore per-pixel normalization after the frozen OOF files' FP16 storage."""
    value = np.asarray(probability, dtype=np.float32)
    if value.ndim != 3 or value.shape[0] != 3 or not np.isfinite(value).all():
        raise ValueError("OOF probability must be finite [3,H,W]")
    if (value < 0).any():
        raise ValueError("OOF probability contains negative values")
    total = value.sum(axis=0, keepdims=True, dtype=np.float32)
    if (total <= 0).any():
        raise ValueError("OOF probability has a zero-sum pixel")
    normalized = value / total
    if not np.allclose(normalized.sum(axis=0), 1.0, atol=1e-6):
        raise ValueError("OOF probability normalization failed")
    return np.ascontiguousarray(normalized, dtype=np.float32)


def array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def macro_dice(prediction: np.ndarray, target: np.ndarray,
               epsilon: float = 0.0) -> float:
    """Exact Stage90 Macro Dice used by the frozen consequence-label code."""
    pred = np.asarray(prediction)
    truth = np.asarray(target)
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("prediction and target must be equal-size 2D class maps")
    scores = []
    for class_id in (1, 2):
        p, g = pred == class_id, truth == class_id
        denominator = int(p.sum() + g.sum())
        scores.append((2.0 * np.logical_and(p, g).sum() / denominator)
                      if denominator else 1.0)
    return float(np.mean(scores))


def memory_swap_utility(base_hard: np.ndarray, swapped_hard: np.ndarray,
                        target_gt: np.ndarray) -> float:
    """Immediate, per-query consequence; not a long-horizon Oracle return."""
    return macro_dice(swapped_hard, target_gt) - macro_dice(base_hard, target_gt)


def lvc_local_gain(base_hard: np.ndarray, branch_hard: np.ndarray,
                   region_mask: np.ndarray, target_gt: np.ndarray) -> float:
    """Exact whole-image Macro Dice delta after the specified local edit."""
    base = np.asarray(base_hard)
    branch = np.asarray(branch_hard)
    region = np.asarray(region_mask, dtype=bool)
    if base.shape != branch.shape or base.shape != region.shape:
        raise ValueError("LVC local edit arrays must have identical shapes")
    changed = base.copy()
    changed[region] = branch[region]
    return macro_dice(changed, target_gt) - macro_dice(base, target_gt)


def runtime_feature_names(row: dict) -> list[str]:
    return sorted(key for key in row if key not in {
        "sample_id", "occurrence_id", "action_id", "physical_image_id", "domain",
        "flow_id", "stream_index", "timestamp", "action", "region_id",
        "pre_state_sha256", "candidate_state_sha256", "teacher_id",
        "source_checkpoint_sha256", "augmentation_id", "outer_fold",
        "feature_vector_sha256", "label", "label_value", "label_formula",
        "gt_path", "gt_sha256", "base_macro_dice", "candidate_macro_dice",
    })


def validate_runtime_features(features: dict[str, float], expected_dim: int) -> None:
    names = list(features)
    if len(names) != expected_dim:
        raise ValueError(f"feature dimension mismatch: {len(names)} != {expected_dim}")
    if len(set(names)) != len(names):
        raise ValueError("duplicate feature name")
    bad = [name for name in names
           if any(token in name.lower() for token in FORBIDDEN_FEATURE_TOKENS)]
    if bad:
        raise ValueError(f"forbidden GT/outcome fields in X: {bad}")
    values = np.asarray([features[name] for name in names], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite runtime feature")


def validate_labeled_record(record: dict, expected_dim: int) -> None:
    if record.get("domain") not in ALLOWED_DOMAINS:
        raise ValueError(f"non-A/B sample domain: {record.get('domain')}")
    if not record.get("physical_image_id"):
        raise ValueError("missing physical image identity")
    if record.get("future_state_used") is not False:
        raise ValueError("future state must not be used in decision-time features")
    if record.get("online_gt_read") is not False:
        raise ValueError("GT read by the online feature/action path")
    features = record.get("features")
    if not isinstance(features, dict):
        raise ValueError("features must be a named mapping")
    validate_runtime_features(features, expected_dim)
    if record.get("feature_vector_sha256") != vector_sha256(features):
        raise ValueError("feature vector hash mismatch")
    if record.get("label_source") != "AB_GT_OFFLINE_ONLY":
        raise ValueError("label source is not explicitly A/B GT")
    if record.get("gt_sha256") is None:
        raise ValueError("missing offline GT provenance hash")


def vector_sha256(features: dict[str, float]) -> str:
    payload = [(name, float(features[name])) for name in sorted(features)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"),
                                   allow_nan=False).encode()).hexdigest()


def validate_grouped_folds(records: Iterable[dict], group_to_fold: dict[str, int],
                           expected_folds: int = 5) -> None:
    seen: dict[str, int] = {}
    for record in records:
        group = str(record["physical_image_id"])
        fold = int(group_to_fold[group])
        if group in seen and seen[group] != fold:
            raise ValueError(f"physical image crosses folds: {group}")
        seen[group] = fold
    if set(group_to_fold.values()) != set(range(expected_folds)):
        raise ValueError("fold mapping must contain every configured fold")


def validate_memory_candidate_family(candidates: list[dict]) -> None:
    """Require candidates from one frozen query state and legal KEEP/SWAP actions."""
    if not candidates:
        return
    pre_states = {x.get("pre_state_sha256") for x in candidates}
    occurrences = {x.get("occurrence_id") for x in candidates}
    if len(pre_states) != 1 or None in pre_states:
        raise ValueError("counterfactual candidates do not share one pre-action state")
    if len(occurrences) != 1 or None in occurrences:
        raise ValueError("counterfactual candidates mix query occurrences")
    for candidate in candidates:
        action = candidate.get("action")
        if action not in MEMORY_ACTIONS:
            raise ValueError(f"illegal Memory action: {action}")
        if action == "SWAP" and not candidate.get("swap_definition"):
            raise ValueError("SWAP is missing outgoing/incoming legal definition")
        if candidate.get("candidate_branch_isolated") is not True:
            raise ValueError("candidate was not evaluated from the shared immutable decision-time state")


def validate_lvc_candidate_family(candidates: list[dict]) -> None:
    if not candidates:
        return
    pre_states = {x.get("pre_state_sha256") for x in candidates}
    if len(pre_states) != 1 or None in pre_states:
        raise ValueError("LVC candidates do not share one frozen pre-edit state")
    for candidate in candidates:
        if candidate.get("action") not in LVC_ACTIONS:
            raise ValueError(f"illegal LVC action: {candidate.get('action')}")
        if not candidate.get("region_id") or not candidate.get("region_mask_sha256"):
            raise ValueError("LVC local edit lacks region provenance")
        if candidate.get("candidate_branch_isolated") is not True:
            raise ValueError("LVC candidate was not evaluated from the shared immutable pre-edit state")
