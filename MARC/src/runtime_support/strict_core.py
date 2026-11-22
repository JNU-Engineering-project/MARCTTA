#!/usr/bin/env python3
"""Causally isolated CCD controllers and SFT memory policies.

This module never reads target labels.  P2 changes only the CCD controller;
P3 changes only the replacement rule.  Retrieval is shared by every arm and
implements the corrected Stage9/paper SFF algebra exactly.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F


CCD_MODES = (
    "legacy_stage9",
    "random200_shared",
    "low_discrepancy200",
    "full_code",
    "full_paper",
    "class_balanced",
    "counterfactual",
)
MEMORY_POLICIES = (
    "fifo",
    "quality",
    "quality_diversity",
    "quality_diversity_recency",
)


def _seed_for_case(sampling_seed: int, case_index: int) -> int:
    """CPU RNG seed independent of model/GPU RNG."""
    return int((int(sampling_seed) * 1_000_003 + int(case_index) * 97_409)
               % (2**63 - 1))


def random_indices(length: int, count: int, sampling_seed: int,
                   case_index: int, device: torch.device) -> torch.Tensor:
    count = min(int(count), int(length))
    if count <= 0:
        raise ValueError("cannot sample an empty tensor")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_seed_for_case(sampling_seed, case_index))
    return torch.randperm(int(length), generator=generator)[:count].to(device)


def legacy_random_indices(length: int, count: int,
                          device: torch.device) -> torch.Tensor:
    """Reproduce corrected Stage9's global CPU torch.randperm trace."""
    count = min(int(count), int(length))
    if count <= 0:
        raise ValueError("cannot sample an empty tensor")
    return torch.randperm(int(length))[:count].to(device)


def _radical_inverse(value: int, base: int) -> float:
    result, factor = 0.0, 1.0 / float(base)
    while value:
        value, digit = divmod(value, base)
        result += digit * factor
        factor /= float(base)
    return result


def low_discrepancy_indices(height: int, width: int, count: int,
                            pattern_seed: int,
                            device: torch.device) -> torch.Tensor:
    """Seed-rotated 2-D Halton points with deterministic collision repair."""
    height, width, count = int(height), int(width), int(count)
    if min(height, width, count) <= 0:
        raise ValueError("height, width and count must be positive")
    count = min(count, height * width)
    shift_y = ((int(pattern_seed) * 2_654_435_761) % 1_000_003) / 1_000_003.0
    shift_x = ((int(pattern_seed) * 2_246_822_519 + 17) % 1_000_033) / 1_000_033.0
    used: set[int] = set()
    values: list[int] = []
    point = 1
    while len(values) < count:
        row = int(((_radical_inverse(point, 2) + shift_y) % 1.0) * height)
        col = int(((_radical_inverse(point, 3) + shift_x) % 1.0) * width)
        index = min(row, height - 1) * width + min(col, width - 1)
        while index in used:
            index = (index + 1) % (height * width)
        used.add(index)
        values.append(index)
        point += 1
    return torch.tensor(values, dtype=torch.long, device=device)


def sampling_signature(indices: torch.Tensor | None, mode: str) -> str:
    if indices is None:
        return mode + ":all"
    payload = indices.detach().cpu().to(torch.int64).numpy().tobytes()
    return mode + ":" + hashlib.sha256(payload).hexdigest()[:16]


def correlation_entropy(prob: torch.Tensor,
                        indices: torch.Tensor | None,
                        normalize_pixels: bool,
                        reduction: str = "mean") -> float:
    """Compute CCD without target labels.

    ``mean`` matches public code. ``sum`` matches Eq. (5) in the paper.
    """
    if prob.ndim != 4 or prob.shape[0] != 1:
        raise ValueError("expected probabilities with shape [1,C,H,W]")
    sample = prob.permute(0, 2, 3, 1).reshape(-1, prob.shape[1])
    if indices is not None:
        sample = sample[indices]
    if normalize_pixels:
        sample = F.normalize(sample, dim=1)
    correlation = F.softmax(sample.t().matmul(sample), dim=1)
    row_entropy = -(correlation * correlation.clamp_min(1e-6).log()).sum(1)
    if reduction == "mean":
        value = float(row_entropy.mean().item())
    elif reduction == "sum":
        value = float(row_entropy.sum().item())
    else:
        raise ValueError("unknown CCD reduction: " + reduction)
    if not math.isfinite(value):
        raise RuntimeError("nonfinite CCD")
    return value


def class_balanced_indices(prob: torch.Tensor,
                           per_class: int = 64) -> tuple[torch.Tensor, float]:
    """Select high-confidence pseudo-pixels equally from present classes."""
    flat = prob.permute(0, 2, 3, 1).reshape(-1, prob.shape[1])
    pseudo = flat.argmax(1)
    selected: list[torch.Tensor] = []
    missing = 0
    for label in range(prob.shape[1]):
        candidates = torch.nonzero(pseudo == label, as_tuple=False).flatten()
        if candidates.numel() == 0:
            missing += 1
            continue
        keep = min(int(per_class), int(candidates.numel()))
        confidence = flat[candidates, label]
        selected.append(candidates[torch.argsort(confidence, descending=True)[:keep]])
    if not selected:
        fallback = low_discrepancy_indices(
            prob.shape[2], prob.shape[3], per_class, 0, prob.device)
        return fallback, 1.0
    return torch.cat(selected), float(missing / prob.shape[1])


def _view_instability(probs: Sequence[torch.Tensor],
                      consensus: torch.Tensor,
                      indices: torch.Tensor) -> tuple[float, float, float]:
    if len(probs) <= 1:
        return 0.0, 0.0, 0.0
    reference = consensus.permute(0, 2, 3, 1).reshape(-1, consensus.shape[1])[indices]
    reference_class = reference.argmax(1)
    js_values: list[float] = []
    hard_values: list[float] = []
    for prob in probs[1:]:
        sample = prob.permute(0, 2, 3, 1).reshape(-1, prob.shape[1])[indices]
        midpoint = 0.5 * (sample + reference)
        js = 0.5 * (
            (sample * (sample.clamp_min(1e-6).log() -
                       midpoint.clamp_min(1e-6).log())).sum(1) +
            (reference * (reference.clamp_min(1e-6).log() -
                          midpoint.clamp_min(1e-6).log())).sum(1)
        ).mean() / math.log(max(2, prob.shape[1]))
        js_values.append(float(js.clamp(0.0, 1.0).item()))
        hard_values.append(float((sample.argmax(1) != reference_class).float().mean().item()))
    view_js = float(sum(js_values) / len(js_values))
    hard = float(sum(hard_values) / len(hard_values))
    return view_js, hard, 0.5 * (view_js + hard)


def compute_ccd(probs: Sequence[torch.Tensor], mode: str,
                sampling_seed: int, case_index: int,
                points: int = 200, per_class: int = 64) -> dict:
    """Return a fresh, label-free CCD diagnostic record for one case."""
    if mode not in CCD_MODES:
        raise ValueError("unknown CCD mode: " + mode)
    if not probs:
        raise ValueError("at least one probability view is required")
    original = probs[0]
    height, width = int(original.shape[2]), int(original.shape[3])
    length = height * width
    indices: torch.Tensor | None
    missing_fraction = 0.0
    view_js = hard = instability = 0.0

    if mode == "legacy_stage9":
        indices = legacy_random_indices(length, points, original.device)
        score = correlation_entropy(original, indices, True, "mean")
    elif mode == "random200_shared":
        indices = random_indices(length, points, sampling_seed,
                                 case_index, original.device)
        score = correlation_entropy(original, indices, True, "mean")
    elif mode == "low_discrepancy200":
        indices = low_discrepancy_indices(height, width, points,
                                          sampling_seed + case_index,
                                          original.device)
        score = correlation_entropy(original, indices, True, "mean")
    elif mode == "full_code":
        indices = None
        score = correlation_entropy(original, None, True, "mean")
    elif mode == "full_paper":
        indices = None
        score = correlation_entropy(original, None, False, "sum")
    else:
        consensus = torch.stack(list(probs)).mean(0)
        indices, missing_fraction = class_balanced_indices(consensus, per_class)
        balanced = [correlation_entropy(item, indices, True, "mean")
                    for item in probs]
        balanced_ccd = float(sum(balanced) / len(balanced))
        if mode == "class_balanced":
            score = missing_fraction + (1.0 - missing_fraction) * balanced_ccd
        else:
            view_js, hard, instability = _view_instability(
                probs, consensus, indices)
            coverage_adjusted = (missing_fraction +
                                 (1.0 - missing_fraction) * balanced_ccd)
            score = 0.5 * coverage_adjusted + 0.5 * instability

    record = {
        "score": float(score),
        "sampling_signature": sampling_signature(indices, mode),
        "sample_count": int(length if indices is None else indices.numel()),
        "missing_class_fraction": float(missing_fraction),
        "view_js": float(view_js),
        "hard_disagreement": float(hard),
        "counterfactual_instability": float(instability),
    }
    if not all(math.isfinite(float(value)) for key, value in record.items()
               if key != "sampling_signature"):
        raise RuntimeError("nonfinite CCD diagnostic")
    return record


def rank_quality(score: float, prior_history: Iterable[float]) -> float:
    """Map lower-is-better CCD to a common empirical [0,1] quality rank."""
    history = [float(item) for item in prior_history]
    if not history:
        return 0.5
    better_or_equal = sum(float(score) <= item for item in history)
    return float((better_or_equal + 0.5) / (len(history) + 1.0))


def rolling_admission(score: float, history: list[float], max_length: int,
                      threshold: float) -> bool:
    """Correct in-place L-bounded Stage9 percentile rule."""
    history.append(float(score))
    if len(history) > int(max_length):
        del history[:-int(max_length)]
    ordered = sorted(history)
    count = int(len(ordered) * (1.0 - float(threshold)))
    return count > 0 and float(score) <= ordered[count - 1]


def stage9_retrieve(query: torch.Tensor, bank: torch.Tensor,
                    top_k: int) -> tuple[torch.Tensor, torch.Tensor | None,
                                         float, torch.Tensor | None]:
    """Exact corrected Stage9 SFF: coefficients always sum to one."""
    if bank.numel() == 0:
        return query, None, 0.0, None
    similarities = F.cosine_similarity(
        query.unsqueeze(1), bank.unsqueeze(0), dim=2)
    count = min(int(top_k), int(bank.shape[0]))
    selected = similarities.argsort(dim=1, descending=True)[:, :count]
    selected_sim = similarities[0, selected[0]]
    mean_similarity = selected_sim.mean()
    weights = mean_similarity * torch.softmax(selected_sim, dim=0)
    mixed = query * (1.0 - mean_similarity)
    for index in range(count):
        mixed = mixed + bank[selected[:, index]] * weights[index]
    return mixed, selected, float(mean_similarity.item()), weights


class StrictMemoryPool(torch.nn.Module):
    """One synchronized pool; only its frozen replacement policy may vary."""

    def __init__(self, device: torch.device, policy: str = "fifo",
                 max_length: int = 40, quality_weight: float = 1.0,
                 diversity_weight: float = 0.20,
                 recency_weight: float = 0.10,
                 age_horizon: float = 400.0,
                 replacement_margin: float = 0.0):
        super().__init__()
        if policy not in MEMORY_POLICIES:
            raise ValueError("unknown memory policy: " + policy)
        if max_length <= 0 or age_horizon <= 0:
            raise ValueError("invalid memory capacity or age horizon")
        self.policy = policy
        self.max_length = int(max_length)
        self.quality_weight = float(quality_weight)
        self.diversity_weight = float(diversity_weight)
        self.recency_weight = float(recency_weight)
        self.age_horizon = float(age_horizon)
        self.replacement_margin = float(replacement_margin)
        self.feature_bank = torch.empty(0, device=device)
        self.image_bank = torch.empty(0, device=device)
        self.mask_bank = torch.empty(0, device=device)
        self.quality_bank = torch.empty(0, device=device)
        self.age_bank = torch.empty(0, device=device)
        self.name_list: list[str] = []
        self.pending_feature: torch.Tensor | None = None
        self.pending_image: torch.Tensor | None = None
        self.pending_mask: torch.Tensor | None = None
        self.pending_name: str | None = None
        self.pending_quality: float | None = None
        self.stream_age = 0
        self._reset_case_diagnostics()

    def _reset_case_diagnostics(self) -> None:
        self.last_admitted = 0
        self.last_policy_evaluated = 0
        self.last_candidate_quality: float | None = None
        self.last_candidate_novelty: float | None = None
        self.last_candidate_utility: float | None = None
        self.last_min_utility: float | None = None
        self.last_victim = -1
        self.last_victim_name = ""
        self.last_retrieval_names: list[str] = []
        self.last_retrieval_similarities: list[float] = []
        self.last_retrieval_qualities: list[float] = []
        self.last_mean_similarity = 0.0
        self.last_retrieval_weight_sum = 0.0

    def begin_case(self) -> None:
        self.stream_age += 1
        if self.age_bank.numel():
            self.age_bank = self.age_bank + 1.0
        self.abort_pending()
        self._reset_case_diagnostics()

    def get_pool_feature(self, x: torch.Tensor, mask=None, top_k: int = 5):
        mixed, selected, mean_similarity, weights = stage9_retrieve(
            x, self.feature_bank, top_k)
        if selected is None:
            return x, x, None, None, 0
        indices = selected[0].detach().cpu().tolist()
        similarities = F.cosine_similarity(
            x.unsqueeze(1), self.feature_bank.unsqueeze(0), dim=2)[0, selected[0]]
        self.last_retrieval_names = [self.name_list[index] for index in indices]
        self.last_retrieval_similarities = [float(item) for item in similarities.detach().cpu()]
        self.last_retrieval_qualities = [float(self.quality_bank[index].item())
                                         for index in indices]
        self.last_mean_similarity = mean_similarity
        self.last_retrieval_weight_sum = float(weights.sum().item())
        return (mixed, self.feature_bank[selected], self.image_bank[selected],
                self.mask_bank[selected], int(self.feature_bank.shape[0]))

    def update_feature_pool(self, feature: torch.Tensor) -> None:
        feature = feature.detach()
        if feature.ndim == 1:
            feature = feature.unsqueeze(0)
        self.pending_feature = feature.mean(0, keepdim=True).clone()

    def update_image_pool(self, image: torch.Tensor) -> None:
        self.pending_image = image.detach().clone()

    def update_mask_pool(self, mask: torch.Tensor) -> None:
        self.pending_mask = mask.detach().clone()

    def update_name_pool(self, name: str) -> None:
        self.pending_name = str(name)
        self._commit_pending()

    def _novelty(self, candidate: torch.Tensor,
                 bank: torch.Tensor | None = None) -> float:
        bank = self.feature_bank if bank is None else bank
        if bank.numel() == 0:
            return 1.0
        candidate = F.normalize(candidate, dim=1)
        bank = F.normalize(bank, dim=1)
        return float((1.0 - (candidate @ bank.t()).max()).clamp(0.0, 1.0).item())

    def _incumbent_novelty(self) -> torch.Tensor:
        count = int(self.feature_bank.shape[0])
        if count <= 1:
            return torch.ones(count, device=self.quality_bank.device)
        bank = F.normalize(self.feature_bank, dim=1)
        similarity = bank @ bank.t()
        similarity.fill_diagonal_(-1.0)
        return (1.0 - similarity.max(1).values).clamp(0.0, 1.0)

    def _utilities(self) -> torch.Tensor:
        diversity = self._incumbent_novelty()
        staleness = (self.age_bank / self.age_horizon).clamp(0.0, 1.0)
        diversity_weight = (self.diversity_weight
                            if self.policy != "quality" else 0.0)
        recency_weight = (self.recency_weight
                          if self.policy == "quality_diversity_recency" else 0.0)
        return (self.quality_weight * self.quality_bank +
                diversity_weight * diversity - recency_weight * staleness)

    def _append(self, quality: float) -> None:
        if self.feature_bank.numel() == 0:
            self.feature_bank = self.pending_feature.clone()
            self.image_bank = self.pending_image.clone()
            self.mask_bank = self.pending_mask.clone()
        else:
            self.feature_bank = torch.cat([self.feature_bank, self.pending_feature], dim=0)
            self.image_bank = torch.cat([self.image_bank, self.pending_image], dim=0)
            self.mask_bank = torch.cat([self.mask_bank, self.pending_mask], dim=0)
        self.quality_bank = torch.cat([
            self.quality_bank,
            torch.tensor([quality], device=self.pending_feature.device),
        ])
        self.age_bank = torch.cat([
            self.age_bank,
            torch.zeros(1, device=self.pending_feature.device),
        ])
        self.name_list.append(str(self.pending_name))
        self.last_admitted = 1

    def _replace(self, victim: int, quality: float) -> None:
        self.last_victim_name = self.name_list[victim]
        self.feature_bank[victim] = self.pending_feature[0]
        self.image_bank[victim] = self.pending_image[0]
        self.mask_bank[victim] = self.pending_mask[0]
        self.quality_bank[victim] = quality
        self.age_bank[victim] = 0.0
        self.name_list[victim] = str(self.pending_name)
        self.last_victim = int(victim)
        self.last_admitted = 1

    def _commit_pending(self) -> None:
        if any(item is None for item in (
                self.pending_feature, self.pending_image, self.pending_mask,
                self.pending_name, self.pending_quality)):
            raise RuntimeError("incomplete strict memory transaction")
        quality = float(min(1.0, max(0.0, float(self.pending_quality))))
        novelty = self._novelty(self.pending_feature)
        self.last_policy_evaluated = 1
        self.last_candidate_quality = quality
        self.last_candidate_novelty = novelty
        if int(self.feature_bank.shape[0]) < self.max_length:
            self._append(quality)
            self.abort_pending()
            return
        if self.policy == "fifo":
            self.last_victim_name = self.name_list[0]
            self.feature_bank = self.feature_bank[1:]
            self.image_bank = self.image_bank[1:]
            self.mask_bank = self.mask_bank[1:]
            self.quality_bank = self.quality_bank[1:]
            self.age_bank = self.age_bank[1:]
            self.name_list = self.name_list[1:]
            self.last_victim = 0
            self._append(quality)
            self.abort_pending()
            return
        utilities = self._utilities()
        victim = int(torch.argmin(utilities).item())
        diversity_weight = (self.diversity_weight
                            if self.policy != "quality" else 0.0)
        candidate_utility = self.quality_weight * quality + diversity_weight * novelty
        self.last_candidate_utility = float(candidate_utility)
        self.last_min_utility = float(utilities[victim].item())
        if candidate_utility > self.last_min_utility + self.replacement_margin:
            self._replace(victim, quality)
        self.abort_pending()

    def abort_pending(self) -> None:
        self.pending_feature = None
        self.pending_image = None
        self.pending_mask = None
        self.pending_name = None
        self.pending_quality = None

    def diagnostics(self) -> dict:
        return {
            "memory_admitted": int(self.last_admitted),
            "policy_evaluated": int(self.last_policy_evaluated),
            "candidate_quality": self.last_candidate_quality,
            "candidate_novelty": self.last_candidate_novelty,
            "candidate_utility": self.last_candidate_utility,
            "min_pool_utility": self.last_min_utility,
            "victim": int(self.last_victim),
            "victim_name": self.last_victim_name,
            "retrieval_names": list(self.last_retrieval_names),
            "retrieval_similarities": list(self.last_retrieval_similarities),
            "retrieval_qualities": list(self.last_retrieval_qualities),
            "mean_similarity": float(self.last_mean_similarity),
            "retrieval_weight_sum": float(self.last_retrieval_weight_sum),
            "pool_size": int(self.feature_bank.shape[0]) if self.feature_bank.ndim else 0,
            "stream_age": int(self.stream_age),
        }
