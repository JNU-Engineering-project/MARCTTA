"""P3-pro protected utility memory and reliability-aware retrieval.

P3-pro keeps the frozen low-discrepancy CCD and anatomy gates. It fixes the
causal gap in core P3 by letting memory utility affect retrieval as well as
full-pool replacement. No target labels, metrics, or domain identifiers enter.
"""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

P3_PRO_POLICY = "p3_protected_utility"


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=1, eps=1e-12)


def _novelty(candidate: torch.Tensor, bank: torch.Tensor) -> float:
    if bank.numel() == 0:
        return 1.0
    sim = (_norm(candidate) @ _norm(bank).t()).max()
    return float((1.0 - sim).clamp(0.0, 1.0).item())


def _diversity(bank: torch.Tensor) -> torch.Tensor:
    n = int(bank.shape[0])
    if n == 0:
        return torch.empty(0, device=bank.device, dtype=bank.dtype)
    if n == 1:
        return torch.ones(1, device=bank.device, dtype=bank.dtype)
    sim = _norm(bank) @ _norm(bank).t()
    sim.fill_diagonal_(-1.0)
    return (1.0 - sim.max(1).values).clamp(0.0, 1.0)


def p3_pro_retrieve(
    query: torch.Tensor,
    bank: torch.Tensor,
    quality: torch.Tensor,
    age: torch.Tensor,
    top_k: int = 5,
    candidate_multiplier: int = 2,
    quality_weight: float = 0.75,
    diversity_weight: float = 0.25,
    staleness_weight: float = 0.10,
    age_horizon: float = 400.0,
    similarity_floor: float = 0.0,
    temperature: float = 8.0,
):
    """Two-stage retrieval: raw-cosine shortlist, then utility ranking.

    The candidate shortlist is bounded to ``candidate_multiplier*top_k``.
    Utility combines similarity, reliability rank, novelty and bounded age.
    Memory mass is c_bar and query mass is 1-c_bar, so coefficients sum to one.
    """
    if bank.numel() == 0:
        return query, None, 0.0, None, {
            "retrieval_mode": P3_PRO_POLICY,
            "fallback": True, "reason": "empty_pool", "candidate_count": 0,
            "coefficient_sum": 1.0,
        }
    if query.ndim != 2 or bank.ndim != 2:
        raise ValueError("query and bank must be rank-2")
    if bank.shape[0] != quality.numel() or bank.shape[0] != age.numel():
        raise ValueError("memory metadata length mismatch")
    if top_k <= 0 or candidate_multiplier <= 0 or age_horizon <= 0 or temperature <= 0:
        raise ValueError("invalid retrieval parameters")
    similarities = F.cosine_similarity(query.unsqueeze(1), bank.unsqueeze(0), dim=2)[0]
    shortlist_n = min(int(bank.shape[0]), int(top_k) * int(candidate_multiplier))
    shortlist = similarities.argsort(descending=True)[:shortlist_n]
    sim_s = similarities[shortlist]
    q_s = quality[shortlist].clamp(0.0, 1.0)
    age_s = (age[shortlist] / float(age_horizon)).clamp(0.0, 1.0)
    div_s = _diversity(bank[shortlist])
    utility_s = ((sim_s + 1.0) * 0.5 + float(quality_weight) * q_s
                 + float(diversity_weight) * div_s
                 - float(staleness_weight) * age_s)
    # Deterministic tie break; source order is never target-label dependent.
    tie = torch.arange(shortlist_n, device=utility_s.device,
                       dtype=utility_s.dtype) * 1e-8
    chosen_local = (utility_s + tie).argsort(descending=True)[:min(int(top_k), shortlist_n)]
    chosen = shortlist[chosen_local].view(1, -1)
    sim_k = similarities[chosen[0]]
    q_k = quality[chosen[0]].clamp(0.0, 1.0)
    age_k = (age[chosen[0]] / float(age_horizon)).clamp(0.0, 1.0)
    div_k = _diversity(bank[chosen[0]])
    utility_k = ((sim_k + 1.0) * 0.5 + float(quality_weight) * q_k
                 + float(diversity_weight) * div_k
                 - float(staleness_weight) * age_k)
    c_bar = float(sim_k.mean().clamp(0.0, 1.0).item())
    trace = {
        "retrieval_mode": P3_PRO_POLICY, "fallback": False,
        "reason": "utility_retrieval", "candidate_count": shortlist_n,
        "selected_indices": chosen[0].detach().cpu().tolist(),
        "selected_similarities": sim_k.detach().cpu().tolist(),
        "selected_utilities": utility_k.detach().cpu().tolist(),
    }
    if c_bar <= float(similarity_floor):
        trace["fallback"] = True
        trace["reason"] = "similarity_floor"
        trace["coefficient_sum"] = 1.0
        return query, None, c_bar, None, trace
    logits = (float(temperature) * sim_k + float(quality_weight) * q_k
              + float(diversity_weight) * div_k - float(staleness_weight) * age_k)
    weights = c_bar * torch.softmax(logits, dim=0)
    mixed = query * (1.0 - c_bar)
    for i in range(int(chosen.shape[1])):
        mixed = mixed + bank[chosen[:, i]] * weights[i]
    if not torch.isfinite(mixed).all():
        raise RuntimeError("nonfinite P3-pro retrieval output")
    trace["coefficient_sum"] = (1.0 - c_bar) + float(weights.sum().item())
    return mixed, chosen, c_bar, weights, trace


class P3ProMemoryPool(nn.Module):
    """Fixed-capacity utility memory with retrieval-aware protection.

    CCD/anatomy admission remains outside this class. This class only stores
    admitted candidates, replaces the lowest-utility incumbent, and retrieves
    a reliability-aware subset for SABE/SFF.
    """
    def __init__(self, device: torch.device, max_length: int = 40,
                 quality_weight: float = 1.0, diversity_weight: float = 0.20,
                 recency_weight: float = 0.10, age_horizon: float = 400.0,
                 replacement_margin: float = 0.0,
                 retrieval_quality_weight: float = 0.75,
                 retrieval_diversity_weight: float = 0.25,
                 retrieval_staleness_weight: float = 0.10,
                 retrieval_candidate_multiplier: int = 2,
                 retrieval_similarity_floor: float = 0.0,
                 retrieval_temperature: float = 8.0):
        super().__init__()
        if max_length <= 0 or age_horizon <= 0 or retrieval_candidate_multiplier <= 0:
            raise ValueError("invalid P3-pro memory configuration")
        self.max_length = int(max_length)
        self.quality_weight = float(quality_weight)
        self.diversity_weight = float(diversity_weight)
        self.recency_weight = float(recency_weight)
        self.age_horizon = float(age_horizon)
        self.replacement_margin = float(replacement_margin)
        self.retrieval_quality_weight = float(retrieval_quality_weight)
        self.retrieval_diversity_weight = float(retrieval_diversity_weight)
        self.retrieval_staleness_weight = float(retrieval_staleness_weight)
        self.retrieval_candidate_multiplier = int(retrieval_candidate_multiplier)
        self.retrieval_similarity_floor = float(retrieval_similarity_floor)
        self.retrieval_temperature = float(retrieval_temperature)
        self.feature_bank = torch.empty(0, device=device)
        self.image_bank = torch.empty(0, device=device)
        self.mask_bank = torch.empty(0, device=device)
        self.quality_bank = torch.empty(0, device=device)
        self.age_bank = torch.empty(0, device=device)
        self.name_list: list[str] = []
        self.pending_feature: Optional[torch.Tensor] = None
        self.pending_image: Optional[torch.Tensor] = None
        self.pending_mask: Optional[torch.Tensor] = None
        self.pending_name: Optional[str] = None
        self.pending_quality: Optional[float] = None
        self.stream_age = 0
        self._reset_case_diagnostics()

    def _reset_case_diagnostics(self):
        self.last_admitted = 0
        self.last_policy_evaluated = 0
        self.last_candidate_quality = None
        self.last_candidate_novelty = None
        self.last_candidate_utility = None
        self.last_min_utility = None
        self.last_victim = -1
        self.last_victim_name = ""
        self.last_retrieval_names = []
        self.last_retrieval_similarities = []
        self.last_retrieval_qualities = []
        self.last_retrieval_utilities = []
        self.last_mean_similarity = 0.0
        self.last_retrieval_weight_sum = 0.0
        self.last_retrieval_fallback = False
        self.last_retrieval_reason = "empty_pool"
        self.last_retrieval_candidate_count = 0
        self.last_retrieval_coefficient_sum = 1.0

    def begin_case(self):
        self.stream_age += 1
        if self.age_bank.numel():
            self.age_bank = self.age_bank + 1.0
        self.abort_pending()
        self._reset_case_diagnostics()

    def get_pool_feature(self, x: torch.Tensor, mask=None, top_k: int = 5):
        mixed, selected, mean_sim, weights, trace = p3_pro_retrieve(
            x, self.feature_bank, self.quality_bank, self.age_bank,
            top_k=top_k, candidate_multiplier=self.retrieval_candidate_multiplier,
            quality_weight=self.retrieval_quality_weight,
            diversity_weight=self.retrieval_diversity_weight,
            staleness_weight=self.retrieval_staleness_weight,
            age_horizon=self.age_horizon,
            similarity_floor=self.retrieval_similarity_floor,
            temperature=self.retrieval_temperature)
        self.last_mean_similarity = float(mean_sim)
        self.last_retrieval_fallback = bool(trace.get("fallback", False))
        self.last_retrieval_reason = str(trace.get("reason", "unknown"))
        self.last_retrieval_candidate_count = int(trace.get("candidate_count", 0))
        self.last_retrieval_coefficient_sum = float(trace.get("coefficient_sum", 1.0))
        self.last_retrieval_similarities = list(trace.get("selected_similarities", []))
        self.last_retrieval_utilities = list(trace.get("selected_utilities", []))
        if selected is None:
            self.last_retrieval_names = []
            self.last_retrieval_qualities = []
            self.last_retrieval_weight_sum = 0.0
            return x, x, None, None, int(self.feature_bank.shape[0])
        indices = selected[0].detach().cpu().tolist()
        self.last_retrieval_names = [self.name_list[i] for i in indices]
        self.last_retrieval_qualities = [float(self.quality_bank[i].item()) for i in indices]
        self.last_retrieval_weight_sum = float(weights.sum().item())
        return (mixed, self.feature_bank[selected], self.image_bank[selected],
                self.mask_bank[selected], int(self.feature_bank.shape[0]))

    def update_feature_pool(self, feature: torch.Tensor):
        feature = feature.detach()
        if feature.ndim == 1:
            feature = feature.unsqueeze(0)
        self.pending_feature = feature.mean(0, keepdim=True).clone()

    def update_image_pool(self, image: torch.Tensor):
        self.pending_image = image.detach().clone()

    def update_mask_pool(self, mask: torch.Tensor):
        self.pending_mask = mask.detach().clone()

    def update_name_pool(self, name: str):
        self.pending_name = str(name)
        self._commit_pending()

    def _retention_utilities(self):
        staleness = (self.age_bank / self.age_horizon).clamp(0.0, 1.0)
        return (self.quality_weight * self.quality_bank
                + self.diversity_weight * _diversity(self.feature_bank)
                - self.recency_weight * staleness)

    def _append(self, quality: float):
        if self.feature_bank.numel() == 0:
            self.feature_bank = self.pending_feature.clone()
            self.image_bank = self.pending_image.clone()
            self.mask_bank = self.pending_mask.clone()
        else:
            self.feature_bank = torch.cat([self.feature_bank, self.pending_feature], 0)
            self.image_bank = torch.cat([self.image_bank, self.pending_image], 0)
            self.mask_bank = torch.cat([self.mask_bank, self.pending_mask], 0)
        self.quality_bank = torch.cat([self.quality_bank,
            torch.tensor([quality], device=self.pending_feature.device)])
        self.age_bank = torch.cat([self.age_bank,
            torch.zeros(1, device=self.pending_feature.device)])
        self.name_list.append(str(self.pending_name))
        self.last_admitted = 1

    def _replace(self, victim: int, quality: float):
        self.last_victim_name = self.name_list[victim]
        self.feature_bank[victim] = self.pending_feature[0]
        self.image_bank[victim] = self.pending_image[0]
        self.mask_bank[victim] = self.pending_mask[0]
        self.quality_bank[victim] = quality
        self.age_bank[victim] = 0.0
        self.name_list[victim] = str(self.pending_name)
        self.last_victim = int(victim)
        self.last_admitted = 1

    def _commit_pending(self):
        if any(v is None for v in (self.pending_feature, self.pending_image,
                                   self.pending_mask, self.pending_name,
                                   self.pending_quality)):
            raise RuntimeError("incomplete P3-pro memory transaction")
        if not all(torch.isfinite(v).all() for v in
                   (self.pending_feature, self.pending_image, self.pending_mask)):
            raise RuntimeError("nonfinite P3-pro memory candidate")
        quality = float(min(1.0, max(0.0, float(self.pending_quality))))
        novelty = _novelty(self.pending_feature, self.feature_bank)
        self.last_policy_evaluated = 1
        self.last_candidate_quality = quality
        self.last_candidate_novelty = novelty
        if int(self.feature_bank.shape[0]) < self.max_length:
            self._append(quality)
            self.abort_pending()
            return
        utility = self._retention_utilities()
        victim = int(torch.argmin(utility).item())
        candidate_utility = self.quality_weight * quality + self.diversity_weight * novelty
        self.last_candidate_utility = float(candidate_utility)
        self.last_min_utility = float(utility[victim].item())
        if candidate_utility > self.last_min_utility + self.replacement_margin:
            self._replace(victim, quality)
        self.abort_pending()

    def abort_pending(self):
        self.pending_feature = self.pending_image = self.pending_mask = None
        self.pending_name = self.pending_quality = None

    def diagnostics(self):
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
            "retrieval_utilities": list(self.last_retrieval_utilities),
            "retrieval_mode": P3_PRO_POLICY,
            "retrieval_fallback": bool(self.last_retrieval_fallback),
            "retrieval_reason": self.last_retrieval_reason,
            "retrieval_candidate_count": int(self.last_retrieval_candidate_count),
            "retrieval_coefficient_sum": float(self.last_retrieval_coefficient_sum),
            "mean_similarity": float(self.last_mean_similarity),
            "retrieval_weight_sum": float(self.last_retrieval_weight_sum),
            "pool_size": int(self.feature_bank.shape[0]) if self.feature_bank.ndim else 0,
            "stream_age": int(self.stream_age),
        }
