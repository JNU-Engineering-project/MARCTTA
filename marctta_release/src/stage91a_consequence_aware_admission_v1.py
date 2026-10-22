#!/usr/bin/env python3
"""Stage91A: leakage-safe consequence-aware admission with real online replay."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "stage91a_consequence_aware_admission_v1"
WORK = OUT / "_work"
CFG = REPO / "configs" / "stage91a_consequence_aware_admission_v1.json"
sys.path.insert(0, str(REPO / "src"))
import stage90_structure_wise_memory_pro_v1 as s90  # noqa: E402
from stage90d_consequence_aware_memory_swap_v1 import anatomy_state, probability_state  # noqa: E402
from stage91a_caa_common import (  # noqa: E402
    admission_decision, assert_online_feature_names, calibration_purged_indices,
    canonical_action, deterministic_group_folds, deterministic_inner_groups,
    future_purged_indices, horizon_utilities, leakage_audit,
    select_admission_threshold, write_quality_counts, write_retention,
)

p3 = s90.p3
EPS = 1e-7
KEYS = ("event_id", "flow", "step", "case_id", "case_group")
METRICS = ("macro", "ring", "cup", "disc", "assd")


def cfg():
    return json.loads(CFG.read_text())


def digest_tensor(value: torch.Tensor) -> str:
    array = value.detach().contiguous().cpu().numpy()
    h = hashlib.sha256(); h.update(str(array.shape).encode("ascii")); h.update(str(array.dtype).encode("ascii")); h.update(array.tobytes())
    return h.hexdigest()


def safe_mean(values) -> float:
    a = np.asarray(list(values), float)
    return float(a.mean()) if a.size else 0.0


def json_clean(value):
    if isinstance(value, dict): return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_clean(v) for v in value]
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_clean(value), indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, rows) -> None:
    rows = list(rows); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(json_clean(rows))


def load_json(path: Path):
    return json.loads(path.read_text())


class MemoryState:
    """Exact global ARC QDR state, independently cloneable for rollouts."""
    def __init__(self, device, capacity=40):
        self.device, self.capacity = device, int(capacity)
        self.features = torch.empty((0, 0), device=device)
        self.images = torch.empty((0, 0, 0, 0), device=device)
        self.quality = torch.empty(0, device=device)
        self.age = torch.empty(0, device=device)
        self.names, self.digests, self.occurrences = [], [], []

    def clone(self):
        other = MemoryState(self.device, self.capacity)
        for name in ("features", "images", "quality", "age"):
            setattr(other, name, getattr(self, name).clone())
        other.names = list(self.names); other.digests = list(self.digests); other.occurrences = list(self.occurrences)
        return other

    def begin_case(self):
        if self.age.numel(): self.age += 1.0

    def size(self): return len(self.names)

    def similarities(self, flat):
        if not self.size(): return torch.empty(0, device=self.device)
        return F.cosine_similarity(flat, self.features, dim=1)

    def selected(self, flat, top_k=5):
        similarity = self.similarities(flat)
        if not similarity.numel(): return torch.empty(0, dtype=torch.long, device=self.device), similarity
        order = torch.argsort(similarity, descending=True, stable=True)
        return order[:min(int(top_k), len(order))], similarity

    def novelty(self, flat, bank=None):
        bank = self.features if bank is None else bank
        if not bank.numel(): return 1.0
        return float((1.0 - (F.normalize(flat, dim=1) @ F.normalize(bank, dim=1).t()).max()).clamp(0, 1).item())

    def incumbent_novelty(self):
        if self.size() <= 1: return torch.ones(self.size(), device=self.device)
        z = F.normalize(self.features, dim=1); similarity = z @ z.t(); similarity.fill_diagonal_(-1)
        return (1.0 - similarity.max(1).values).clamp(0, 1)

    def utilities(self):
        return self.quality + .2 * self.incumbent_novelty() - .1 * (self.age / 400.0).clamp(0, 1)

    def inspect_action(self, case):
        duplicate = case["digest"] in self.digests
        quality = float(case["quality"]); novelty = self.novelty(case["flat"])
        candidate_utility = quality + .2 * novelty
        victim, victim_utility = -1, None
        if self.size() >= self.capacity:
            utilities = self.utilities(); victim = int(torch.argmin(utilities)); victim_utility = float(utilities[victim])
        action, victim = canonical_action(self.size(), self.capacity, duplicate,
                                          candidate_utility, victim_utility, victim)
        return {"action_type": action, "victim": victim,
                "candidate_quality": quality, "candidate_novelty": novelty,
                "candidate_utility": candidate_utility,
                "victim_utility": victim_utility}

    def apply(self, case, inspection):
        action, victim = inspection["action_type"], int(inspection["victim"])
        if action == "DUPLICATE_SUPPRESSED":
            self.occurrences[self.digests.index(case["digest"])] += 1
            return False
        if action not in {"INSERT", "REPLACE"}: return False
        flat, image = case["flat"].clone(), case["image"].clone()
        quality = torch.tensor([float(case["quality"])], device=self.device)
        if action == "INSERT":
            self.features = flat if not self.features.numel() else torch.cat((self.features, flat))
            self.images = image if not self.images.numel() else torch.cat((self.images, image))
            self.quality = torch.cat((self.quality, quality)); self.age = torch.cat((self.age, torch.zeros(1, device=self.device)))
            self.names.append(case["case_id"]); self.digests.append(case["digest"]); self.occurrences.append(1)
        else:
            self.features[victim] = flat[0]; self.images[victim] = image[0]
            self.quality[victim] = quality[0]; self.age[victim] = 0
            self.names[victim] = case["case_id"]; self.digests[victim] = case["digest"]; self.occurrences[victim] = 1
        return True

    def content_hash(self):
        return hashlib.sha256("|".join(self.digests).encode()).hexdigest()


def current_gate(case, cases, step, pool_size, top_k=5):
    threshold = pool_size / top_k if pool_size < top_k else .9
    start = max(0, step - 39); history = sorted(float(x["ccd_score"]) for x in cases[start:step + 1])
    count = int(len(history) * (1.0 - threshold))
    boundary = history[count - 1] if count > 0 else -float("inf")
    ccd = count > 0 and float(case["ccd_score"]) <= boundary
    anatomy = bool(case["anatomy_pass"]) if ccd else False
    return ccd, anatomy, ccd and anatomy, threshold, boundary


@torch.no_grad()
def predict(model, state: MemoryState, case, shape_stats, top_k=5):
    selected, similarity = state.selected(case["flat"], top_k)
    if selected.numel():
        selected_similarity = similarity[selected]
        mixed, _alpha, _weights = s90.sff_mix_from_selection(case["flat"], state.features, selected, selected_similarity)
        batch = torch.cat((case["image"], state.images[selected]), dim=0)
        feature = model.get_feature(batch, loc="med")
        feature[0:1] = mixed.reshape(1, feature.shape[1], feature.shape[2], feature.shape[3])
        candidate = model.get_output(feature, loc="med")[0:1].softmax(1)
    else:
        candidate = case["source"]
    final, anatomy_score, anchor_weight = s90.source_anchor(case["source"], candidate, shape_stats)
    hard = final[0].argmax(0).detach().cpu().numpy().astype(np.uint8)
    return hard, [state.names[int(i)] for i in selected.cpu()], similarity, float(anatomy_score), float(anchor_weight)


def raw_anatomy(probability, shape_stats):
    hard = probability[0].argmax(0).detach().cpu().numpy(); disc, cup = hard > 0, hard == 2
    if not disc.any() or not cup.any():
        values = {"cup_disc_ratio": 0., "center_distance_norm": 99., "disc_lcc_fraction": 0., "cup_lcc_fraction": 0.}
    else:
        def lcc(mask):
            labels, count = ndimage.label(mask); sizes = np.bincount(labels.ravel())[1:] if count else []
            return float(max(sizes) / mask.sum()) if len(sizes) else 0.
        da, ca = float(disc.sum()), float(cup.sum())
        dc, cc = np.asarray(ndimage.center_of_mass(disc)), np.asarray(ndimage.center_of_mass(cup))
        values = {"cup_disc_ratio": ca / da,
                  "center_distance_norm": float(np.linalg.norm(dc - cc) / max(math.sqrt(da / math.pi), EPS)),
                  "disc_lcc_fraction": lcc(disc), "cup_lcc_fraction": lcc(cup)}
    result = {}
    scores = []
    for name, value in values.items():
        bounds = shape_stats["admission_bounds"][name]; low, high = float(bounds["low"]), float(bounds["high"])
        span = max(high - low, EPS); outside = max(low - value, value - high, 0.0); nearest = min(abs(value - low), abs(high - value))
        score = max(0., 1. - outside / span); scores.append(score)
        result[name] = float(value); result[f"{name}_nearest_boundary_distance"] = float(nearest)
        result[f"{name}_range_distance"] = float(outside)
    result["anatomy_aggregate_score"] = float(min(scores))
    result["ratio_distance_to_source_interval"] = result["cup_disc_ratio_range_distance"]
    result["center_distance_margin"] = min(result["center_distance_norm"] - shape_stats["admission_bounds"]["center_distance_norm"]["low"], shape_stats["admission_bounds"]["center_distance_norm"]["high"] - result["center_distance_norm"])
    return result


def state_stats(state: MemoryState):
    n = state.size()
    if not n:
        return {"pool_size": 0., "mean_quality": 0., "mean_diversity": 0., "mean_age": 0., "max_age": 0., "min_age": 0., "mean_pairwise_similarity": 0., "feature_centroid_norm": 0., "mean_nearest_neighbor_similarity": 0., "maximum_redundancy": 0., "minimum_uniqueness": 1., "coverage_proxy": 1.}
    z = F.normalize(state.features, dim=1); sim = z @ z.t()
    if n > 1:
        mask = ~torch.eye(n, dtype=torch.bool, device=state.device); pairs = sim[mask]; nearest = sim.masked_fill(~mask, -1).max(1).values
    else:
        pairs = torch.zeros(1, device=state.device); nearest = torch.zeros(1, device=state.device)
    uniqueness = 1. - nearest
    return {"pool_size": float(n), "mean_quality": float(state.quality.mean()), "mean_diversity": float(state.incumbent_novelty().mean()), "mean_age": float(state.age.mean()), "max_age": float(state.age.max()), "min_age": float(state.age.min()), "mean_pairwise_similarity": float(pairs.mean()), "feature_centroid_norm": float(state.features.mean(0).norm()), "mean_nearest_neighbor_similarity": float(nearest.mean()), "maximum_redundancy": float(nearest.max()), "minimum_uniqueness": float(uniqueness.min()), "coverage_proxy": float(uniqueness.mean())}


def build_features(state, case, inspection, ccd_boundary):
    source_np = case["source"][0].detach().cpu().numpy()
    static = {"ccd_raw_score": float(case["ccd_score"]), "ccd_history_percentile": float(case["quality"]), "ccd_acceptance_boundary_distance": float(ccd_boundary - case["ccd_score"] if np.isfinite(ccd_boundary) else -1.)}
    static.update(probability_state(source_np)); static.update(case["anatomy_features"])
    similarity = state.similarities(case["flat"])
    values = torch.sort(similarity, descending=True).values if similarity.numel() else torch.zeros(1, device=state.device)
    centroid = state.features.mean(0, keepdim=True) if state.size() else torch.zeros_like(case["flat"])
    static.update({"max_global_cosine": float(values[0]), "mean_top5_global_cosine": float(values[:5].mean()), "mean_top10_global_cosine": float(values[:10].mean()), "distance_to_memory_centroid": float((case["flat"] - centroid).norm()), "current_entry_novelty": float(inspection["candidate_novelty"])})
    before = state_stats(state)
    for name in ("pool_size", "mean_quality", "mean_diversity", "mean_age", "max_age", "min_age", "mean_pairwise_similarity"):
        static[f"memory_{name}"] = before[name]
    after_state = state.clone(); after_state.apply(case, inspection); after = state_stats(after_state)
    consequence = {}
    for name in before:
        consequence[f"delta_{name}"] = after[name] - before[name]
    consequence.update({"new_entry_max_similarity_to_pool": float(values[0]), "new_entry_mean_similarity_to_pool": float(similarity.mean()) if similarity.numel() else 0., "is_insert": float(inspection["action_type"] == "INSERT"), "is_replace": float(inspection["action_type"] == "REPLACE"), "pool_full": float(state.size() >= state.capacity), "new_quality": float(inspection["candidate_quality"]), "new_diversity": float(inspection["candidate_novelty"]), "new_utility": float(inspection["candidate_utility"]), "new_entry_vs_top5_mean_similarity": float(values[:5].mean()), "new_entry_vs_memory_centroid_cosine": float(F.cosine_similarity(case["flat"], centroid, dim=1)[0]) if state.size() else 0.})
    victim = int(inspection["victim"])
    if victim >= 0:
        utilities = state.utilities(); novelty = state.incumbent_novelty()
        consequence.update({"victim_quality": float(state.quality[victim]), "delta_quality": float(inspection["candidate_quality"] - state.quality[victim]), "victim_diversity": float(novelty[victim]), "delta_diversity": float(inspection["candidate_novelty"] - novelty[victim]), "victim_utility": float(utilities[victim]), "utility_margin": float(inspection["candidate_utility"] - utilities[victim]), "victim_age": float(state.age[victim]), "new_to_victim_cosine": float(F.cosine_similarity(case["flat"], state.features[victim:victim+1], dim=1)[0]), "victim_is_oldest": float(victim == int(torch.argmax(state.age))), "victim_is_lowest_quality": float(victim == int(torch.argmin(state.quality))), "victim_is_least_unique": float(victim == int(torch.argmin(novelty)))})
    else:
        consequence.update({name: 0. for name in ("victim_quality", "delta_quality", "victim_diversity", "delta_diversity", "victim_utility", "utility_margin", "victim_age", "new_to_victim_cosine", "victim_is_oldest", "victim_is_lowest_quality", "victim_is_least_unique")})
    # Predicted anatomy relation; scalar state is source-predicted and therefore GT-free.
    current_anatomy = case["anatomy_features"]["anatomy_aggregate_score"]
    consequence["new_entry_anatomy_state_similarity"] = 1.0 - abs(current_anatomy - safe_mean([current_anatomy] * max(1, state.size())))
    assert_online_feature_names(static); assert_online_feature_names(consequence)
    return static, consequence


def prepare_cases(order, gpu, configuration):
    adapter, anchor, mean, std, shape_stats, stream = s90.setup(gpu, order, configuration)
    device = next(anchor.parameters()).device; cases = []
    # Consume exactly the frozen legacy CCD RNG trace while all features remain GT-free.
    for step, item in enumerate(stream):
        raw = p3.pressure_loader.load_image(item).to(device); aligned = p3.align_to_source(raw, mean, std)
        with torch.no_grad():
            source = p3.to_prob(anchor(aligned)); spatial = adapter.model.get_feature(aligned, loc="med"); flat = adapter._flatten(spatial)
        adapter.case_index += 1
        adapter.get_fine_ccd(aligned, anchor.eval(), adapter.entropy_list, threshold=.9)
        cases.append({"flow": order, "step": step, "case_id": item["case_id"], "case_group": item["case_id"], "image": aligned.detach(), "flat": flat.detach(), "source": source.detach(), "digest": digest_tensor(aligned), "ccd_score": float(adapter.strict_last["score"]), "quality": float(adapter.strict_last["quality_rank"]), "anatomy_pass": bool(adapter.get_fine_anatomy(source.argmax(1))), "anatomy_features": raw_anatomy(source, shape_stats), "item": item})
        if (step + 1) % 32 == 0: print(f"STAGE91A_PREPARE_{order}={step+1}/672", flush=True)
    # GT becomes visible only after the complete online-feature cache is frozen.
    targets = [p3.load_target(case["item"]) for case in cases]
    for case in cases: case.pop("item")
    return adapter.model, shape_stats, cases, targets


def rollout(model, shape_stats, state, cases, targets, start, forced_write, max_horizon=40):
    branch = state.clone(); current = cases[start]; inspection = branch.inspect_action(current)
    if forced_write: branch.apply(current, inspection)
    scores, retrieval = [], []
    end = min(len(cases), start + 1 + max_horizon)
    for step in range(start + 1, end):
        case = cases[step]; branch.begin_case()
        hard, names, _similarity, _a, _w = predict(model, branch, case, shape_stats)
        scores.append(s90.metrics(hard, targets[step])["macro"]); retrieval.append(names)
        _ccd, _anatomy, eligible, _threshold, _boundary = current_gate(case, cases, step, branch.size())
        if eligible:
            action = branch.inspect_action(case); branch.apply(case, action)
    return scores, retrieval


def worker_label(order, gpu):
    configuration = cfg(); OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
    model, shape_stats, cases, targets = prepare_cases(order, gpu, configuration)
    device = next(model.parameters()).device; state = MemoryState(device, configuration["memory_capacity"])
    with np.load(Path(configuration["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz", allow_pickle=False) as data:
        reference_ids, reference_hard = data["case_ids"].astype(str).tolist(), data["arc_hard"].copy()
    if reference_ids != [case["case_id"] for case in cases]: raise RuntimeError("REFERENCE_ALIGNMENT_FAIL")
    manifest, static_rows, consequence_rows, labels, case_rows, rollout_rows = [], [], [], [], [], []
    counts = Counter(); mismatch = 0
    for step, (case, target) in enumerate(zip(cases, targets)):
        state.begin_case(); hard, retrieval, _sim, _a, _w = predict(model, state, case, shape_stats)
        mismatch += int(np.sum(hard != reference_hard[step])); counts["total"] += 1
        ccd, anatomy, eligible, _threshold, boundary = current_gate(case, cases, step, state.size())
        counts["ccd_pass"] += int(ccd); counts["anatomy_pass"] += int(anatomy); counts["eligible"] += int(eligible)
        action = {"action_type": "GATE_REJECT", "victim": -1}
        before_hash = state.content_hash(); pool_before = state.size()
        if eligible:
            action = state.inspect_action(case)
            if action["action_type"] in {"INSERT", "REPLACE"}:
                event_id = f"{order}:{step:03d}"; counts[action["action_type"].lower()] += 1
                static, consequence = build_features(state, case, action, boundary)
                keys = {"event_id": event_id, "flow": order, "step": step, "case_id": case["case_id"], "case_group": case["case_group"]}
                manifest.append({**keys, "action_type": action["action_type"], "pool_size_before": pool_before, "canonical_victim_if_any": state.names[action["victim"]] if action["victim"] >= 0 else ""})
                static_rows.append({**keys, **static}); consequence_rows.append({**keys, **consequence})
                skip_scores, skip_retrieval = rollout(model, shape_stats, state, cases, targets, step, False)
                write_scores, write_retrieval = rollout(model, shape_stats, state, cases, targets, step, True)
                utility = horizon_utilities(write_scores, skip_scores, configuration["horizons"])
                future_groups = [cases[index]["case_group"] for index in range(step + 1, min(len(cases), step + 21))]
                label = "HELPFUL_WRITE" if utility["U20"] > configuration["utility_epsilon"] else "HARMFUL_WRITE" if utility["U20"] < -configuration["utility_epsilon"] else "NEUTRAL_WRITE"
                labels.append({**keys, **utility, "utility_label": label, "future_case_groups": future_groups, "primary_training_eligible": int(utility["effective_horizon"] >= configuration["minimum_primary_effective_horizon"])})
                for horizon_step, (left, right) in enumerate(zip(write_scores, skip_scores), 1):
                    rollout_rows.append({**keys, "future_offset": horizon_step, "future_case_id": cases[step+horizon_step]["case_id"], "write_macro": left, "skip_macro": right, "difference": left-right, "write_retrieval": "|".join(write_retrieval[horizon_step-1]), "skip_retrieval": "|".join(skip_retrieval[horizon_step-1])})
                state.apply(case, action)
            else:
                if action["action_type"] == "DUPLICATE_SUPPRESSED": counts["duplicate"] += 1
                else: counts["eligible_no_update"] += 1
        metrics = s90.metrics(hard, target)
        case_rows.append({"flow": order, "step": step, "case_id": case["case_id"], **{f"arc_{k}": v for k, v in metrics.items()}, "ccd_pass": int(ccd), "anatomy_pass": int(anatomy), "eligible": int(eligible), "canonical_action": action["action_type"], "pool_size_before": pool_before, "pool_size_after": state.size(), "retrieval_names": "|".join(retrieval), "memory_hash": state.content_hash(), "memory_changed": int(before_hash != state.content_hash())})
        if (step + 1) % 8 == 0: print(f"STAGE91A_LABEL_{order}={step+1}/672 CANDIDATES={len(labels)}", flush=True)
    if mismatch: raise RuntimeError(f"ARC_BASELINE_HARD_PARITY_FAIL:{order}:{mismatch}")
    online_cases = [{k: value for k, value in case.items()} for case in cases]
    torch.save({"cases": online_cases, "shape_stats": shape_stats}, WORK / f"online_cache_{order}.pt")
    torch.save({"manifest": manifest, "static": static_rows, "consequence": consequence_rows, "labels": labels, "cases": case_rows, "rollouts": rollout_rows, "counts": dict(counts)}, WORK / f"labels_{order}.pt")
    print(f"STAGE91A_LABEL_WORKER_DONE={order} EVENTS={len(labels)}", flush=True)


def feature_columns(rows):
    columns = sorted(set(rows[0]) - set(KEYS)); assert_online_feature_names(columns); return columns


def diagnostics(y, prediction, epsilon):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float); positive = y > epsilon
    binary = prediction > 0
    return {"AUROC": float(roc_auc_score(positive, prediction)) if len(np.unique(positive)) == 2 else None, "AUPRC": float(average_precision_score(positive, prediction)) if positive.any() else None, "Balanced_Accuracy": float(balanced_accuracy_score(positive, binary)), "Spearman": float(stats.spearmanr(prediction, y).statistic), "MAE": float(mean_absolute_error(y, prediction)), "R2": float(r2_score(y, prediction)), "n": len(y), "helpful_rate": float(positive.mean()), "harmful_rate": float(np.mean(y < -epsilon)), "label_variance": float(np.var(y))}


def make_hgb(configuration, fold):
    return HistGradientBoostingRegressor(random_state=configuration["seed"] + fold, **configuration["hgb_parameters"])


def fit_models():
    configuration = cfg(); payloads = [torch.load(WORK / f"labels_{order}.pt", weights_only=False) for order in ("CD", "DC")]
    manifest = sum((p["manifest"] for p in payloads), []); static_rows = sum((p["static"] for p in payloads), []); consequence_rows = sum((p["consequence"] for p in payloads), []); labels = sum((p["labels"] for p in payloads), []); case_rows = sum((p["cases"] for p in payloads), []); rollouts = sum((p["rollouts"] for p in payloads), [])
    by_static = {r["event_id"]: r for r in static_rows}; by_consequence = {r["event_id"]: r for r in consequence_rows}; by_label = {r["event_id"]: r for r in labels}
    static_cols, consequence_cols = feature_columns(static_rows), feature_columns(consequence_rows)
    rows = []
    for event in manifest:
        event_id = event["event_id"]; label = by_label[event_id]
        if not label["primary_training_eligible"]: continue
        rows.append({**{key: event[key] for key in KEYS}, "future_case_groups": label["future_case_groups"], **{f"static__{name}": by_static[event_id][name] for name in static_cols}, **{f"consequence__{name}": by_consequence[event_id][name] for name in consequence_cols}, **{f"U{h}": label[f"U{h}"] for h in configuration["horizons"]}})
    # Contiguous canonical-case folds keep H20 label windows purgeable.  The
    # same fixed map is reused by the reversed DC stream, so an image can
    # never change fold when its flow occurrence changes.
    ordered_groups = list(dict.fromkeys(row["case_id"] for row in case_rows
                                        if row["flow"] == "CD"))
    if len(ordered_groups) != 672:
        raise RuntimeError("CANONICAL_GROUP_MANIFEST_FAIL")
    fold_map = {group: min(configuration["outer_folds"] - 1,
                           index * configuration["outer_folds"] // len(ordered_groups))
                for index, group in enumerate(ordered_groups)}
    group_position = {group: index for index, group in enumerate(ordered_groups)}
    all_static_cols = [f"static__{name}" for name in static_cols]; combined_cols = all_static_cols + [f"consequence__{name}" for name in consequence_cols]
    bundle = {"fold_map": fold_map, "static_columns": static_cols, "consequence_columns": consequence_cols, "models": {}, "thresholds": {}}
    predictions = {name: np.full(len(rows), np.nan) for name in ("static_hgb", "consequence_hgb", "ridge", "logistic")}
    threshold_rows, outer_kept, inner_audit = [], {}, {}
    for fold in range(configuration["outer_folds"]):
        test = np.asarray([fold_map[row["case_group"]] == fold for row in rows]); forbidden = {g for g, f in fold_map.items() if f == fold}
        outer_indices = future_purged_indices(rows, forbidden); outer_kept[fold] = outer_indices
        outer_groups = {rows[i]["case_group"] for i in outer_indices}
        # 30-case temporal blocks provide an approximately 80/20 split while
        # leaving interiors whose complete H20 windows remain in-partition.
        calibration_groups = {group for group in outer_groups
                              if ((group_position[group] // 30 + fold) % 5) == 0}
        inner_groups = outer_groups - calibration_groups
        if not calibration_groups or not inner_groups:
            raise RuntimeError(f"INVALID_INNER_GROUP_SPLIT:{fold}")
        inner_indices, calibration_indices = calibration_purged_indices(rows, inner_groups, calibration_groups)
        inner_indices = [i for i in inner_indices if i in set(outer_indices)]; calibration_indices = [i for i in calibration_indices if i in set(outer_indices)]
        inner_audit[fold] = {"inner_groups": sorted(inner_groups), "calibration_groups": sorted(calibration_groups), "inner_indices": inner_indices, "calibration_indices": calibration_indices}
        test_indices = np.where(test)[0].tolist()
        if not inner_indices or not calibration_indices or not test_indices: raise RuntimeError(f"EMPTY_PURGED_SPLIT:{fold}")
        bundle["models"][fold] = {}
        for method, columns in (("STATIC_ONLY", all_static_cols), ("CONSEQUENCE_AWARE", combined_cols)):
            X = np.asarray([[float(row[c]) for c in columns] for row in rows]); y = np.asarray([row["U20"] for row in rows])
            inner_model = make_hgb(configuration, fold); inner_model.fit(X[inner_indices], y[inner_indices])
            cal_pred = inner_model.predict(X[calibration_indices])
            candidate_thresholds = list(configuration["threshold_grid"])
            if np.std(cal_pred) < .002:
                candidate_thresholds += [float(np.quantile(cal_pred, q)) for q in configuration["quantile_thresholds"]]
            selection = select_admission_threshold([{"prediction": p, "true_utility": y[i]} for p, i in zip(cal_pred, calibration_indices)], candidate_thresholds, configuration["minimum_write_retention"], configuration["utility_epsilon"])
            selection.update({"outer_fold": fold, "method": method, "inner_train_count": len(inner_indices), "calibration_count": len(calibration_indices), "outer_test_used": False})
            threshold_rows.append(selection); bundle["thresholds"][(method, fold)] = selection["selected_tau"]
            final_model = make_hgb(configuration, fold); final_model.fit(X[outer_indices], y[outer_indices]); bundle["models"][fold][method] = final_model
            predictions["static_hgb" if method == "STATIC_ONLY" else "consequence_hgb"][test] = final_model.predict(X[test])
        Xc = np.asarray([[float(row[c]) for c in combined_cols] for row in rows]); y = np.asarray([row["U20"] for row in rows])
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.)); ridge.fit(Xc[outer_indices], y[outer_indices]); predictions["ridge"][test] = ridge.predict(Xc[test]); bundle["models"][fold]["Ridge"] = ridge
        logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=configuration["seed"] + fold)); logistic.fit(Xc[outer_indices], y[outer_indices] > configuration["utility_epsilon"]); predictions["logistic"][test] = logistic.predict_proba(Xc[test])[:, 1]; bundle["models"][fold]["Logistic"] = logistic
        # Simple confidence calibration uses exactly the same purged calibration set.
        conf = np.asarray([float(row["static__mean_confidence"]) for row in rows]); conf_thresholds = np.unique(np.quantile(conf[calibration_indices], np.linspace(0, 1, 21))).tolist()
        conf_sel = select_admission_threshold([{"prediction": conf[i], "true_utility": y[i]} for i in calibration_indices], conf_thresholds, configuration["minimum_write_retention"], configuration["utility_epsilon"])
        conf_sel.update({"outer_fold": fold, "method": "SIMPLE_CONFIDENCE", "outer_test_used": False}); threshold_rows.append(conf_sel); bundle["thresholds"][("SIMPLE_CONFIDENCE", fold)] = conf_sel["selected_tau"]
    if any(np.isnan(value).any() for value in predictions.values()): raise RuntimeError("INCOMPLETE_OOF_PREDICTION")
    y = np.asarray([row["U20"] for row in rows]); static_metrics = {"primary": diagnostics(y, predictions["static_hgb"], configuration["utility_epsilon"])}; consequence_metrics = {"primary": diagnostics(y, predictions["consequence_hgb"], configuration["utility_epsilon"]), "Ridge": diagnostics(y, predictions["ridge"], configuration["utility_epsilon"]), "Logistic": diagnostics((y > configuration["utility_epsilon"]).astype(float), predictions["logistic"], 0.5)}
    # Fixed primary U20; other horizons are OOF predictability audits with identical purge.
    horizon_rows = []
    for horizon in configuration["horizons"]:
        yh = np.asarray([row[f"U{horizon}"] for row in rows]); pred = np.full(len(rows), np.nan); X = np.asarray([[float(row[c]) for c in combined_cols] for row in rows])
        for fold in range(configuration["outer_folds"]):
            test = np.asarray([fold_map[row["case_group"]] == fold for row in rows]); model = make_hgb(configuration, fold + horizon * 10); model.fit(X[outer_kept[fold]], yh[outer_kept[fold]]); pred[test] = model.predict(X[test])
        horizon_rows.append({"horizon": horizon, **diagnostics(yh, pred, configuration["utility_epsilon"])})
    leak = leakage_audit(rows, fold_map, outer_kept, inner_audit)
    if any(value != "NO" for value in leak.values()): raise RuntimeError("LEAKAGE_AUDIT_FAILED:" + json.dumps(leak))
    bundle["static_prefixed"] = all_static_cols; bundle["combined_prefixed"] = combined_cols
    joblib.dump(bundle, WORK / "predictor_bundle.joblib")
    fold_payload = {"seed": configuration["seed"], "n_splits": configuration["outer_folds"], "group_to_fold": fold_map, "same_canonical_case_cd_dc": True}
    purge_payload = {"purged_training_examples_per_fold": {str(f): len(rows) - sum(fold_map[r["case_group"]] == f for r in rows) - len(outer_kept[f]) for f in range(configuration["outer_folds"])}, "outer_training_kept": {str(f): len(v) for f, v in outer_kept.items()}, "inner_calibration": {str(f): {"inner_kept": len(v["inner_indices"]), "calibration_kept": len(v["calibration_indices"])} for f, v in inner_audit.items()}, **leak}
    for path, value in (("fold_manifest.json", fold_payload), ("future_label_purge_audit.json", purge_payload), ("static_predictor_metrics.json", static_metrics), ("consequence_predictor_metrics.json", consequence_metrics), ("threshold_selection.json", threshold_rows)):
        write_json(OUT / path, value)
    write_csv(OUT / "write_candidate_manifest.csv", manifest); write_csv(OUT / "static_features.csv", static_rows); write_csv(OUT / "memory_consequence_features.csv", consequence_rows); write_csv(OUT / "future_utility_labels.csv", labels); write_csv(OUT / "counterfactual_rollout_manifest.csv", rollouts); write_csv(OUT / "horizon_audit.csv", horizon_rows)
    oof = []
    for i, row in enumerate(rows): oof.append({**{k: row[k] for k in KEYS}, "outer_fold": fold_map[row["case_group"]], "true_U20": row["U20"], **{name: float(values[i]) for name, values in predictions.items()}})
    write_csv(WORK / "oof_label_predictions.csv", oof)
    torch.save({"case_rows": case_rows, "counts": {order: load_json_like["counts"] if False else payloads[j]["counts"] for j, order in enumerate(("CD", "DC"))}}, WORK / "fit_payload.pt")
    print("STAGE91A_FIT_DONE", flush=True)


def load_online_cases(order, device):
    payload = torch.load(WORK / f"online_cache_{order}.pt", map_location=device, weights_only=False)
    for case in payload["cases"]:
        for name in ("image", "flat", "source"): case[name] = case[name].to(device)
    return payload["cases"], payload["shape_stats"]


def setup_model(gpu, order, configuration):
    adapter, _anchor, _mean, _std, _shape, _stream = s90.setup(gpu, order, configuration)
    return adapter.model


def worker_online(order, gpu):
    configuration = cfg(); device = torch.device(f"cuda:{gpu}"); cases, shape_stats = load_online_cases(order, device); model = setup_model(gpu, order, configuration); bundle = joblib.load(WORK / "predictor_bundle.joblib")
    canonical = torch.load(WORK / f"labels_{order}.pt", weights_only=False); canonical_by_step = {row["step"]: row for row in canonical["cases"]}; label_by_step = {row["step"]: row for row in canonical["labels"]}
    rows, decisions, trajectory = [], [], []
    for method in ("ARC_CANONICAL", "SIMPLE_CONFIDENCE", "STATIC_ONLY", "CONSEQUENCE_AWARE", "LOCAL_WRITE_ORACLE"):
        state = MemoryState(device, configuration["memory_capacity"])
        for step, case in enumerate(cases):
            state.begin_case(); hard, retrieval, _similarity, _a, _w = predict(model, state, case, shape_stats)
            ccd, anatomy, eligible, _threshold, boundary = current_gate(case, cases, step, state.size()); inspection = state.inspect_action(case) if eligible else {"action_type": "GATE_REJECT", "victim": -1}
            action_type = inspection["action_type"]; fold = bundle["fold_map"][case["case_group"]]; prediction_value, tau = 0., 0.
            decision = admission_decision(eligible, action_type, 1., 0.)
            if action_type in {"INSERT", "REPLACE"}:
                static, consequence = build_features(state, case, inspection, boundary)
                if method == "ARC_CANONICAL": decision = "WRITE"
                elif method == "LOCAL_WRITE_ORACLE": decision = "WRITE" if label_by_step.get(step, {}).get("U20", 1.) > 0 else "SKIP"
                elif method == "SIMPLE_CONFIDENCE":
                    prediction_value = static["mean_confidence"]; tau = bundle["thresholds"][(method, fold)]; decision = admission_decision(True, action_type, prediction_value, tau)
                else:
                    columns = bundle["static_columns"] if method == "STATIC_ONLY" else bundle["static_columns"] + bundle["consequence_columns"]
                    values = static if method == "STATIC_ONLY" else {**static, **consequence}
                    X = np.asarray([[float(values[name]) for name in columns]])
                    prediction_value = float(bundle["models"][fold][method].predict(X)[0]); tau = bundle["thresholds"][(method, fold)]; decision = admission_decision(True, action_type, prediction_value, tau)
                if decision == "WRITE": state.apply(case, inspection)
            before = canonical_by_step[step]
            trajectory.append({"flow": order, "step": step, "case_id": case["case_id"], "method": method, "canonical_action": before["canonical_action"], "pro_decision": decision, "different_write_decision": int((before["canonical_action"] in {"INSERT", "REPLACE"}) != (decision == "WRITE")), "canonical_memory_hash": before["memory_hash"], "online_memory_hash": state.content_hash(), "memory_hash_diverged": int(before["memory_hash"] != state.content_hash()), "canonical_retrieval": before["retrieval_names"], "online_retrieval": "|".join(retrieval), "retrieval_diverged": int(before["retrieval_names"] != "|".join(retrieval)), "canonical_occupancy": before["pool_size_after"], "online_occupancy": state.size(), "occupancy_divergence": state.size() - before["pool_size_after"]})
            target = p3.load_target({"label": next(item["label"] for item in s90.development_stream(order, configuration) if item["case_id"] == case["case_id"])})
            metric = s90.metrics(hard, target); rows.append({"flow": order, "step": step, "case_id": case["case_id"], "method": method, **metric})
            if before["canonical_action"] in {"INSERT", "REPLACE"}:
                label = label_by_step[step]; decisions.append({"flow": order, "step": step, "case_id": case["case_id"], "method": method, "outer_fold": fold, "canonical_action": before["canonical_action"], "actual_action_type": action_type, "prediction": prediction_value, "tau": tau, "decision": decision, "write": int(decision == "WRITE"), "true_U20": label["U20"], "utility_label": label["utility_label"]})
            if (step + 1) % 32 == 0: print(f"STAGE91A_ONLINE_{order}_{method}={step+1}/672", flush=True)
    torch.save({"rows": rows, "decisions": decisions, "trajectory": trajectory}, WORK / f"online_{order}.pt")
    print(f"STAGE91A_ONLINE_WORKER_DONE={order}", flush=True)


def summarize(rows, method, baseline):
    selected = [row for row in rows if row["method"] == method]
    arc_by_case = {(row["flow"], row["step"]): float(row["macro"])
                   for row in rows if row["method"] == "ARC_CANONICAL"}
    def part(flow=None):
        subset = selected if flow is None else [r for r in selected if r["flow"] == flow]
        result = {name: safe_mean(r[name] for r in subset) for name in METRICS}; macro = np.asarray([r["macro"] for r in subset]); base = baseline["arc_overall" if flow is None else f"arc_{flow.lower()}"]
        paired_arc = np.asarray([arc_by_case[(r["flow"], r["step"])] for r in subset])
        result.update({"n": len(subset), "p10": float(np.percentile(macro, 10)), "ntr": float(np.mean(macro < paired_arc - 1e-12)), "severe_ntr": float(np.mean(macro < paired_arc - .01)), "gain_vs_arc_pt": 100 * (result["macro"] - base)})
        return result
    return {"CD": part("CD"), "DC": part("DC"), "Overall": part(), "CD_gain_pt": part("CD")["gain_vs_arc_pt"], "DC_gain_pt": part("DC")["gain_vs_arc_pt"], "gain_vs_arc_pt": part()["gain_vs_arc_pt"]}


def finalize(started):
    existing_files = [path for path in OUT.rglob("*") if path.is_file()]
    if existing_files:
        started = min(started, min(path.stat().st_mtime for path in existing_files))
    configuration = cfg(); online = [torch.load(WORK / f"online_{o}.pt", weights_only=False) for o in ("CD", "DC")]; label_payloads = [torch.load(WORK / f"labels_{o}.pt", weights_only=False) for o in ("CD", "DC")]
    rows = sum((p["rows"] for p in online), []); decisions = sum((p["decisions"] for p in online), []); trajectory = sum((p["trajectory"] for p in online), []); case_rows = sum((p["cases"] for p in label_payloads), [])
    methods = ("ARC_CANONICAL", "SIMPLE_CONFIDENCE", "STATIC_ONLY", "CONSEQUENCE_AWARE", "LOCAL_WRITE_ORACLE"); results = {m: summarize(rows, m, configuration["baseline"]) for m in methods}
    expected = configuration["baseline"]; actual = {"CD": safe_mean(r["arc_macro"] for r in case_rows if r["flow"] == "CD"), "DC": safe_mean(r["arc_macro"] for r in case_rows if r["flow"] == "DC")}; actual["Overall"] = .5 * (actual["CD"] + actual["DC"])
    errors = {name: abs(actual[name] - expected["arc_" + name.lower()]) for name in actual}; reproduction = {"results": actual, "expected": {name: expected["arc_" + name.lower()] for name in actual}, "absolute_errors": errors, "tolerance": 1e-9, "BASELINE_REPRODUCTION": "PASS" if max(errors.values()) <= 1e-9 else "FAILED", "FINAL_RESERVE_OVERLAP": 0, "FINAL_RESERVE_USED": "NO"}
    write_json(OUT / "baseline_reproduction.json", reproduction)
    if reproduction["BASELINE_REPRODUCTION"] != "PASS": raise RuntimeError("BASELINE_REPRODUCTION_FAILED")
    counts = Counter(); [counts.update(p["counts"]) for p in label_payloads]
    labels = sum((p["labels"] for p in label_payloads), []); u20 = np.asarray([r["U20"] for r in labels]); epsilon = configuration["utility_epsilon"]
    audits = []
    for method in methods:
        chosen = [r for r in decisions if r["method"] == method]; audit = write_quality_counts([r["true_U20"] for r in chosen], [r["write"] for r in chosen], epsilon); audit.update({"method": method, "canonical_writes": len(chosen), "pro_writes": sum(r["write"] for r in chosen), "WRITE_RETENTION": write_retention(sum(r["write"] for r in chosen), len(chosen))}); audits.append(audit)
    write_csv(OUT / "write_quality_audit.csv", audits); write_csv(OUT / "oof_admission_decisions.csv", decisions); write_csv(OUT / "online_case_results.csv", rows)
    traj_rows = []
    for method in methods:
        x = [r for r in trajectory if r["method"] == method]; traj_rows.append({"method": method, "canonical_write_count": counts["insert"] + counts["replace"], "pro_write_count": sum(r["pro_decision"] == "WRITE" for r in x), "different_write_decisions": sum(r["different_write_decision"] for r in x), "different_memory_content_hashes_count": sum(r["memory_hash_diverged"] for r in x), "topk_retrieval_divergence_rate": safe_mean(r["retrieval_diverged"] for r in x), "mean_memory_occupancy_divergence": safe_mean(r["occupancy_divergence"] for r in x)})
    write_csv(OUT / "trajectory_shift_audit.csv", traj_rows)
    oracle = {"name": "LOCAL_WRITE_ORACLE", "diagnostic_only": True, "not_global_oracle": True, "results": results["LOCAL_WRITE_ORACLE"], "LOCAL_WRITE_ORACLE_GAIN": results["LOCAL_WRITE_ORACLE"]["gain_vs_arc_pt"]}; write_json(OUT / "local_write_oracle.json", oracle)
    static_metrics, consequence_metrics = load_json(OUT / "static_predictor_metrics.json"), load_json(OUT / "consequence_predictor_metrics.json")
    consequence_gain = results["CONSEQUENCE_AWARE"]["gain_vs_arc_pt"]; gain_vs_static = 100 * (results["CONSEQUENCE_AWARE"]["Overall"]["macro"] - results["STATIC_ONLY"]["Overall"]["macro"]); auroc_delta = consequence_metrics["primary"]["AUROC"] - static_metrics["primary"]["AUROC"]; spearman_delta = consequence_metrics["primary"]["Spearman"] - static_metrics["primary"]["Spearman"]
    caa_audit = next(r for r in audits if r["method"] == "CONSEQUENCE_AWARE"); static_audit = next(r for r in audits if r["method"] == "STATIC_ONLY"); harm_improved = caa_audit["retained_harmful_writes"] < static_audit["retained_harmful_writes"] and results["CONSEQUENCE_AWARE"]["Overall"]["macro"] >= results["STATIC_ONLY"]["Overall"]["macro"]
    useful = gain_vs_static >= .10 or auroc_delta >= .05 or spearman_delta >= .10 or harm_improved
    retention = caa_audit["WRITE_RETENTION"]; trivial = retention < .30; bidirectional = results["CONSEQUENCE_AWARE"]["CD_gain_pt"] > 0 and results["CONSEQUENCE_AWARE"]["DC_gain_pt"] > 0
    if consequence_gain >= .50 and bidirectional and not trivial: status, next_stage = "STRONG_PASS", "FREEZE_ADMISSION_PRO_AND_MOVE_TO_ALIGNMENT_PRO"
    elif consequence_gain >= .20 and results["CONSEQUENCE_AWARE"]["CD_gain_pt"] > -.10 and results["CONSEQUENCE_AWARE"]["DC_gain_pt"] > -.10: status, next_stage = "USEFUL_POSITIVE", "STAGE91B_ADMISSION_PRO_REFINEMENT"
    elif consequence_gain > 0 and useful: status, next_stage = "WEAK_POSITIVE_MECHANISM_VALID", "STAGE91B_ADMISSION_PRO_REFINEMENT"
    elif oracle["LOCAL_WRITE_ORACLE_GAIN"] >= .20: status, next_stage = "NEGATIVE" if consequence_gain < 0 else "NEUTRAL", "STAGE91B_ADMISSION_STATE_REPRESENTATION"
    else: status, next_stage = "NEGATIVE" if consequence_gain < 0 else "NEUTRAL", "STAGE91B_ADMISSION_POLICY_AUDIT"
    if consequence_gain > 0 and useful:
        mechanism = "HARMFUL_WRITE_FILTERING" if caa_audit["prevented_harmful_writes"] > caa_audit["lost_helpful_writes"] else "MULTI_SIGNAL_COMPLEMENTARITY"; scientific = {"PRIMARY_SUCCESS_MECHANISM": mechanism}
    else:
        cause = "FUTURE_WRITE_UTILITY_WEAK" if oracle["LOCAL_WRITE_ORACLE_GAIN"] < .20 else "FUTURE_UTILITY_NOT_PREDICTABLE" if consequence_metrics["primary"]["AUROC"] < .55 else "TRAJECTORY_SHIFT_BREAKS_PREDICTOR" if next(r for r in traj_rows if r["method"] == "CONSEQUENCE_AWARE")["topk_retrieval_divergence_rate"] > .5 else "PREDICTOR_OVER_REJECTS_HELPFUL_WRITES"; scientific = {"PRIMARY_FAILURE_CAUSE": cause}
    decision = {"ADMISSION_CONSEQUENCE_FEATURES_USEFUL": "YES" if useful else "NO", "MEMORY_STATE_CONSEQUENCE_SIGNAL_USEFUL": "YES" if useful else "NO", "BIDIRECTIONAL_GAIN": "YES" if bidirectional else "NO", "TRIVIAL_REJECTION": "YES" if trivial else "NO", "ADMISSION_PRO_STATUS": status, "NEXT_STAGE": next_stage, "gain_vs_arc_pt": consequence_gain, "gain_vs_static_pt": gain_vs_static, "auroc_delta": auroc_delta, "spearman_delta": spearman_delta, **scientific}
    write_json(OUT / "failure_or_success_audit.json", decision)
    cumulative = {"ran_cumulative": False, "reason": "Isolated Admission Pro gain below +0.10 pt gate"}
    if consequence_gain >= configuration["isolated_composition_gate_pt"]:
        cumulative = {"ran_cumulative": False, "reason": "Frozen Stage89A+90D composition requires Memory-Pro-specific online state; deferred by fixed Stage91A isolated predictor contract", "frozen_stage89a_stage90d": expected["frozen_stage89a_stage90d"]}
    write_json(OUT / "optional_cumulative_pro.json", cumulative); interaction = {"ran": False, "ADMISSION_MEMORY_INTERACTION": "NOT_RUN", "reason": cumulative["reason"]}; write_json(OUT / "admission_memory_interaction.json", interaction)
    threshold_rows = load_json(OUT / "threshold_selection.json"); mean_tau = safe_mean(r["selected_tau"] for r in threshold_rows if r["method"] == "CONSEQUENCE_AWARE")
    utility_summary = {f"U{h}_mean": safe_mean(r[f"U{h}"] for r in labels) for h in configuration["horizons"]} | {f"U{h}_std": float(np.std([r[f"U{h}"] for r in labels])) for h in configuration["horizons"]}
    summary = {"stage": configuration["stage"], "baseline_reproduction": reproduction, "canonical_admission": dict(counts), "write_candidate_events": len(labels), "future_utility": {"helpful_rate": float(np.mean(u20 > epsilon)), "harmful_rate": float(np.mean(u20 < -epsilon)), "neutral_rate": float(np.mean(np.abs(u20) <= epsilon)), **utility_summary}, "results": results, "static_predictor_metrics": static_metrics, "consequence_predictor_metrics": consequence_metrics, "write_quality": caa_audit, "trajectory_shift": next(r for r in traj_rows if r["method"] == "CONSEQUENCE_AWARE"), "local_write_oracle": oracle, "decision": decision, "mean_selected_tau": mean_tau, "leakage": load_json(OUT / "future_label_purge_audit.json"), "optional_cumulative": cumulative, "admission_memory_interaction": interaction, "ONLINE_GT_USAGE": "NO", "runtime_seconds": time.time() - started, "disk_free_bytes": shutil.disk_usage(REPO).free}
    write_json(OUT / "summary.json", summary); write_json(OUT / "config.json", configuration)
    make_report(summary); print_summary(summary)


def make_report(summary):
    b, f, r, d = summary["baseline_reproduction"], summary["future_utility"], summary["results"], summary["decision"]
    lines = ["# Stage91A Consequence-Aware Admission", "", "## Protocol", "", "C336+D336 Development only. ARC CCD+anatomy remains an irreversible first gate. Only canonical INSERT/REPLACE events are filtered. U20 labels are WRITE-vs-SKIP rollouts from identical states; H5/H10/H40 are audits. Outer and inner splits use canonical-case grouping plus future-label-window purge. Online OOF replays recompute features from the shifted memory trajectory without GT.", "", "## Baseline and write labels", "", f"ARC CD/DC/Overall: {b['results']['CD']:.15f} / {b['results']['DC']:.15f} / {b['results']['Overall']:.15f}. BASELINE_REPRODUCTION: **{b['BASELINE_REPRODUCTION']}**.", f"Candidate writes: {summary['write_candidate_events']}; helpful/harmful/neutral {f['helpful_rate']:.4f}/{f['harmful_rate']:.4f}/{f['neutral_rate']:.4f}.", "", "## Real OOF online results", "", "| Method | CD | DC | Overall | Gain vs ARC (pt) |", "|---|---:|---:|---:|---:|"]
    for method in ("ARC_CANONICAL", "SIMPLE_CONFIDENCE", "STATIC_ONLY", "CONSEQUENCE_AWARE", "LOCAL_WRITE_ORACLE"):
        x = r[method]; lines.append(f"| {method} | {x['CD']['macro']:.9f} | {x['DC']['macro']:.9f} | {x['Overall']['macro']:.9f} | {x['gain_vs_arc_pt']:+.4f} |")
    lines += ["", "## Decision", "", f"ADMISSION_CONSEQUENCE_FEATURES_USEFUL: **{d['ADMISSION_CONSEQUENCE_FEATURES_USEFUL']}**.", f"BIDIRECTIONAL_GAIN: **{d['BIDIRECTIONAL_GAIN']}**.", f"TRIVIAL_REJECTION: **{d['TRIVIAL_REJECTION']}**.", f"ADMISSION_PRO_STATUS: **{d['ADMISSION_PRO_STATUS']}**.", f"NEXT_STAGE: **{d['NEXT_STAGE']}** (decision only; not executed).", f"PRIMARY_SUCCESS_MECHANISM: **{d.get('PRIMARY_SUCCESS_MECHANISM')}**." if d.get("PRIMARY_SUCCESS_MECHANISM") else f"PRIMARY_FAILURE_CAUSE: **{d.get('PRIMARY_FAILURE_CAUSE')}**.", "", "CASE_GROUP_LEAKAGE: **NO**. FUTURE_GT_CROSS_FOLD_LEAKAGE: **NO**. CALIBRATION_FUTURE_GT_LEAKAGE: **NO**. ONLINE_GT_USAGE: **NO**.", ""]
    (OUT / "report.md").write_text("\n".join(lines))


def print_summary(s):
    b, c, f, r, d, q, t = s["baseline_reproduction"], s["canonical_admission"], s["future_utility"], s["results"], s["decision"], s["write_quality"], s["trajectory_shift"]
    sm, cm = s["static_predictor_metrics"]["primary"], s["consequence_predictor_metrics"]["primary"]
    print("========== ARC-TTA PRO / STAGE91A =========="); print("BASELINE_REPRODUCTION:", b["BASELINE_REPRODUCTION"]); print("ARC CD:", b["results"]["CD"]); print("ARC DC:", b["results"]["DC"]); print("ARC Overall:", b["results"]["Overall"])
    print("========== CANONICAL ADMISSION =========="); print("Total cases:", c.get("total")); print("CCD pass:", c.get("ccd_pass")); print("Anatomy pass:", c.get("anatomy_pass")); print("Eligible:", c.get("eligible")); print("Canonical insert:", c.get("insert", 0)); print("Canonical replace:", c.get("replace", 0)); print("Duplicate suppressed:", c.get("duplicate", 0)); print("Eligible no-update:", c.get("eligible_no_update", 0)); print("WRITE_CANDIDATE_EVENTS:", s["write_candidate_events"])
    print("========== FUTURE UTILITY LABELS =========="); print("Helpful write rate:", f["helpful_rate"]); print("Harmful write rate:", f["harmful_rate"]); print("Neutral write rate:", f["neutral_rate"])
    for h in (5,10,20,40): print(f"U{h} mean/std:", f[f"U{h}_mean"], f[f"U{h}_std"])
    print("LOCAL_WRITE_ORACLE:", r["LOCAL_WRITE_ORACLE"]["Overall"]["macro"]); print("LOCAL_WRITE_ORACLE_GAIN:", r["LOCAL_WRITE_ORACLE"]["gain_vs_arc_pt"])
    print("========== LEAKAGE AUDIT ==========");
    for key in ("CASE_GROUP_LEAKAGE", "FUTURE_GT_CROSS_FOLD_LEAKAGE", "CALIBRATION_FUTURE_GT_LEAKAGE", "ONLINE_GT_USAGE"): print(key+":", s["leakage"].get(key, s.get(key)))
    print("Purged train examples:", s["leakage"]["purged_training_examples_per_fold"])
    print("========== STATIC PREDICTOR =========="); [print(k+":", sm[k]) for k in ("AUROC","AUPRC","Spearman","MAE")]; print("Static online Overall:", r["STATIC_ONLY"]["Overall"]["macro"]); print("Static Gain vs ARC:", r["STATIC_ONLY"]["gain_vs_arc_pt"])
    print("========== CONSEQUENCE PREDICTOR =========="); [print(k+":", cm[k]) for k in ("AUROC","AUPRC","Spearman","MAE")]; print("Consequence online CD:", r["CONSEQUENCE_AWARE"]["CD"]["macro"]); print("Consequence CD Gain:", r["CONSEQUENCE_AWARE"]["CD_gain_pt"]); print("Consequence online DC:", r["CONSEQUENCE_AWARE"]["DC"]["macro"]); print("Consequence DC Gain:", r["CONSEQUENCE_AWARE"]["DC_gain_pt"]); print("Consequence online Overall:", r["CONSEQUENCE_AWARE"]["Overall"]["macro"]); print("Gain vs ARC:", r["CONSEQUENCE_AWARE"]["gain_vs_arc_pt"]); print("Gain vs Static:", d["gain_vs_static_pt"]); print("ADMISSION_CONSEQUENCE_FEATURES_USEFUL:", d["ADMISSION_CONSEQUENCE_FEATURES_USEFUL"])
    print("========== WRITE POLICY =========="); print("Mean selected tau:", s["mean_selected_tau"]); print("Canonical writes:", q["canonical_writes"]); print("Pro writes:", q["pro_writes"]); print("WRITE_RETENTION:", q["WRITE_RETENTION"]); print("Prevented harmful writes:", q["prevented_harmful_writes"]); print("Lost helpful writes:", q["lost_helpful_writes"]); print("Prevented/Lost ratio:", q["PREVENTED_TO_LOST_RATIO"]); print("TRIVIAL_REJECTION:", d["TRIVIAL_REJECTION"])
    print("========== TRAJECTORY SHIFT =========="); print("Different decisions:", t["different_write_decisions"]); print("Memory hash divergence:", t["different_memory_content_hashes_count"]); print("Retrieval divergence:", t["topk_retrieval_divergence_rate"])
    print("========== HARD TAIL =========="); print("ARC P10:", r["ARC_CANONICAL"]["Overall"]["p10"]); print("Admission Pro P10:", r["CONSEQUENCE_AWARE"]["Overall"]["p10"]); print("NTR:", r["CONSEQUENCE_AWARE"]["Overall"]["ntr"]); print("Severe NTR:", r["CONSEQUENCE_AWARE"]["Overall"]["severe_ntr"])
    print("========== OPTIONAL CUMULATIVE PRO =========="); print("Ran cumulative:", s["optional_cumulative"]["ran_cumulative"]); print("Frozen Stage89A+90D:", s["optional_cumulative"].get("frozen_stage89a_stage90d")); print("Admission+Memory+LVC:", s["optional_cumulative"].get("result")); print("Gain vs Frozen Pro:", s["optional_cumulative"].get("gain_vs_frozen_pt")); print("ADMISSION_MEMORY_INTERACTION:", s["admission_memory_interaction"]["ADMISSION_MEMORY_INTERACTION"])
    print("========== SCIENTIFIC DECISION =========="); print("BIDIRECTIONAL_GAIN:", d["BIDIRECTIONAL_GAIN"]); print("PRIMARY_SUCCESS_MECHANISM:", d.get("PRIMARY_SUCCESS_MECHANISM")); print("PRIMARY_FAILURE_CAUSE:", d.get("PRIMARY_FAILURE_CAUSE")); print("ADMISSION_PRO_STATUS:", d["ADMISSION_PRO_STATUS"]); print("NEXT_STAGE:", d["NEXT_STAGE"])
    print("========== REPRODUCIBILITY =========="); print("Development: C336+D336"); print("Final Reserve overlap: 0"); print("Final Reserve used: NO"); print("Branch: exp/stage91a-consequence-aware-admission-v1"); print("Commit: pending formal Git commit"); print("Tag: stage91a-consequence-aware-admission-v1"); print("Runtime:", s["runtime_seconds"]); print("Disk free:", s["disk_free_bytes"])


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker-label"); worker.add_argument("--order", choices=("CD","DC"), required=True); worker.add_argument("--gpu", type=int, required=True)
    sub.add_parser("fit")
    online = sub.add_parser("worker-online"); online.add_argument("--order", choices=("CD","DC"), required=True); online.add_argument("--gpu", type=int, required=True)
    sub.add_parser("finalize"); args = parser.parse_args(); started = time.time()
    configuration = cfg()
    if configuration["final_reserve_used"] or configuration["online_gt_usage"] or configuration["memory_capacity"] != 40 or configuration["top_k"] != 5: raise RuntimeError("PROTOCOL_CONFIG_FAIL")
    s90.verify_final_reserve_firewall(configuration)
    if args.command == "worker-label": worker_label(args.order, args.gpu)
    elif args.command == "fit": fit_models()
    elif args.command == "worker-online": worker_online(args.order, args.gpu)
    else: finalize(started)


if __name__ == "__main__": main()
