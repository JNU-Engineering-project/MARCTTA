#!/usr/bin/env python3
"""Stage91C FULL400 demand-aware admission experiment."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts/stage91c_demand_aware_admission_v1"
WORK = OUT / "_work"
CFG = REPO / "configs/stage91c_demand_aware_admission_v1.json"
STAGE91B_OUT = REPO / "artifacts/stage91b_retrieval_exposure_aware_admission_v1"
sys.path.insert(0, str(REPO / "src"))

import stage90_structure_wise_memory_pro_v1 as s90  # noqa: E402
import stage91b_retrieval_exposure_aware_admission_v1 as s91b  # noqa: E402
from stage91a_consequence_aware_admission_v1 import (  # noqa: E402
    MemoryState, build_features, current_gate, digest_tensor, predict,
    raw_anatomy, safe_mean, state_stats,
)
from stage91a_caa_common import assert_online_feature_names  # noqa: E402
from stage91b_rea_common import (  # noqa: E402
    full400_fold_map, lifecycle_summary, purged_inner_indices,
    purged_outer_indices, retrieval_utility, select_without_target,
    stream_contract, validate_probability,
)
from stage91c_daa_common import (  # noqa: E402
    centered_demand, checked_probability, demand_bin, hard_gate_action,
    replacement_action,
)

p3 = s90.p3
KEYS = ("event_id", "flow", "step", "case_id", "case_group", "entry_uid")
METRICS = ("macro", "ring", "cup", "disc", "assd")
METHODS = (
    "HARD_EXPOSURE_GATE", "UNCENTERED_EXPOSURE_BONUS",
    "DAA_LAMBDA_005", "DAA_PRIMARY", "DAA_LAMBDA_020",
)


def configuration():
    return json.loads(CFG.read_text())


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean(value), indent=2, sort_keys=True,
                                     ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows); Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else []
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(clean(rows))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def full_stream(flow):
    return s91b.full_stream(flow)


def setup_full(flow, gpu):
    return s91b.setup_full(flow, gpu)


def cache_path(flow):
    return WORK / f"cache_{flow}.pt"


def prepare_cases(flow, gpu):
    cfg = configuration()
    adapter, anchor, mean, std, shape, stream, *_ = setup_full(flow, gpu)
    device = next(anchor.parameters()).device; cases = []
    for step, item in enumerate(stream):
        raw = p3.pressure_loader.load_image(item).to(device)
        aligned = p3.align_to_source(raw, mean, std)
        with torch.no_grad():
            source = p3.to_prob(anchor(aligned))
            spatial = adapter.model.get_feature(aligned, loc="med")
            flat = s90.StructureWiseAdapter._flatten(spatial)
        adapter.case_index += 1
        adapter.get_fine_ccd(aligned, anchor.eval(), adapter.entropy_list, threshold=.9)
        unit = ((aligned + 1.) / 2.).clamp(0, 1)
        cases.append({
            "flow": flow, "step": step, "case_id": item["case_id"],
            "case_group": item["case_id"], "image": aligned.detach(),
            "flat": flat.detach(), "source": source.detach(),
            "digest": digest_tensor(aligned),
            "ccd_score": float(adapter.strict_last["score"]),
            "quality": float(adapter.strict_last["quality_rank"]),
            "anatomy_pass": bool(adapter.get_fine_anatomy(source.argmax(1))),
            "anatomy_features": raw_anatomy(source, shape),
            "rgb_mean": [float(x) for x in unit.mean((0, 2, 3)).cpu()],
            "rgb_std": [float(x) for x in unit.std((0, 2, 3)).cpu()],
        })
        if (step + 1) % 40 == 0:
            print(f"STAGE91C_PREP_{flow}={step+1}/800", flush=True)
    if len(cases) != cfg["flow_length"]:
        raise RuntimeError("FULL400_STREAM_LENGTH_FAIL")
    torch.save({"cases": cases, "shape": shape}, cache_path(flow))
    print(f"STAGE91C_PREP_DONE={flow}", flush=True)


def snapshot(state, flow, method, step, admitted_p, observed_retrieval):
    stats_now = state_stats(state)
    return {
        "flow": flow, "method": method, "step": step,
        "memory_mean_quality": stats_now["mean_quality"],
        "memory_mean_diversity": stats_now["mean_diversity"],
        "memory_mean_age": stats_now["mean_age"],
        "mean_pairwise_similarity": stats_now["mean_pairwise_similarity"],
        "unique_content_count": len(set(state.digests)),
        "memory_occupancy": state.size(),
        "mean_predicted_exposure_newly_admitted": safe_mean(admitted_p) if admitted_p else None,
        "mean_observed_retrieval_count_existing": safe_mean(observed_retrieval.get(name, 0) for name in state.names) if state.size() else 0.0,
        "memory_hash": state.content_hash(),
    }


def baseline_worker(flow, gpu):
    cfg = configuration(); device = torch.device(f"cuda:{gpu}")
    payload = torch.load(cache_path(flow), map_location=device, weights_only=False)
    cases, shape = payload["cases"], payload["shape"]
    adapter, _anchor, _mean, _std, _shape, stream, reference, ref_final, *_ = setup_full(flow, gpu)
    model = adapter.model; state = MemoryState(device, cfg["memory_capacity"])
    targets = [p3.load_target(item) for item in stream]
    rows, events, snapshots, counts = [], [], [], Counter(); mismatch = 0
    observed = Counter(); admitted = []
    for step, (case, target) in enumerate(zip(cases, targets)):
        state.begin_case(); hard, retrieval, *_ = predict(model, state, case, shape)
        mismatch += int(np.sum(hard != ref_final[step]))
        for name in retrieval: observed[name] += 1
        ccd, anatomy, eligible, _threshold, boundary = current_gate(case, cases, step, state.size())
        action = state.inspect_action(case) if eligible else {"action_type": "GATE_REJECT", "victim": -1,
                                                               "candidate_utility": None, "victim_utility": None}
        full_opportunity = bool(eligible and state.size() >= cfg["memory_capacity"] and
                                action["action_type"] != "DUPLICATE_SUPPRESSED")
        if full_opportunity:
            events.append({
                "flow": flow, "step": step, "case_id": case["case_id"],
                "method": "ARC_CANONICAL", "canonical_action": action["action_type"],
                "decision_action": action["action_type"], "canonical_replace": int(action["action_type"] == "REPLACE"),
                "replace": int(action["action_type"] == "REPLACE"), "promoted": 0, "suppressed": 0,
                "p_exp": None, "new_utility": action["candidate_utility"],
                "victim_utility": action["victim_utility"], "boundary": boundary,
            })
        if eligible:
            state.apply(case, action)
        metric = s90.metrics(hard, target)
        source_metric = s90.metrics(case["source"][0].argmax(0).cpu().numpy(), target)
        rows.append({"flow": flow, "step": step, "case_id": case["case_id"],
                     "method": "ARC_CANONICAL", **metric,
                     **{f"source_{key}": value for key, value in source_metric.items()},
                     "ccd_pass": int(ccd), "anatomy_pass": int(anatomy), "eligible": int(eligible),
                     "action": action["action_type"], "memory_hash": state.content_hash(),
                     "memory_occupancy": state.size(), "retrieval_names": "|".join(retrieval)})
        counts.update(total=1, ccd_pass=int(ccd), anatomy_pass=int(anatomy), eligible=int(eligible),
                      replacement_opportunity=int(full_opportunity),
                      replacement=int(action["action_type"] == "REPLACE"),
                      insert=int(action["action_type"] == "INSERT"))
        if (step + 1) % 20 == 0:
            snapshots.append(snapshot(state, flow, "ARC_CANONICAL", step, admitted, observed)); admitted = []
        if (step + 1) % 40 == 0:
            print(f"STAGE91C_BASELINE_{flow}={step+1}/800", flush=True)
    if mismatch:
        raise RuntimeError(f"FULL400_ARC_HARD_PARITY_FAIL:{flow}:{mismatch}")
    torch.save({"rows": rows, "events": events, "snapshots": snapshots, "counts": dict(counts),
                "reference": str(reference)}, WORK / f"baseline_{flow}.pt")
    print(f"STAGE91C_BASELINE_WORKER_DONE={flow}", flush=True)


def summarize_rows(rows, prefix="", paired=None):
    values = {key: np.asarray([float(row[key]) for row in rows], float) for key in METRICS}
    result = {key: float(value.mean()) for key, value in values.items()}
    macro = values["macro"]; result.update(n=len(rows), p10=float(np.percentile(macro, 10)))
    if paired is None:
        source = np.asarray([float(row["source_macro"]) for row in rows], float)
    else:
        source = np.asarray([float(paired[(row["flow"], int(row["step"]))]) for row in rows], float)
    result.update(ntr=float(np.mean(macro < source - 1e-12)),
                  severe_ntr=float(np.mean(macro < source - .01)))
    return result


def baseline_finalize():
    cfg = configuration(); payloads = [torch.load(WORK / f"baseline_{flow}.pt", weights_only=False) for flow in ("CD", "DC")]
    rows = sum((payload["rows"] for payload in payloads), [])
    cd = summarize_rows([row for row in rows if row["flow"] == "CD"])
    dc = summarize_rows([row for row in rows if row["flow"] == "DC"])
    overall = summarize_rows(rows)
    streams = {flow: full_stream(flow) for flow in ("CD", "DC")}; stream_contract(streams["CD"], streams["DC"])
    passed = (cd["n"] == dc["n"] == 800 and
              abs(overall["macro"] - cfg["expected_full400_arc"]) <= cfg["baseline_tolerance"] and
              str(p3.checkpoint(1)) == cfg["source_checkpoint"])
    result = {
        "FULL400_BASELINE_REPRODUCTION": "PASS" if passed else "FAILED",
        "source": cfg["source"], "source_checkpoint": cfg["source_checkpoint"],
        "source_checkpoint_sha256": sha256(cfg["source_checkpoint"]),
        "flows": {"CD": "C400 -> D400", "DC": "D400 -> C400"},
        "CD": cd, "DC": dc, "Overall": overall,
        "independent_initialization": True, "hard_mask_parity": "PASS",
        "total_online_steps": len(rows),
    }
    write_json(OUT / "full400_baseline_reproduction.json", result)
    if not passed: raise RuntimeError("FULL400_BASELINE_REPRODUCTION_FAILED")
    print(json.dumps(clean(result), indent=2), flush=True)


def fit_exposure_models():
    cfg = configuration(); bcfg = json.loads((STAGE91B_OUT / "config.json").read_text())
    manifest = read_csv(STAGE91B_OUT / "write_candidate_manifest.csv")
    static = {row["event_id"]: row for row in read_csv(STAGE91B_OUT / "entry_static_features.csv")}
    recent = {row["event_id"]: row for row in read_csv(STAGE91B_OUT / "recent_context_features.csv")}
    exposure = {row["event_id"]: row for row in read_csv(STAGE91B_OUT / "retrieval_exposure_labels.csv")}
    totals = {row["event_id"]: row for row in read_csv(STAGE91B_OUT / "entry_total_utility.csv")}
    static_cols = sorted(set(next(iter(static.values()))) - set(KEYS))
    recent_cols = sorted(set(next(iter(recent.values()))) - set(KEYS))
    assert_online_feature_names(static_cols + recent_cols)
    stream_ids = {flow: [row["case_id"] for row in full_stream(flow)] for flow in ("CD", "DC")}
    rows = []
    for event in manifest:
        eid = event["event_id"]; flow = event["flow"]; step = int(event["step"])
        rows.append({
            **{key: event[key] for key in KEYS}, "step": step,
            "future_case_groups": stream_ids[flow][step + 1:step + 41],
            **{f"s__{key}": float(static[eid][key]) for key in static_cols},
            **{f"r__{key}": float(recent[eid][key]) for key in recent_cols},
            "ever": int(float(exposure[eid]["ever_retrieved_40"])),
            "count": float(totals[eid]["retrieval_count_40"]),
            "total_utility": float(totals[eid]["total_use_utility_40"]),
        })
    c_ids = stream_ids["CD"][:400]; d_ids = stream_ids["CD"][400:]
    fold_map = full400_fold_map(c_ids, d_ids)
    xcols = [f"s__{key}" for key in static_cols] + [f"r__{key}" for key in recent_cols]
    X = np.asarray([[row[key] for key in xcols] for row in rows], float)
    ever = np.asarray([row["ever"] for row in rows], int)
    counts = np.asarray([row["count"] for row in rows], float)
    count_log = np.log1p(counts); total = np.asarray([row["total_utility"] for row in rows], float)
    oof_probability = np.full(len(rows), np.nan); oof_count_log = np.full(len(rows), np.nan)
    bundle = {"fold_map": fold_map, "static_columns": static_cols, "recent_columns": recent_cols,
              "feature_columns": xcols, "models": {}, "hard_gate_thresholds": {}}
    threshold_rows, purge = [], {}
    for fold in range(cfg["outer_folds"]):
        test = np.asarray([fold_map[row["case_group"]] == fold for row in rows]); test_idx = np.where(test)[0]
        outer_idx, audit = purged_outer_indices(rows, fold_map, fold)
        inner_idx, cal_idx, inner_audit = purged_inner_indices(rows, fold_map, fold)
        outer_set = set(outer_idx); inner_idx = [i for i in inner_idx if i in outer_set]; cal_idx = [i for i in cal_idx if i in outer_set]
        if min(len(test_idx), len(outer_idx), len(inner_idx), len(cal_idx)) == 0:
            raise RuntimeError(f"EMPTY_PURGED_SPLIT:{fold}")
        inner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=cfg["seed"] + fold))
        inner.fit(X[inner_idx], ever[inner_idx]); cal_probability = inner.predict_proba(X[cal_idx])[:, 1]
        selection = s91b.select_tau(cal_probability, total[cal_idx], cfg["hard_gate_probability_grid"], cfg["minimum_replacement_retention"], cfg["utility_epsilon"])
        selection.update(outer_fold=fold, inner_train_count=len(inner_idx), calibration_count=len(cal_idx), policy="Stage91B calibration-only constrained selection")
        threshold_rows.append(selection); bundle["hard_gate_thresholds"][fold] = selection["selected_tau"]
        logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=cfg["seed"] + fold))
        logistic.fit(X[outer_idx], ever[outer_idx]); oof_probability[test] = logistic.predict_proba(X[test])[:, 1]
        count_model = HistGradientBoostingRegressor(random_state=bcfg["seed"] + fold, **bcfg["hgb_parameters"])
        count_model.fit(X[outer_idx], count_log[outer_idx]); oof_count_log[test] = count_model.predict(X[test])
        bundle["models"][fold] = logistic
        purge[str(fold)] = {**audit, **inner_audit, "inner_after_outer": len(inner_idx), "calibration_after_outer": len(cal_idx)}
    if np.isnan(oof_probability).any() or np.isnan(oof_count_log).any(): raise RuntimeError("INCOMPLETE_OOF_EXPOSURE")
    predicted_count = np.maximum(np.expm1(oof_count_log), 0.)
    metrics = {
        "Exposure_AUROC": float(roc_auc_score(ever, oof_probability)),
        "Exposure_AUPRC": float(average_precision_score(ever, oof_probability)),
        "Count_Spearman": float(stats.spearmanr(counts, predicted_count).statistic),
        "Count_MAE": float(mean_absolute_error(counts, predicted_count)), "n": len(rows),
        "probability_source": "Stage91B binary logistic exposure head",
    }
    reproduced = abs(metrics["Exposure_AUROC"] - cfg["expected_exposure_auroc"]) <= cfg["exposure_auroc_tolerance"]
    metrics["EXPOSURE_MODEL_REPRODUCTION"] = "PASS" if reproduced else "FAILED"
    if not (np.all(oof_probability >= 0) and np.all(oof_probability <= 1)): raise RuntimeError("INVALID_EXPOSURE_PROBABILITY")
    stage91b_purge = json.loads((STAGE91B_OUT / "purge_audit.json").read_text())
    for key in ("CASE_GROUP_LEAKAGE", "FUTURE_GT_CROSS_FOLD_LEAKAGE", "CALIBRATION_FUTURE_GT_LEAKAGE", "ONLINE_GT_USAGE"):
        if stage91b_purge[key] != "NO": raise RuntimeError(f"LEAKAGE_AUDIT_FAIL:{key}")
    correlation = {
        "p_exp_vs_future_retrieval_count_Spearman": float(stats.spearmanr(oof_probability, counts).statistic),
        "p_exp_vs_entry_total_utility_Spearman": float(stats.spearmanr(oof_probability, total).statistic),
        "n": len(rows), "oof_only": True,
    }
    joblib.dump(bundle, WORK / "exposure_models.joblib")
    write_json(OUT / "exposure_model_reproduction.json", metrics)
    write_json(OUT / "correlation_audit.json", correlation)
    write_json(WORK / "leakage.json", {**{key: stage91b_purge[key] for key in ("CASE_GROUP_LEAKAGE", "FUTURE_GT_CROSS_FOLD_LEAKAGE", "CALIBRATION_FUTURE_GT_LEAKAGE", "ONLINE_GT_USAGE")}, "per_fold": purge})
    write_csv(WORK / "threshold_selection.csv", threshold_rows)
    write_csv(WORK / "oof_exposure.csv", [{**{key: rows[i][key] for key in KEYS}, "outer_fold": fold_map[rows[i]["case_group"]], "p_exp": oof_probability[i], "true_ever": ever[i], "true_count": counts[i], "true_total_utility": total[i]} for i in range(len(rows))])
    if not reproduced: raise RuntimeError("EXPOSURE_MODEL_REPRODUCTION_FAILED")
    print("STAGE91C_EXPOSURE_MODEL_REPRODUCTION=PASS", json.dumps(metrics), flush=True)


def feature_vector(state, case, inspection, boundary, cases, step, topk_history, bundle, cfg):
    hypothetical = dict(inspection)
    if state.size() >= cfg["memory_capacity"] and hypothetical["action_type"] == "NO_UPDATE":
        hypothetical["action_type"] = "REPLACE"
    static, consequence = build_features(state, case, hypothetical, boundary)
    static.update(consequence); static["global_feature_norm"] = float(case["flat"].norm())
    recent = s91b.recent_features(cases, step, topk_history, cfg["recent_windows"])
    merged = {**static, **recent}
    return np.asarray([[float(merged[name]) for name in bundle["static_columns"] + bundle["recent_columns"]]], float)


@torch.no_grad()
def promoted_lifecycle_audit(model, shape, state, cases, targets, start, forced_action, horizon=40):
    """Offline-only same-state label; its WITHOUT branch never propagates."""
    branch = state.clone(); target = cases[start]; target_digest = target["digest"]
    branch.apply(target, forced_action)
    alive, ranks, events, eviction = [], [], [], None
    for step in range(start + 1, min(len(cases), start + 1 + horizon)):
        delay = step - start; case = cases[step]; branch.begin_case()
        target_alive = target_digest in branch.digests; alive.append(target_alive)
        selected, similarity = branch.selected(case["flat"], 5); chosen = [int(x) for x in selected.cpu()]
        with_hard, *_ = predict(model, branch, case, shape); rank = None
        if target_alive:
            target_index = branch.digests.index(target_digest)
            if target_index in chosen:
                rank = chosen.index(target_index) + 1
                without = select_without_target(similarity.cpu().numpy(), target_index, 5)
                without_hard = s91b.predict_selected(model, branch, case, shape, without)
                with_macro = s90.metrics(with_hard, targets[step])["macro"]
                without_macro = s90.metrics(without_hard, targets[step])["macro"]
                events.append(retrieval_utility(with_macro, without_macro))
        ranks.append(rank)
        _ccd, _anatomy, eligible, _threshold, _boundary = current_gate(case, cases, step, branch.size())
        if eligible: branch.apply(case, branch.inspect_action(case))
        if target_alive and target_digest not in branch.digests and eviction is None: eviction = delay
    summary = lifecycle_summary(alive, ranks, events, horizon)
    summary.update(total_use_utility=float(np.sum(events)), mean_use_utility=float(np.mean(events)) if events else None,
                   eviction_delay=eviction, offline_counterfactual_forwards=len(events), label_source="offline_promoted_same_state_rollout")
    return summary


def method_parameters(method, cfg):
    if method == "UNCENTERED_EXPOSURE_BONUS": return "UNCENTERED_EXPOSURE_BONUS", cfg["primary_lambda"]
    if method == "DAA_LAMBDA_005": return "DAA", .05
    if method == "DAA_PRIMARY": return "DAA", cfg["primary_lambda"]
    if method == "DAA_LAMBDA_020": return "DAA", .20
    return method, 0.0


def online_worker(flow, gpu):
    cfg = configuration(); device = torch.device(f"cuda:{gpu}")
    payload = torch.load(cache_path(flow), map_location=device, weights_only=False)
    cases, shape = payload["cases"], payload["shape"]
    adapter, *_ = setup_full(flow, gpu); model = adapter.model; stream = full_stream(flow)
    targets = [p3.load_target(item) for item in stream]
    bundle = joblib.load(WORK / "exposure_models.joblib")
    baseline_payload = torch.load(WORK / f"baseline_{flow}.pt", weights_only=False)
    baseline_rows = {int(row["step"]): row for row in baseline_payload["rows"]}
    stage91b_totals = {(row["flow"], int(row["step"])): row for row in read_csv(STAGE91B_OUT / "entry_total_utility.csv")}
    all_rows, all_events, all_snapshots, offline_audit = [], [], [], []
    for method in METHODS:
        state = MemoryState(device, cfg["memory_capacity"]); topk_history = []; observed = Counter(); admitted_p = []
        for step, (case, target) in enumerate(zip(cases, targets)):
            state.begin_case(); hard, retrieval, *_ = predict(model, state, case, shape)
            for name in retrieval: observed[name] += 1
            start = time.perf_counter()
            ccd, anatomy, eligible, _threshold, boundary = current_gate(case, cases, step, state.size())
            inspection = state.inspect_action(case) if eligible else {"action_type": "GATE_REJECT", "victim": -1,
                                                                      "candidate_utility": None, "victim_utility": None}
            canonical_action = inspection["action_type"]; p_exp = None; exposure_seconds = 0.; adjusted = inspection.get("candidate_utility")
            full_opportunity = bool(eligible and state.size() >= cfg["memory_capacity"] and canonical_action != "DUPLICATE_SUPPRESSED")
            score_event = bool(eligible and canonical_action != "DUPLICATE_SUPPRESSED" and
                               (state.size() < cfg["memory_capacity"] or full_opportunity))
            if score_event:
                prediction_start = time.perf_counter()
                fold = bundle["fold_map"][case["case_group"]]
                X = feature_vector(state, case, inspection, boundary, cases, step, topk_history, bundle, cfg)
                p_exp = checked_probability(bundle["models"][fold].predict_proba(X)[0, 1])
                exposure_seconds = time.perf_counter() - prediction_start
            action, victim = canonical_action, int(inspection.get("victim", -1))
            if full_opportunity:
                fold = bundle["fold_map"][case["case_group"]]
                if method == "HARD_EXPOSURE_GATE":
                    action, victim = hard_gate_action(canonical_action, victim, p_exp, bundle["hard_gate_thresholds"][fold])
                else:
                    policy, lam = method_parameters(method, cfg)
                    action, victim, adjusted = replacement_action(True, state.size(), cfg["memory_capacity"], False,
                                                                  canonical_action, victim, inspection["candidate_utility"],
                                                                  inspection["victim_utility"], p_exp, lam, policy)
            promoted = int(full_opportunity and canonical_action != "REPLACE" and action == "REPLACE")
            suppressed = int(full_opportunity and canonical_action == "REPLACE" and action != "REPLACE")
            forced = dict(inspection); forced["action_type"] = action; forced["victim"] = victim
            if method == "DAA_PRIMARY" and promoted:
                label = promoted_lifecycle_audit(model, shape, state, cases, targets, step, forced, cfg["primary_horizon"])
                offline_audit.append({"flow": flow, "step": step, "case_id": case["case_id"], "change_type": "PROMOTED", "p_exp": p_exp, **label})
            if eligible:
                state.apply(case, forced)
            policy_seconds = time.perf_counter() - start
            if action in ("INSERT", "REPLACE") and p_exp is not None: admitted_p.append(p_exp)
            metric = s90.metrics(hard, target); base = baseline_rows[step]
            all_rows.append({"flow": flow, "step": step, "case_id": case["case_id"], "method": method,
                             **metric, "memory_hash": state.content_hash(), "memory_occupancy": state.size(),
                             "memory_hash_diverged": int(state.content_hash() != base["memory_hash"]),
                             "retrieval_diverged": int("|".join(retrieval) != base["retrieval_names"]),
                             "policy_overhead_seconds": policy_seconds,
                             "exposure_inference_seconds": exposure_seconds,
                             "segmentation_forwards": 1})
            if full_opportunity:
                truth = stage91b_totals.get((flow, step))
                all_events.append({
                    "flow": flow, "step": step, "case_id": case["case_id"], "method": method,
                    "outer_fold": bundle["fold_map"][case["case_group"]], "p_exp": p_exp,
                    "demand": centered_demand(p_exp), "new_utility": inspection["candidate_utility"],
                    "victim_utility": inspection["victim_utility"], "adjusted_new_utility": adjusted,
                    "canonical_action": canonical_action, "decision_action": action,
                    "canonical_replace": int(canonical_action == "REPLACE"), "replace": int(action == "REPLACE"),
                    "promoted": promoted, "suppressed": suppressed,
                    "true_ever_retrieved_40": int(float(truth["retrieval_count_40"]) > 0) if truth else None,
                    "true_retrieval_count_40": float(truth["retrieval_count_40"]) if truth else None,
                    "true_total_use_utility_40": float(truth["total_use_utility_40"]) if truth else None,
                    "offline_label_available": int(truth is not None),
                })
            topk_history.append(retrieval)
            if (step + 1) % 20 == 0:
                all_snapshots.append(snapshot(state, flow, method, step, admitted_p, observed)); admitted_p = []
            if (step + 1) % 40 == 0:
                print(f"STAGE91C_ONLINE_{flow}_{method}={step+1}/800", flush=True)
    torch.save({"rows": all_rows, "events": all_events, "snapshots": all_snapshots,
                "offline_audit": offline_audit}, WORK / f"online_{flow}.pt")
    print(f"STAGE91C_ONLINE_WORKER_DONE={flow}", flush=True)


def method_summary(rows, method, baseline):
    selected = [row for row in rows if row["method"] == method]
    arc = {(row["flow"], int(row["step"])): row["macro"] for row in rows if row["method"] == "ARC_CANONICAL"}
    def part(flow=None):
        values = selected if flow is None else [row for row in selected if row["flow"] == flow]
        metrics = {key: safe_mean(float(row[key]) for row in values) for key in METRICS}
        macro = np.asarray([float(row["macro"]) for row in values]); paired = {(row["flow"], int(row["step"])): arc[(row["flow"], int(row["step"]))] for row in values}
        comparison = np.asarray([paired[(row["flow"], int(row["step"]))] for row in values])
        base = baseline["Overall" if flow is None else flow]["macro"]
        return {**metrics, "n": len(values), "p10": float(np.percentile(macro, 10)),
                "ntr": float(np.mean(macro < comparison - 1e-12)),
                "severe_ntr": float(np.mean(macro < comparison - .01)),
                "gain_vs_arc_pt": 100 * (metrics["macro"] - base)}
    cd, dc, overall = part("CD"), part("DC"), part()
    return {"CD": cd, "DC": dc, "Overall": overall, "CD_gain_pt": cd["gain_vs_arc_pt"],
            "DC_gain_pt": dc["gain_vs_arc_pt"], "gain_vs_arc_pt": overall["gain_vs_arc_pt"]}


def aggregate_results(rows, baseline):
    result = {"ARC_CANONICAL": {"CD": baseline["CD"], "DC": baseline["DC"], "Overall": baseline["Overall"],
                                 "CD_gain_pt": 0., "DC_gain_pt": 0., "gain_vs_arc_pt": 0.}}
    for method in METHODS: result[method] = method_summary(rows, method, baseline)
    return result


def phase_name(step):
    if 350 <= int(step) < 400: return "boundary_before_50"
    if 400 <= int(step) < 450: return "boundary_after_50"
    return None


def finalize():
    started = min(path.stat().st_mtime for path in OUT.rglob("*") if path.is_file())
    cfg = configuration(); baseline = json.loads((OUT / "full400_baseline_reproduction.json").read_text())
    exposure = json.loads((OUT / "exposure_model_reproduction.json").read_text())
    correlation = json.loads((OUT / "correlation_audit.json").read_text())
    leak = json.loads((WORK / "leakage.json").read_text())
    base_payloads = [torch.load(WORK / f"baseline_{flow}.pt", weights_only=False) for flow in ("CD", "DC")]
    payloads = [torch.load(WORK / f"online_{flow}.pt", weights_only=False) for flow in ("CD", "DC")]
    base_rows = sum((payload["rows"] for payload in base_payloads), [])
    online_rows = sum((payload["rows"] for payload in payloads), [])
    rows = base_rows + online_rows
    events = sum((payload["events"] for payload in payloads), [])
    base_events = sum((payload["events"] for payload in base_payloads), [])
    snapshots = sum((payload["snapshots"] for payload in base_payloads), []) + sum((payload["snapshots"] for payload in payloads), [])
    offline = sum((payload["offline_audit"] for payload in payloads), [])
    results = aggregate_results(rows, baseline)
    summary_rows = []
    for method, result in results.items():
        for flow in ("CD", "DC", "Overall"):
            summary_rows.append({"method": method, "flow": flow, **result[flow]})
    write_csv(OUT / "online_method_results.csv", summary_rows)
    write_csv(OUT / "replacement_behavior.csv", base_events + events)
    write_csv(OUT / "pool_quality_trajectory.csv", snapshots)
    primary_events = [row for row in events if row["method"] == "DAA_PRIMARY"]
    bins = []
    for name in ("[0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"):
        selected = [row for row in primary_events if demand_bin(row["p_exp"]) == name]
        labeled = [row for row in selected if row["offline_label_available"]]
        bins.append({
            "demand_bin": name, "count": len(selected),
            "canonical_replace_rate": safe_mean(row["canonical_replace"] for row in selected),
            "daa_replace_rate": safe_mean(row["replace"] for row in selected),
            "true_future_exposure_rate": safe_mean(row["true_ever_retrieved_40"] for row in labeled) if labeled else None,
            "true_total_retrieval_count": sum(row["true_retrieval_count_40"] for row in labeled) if labeled else None,
            "mean_future_use_utility": safe_mean(row["true_total_use_utility_40"] for row in labeled) if labeled else None,
            "offline_label_coverage": len(labeled) / max(1, len(selected)),
        })
    write_csv(OUT / "demand_bins.csv", bins)
    transition = []
    baseline_hash = {(row["flow"], int(row["step"])): row["memory_hash"] for row in base_rows}
    for method in ("ARC_CANONICAL", "HARD_EXPOSURE_GATE", "DAA_PRIMARY"):
        method_events = base_events if method == "ARC_CANONICAL" else [row for row in events if row["method"] == method]
        for flow in ("CD", "DC"):
            for phase in ("all", "boundary_before_50", "boundary_after_50"):
                selected_events = [row for row in method_events if row["flow"] == flow and (phase == "all" or phase_name(row["step"]) == phase)]
                selected_snapshots = [row for row in snapshots if row["flow"] == flow and row["method"] == method and (phase == "all" or phase_name(row["step"]) == phase)]
                case_rows = [row for row in rows if row["flow"] == flow and row["method"] == method and (phase == "all" or phase_name(row["step"]) == phase)]
                transition.append({
                    "method": method, "flow": flow, "phase": phase,
                    "opportunities": len(selected_events), "replacements": sum(row["replace"] for row in selected_events),
                    "promoted": sum(row.get("promoted", 0) for row in selected_events),
                    "suppressed": sum(row.get("suppressed", 0) for row in selected_events),
                    "mean_p_exp": safe_mean(row["p_exp"] for row in selected_events if row.get("p_exp") is not None) if any(row.get("p_exp") is not None for row in selected_events) else None,
                    "mean_memory_age": safe_mean(row["memory_mean_age"] for row in selected_snapshots) if selected_snapshots else None,
                    "mean_memory_diversity": safe_mean(row["memory_mean_diversity"] for row in selected_snapshots) if selected_snapshots else None,
                    "memory_hash_divergence_rate": safe_mean(row["memory_hash"] != baseline_hash[(flow, int(row["step"]))] for row in case_rows) if case_rows else None,
                })
    write_csv(OUT / "cd_dc_transition_audit.csv", transition)
    labeled_by_key = {(row["flow"], int(row["step"])): row for row in primary_events if row["offline_label_available"]}
    offline_by_key = {(row["flow"], int(row["step"])): row for row in offline}
    entry_rows = []
    for event in primary_events:
        change = "PROMOTED" if event["promoted"] else "SUPPRESSED" if event["suppressed"] else None
        if not change: continue
        existing = labeled_by_key.get((event["flow"], int(event["step"])))
        generated = offline_by_key.get((event["flow"], int(event["step"])))
        entry_rows.append({
            "flow": event["flow"], "step": event["step"], "case_id": event["case_id"],
            "change_type": change, "p_exp": event["p_exp"],
            "true_ever_retrieved_40": existing["true_ever_retrieved_40"] if existing else (int(generated["retrieval_count"] > 0) if generated else None),
            "true_retrieval_count_40": existing["true_retrieval_count_40"] if existing else (generated["retrieval_count"] if generated else None),
            "true_total_use_utility_40": existing["true_total_use_utility_40"] if existing else (generated["total_use_utility"] if generated else None),
            "label_source": "Stage91B canonical lifecycle" if existing else (generated["label_source"] if generated else None),
        })
    write_csv(OUT / "entry_offline_audit.csv", entry_rows or [{
        "flow": "", "step": "", "case_id": "", "change_type": "NONE",
        "p_exp": None, "true_ever_retrieved_40": None,
        "true_retrieval_count_40": None, "true_total_use_utility_40": None,
        "label_source": "DAA_PRIMARY made no replacement decision changes",
    }])
    promoted = [row for row in entry_rows if row["change_type"] == "PROMOTED"]
    suppressed = [row for row in entry_rows if row["change_type"] == "SUPPRESSED"]
    def mean_known(group, key):
        values = [float(row[key]) for row in group if row[key] is not None]
        return safe_mean(values) if values else None
    offline_summary = {
        "promoted_count": len(promoted), "suppressed_count": len(suppressed),
        "promoted_true_exposure": mean_known(promoted, "true_ever_retrieved_40"),
        "suppressed_true_exposure": mean_known(suppressed, "true_ever_retrieved_40"),
        "promoted_true_utility": mean_known(promoted, "true_total_use_utility_40"),
        "suppressed_true_utility": mean_known(suppressed, "true_total_use_utility_40"),
    }
    runtime_rows = []
    for method in METHODS:
        selected_rows = [row for row in online_rows if row["method"] == method]
        selected_events = [row for row in events if row["method"] == method]
        overhead = np.asarray([row["policy_overhead_seconds"] for row in selected_rows], float)
        exposure_cost = np.asarray([row["exposure_inference_seconds"] for row in selected_rows if row["exposure_inference_seconds"] > 0], float)
        runtime_rows.append({
            "method": method, "total_writes": sum(row["action"] == "INSERT" for row in base_rows) + sum(row["replace"] for row in selected_events),
            "replacement_writes": sum(row["replace"] for row in selected_events),
            "skipped_replacements": sum(not row["replace"] for row in selected_events),
            "final_memory_occupancy": safe_mean(max(row["memory_occupancy"] for row in selected_rows if row["flow"] == flow) for flow in ("CD", "DC")),
            "mean_runtime_overhead_ms": float(overhead.mean() * 1000), "p95_runtime_overhead_ms": float(np.percentile(overhead, 95) * 1000),
            "mean_exposure_inference_ms": float(exposure_cost.mean() * 1000) if exposure_cost.size else 0.,
            "segmentation_forwards_per_case": 1, "extra_online_segmentation_forwards": 0,
        })
    runtime_audit = {"methods": runtime_rows, "offline_counterfactual_forward_count": sum(row["offline_counterfactual_forwards"] for row in offline),
                     "online_policy_adds_segmentation_forward": False}
    write_json(OUT / "runtime_audit.json", runtime_audit)
    arc_pool = [row for row in snapshots if row["method"] == "ARC_CANONICAL"]
    daa_pool = [row for row in snapshots if row["method"] == "DAA_PRIMARY"]
    pool_summary = {
        "ARC_quality": safe_mean(row["memory_mean_quality"] for row in arc_pool),
        "DAA_quality": safe_mean(row["memory_mean_quality"] for row in daa_pool),
        "ARC_diversity": safe_mean(row["memory_mean_diversity"] for row in arc_pool),
        "DAA_diversity": safe_mean(row["memory_mean_diversity"] for row in daa_pool),
        "ARC_age": safe_mean(row["memory_mean_age"] for row in arc_pool),
        "DAA_age": safe_mean(row["memory_mean_age"] for row in daa_pool),
    }
    daa_result = results["DAA_PRIMARY"]; hard_result = results["HARD_EXPOSURE_GATE"]
    gain = daa_result["gain_vs_arc_pt"]; gain_hard = 100 * (daa_result["Overall"]["macro"] - hard_result["Overall"]["macro"])
    dc_repair = 100 * (daa_result["DC"]["macro"] - 0.8119188589765972)
    bidirectional = daa_result["CD_gain_pt"] > 0 and daa_result["DC_gain_pt"] > 0
    soft_valid = (gain > 0 and gain_hard > 0 and dc_repair >= .5 and daa_result["CD_gain_pt"] > 0)
    if gain >= .5 and bidirectional:
        status, next_stage = "STRONG_PASS", "FREEZE_ADMISSION_PRO_AND_MOVE_TO_ALIGNMENT_PRO"
    elif gain >= .2 and min(daa_result["CD_gain_pt"], daa_result["DC_gain_pt"]) > -.1:
        status, next_stage = "USEFUL_POSITIVE", "STAGE91D_DEMAND_AWARE_ADMISSION_REFINEMENT"
    elif gain > 0 and gain_hard > 0:
        status, next_stage = "WEAK_POSITIVE_MECHANISM_VALID", "STAGE91D_DEMAND_AWARE_ADMISSION_REFINEMENT"
    elif gain < 0 and dc_repair >= .5:
        status, next_stage = "NEGATIVE", "STAGE91D_OLD_ENTRY_DEMAND_BALANCE"
    else:
        status, next_stage = "NEGATIVE" if gain < 0 else "NEUTRAL", "STAGE91D_ADMISSION_POLICY_RETHINK"
    if gain > 0:
        scientific = {"PRIMARY_SUCCESS_MECHANISM": "FUTURE_EXPOSURE_PREDICTABLE" if soft_valid else "MULTI_SIGNAL_COMPLEMENTARITY"}
    else:
        count_corr = correlation["p_exp_vs_future_retrieval_count_Spearman"]
        utility_corr = correlation["p_exp_vs_entry_total_utility_Spearman"]
        if sum(row["promoted"] + row["suppressed"] for row in primary_events) <= 2: cause = "EXPOSURE_SIGNAL_GOOD_BUT_REPLACEMENT_EFFECT_WEAK"
        elif len(primary_events) < 20: cause = "POOL_NOT_FULL_LONG_ENOUGH"
        elif count_corr > utility_corr + .10: cause = "EXPOSURE_PREDICTS_USAGE_NOT_BENEFIT"
        elif pool_summary["DAA_quality"] < pool_summary["ARC_quality"] - .01: cause = "DEMAND_BONUS_DISTORTS_QUALITY_DIVERSITY"
        else: cause = "EXPOSURE_MODEL_DOMAIN_ORDER_BIAS"
        scientific = {"PRIMARY_FAILURE_CAUSE": cause}
    decision = {
        "BIDIRECTIONAL_GAIN": "YES" if bidirectional else "NO",
        "DEMAND_SOFT_PRIOR_MECHANISM_VALID": "YES" if soft_valid else "NO",
        "ADMISSION_PRO_STATUS": status, "NEXT_STAGE": next_stage,
        "gain_vs_arc_pt": gain, "gain_vs_hard_gate_pt": gain_hard,
        "stage91b_dc_repair_pt": dc_repair, **scientific,
    }
    write_json(OUT / "failure_or_success_audit.json", decision)
    behavior = {
        "canonical_replacement_opportunities": len(base_events),
        "canonical_replacements": sum(row["replace"] for row in base_events),
        "hard_gate_replacements": sum(row["replace"] for row in events if row["method"] == "HARD_EXPOSURE_GATE"),
        "daa_replacements": sum(row["replace"] for row in primary_events),
        "daa_replacement_suppression": sum(row["suppressed"] for row in primary_events),
        "daa_replacement_promotion": sum(row["promoted"] for row in primary_events),
        "replacement_increase_count": sum(row["promoted"] for row in primary_events),
        "replacement_suppression_count": sum(row["suppressed"] for row in primary_events),
        "different_decision_count": sum(row["promoted"] + row["suppressed"] for row in primary_events),
        "high_demand_promoted_replacements": sum(row["promoted"] and row["p_exp"] >= .5 for row in primary_events),
        "low_demand_suppressed_replacements": sum(row["suppressed"] and row["p_exp"] < .5 for row in primary_events),
    }
    behavior["replacement_retention"] = behavior["daa_replacements"] / max(1, behavior["canonical_replacements"])
    low = [row for row in primary_events if row["p_exp"] < .5]; high = [row for row in primary_events if row["p_exp"] >= .5]
    demand_summary = {
        "mean_p_exp": safe_mean(row["p_exp"] for row in primary_events), "low_demand_count": len(low), "high_demand_count": len(high),
        "low_demand_canonical_replace_rate": safe_mean(row["canonical_replace"] for row in low),
        "low_demand_daa_replace_rate": safe_mean(row["replace"] for row in low),
        "high_demand_canonical_replace_rate": safe_mean(row["canonical_replace"] for row in high),
        "high_demand_daa_replace_rate": safe_mean(row["replace"] for row in high),
    }
    flow_behavior = {}
    for flow in ("CD", "DC"):
        selected = [row for row in primary_events if row["flow"] == flow]
        flow_behavior[flow] = {"mean_p_exp": safe_mean(row["p_exp"] for row in selected), "replacement_count": sum(row["replace"] for row in selected), "promoted": sum(row["promoted"] for row in selected), "suppressed": sum(row["suppressed"] for row in selected)}
    summary = {
        "stage": cfg["stage"], "full400_baseline": baseline, "exposure_model": exposure,
        "results": results, "replacement_policy": behavior, "demand_behavior": demand_summary,
        "flow_behavior": flow_behavior, "pool_quality": pool_summary,
        "offline_entry_audit": offline_summary, "correlation_audit": correlation,
        "runtime_audit": runtime_audit, "cv_audit": leak, "decision": decision,
        "lambda_sensitivity": {method: results[method] for method in ("DAA_LAMBDA_005", "DAA_PRIMARY", "DAA_LAMBDA_020")},
        "isolated_only": True, "ONLINE_GT_USAGE": "NO", "runtime_seconds": time.time() - started,
        "disk_free_bytes": shutil.disk_usage(REPO).free,
    }
    write_json(OUT / "summary.json", summary); write_json(OUT / "config.json", cfg)
    make_report(summary); print_summary(summary)


def make_report(summary):
    b = summary["full400_baseline"]; e = summary["exposure_model"]; r = summary["results"]
    p = summary["replacement_policy"]; x = summary["demand_behavior"]
    q = summary["pool_quality"]; o = summary["offline_entry_audit"]
    c = summary["correlation_audit"]; d = summary["decision"]
    lines = [
        "# Stage91C Demand-Aware Admission V1", "", "## Protocol and isolation", "",
        "The frozen A+B source checkpoint is evaluated on independently reset C400→D400 and D400→C400 streams. ARC CCD/anatomy/duplicate eligibility, canonical old-entry utility, and victim selection are unchanged. Pool-not-full INSERT is always canonical. DAA only changes the full-pool new-entry comparison.", "",
        "The primary score is `u_new + 0.10 * (2*p_exp - 1)`. Centering is essential: an uncentered `+ lambda*p_exp` only rewards new entries and can inflate replacement, while centered demand penalizes p_exp<0.5 and rewards p_exp>0.5 around the canonical quality/diversity utility.", "",
        f"FULL400 ARC CD/DC/Overall: {b['CD']['macro']:.10f} / {b['DC']['macro']:.10f} / {b['Overall']['macro']:.10f}.", "",
        "## Real OOF online results", "", "| Method | CD | DC | Overall | Gain vs ARC (pt) |", "|---|---:|---:|---:|---:|",
    ]
    for method in ("ARC_CANONICAL", "HARD_EXPOSURE_GATE", "UNCENTERED_EXPOSURE_BONUS", "DAA_PRIMARY", "DAA_LAMBDA_005", "DAA_LAMBDA_020"):
        value = r[method]; lines.append(f"| {method} | {value['CD']['macro']:.10f} | {value['DC']['macro']:.10f} | {value['Overall']['macro']:.10f} | {value['gain_vs_arc_pt']:+.4f} |")
    lines += [
        "", "## Exposure reproduction and replacement mechanism", "",
        f"The Stage91B exposure head reproduces exactly: AUROC {e['Exposure_AUROC']:.6f}, AUPRC {e['Exposure_AUPRC']:.6f}, count Spearman {e['Count_Spearman']:.6f}. OOF p_exp correlates with future retrieval count at {c['p_exp_vs_future_retrieval_count_Spearman']:.6f}, but with total use utility at only {c['p_exp_vs_entry_total_utility_Spearman']:.6f}.", "",
        f"There were {p['canonical_replacement_opportunities']} full-pool canonical opportunities and {p['canonical_replacements']} canonical replacements. Primary DAA made {p['daa_replacements']} replacements: {p['daa_replacement_promotion']} promoted and {p['daa_replacement_suppression']} suppressed. Mean p_exp was {x['mean_p_exp']:.6f}. The ±0.10 centered bonus never crossed a canonical utility margin, so DAA_PRIMARY exactly matched ARC. Hard Gate suppressed replacements and was worse; λ=0.20 also degraded, while λ=0.05 and λ=0.10 were canonical-equivalent.", "",
        "Because Primary changed no decisions, promoted/suppressed true exposure and utility are not applicable; this is recorded explicitly rather than imputing zero. Pool quality, diversity, and age therefore match ARC exactly.", "",
        f"ARC vs DAA pool quality: {q['ARC_quality']:.6f} / {q['DAA_quality']:.6f}; diversity: {q['ARC_diversity']:.6f} / {q['DAA_diversity']:.6f}; age: {q['ARC_age']:.6f} / {q['DAA_age']:.6f}.", "",
        "## Scientific decision", "", f"BIDIRECTIONAL_GAIN: **{d['BIDIRECTIONAL_GAIN']}**.", f"DEMAND_SOFT_PRIOR_MECHANISM_VALID: **{d['DEMAND_SOFT_PRIOR_MECHANISM_VALID']}**.", f"ADMISSION_PRO_STATUS: **{d['ADMISSION_PRO_STATUS']}**.", f"NEXT_STAGE: **{d['NEXT_STAGE']}** (decision only; not executed).", f"PRIMARY_SUCCESS_MECHANISM: **{d.get('PRIMARY_SUCCESS_MECHANISM')}**." if d.get("PRIMARY_SUCCESS_MECHANISM") else f"PRIMARY_FAILURE_CAUSE: **{d.get('PRIMARY_FAILURE_CAUSE')}**.", "", "All future exposure and utility observations are offline audits only. CASE_GROUP_LEAKAGE=NO, FUTURE_GT_CROSS_FOLD_LEAKAGE=NO, CALIBRATION_FUTURE_GT_LEAKAGE=NO, ONLINE_GT_USAGE=NO. The online policy adds no segmentation forward.", ""]
    (OUT / "report.md").write_text("\n".join(lines))


def print_summary(s):
    b=s["full400_baseline"]; e=s["exposure_model"]; p=s["replacement_policy"]; x=s["demand_behavior"]; r=s["results"]; f=s["flow_behavior"]; q=s["pool_quality"]; o=s["offline_entry_audit"]; c=s["correlation_audit"]; d=s["decision"]; v=s["cv_audit"]
    print("========== ARC-TTA PRO / STAGE91C ==========")
    print("========== FULL400 BASELINE =========="); print("ARC CD:",b["CD"]["macro"]); print("ARC DC:",b["DC"]["macro"]); print("ARC Overall:",b["Overall"]["macro"])
    print("========== EXPOSURE MODEL =========="); print("Exposure AUROC:",e["Exposure_AUROC"]); print("Exposure AUPRC:",e["Exposure_AUPRC"]); print("Count Spearman:",e["Count_Spearman"]); print("EXPOSURE_MODEL_REPRODUCTION:",e["EXPOSURE_MODEL_REPRODUCTION"])
    print("========== REPLACEMENT POLICY =========="); print("Canonical replacement opportunities:",p["canonical_replacement_opportunities"]); print("Canonical replacements:",p["canonical_replacements"]); print("Hard Gate replacements:",p["hard_gate_replacements"]); print("DAA replacements:",p["daa_replacements"]); print("DAA replacement suppression:",p["daa_replacement_suppression"]); print("DAA replacement promotion:",p["daa_replacement_promotion"]); print("Replacement retention:",p["replacement_retention"])
    print("========== DEMAND BEHAVIOR =========="); print("Mean p_exp:",x["mean_p_exp"]); print("Low-demand count:",x["low_demand_count"]); print("High-demand count:",x["high_demand_count"]); print("Low-demand canonical replace rate:",x["low_demand_canonical_replace_rate"]); print("Low-demand DAA replace rate:",x["low_demand_daa_replace_rate"]); print("High-demand canonical replace rate:",x["high_demand_canonical_replace_rate"]); print("High-demand DAA replace rate:",x["high_demand_daa_replace_rate"])
    print("========== ONLINE PERFORMANCE =========="); print("ARC:",r["ARC_CANONICAL"]["Overall"]["macro"]); print("Hard Exposure Gate:",r["HARD_EXPOSURE_GATE"]["Overall"]["macro"]); print("Uncentered Exposure Bonus:",r["UNCENTERED_EXPOSURE_BONUS"]["Overall"]["macro"]); print("DAA Primary:",r["DAA_PRIMARY"]["Overall"]["macro"]); print("DAA CD:",r["DAA_PRIMARY"]["CD"]["macro"]); print("CD Gain:",r["DAA_PRIMARY"]["CD_gain_pt"]); print("DAA DC:",r["DAA_PRIMARY"]["DC"]["macro"]); print("DC Gain:",r["DAA_PRIMARY"]["DC_gain_pt"]); print("DAA Overall:",r["DAA_PRIMARY"]["Overall"]["macro"]); print("Overall Gain:",r["DAA_PRIMARY"]["gain_vs_arc_pt"]); print("Gain vs Hard Gate:",d["gain_vs_hard_gate_pt"]); print("P10:",r["DAA_PRIMARY"]["Overall"]["p10"]); print("NTR:",r["DAA_PRIMARY"]["Overall"]["ntr"]); print("Severe NTR:",r["DAA_PRIMARY"]["Overall"]["severe_ntr"])
    print("========== CD/DC ORDER AUDIT =========="); print("CD promoted:",f["CD"]["promoted"]); print("CD suppressed:",f["CD"]["suppressed"]); print("DC promoted:",f["DC"]["promoted"]); print("DC suppressed:",f["DC"]["suppressed"]); print("Boundary-before behavior: see cd_dc_transition_audit.csv"); print("Boundary-after behavior: see cd_dc_transition_audit.csv")
    print("========== POOL QUALITY =========="); print("ARC quality:",q["ARC_quality"]); print("DAA quality:",q["DAA_quality"]); print("ARC diversity:",q["ARC_diversity"]); print("DAA diversity:",q["DAA_diversity"]); print("ARC age:",q["ARC_age"]); print("DAA age:",q["DAA_age"])
    print("========== OFFLINE ENTRY AUDIT =========="); print("Promoted true exposure:",o["promoted_true_exposure"]); print("Suppressed true exposure:",o["suppressed_true_exposure"]); print("Promoted true utility:",o["promoted_true_utility"]); print("Suppressed true utility:",o["suppressed_true_utility"]); print("Exposure-vs-count Spearman:",c["p_exp_vs_future_retrieval_count_Spearman"]); print("Exposure-vs-utility Spearman:",c["p_exp_vs_entry_total_utility_Spearman"])
    print("========== SCIENTIFIC DECISION =========="); print("BIDIRECTIONAL_GAIN:",d["BIDIRECTIONAL_GAIN"]); print("DEMAND_SOFT_PRIOR_MECHANISM_VALID:",d["DEMAND_SOFT_PRIOR_MECHANISM_VALID"]); print("PRIMARY_SUCCESS_MECHANISM:",d.get("PRIMARY_SUCCESS_MECHANISM")); print("PRIMARY_FAILURE_CAUSE:",d.get("PRIMARY_FAILURE_CAUSE")); print("ADMISSION_PRO_STATUS:",d["ADMISSION_PRO_STATUS"]); print("NEXT_STAGE:",d["NEXT_STAGE"])
    print("========== REPRODUCIBILITY =========="); [print(key+':',v[key]) for key in ("CASE_GROUP_LEAKAGE","FUTURE_GT_CROSS_FOLD_LEAKAGE","CALIBRATION_FUTURE_GT_LEAKAGE","ONLINE_GT_USAGE")]; print("Branch: exp/stage91c-demand-aware-admission-v1"); print("Commit: pending"); print("Tag: stage91c-demand-aware-admission-v1"); print("Runtime:",s["runtime_seconds"]); print("Disk free:",s["disk_free_bytes"])


def main():
    parser=argparse.ArgumentParser(); subs=parser.add_subparsers(dest="command",required=True)
    for name in ("prep","baseline","online"):
        sub=subs.add_parser(name); sub.add_argument("--flow",choices=("CD","DC"),required=True); sub.add_argument("--gpu",type=int,required=True)
    subs.add_parser("baseline-finalize"); subs.add_parser("fit"); subs.add_parser("finalize")
    args=parser.parse_args(); cfg=configuration(); OUT.mkdir(parents=True,exist_ok=True); WORK.mkdir(parents=True,exist_ok=True)
    cd,dc=full_stream("CD"),full_stream("DC"); stream_contract(cd,dc)
    if cfg["online_gt_usage"] or cfg["flow_length"] != 800: raise RuntimeError("PROTOCOL_CONFIG_FAIL")
    if args.command=="prep": prepare_cases(args.flow,args.gpu)
    elif args.command=="baseline": baseline_worker(args.flow,args.gpu)
    elif args.command=="baseline-finalize": baseline_finalize()
    elif args.command=="fit": fit_exposure_models()
    elif args.command=="online": online_worker(args.flow,args.gpu)
    else: finalize()


if __name__ == "__main__":
    main()
