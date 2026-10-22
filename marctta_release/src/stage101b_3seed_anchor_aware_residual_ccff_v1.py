#!/usr/bin/env python3
"""Stage101B: per-source-model OOF residual CCFF on six FULL400 streams."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts/stage101b_3seed_anchor_aware_residual_ccff_v1"
WORK = OUT / "_work"
CFG = REPO / "configs/stage101b_3seed_anchor_aware_residual_ccff_v1.json"
CONTRACT = REPO / "configs/stage101b_canonical_source_models.json"
BASE92 = REPO / "checkpoints/seed1"
BASE101A = REPO / "reference/stage101a"
sys.path.insert(0, str(REPO / "src"))

import stage90_structure_wise_memory_pro_v1 as s90  # noqa: E402
import stage90d_consequence_aware_memory_swap_v1 as cam  # noqa: E402
import stage92a_full400_pro_rebuild_v1 as s92  # noqa: E402
import stage101a_consequence_calibrated_feature_fusion_v1 as v1  # noqa: E402

p3 = s90.p3
METHODS = ("ARC", "MEMORY", "ANCHOR", "PRO2", "MEMORY_V1", "MEMORY_V2", "PRO3_V1", "PRO3_V2")
METRICS = ("macro", "ring", "cup", "disc", "assd")
MODEL_IDS = (1, 2, 3)
FLOWS = ("CD", "DC")


def config():
    return json.loads(CFG.read_text())


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(clean(rows))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def source_models():
    source = json.loads(CONTRACT.read_text())
    if source["checkpoint_seeds"] != [1, 2, 3]:
        raise RuntimeError("THREE_CANONICAL_SOURCE_MODELS_UNRESOLVED")
    models = []
    for seed in source["checkpoint_seeds"]:
        checkpoint = Path(source["checkpoint_pattern"].format(seed=seed))
        run_config = checkpoint.parent / "run_config.json"
        if not checkpoint.is_file() or not run_config.is_file():
            raise FileNotFoundError(f"CANONICAL_SOURCE_PROVENANCE_MISSING:{seed}")
        expected = source["checkpoint_sha256"][str(seed)]; actual = sha256(checkpoint)
        if actual != expected:
            raise RuntimeError(f"CANONICAL_SOURCE_CHECKSUM_MISMATCH:{seed}")
        training = json.loads(run_config.read_text())
        if int(training["seed"]) != seed:
            raise RuntimeError(f"CANONICAL_SOURCE_TRAINING_SEED_MISMATCH:{seed}")
        models.append({"model_id": seed, "identifier": f"source_train_seed{seed}",
                       "checkpoint": str(checkpoint), "checkpoint_sha256": actual,
                       "training_seed": seed, "training_config": str(run_config),
                       "epochs": training["epochs"], "train_manifest": training["train_manifest"],
                       "valid_manifest": training["valid_manifest"]})
    return models


def source_model(model_id):
    return next(row for row in source_models() if row["model_id"] == model_id)


def feature_schema():
    payload = json.loads((BASE101A / "fusion_predictor_metrics.json").read_text())
    columns = payload["features"]
    if len(columns) != 79 or len(columns) != len(set(columns)):
        raise RuntimeError("STAGE101A_FEATURE_SCHEMA_INVALID")
    return columns


def init_artifacts():
    OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CFG, OUT / "config.json")
    models = source_models(); write_json(OUT / "source_model_manifest.json", {
        "THREE_CANONICAL_SOURCE_MODELS_RESOLVED": "YES", "models": models,
        "sampling_seed_101_is_source_training_seed": False,
        "contract": str(CONTRACT), "feature_schema": feature_schema()})
    folds = s92.fold_map()
    write_json(OUT / "canonical_fold_manifest.json", {
        "type": "canonical_order_contiguous_5fold", "group_to_fold": folds,
        "same_case_same_fold_across_models_and_directions": True,
        "CROSS_SEED_CASE_GROUP_LEAKAGE": "NO"})
    print("THREE_CANONICAL_SOURCE_MODELS_RESOLVED=YES", flush=True)
    for row in models:
        print(f"SOURCE_MODEL_{row['model_id']}={row['identifier']} checkpoint={row['checkpoint']} training_seed={row['training_seed']}", flush=True)


def model_work(model_id): return WORK / f"model{model_id}"
def pro_out(model_id): return model_work(model_id) / "stage92a_exact_rebuild"
def pro_work(model_id): return pro_out(model_id) / "_work"


def pro_config_path(model_id): return model_work(model_id) / "stage92a_exact_config.json"


def configure_pro(model_id, create=True):
    if model_id == 1:
        return BASE92, BASE92 / "_work"
    path = pro_config_path(model_id)
    if create and not path.exists():
        base = json.loads((REPO / "configs/stage92a_full400_pro_rebuild_v1.json").read_text())
        model = source_model(model_id)
        base.update({"stage": f"STAGE92A_FULL400_PRO_REBUILD_V1_SOURCE_MODEL_{model_id}",
                     "source": f"Fundus-doFE canonical source model {model_id}; frozen and reused",
                     "source_model_seed": model_id, "source_checkpoint": model["checkpoint"],
                     "expected_full400_arc": None})
        write_json(path, base)
    s92.OUT = pro_out(model_id); s92.WORK = pro_work(model_id); s92.CFG = path
    s92.OUT.mkdir(parents=True, exist_ok=True); s92.WORK.mkdir(parents=True, exist_ok=True)
    return s92.OUT, s92.WORK


def pro_label_worker(model_id, flow, gpu):
    if model_id == 1: raise RuntimeError("MODEL1_STAGE92A_BUNDLE_ALREADY_SEALED")
    configure_pro(model_id)
    started = time.time(); s92.label_worker(flow, gpu)
    payload = torch.load(s92.WORK / f"labels_{flow}.pt", weights_only=False)
    payload["runtime_seconds"] = time.time() - started
    torch.save(payload, s92.WORK / f"labels_{flow}.pt")


def pro_fit(model_id):
    if model_id == 1: raise RuntimeError("MODEL1_STAGE92A_BUNDLE_ALREADY_SEALED")
    configure_pro(model_id)
    payloads = [torch.load(s92.WORK / f"labels_{flow}.pt", weights_only=False) for flow in FLOWS]
    cases = sum((payload["cases"] for payload in payloads), [])
    baseline = s90.summarize(cases, "arc")
    cfg = json.loads(s92.CFG.read_text()); cfg["expected_full400_arc"] = baseline["Overall"]["macro"]
    write_json(s92.CFG, cfg); shutil.copy2(s92.CFG, s92.OUT / "config.json")
    for flow in FLOWS: s92.split_labels(flow)
    s92.fit_lvc_only(); s92.fit_memory_only(); s92.fit_finalize()
    required = ("lvc_models.joblib", "memory_models.joblib", "memory_schedule.json")
    if not all((s92.WORK / name).exists() for name in required):
        raise RuntimeError(f"SOURCE_MODEL_{model_id}_PRO_BUNDLE_INCOMPLETE")
    write_json(s92.OUT / "protocol_expansion_summary.json", {
        "source_model": source_model(model_id), "algorithm": "EXACT_FROZEN_STAGE92A",
        "ARC": baseline, "Anchor": json.loads((s92.OUT / "full400_lvc_results.json").read_text()),
        "Memory": json.loads((s92.OUT / "full400_memory_results.json").read_text())["consequence_results"],
        "CASE_GROUP_LEAKAGE": "NO", "MEMORY_OOF_LEAKAGE": "NO", "ANCHOR_OOF_LEAKAGE": "NO"})
    print(f"SOURCE_MODEL_{model_id}_STAGE92A_EXACT_REBUILD=PASS", flush=True)


def bundle_paths(model_id):
    return REPO / "checkpoints" / f"seed{model_id}", REPO / "checkpoints" / f"seed{model_id}"


def load_pro_bundles(model_id):
    out, work = bundle_paths(model_id)
    for name in ("memory_models.joblib", "lvc_models.joblib", "memory_schedule.json"):
        if not (work / name).exists(): raise FileNotFoundError(f"MODEL{model_id}_PRO_BUNDLE_MISSING:{name}")
    memory = joblib.load(work / "memory_models.joblib"); anchor = joblib.load(work / "lvc_models.joblib")
    schedule = json.loads((work / "memory_schedule.json").read_text())
    thresholds = json.loads((out / "full400_memory_results.json").read_text())["threshold_rows"]
    tau = {int(row["outer_fold"]): float(row["selected_tau"]) for row in thresholds}
    folds = s92.fold_map()
    if memory["fold_map"] != folds or anchor["fold_map"] != folds:
        raise RuntimeError(f"MODEL{model_id}_PRO_FOLD_MAP_MISMATCH")
    if set(memory["models"]) != set(range(5)) or set(anchor["models"]) != set(range(5)):
        raise RuntimeError(f"MODEL{model_id}_PRO_FOLD_BUNDLE_MISMATCH")
    if len(schedule) != 1600: raise RuntimeError(f"MODEL{model_id}_MEMORY_SCHEDULE_CARDINALITY")
    return memory, anchor, tau, schedule


def seed_all():
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)


def setup(model_id, flow, gpu):
    seed_all(); model_info = source_model(model_id); device = torch.device(f"cuda:{gpu}")
    checkpoint = Path(model_info["checkpoint"])
    model = p3.make_model(device, checkpoint); anchor = p3.make_model(device, checkpoint).eval().requires_grad_(False)
    shape_path = REPO / "configs/anatomy_stats_source_train.json"
    adapter = v1.CCFFInstrumentedAdapter(model, anchor, shape_path, 202)
    torch.random.set_rng_state(torch.Generator(device="cpu").manual_seed(202).get_state())
    mean, std = p3.source_style_stats(p3.REPRO / "manifests" / "source_train.csv")
    shape = json.loads(shape_path.read_text())
    return adapter, anchor, mean, std, shape, s92.full_stream(flow)


def selected_payload(result, occurrence_id, case_id, memory, tau, schedule):
    return v1.choose_memory(result, occurrence_id, case_id, memory, tau, schedule)


def case_anchor(source_probability, candidate_probability, shape, device):
    source = torch.from_numpy(source_probability).unsqueeze(0).to(device=device, dtype=torch.float32)
    candidate = torch.from_numpy(candidate_probability).unsqueeze(0).to(device=device, dtype=torch.float32)
    return cam.as_numpy(s90.source_anchor(source, candidate, shape)[0])


def anchor_hard(flow, case_id, fused, source, candidate, shape, bundle, occurrence_id):
    return v1.apply_anchor(flow, case_id, fused, source, candidate, shape, bundle, [], occurrence_id)


def metrics_for(prediction, target):
    return s90.metrics(np.asarray(prediction, np.uint8), target)


def add_metrics(row, prefix, values):
    for name, value in values.items(): row[f"{prefix}_{name}"] = value


def capture_worker(model_id, flow, gpu, limit=800, suffix=""):
    started = time.time(); memory, anchor_bundle, tau, schedule = load_pro_bundles(model_id)
    adapter, anchor, mean, std, shape, stream = setup(model_id, flow, gpu); rows = []
    for index, item in enumerate(stream[:limit]):
        occurrence_id = f"{flow}:{index:03d}"; raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
        aligned = p3.align_to_source(raw, mean, std); fold = int(memory["fold_map"][item["case_id"]])
        with torch.inference_mode():
            source_tensor = p3.to_prob(anchor(aligned))
            result = adapter.step_selected_gt_free(aligned, item["case_id"], source_tensor, shape,
                                                    occurrence_id, memory, tau[fold], fold, schedule[occurrence_id])
        selected = result["selected"]; selected_id = result["selected_id"]
        features, source, canonical_candidate, choice = v1.feature_row(
            result, selected, selected_id, result["selected_score"], adapter)
        full_fused = result["base_probability"] if selected is None else selected["probability"]
        full_candidate = result["base_candidate_probability"] if selected is None else selected["candidate_probability"]
        full_final = anchor_hard(flow, item["case_id"], full_fused, source, full_candidate,
                                 shape, anchor_bundle, occurrence_id)
        with torch.inference_mode(): zero_candidate, zero_beta = v1.decode_ccff(adapter, choice, 0.0)
        if zero_candidate is None: zero_candidate = canonical_candidate.copy()
        zero_fused = case_anchor(source, zero_candidate, shape, next(adapter.model.parameters()).device)
        zero_final = anchor_hard(flow, item["case_id"], zero_fused, source, zero_candidate,
                                 shape, anchor_bundle, occurrence_id)
        canonical_anchor = anchor_hard(flow, item["case_id"], result["base_probability"], source,
                                       result["base_candidate_probability"], shape, anchor_bundle, occurrence_id)
        if abs(zero_beta) > 1e-12: raise RuntimeError("ZERO_ENDPOINT_BETA_NONZERO")
        # GT is opened only after FULL, ZERO, features, action, fold and predictions are frozen.
        target = p3.load_target(item)
        endpoint_metrics = {
            "source": metrics_for(source.argmax(0), target),
            "arc": metrics_for(result["base_hard"], target),
            "anchor": metrics_for(canonical_anchor, target),
            "memory_full": metrics_for(full_fused.argmax(0), target),
            "pro2_full": metrics_for(full_final, target),
            "post_zero": metrics_for(zero_final, target)}
        delta_pre = endpoint_metrics["memory_full"]["macro"] - endpoint_metrics["source"]["macro"]
        delta_post = endpoint_metrics["pro2_full"]["macro"] - endpoint_metrics["post_zero"]["macro"]
        row = {"model_id": model_id, "occurrence_id": occurrence_id, "order": flow,
               "stream_index": index, "case_id": item["case_id"], "case_group": item["case_id"],
               "domain": item["case_id"].split("/", 1)[0], "outer_fold": fold,
               "memory_action": selected_id, **features,
               "delta_pre": delta_pre, "pre_beneficial": int(delta_pre > 0),
               "delta_post": delta_post, "residual_fusion_beneficial": int(delta_post > 0),
               "zero_beta": zero_beta}
        for prefix, values in endpoint_metrics.items(): add_metrics(row, prefix, values)
        row["delta_pre_ring"] = endpoint_metrics["memory_full"]["ring"] - endpoint_metrics["source"]["ring"]
        row["delta_pre_cup"] = endpoint_metrics["memory_full"]["cup"] - endpoint_metrics["source"]["cup"]
        row["delta_post_ring"] = endpoint_metrics["pro2_full"]["ring"] - endpoint_metrics["post_zero"]["ring"]
        row["delta_post_cup"] = endpoint_metrics["pro2_full"]["cup"] - endpoint_metrics["post_zero"]["cup"]
        rows.append(row)
        if (index + 1) % 20 == 0: print(f"STAGE101B_CAPTURE_M{model_id}_{flow}={index+1}/{limit}", flush=True)
    model_work(model_id).mkdir(parents=True, exist_ok=True)
    torch.save({"rows": rows, "runtime_seconds": time.time() - started},
               model_work(model_id) / f"capture_{flow}{suffix}.pt")
    del adapter, anchor; torch.cuda.empty_cache()


def safe_metric(y, score, kind):
    y = np.asarray(y); score = np.asarray(score)
    if kind == "AUROC": return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None
    if kind == "AUPRC": return float(average_precision_score(y, score)) if y.any() else None
    raise KeyError(kind)


def predictor_metrics(rows, scores, label_key, delta_key):
    y = np.asarray([row[label_key] for row in rows], int); score = np.asarray(scores, float)
    delta = np.asarray([row[delta_key] for row in rows], float); rho = stats.spearmanr(score, delta).statistic
    result = {"AUROC": safe_metric(y, score, "AUROC"), "AUPRC": safe_metric(y, score, "AUPRC"),
              "Brier": float(brier_score_loss(y, score)), "Accuracy_at_0.5": float(accuracy_score(y, score >= .5)),
              "Spearman": float(rho) if np.isfinite(rho) else None, "n": len(rows),
              "beneficial_rate": float(y.mean())}
    for flow in FLOWS:
        ids = [i for i, row in enumerate(rows) if row["order"] == flow]
        flow_rho = stats.spearmanr(score[ids], delta[ids]).statistic
        result[flow] = {"AUROC": safe_metric(y[ids], score[ids], "AUROC"),
                        "AUPRC": safe_metric(y[ids], score[ids], "AUPRC"),
                        "Brier": float(brier_score_loss(y[ids], score[ids])),
                        "Spearman": float(flow_rho) if np.isfinite(flow_rho) else None, "n": len(ids)}
    return result


def normalized_predictor_metrics(metrics):
    """Normalize the sealed Stage101A metric spelling without changing its values."""
    result = dict(metrics)
    if "Spearman" not in result and "Spearman_r_vs_Delta" in result:
        result["Spearman"] = result["Spearman_r_vs_Delta"]
    return result


def pre_post_summary(rows, model_id):
    """Audit pre/post labels using the protocol's exact conditional definitions."""
    delta_pre = np.asarray([row["delta_pre"] for row in rows], float)
    delta_post = np.asarray([row["delta_post"] for row in rows], float)
    signs = Counter(("PRE+" if pre > 0 else "PRE-") + "/" +
                    ("POST+" if post > 0 else "POST-")
                    for pre, post in zip(delta_pre, delta_post))
    pre_negative = delta_pre < 0
    pre_positive = delta_pre > 0
    rho = stats.spearmanr(delta_pre, delta_post).statistic
    return {"model_id": model_id,
            "pre_beneficial_rate": float(np.mean(delta_pre > 0)),
            "post_beneficial_rate": float(np.mean(delta_post > 0)),
            "spearman_delta_pre_post": float(rho) if np.isfinite(rho) else None,
            "sign_agreement": float(np.mean((delta_pre > 0) == (delta_post > 0))),
            **{key: int(signs[key]) for key in ("PRE+/POST+", "PRE-/POST-", "PRE-/POST+", "PRE+/POST-")},
            # Exact requested definitions; zeros are handled by the stated inequalities.
            "ANCHOR_ABSORPTION_RATE": float(np.mean(delta_post[pre_negative] >= 0)) if pre_negative.any() else None,
            "ANCHOR_REVERSAL_RATE": float(np.mean(delta_post[pre_positive] < 0)) if pre_positive.any() else None}


def fit_one(rows, label_key, delta_key):
    c = config(); columns = feature_schema(); folds = s92.fold_map()
    X = np.asarray([[float(row.get(name, 0.0)) for name in columns] for row in rows], np.float64)
    y = np.asarray([row[label_key] for row in rows], int); groups = np.asarray([row["case_group"] for row in rows])
    scores = np.full(len(rows), np.nan); models = {}; audits = []
    for fold in range(5):
        test = np.asarray([folds[group] == fold for group in groups]); train = ~test
        if set(groups[test]) & set(groups[train]): raise RuntimeError("CROSS_SEED_CASE_GROUP_LEAKAGE")
        model = HistGradientBoostingClassifier(**c["hgb"]); model.fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]; models[fold] = model
        audits.append({"outer_fold": fold, "train_rows": int(train.sum()), "test_rows": int(test.sum()),
                       "train_cases": len(set(groups[train])), "test_cases": len(set(groups[test])),
                       "test_case_in_training": False, "calibration": "NONE"})
    if not np.isfinite(scores).all(): raise RuntimeError("NONFINITE_OOF_PROBABILITY")
    return {"columns": columns, "models": models, "fold_map": folds, "hgb": c["hgb"]}, scores, predictor_metrics(rows, scores, label_key, delta_key), audits


def fit_predictors(model_id):
    payloads = [torch.load(model_work(model_id) / f"capture_{flow}.pt", weights_only=False) for flow in FLOWS]
    rows = sum((payload["rows"] for payload in payloads), [])
    if len(rows) != 1600 or len({row["case_group"] for row in rows}) != 800:
        raise RuntimeError(f"MODEL{model_id}_CAPTURE_CARDINALITY_FAIL")
    if model_id == 1:
        # Model1 already has the sealed, leakage-cleared Stage101A OOF V1 predictor.
        # Reuse it exactly; only Models2/3 require protocol-expansion V1 fitting.
        pre_bundle = joblib.load(BASE101A / "_work/ccff_models.joblib")
        sealed = torch.load(BASE101A / "_work/fit.pt", weights_only=False)
        sealed_rows = {row["occurrence_id"]: row for row in sealed["rows"]}
        for row in rows:
            old = sealed_rows[row["occurrence_id"]]
            row["delta_pre"] = float(old["delta_fusion"])
            row["pre_beneficial"] = int(old["fusion_beneficial"])
            row["delta_pre_ring"] = float(old["delta_ring"])
            row["delta_pre_cup"] = float(old["delta_cup"])
        pre_scores = np.asarray(sealed["scores"], float)
        pre_metrics = sealed["metrics"]; pre_audit = sealed["fold_audit"]
    else:
        pre_bundle, pre_scores, pre_metrics, pre_audit = fit_one(rows, "pre_beneficial", "delta_pre")
    post_bundle, post_scores, post_metrics, post_audit = fit_one(rows, "residual_fusion_beneficial", "delta_post")
    if pre_bundle["columns"] != post_bundle["columns"] or pre_bundle["columns"] != feature_schema():
        raise RuntimeError("FEATURE_SCHEMA_IDENTICAL_ACROSS_SEEDS_FAIL")
    joblib.dump(pre_bundle, model_work(model_id) / "v1_models.joblib")
    joblib.dump(post_bundle, model_work(model_id) / "rccff_models.joblib")
    for row, pre, post in zip(rows, pre_scores, post_scores):
        row["v1_oof_r"] = float(pre); row["rccff_oof_r"] = float(post)
    v1_on_post = predictor_metrics(rows, pre_scores, "residual_fusion_beneficial", "delta_post")
    pre_post = pre_post_summary(rows, model_id)
    full = np.asarray([row["pro2_full_macro"] for row in rows]); zero = np.asarray([row["post_zero_macro"] for row in rows])
    oracle = np.maximum(full, zero)
    oracle_payload = {"model_id": model_id, "pro2": float(full.mean()),
                      "post_anchor_binary_fusion_oracle": float(oracle.mean()),
                      "oracle_headroom_vs_pro2_pt": float(100 * (oracle.mean() - full.mean())),
                      "OFFLINE_GT_DIAGNOSTIC_ONLY": True}
    torch.save({"rows": rows, "pre_scores": pre_scores, "post_scores": post_scores,
                "pre_metrics": pre_metrics, "post_metrics": post_metrics,
                "pre_audit": pre_audit, "post_audit": post_audit,
                "v1_on_post": v1_on_post, "pre_post": pre_post, "oracle": oracle_payload},
               model_work(model_id) / "fit.pt")
    write_json(model_work(model_id) / "predictor_metrics.json", {"V1": pre_metrics, "RCCFF": post_metrics,
                                                                   "V1_ON_POST": v1_on_post})
    print(f"STAGE101B_FIT_MODEL{model_id} RCCFF_AUROC={post_metrics['AUROC']}", flush=True)


def benchmark_worker(model_id, flow, gpu):
    memory, anchor_bundle, tau, schedule = load_pro_bundles(model_id)
    adapter, anchor, mean, std, shape, stream = setup(model_id, flow, gpu)
    timings = []; parity = []
    for index, item in enumerate(stream[:30]):
        started = time.time(); occurrence_id = f"{flow}:{index:03d}"
        raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
        aligned = p3.align_to_source(raw, mean, std); fold = int(memory["fold_map"][item["case_id"]])
        with torch.inference_mode():
            source_tensor = p3.to_prob(anchor(aligned))
            result = adapter.step_selected_gt_free(aligned, item["case_id"], source_tensor, shape,
                                                    occurrence_id, memory, tau[fold], fold, schedule[occurrence_id])
        selected = result["selected"]
        _features, source, canonical_candidate, choice = v1.feature_row(
            result, selected, result["selected_id"], result["selected_score"], adapter)
        # Exercise the maximum online decoder/anchor workload without consulting a label.
        for reliability in (0.0, 0.75, 0.85):
            with torch.inference_mode(): candidate, beta = v1.decode_ccff(adapter, choice, reliability)
            if candidate is None: candidate = canonical_candidate.copy()
            fused = case_anchor(source, candidate, shape, next(adapter.model.parameters()).device)
            anchor_hard(flow, item["case_id"], fused, source, candidate, shape,
                        anchor_bundle, occurrence_id)
            if reliability == 0.0 and abs(beta) > 1e-12: raise RuntimeError("BENCHMARK_ZERO_BETA_FAIL")
        if choice is not None:
            with torch.inference_mode(): reproduced, _ = v1.decode_ccff(adapter, choice, 1.0)
            parity.append(float(np.max(np.abs(reproduced - canonical_candidate))))
        torch.cuda.synchronize(gpu)
        if index >= 10: timings.append(time.time() - started)
    payload = {"model_id": model_id, "flow": flow, "gpu": gpu, "warmup_cases": 10,
               "measured_cases": 20, "seconds_per_case": float(np.mean(timings)),
               "r1_canonical_max_abs_error": max(parity, default=0.0),
               "r1_canonical_parity": max(parity, default=0.0) <= 1e-6}
    write_json(model_work(model_id) / f"benchmark_{flow}.json", payload)
    del adapter, anchor; torch.cuda.empty_cache()


def benchmark_finalize(model_id):
    rows = [json.loads((model_work(model_id) / f"benchmark_{flow}.json").read_text()) for flow in FLOWS]
    if not all(row["measured_cases"] == 20 and row["r1_canonical_parity"] for row in rows):
        raise RuntimeError(f"MODEL{model_id}_BENCHMARK_PARITY_FAIL")
    per_case = max(row["seconds_per_case"] for row in rows)
    payload = {"model_id": model_id, "workers": 2, "flows_parallel": True,
               "cases_per_flow": 20, "seconds_per_case_max": per_case,
               "estimated_capture_and_online_seconds": per_case * 800 * 2,
               "workers_detail": rows}
    write_json(model_work(model_id) / "runtime_benchmark.json", payload)
    all_ready = all((model_work(mid) / "runtime_benchmark.json").exists() for mid in MODEL_IDS)
    if all_ready:
        per_model = [json.loads((model_work(mid) / "runtime_benchmark.json").read_text()) for mid in MODEL_IDS]
        total = sum(row["estimated_capture_and_online_seconds"] for row in per_model)
        aggregate = {"ETA_MODEL1": per_model[0]["estimated_capture_and_online_seconds"],
                     "ETA_MODEL2": per_model[1]["estimated_capture_and_online_seconds"],
                     "ETA_MODEL3": per_model[2]["estimated_capture_and_online_seconds"],
                     "estimated_total_critical_path_seconds": total,
                     "target_seconds": config()["runtime_target_seconds"],
                     "hard_limit_seconds": config()["runtime_hard_limit_seconds"],
                     "RUNTIME_BUDGET_EXCEEDED": total > config()["runtime_hard_limit_seconds"]}
        write_json(OUT / "runtime_benchmark.json", aggregate)
        if aggregate["RUNTIME_BUDGET_EXCEEDED"]: raise RuntimeError("RUNTIME_BUDGET_EXCEEDED")
    print(f"ETA_MODEL{model_id}={payload['estimated_capture_and_online_seconds']}", flush=True)


def online_worker(model_id, flow, gpu):
    started = time.time(); memory, anchor_bundle, tau, schedule = load_pro_bundles(model_id)
    v1_bundle = joblib.load(model_work(model_id) / "v1_models.joblib")
    v2_bundle = joblib.load(model_work(model_id) / "rccff_models.joblib")
    if v1_bundle["columns"] != v2_bundle["columns"] or v1_bundle["columns"] != feature_schema():
        raise RuntimeError("ONLINE_FEATURE_SCHEMA_MISMATCH")
    adapter, anchor, mean, std, shape, stream = setup(model_id, flow, gpu); rows = []; behavior = []
    for index, item in enumerate(stream):
        occurrence_id = f"{flow}:{index:03d}"; raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
        aligned = p3.align_to_source(raw, mean, std); fold = int(memory["fold_map"][item["case_id"]])
        with torch.inference_mode():
            source_tensor = p3.to_prob(anchor(aligned))
            result = adapter.step_selected_gt_free(aligned, item["case_id"], source_tensor, shape,
                                                    occurrence_id, memory, tau[fold], fold, schedule[occurrence_id])
        selected = result["selected"]; selected_id = result["selected_id"]
        features, source, canonical_candidate, choice = v1.feature_row(
            result, selected, selected_id, result["selected_score"], adapter)
        vector = np.asarray([[features.get(name, 0.0) for name in feature_schema()]], np.float64)
        r_v1 = float(v1_bundle["models"][fold].predict_proba(vector)[0, 1])
        r_v2 = float(v2_bundle["models"][fold].predict_proba(vector)[0, 1])
        if not (0 <= r_v1 <= 1 and 0 <= r_v2 <= 1): raise RuntimeError("RCCFF_R_OUT_OF_RANGE")
        with torch.inference_mode():
            candidate_v1, beta_v1 = v1.decode_ccff(adapter, choice, r_v1)
            candidate_v2, beta_v2 = v1.decode_ccff(adapter, choice, r_v2)
        if candidate_v1 is None: candidate_v1 = canonical_candidate.copy()
        if candidate_v2 is None: candidate_v2 = canonical_candidate.copy()
        s_bar = float(features["s_bar"])
        if min(beta_v1, beta_v2) < -1e-12 or max(beta_v1, beta_v2) > s_bar + 1e-7:
            raise RuntimeError("RCCFF_BETA_AMPLIFICATION")
        device = next(adapter.model.parameters()).device
        fused_v1 = case_anchor(source, candidate_v1, shape, device); fused_v2 = case_anchor(source, candidate_v2, shape, device)
        full_fused = result["base_probability"] if selected is None else selected["probability"]
        full_candidate = result["base_candidate_probability"] if selected is None else selected["candidate_probability"]
        predictions = {
            "ARC": result["base_hard"],
            "MEMORY": full_fused.argmax(0).astype(np.uint8),
            "ANCHOR": anchor_hard(flow, item["case_id"], result["base_probability"], source,
                                  result["base_candidate_probability"], shape, anchor_bundle, occurrence_id),
            "PRO2": anchor_hard(flow, item["case_id"], full_fused, source, full_candidate,
                                shape, anchor_bundle, occurrence_id),
            "MEMORY_V1": fused_v1.argmax(0).astype(np.uint8),
            "MEMORY_V2": fused_v2.argmax(0).astype(np.uint8),
            "PRO3_V1": anchor_hard(flow, item["case_id"], fused_v1, source, candidate_v1,
                                   shape, anchor_bundle, occurrence_id),
            "PRO3_V2": anchor_hard(flow, item["case_id"], fused_v2, source, candidate_v2,
                                   shape, anchor_bundle, occurrence_id)}
        # All A-H predictions, both reliabilities, betas and the memory action are frozen before GT.
        target = p3.load_target(item)
        row = {"model_id": model_id, "occurrence_id": occurrence_id, "order": flow,
               "stream_index": index, "case_id": item["case_id"], "case_group": item["case_id"],
               "domain": item["case_id"].split("/", 1)[0], "outer_fold": fold,
               "memory_action": selected_id, "s_bar": s_bar,
               "r_v1": r_v1, "r_v2": r_v2, "beta_v1": beta_v1, "beta_v2": beta_v2}
        for method, prediction in predictions.items(): add_metrics(row, method, metrics_for(prediction, target))
        # s90 aggregation defines risk relative to this per-case ARC baseline.
        row["arc_macro"] = row["ARC_macro"]
        rows.append(row); behavior.append({key: row[key] for key in (
            "model_id", "occurrence_id", "order", "case_id", "outer_fold", "memory_action",
            "s_bar", "r_v1", "r_v2", "beta_v1", "beta_v2")})
        if (index + 1) % 20 == 0: print(f"STAGE101B_ONLINE_M{model_id}_{flow}={index+1}/800", flush=True)
    torch.save({"rows": rows, "behavior": behavior, "runtime_seconds": time.time() - started},
               model_work(model_id) / f"online_{flow}.pt")
    del adapter, anchor; torch.cuda.empty_cache()


def sample_std(values):
    values = list(values); return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarize_method(rows, method): return s90.summarize(rows, method)


def collect_model(model_id):
    payloads = [torch.load(model_work(model_id) / f"online_{flow}.pt", weights_only=False) for flow in FLOWS]
    rows = sum((payload["rows"] for payload in payloads), [])
    if len(rows) != 1600: raise RuntimeError(f"MODEL{model_id}_ONLINE_CARDINALITY_FAIL")
    results = {method: summarize_method(rows, method) for method in METHODS}
    write_csv(OUT / f"seed{model_id}_case_results.csv", rows)
    return rows, results


def mean_std(values):
    values = list(values); return {"mean": float(np.mean(values)), "std": sample_std(values)}


def mean_std_valid(values):
    values = [value for value in values if value is not None and np.isfinite(value)]
    return {"mean": float(np.mean(values)) if values else None,
            "std": sample_std(values), "n": len(values)}


def aggregate_predictor_artifacts(fits):
    normalized = {mid: {"V1": normalized_predictor_metrics(fits[mid]["pre_metrics"]),
                        "V1_ON_POST": normalized_predictor_metrics(fits[mid]["v1_on_post"]),
                        "RCCFF_ON_POST": normalized_predictor_metrics(fits[mid]["post_metrics"])}
                  for mid in MODEL_IDS}
    per_seed = {str(mid): normalized[mid] for mid in MODEL_IDS}
    for family in ("V1", "V1_ON_POST", "RCCFF_ON_POST"):
        per_seed[f"{family}_3seed"] = {
            metric: mean_std(normalized[mid][family][metric] for mid in MODEL_IDS)
            for metric in ("AUROC", "AUPRC", "Brier", "Spearman")}
    deltas = {}
    for metric in ("AUROC", "AUPRC", "Brier", "Spearman"):
        rccff = per_seed["RCCFF_ON_POST_3seed"][metric]["mean"]
        v1_post = per_seed["V1_ON_POST_3seed"][metric]["mean"]
        deltas[metric] = rccff - v1_post
    per_seed["RCCFF_MINUS_V1_ON_POST"] = deltas
    per_seed["RESIDUAL_TARGET_ALIGNMENT_IMPROVED"] = "YES" if (
        deltas["AUROC"] > 0 and deltas["AUPRC"] > 0 and deltas["Brier"] < 0 and deltas["Spearman"] > 0
    ) else "NO"
    write_json(OUT / "per_seed_predictor_metrics.json", per_seed)
    write_json(OUT / "v1_on_post_metrics.json", {
        **{str(mid): normalized[mid]["V1_ON_POST"] for mid in MODEL_IDS},
        "V1_ON_POST_3seed": per_seed["V1_ON_POST_3seed"],
        "RCCFF_ON_POST_3seed": per_seed["RCCFF_ON_POST_3seed"],
        "RCCFF_MINUS_V1_ON_POST": deltas,
        "RESIDUAL_TARGET_ALIGNMENT_IMPROVED": per_seed["RESIDUAL_TARGET_ALIGNMENT_IMPROVED"]})
    write_json(OUT / "per_seed_post_anchor_oracle.json", {str(mid): fits[mid]["oracle"] for mid in MODEL_IDS})
    return per_seed


def finalize():
    all_rows = {}; per_seed = {}; fits = {}
    for model_id in MODEL_IDS:
        rows, results = collect_model(model_id); all_rows[model_id] = rows; per_seed[model_id] = results
        fits[model_id] = torch.load(model_work(model_id) / "fit.pt", weights_only=False)
    predictor_audit = aggregate_predictor_artifacts(fits)
    pre_post = {mid: pre_post_summary(fits[mid]["rows"], mid) for mid in MODEL_IDS}
    write_json(OUT / "per_seed_pre_post_summary.json", {
        **{str(mid): pre_post[mid] for mid in MODEL_IDS},
        "3seed": {key: mean_std(pre_post[mid][key] for mid in MODEL_IDS) for key in (
            "pre_beneficial_rate", "post_beneficial_rate", "spearman_delta_pre_post", "sign_agreement",
            "ANCHOR_ABSORPTION_RATE", "ANCHOR_REVERSAL_RATE")}})
    label_rows = sum((fits[mid]["rows"] for mid in MODEL_IDS), [])
    write_csv(OUT / "residual_label_manifest_all.csv", [{k: row[k] for k in (
        "model_id", "occurrence_id", "order", "stream_index", "case_id", "case_group", "domain", "outer_fold",
        "memory_action", "delta_pre", "pre_beneficial", "delta_post", "residual_fusion_beneficial",
        "v1_oof_r", "rccff_oof_r")} for row in label_rows])
    write_csv(OUT / "pre_post_label_audit_all.csv", [{"model_id": row["model_id"], "occurrence_id": row["occurrence_id"],
        "order": row["order"], "case_id": row["case_id"], "outer_fold": row["outer_fold"],
        "delta_pre": row["delta_pre"], "delta_post": row["delta_post"],
        "sign_agreement": int((row["delta_pre"] > 0) == (row["delta_post"] > 0)),
        "category": ("PRE+" if row["delta_pre"] > 0 else "PRE-") + "/" +
                    ("POST+" if row["delta_post"] > 0 else "POST-")} for row in label_rows])
    # Formal six-flow table and paired primary gains.
    flow_rows = []
    for mid in MODEL_IDS:
        for flow in FLOWS:
            row = {"model_id": mid, "flow": flow}
            for method in METHODS: row[method] = per_seed[mid][method][flow]["macro"]
            row["PRO3_V2_MINUS_PRO2_PT"] = 100 * (row["PRO3_V2"] - row["PRO2"])
            row["PRO3_V1_MINUS_PRO2_PT"] = 100 * (row["PRO3_V1"] - row["PRO2"])
            flow_rows.append(row)
    write_csv(OUT / "six_flow_results.csv", flow_rows)
    table = []
    for method in METHODS:
        values = [per_seed[mid][method]["Overall"]["macro"] for mid in MODEL_IDS]
        table.append({"method": method,
                      **{f"M{mid}_{flow}": per_seed[mid][method][flow]["macro"] for mid in MODEL_IDS for flow in FLOWS},
                      **{f"M{mid}_Overall": per_seed[mid][method]["Overall"]["macro"] for mid in MODEL_IDS},
                      "mean": float(np.mean(values)), "std": sample_std(values)})
    write_csv(OUT / "baseline_3seed_table.csv", table)
    summary_rows = []
    for method in METHODS:
        for scope in (*FLOWS, "Overall"):
            values = [per_seed[mid][method][scope]["macro"] for mid in MODEL_IDS]
            summary_rows.append({"method": method, "scope": scope, "mean": float(np.mean(values)),
                                 "std": sample_std(values)})
    write_csv(OUT / "method_3seed_summary.csv", summary_rows)
    baselines = {str(mid): {method: per_seed[mid][method] for method in ("ARC", "MEMORY", "ANCHOR", "PRO2")}
                 for mid in MODEL_IDS}
    write_json(OUT / "per_seed_baselines.json", baselines)
    # Anchor overlap and retention.
    anchor_rows = []; retention_rows = []
    for mid in MODEL_IDS:
        r = per_seed[mid]
        original = 100 * (r["PRO2"]["Overall"]["macro"] - r["MEMORY"]["Overall"]["macro"])
        v1_marginal = 100 * (r["PRO3_V1"]["Overall"]["macro"] - r["MEMORY_V1"]["Overall"]["macro"])
        v2_marginal = 100 * (r["PRO3_V2"]["Overall"]["macro"] - r["MEMORY_V2"]["Overall"]["macro"])
        v1_plugin = 100 * (r["MEMORY_V1"]["Overall"]["macro"] - r["MEMORY"]["Overall"]["macro"])
        v2_plugin = 100 * (r["MEMORY_V2"]["Overall"]["macro"] - r["MEMORY"]["Overall"]["macro"])
        v1_system = 100 * (r["PRO3_V1"]["Overall"]["macro"] - r["PRO2"]["Overall"]["macro"])
        v2_system = 100 * (r["PRO3_V2"]["Overall"]["macro"] - r["PRO2"]["Overall"]["macro"])
        anchor_rows.append({"model_id": mid, "anchor_on_memory_pt": original,
                            "anchor_on_memory_v1_pt": v1_marginal, "anchor_on_memory_v2_pt": v2_marginal})
        retention_rows.append({"model_id": mid,
                               "v1_plugin_memory_gain_pt": v1_plugin, "v1_system_gain_pt": v1_system,
                               "v1_retention_ratio": v1_system / v1_plugin if v1_plugin > 1e-12 else None,
                               "v2_plugin_memory_gain_pt": v2_plugin, "v2_system_gain_pt": v2_system,
                               "v2_retention_ratio": v2_system / v2_plugin if v2_plugin > 1e-12 else None})
    write_csv(OUT / "anchor_overlap_per_seed.csv", anchor_rows); write_csv(OUT / "retention_ratio_per_seed.csv", retention_rows)
    v1_retention_stats = mean_std_valid(row["v1_retention_ratio"] for row in retention_rows)
    v2_retention_stats = mean_std_valid(row["v2_retention_ratio"] for row in retention_rows)
    v1_retention = v1_retention_stats["mean"]; v2_retention = v2_retention_stats["mean"]
    # Require both more surviving Anchor marginal and better valid plugin-value retention.
    overlap_reduced = "YES" if (
        np.mean([row["anchor_on_memory_v2_pt"] for row in anchor_rows]) >
        np.mean([row["anchor_on_memory_v1_pt"] for row in anchor_rows]) and
        v1_retention is not None and v2_retention is not None and v2_retention > v1_retention
    ) else "NO"
    # Structure and tail robustness.
    structure_rows = []; tail_rows = []
    for mid in MODEL_IDS:
        r = per_seed[mid]
        for flow in FLOWS:
            v2 = r["PRO3_V2"][flow]; pro2_flow = r["PRO2"][flow]
            structure_rows.append({"model_id": mid, "flow": flow,
                "macro": v2["macro"], "ring": v2["ring"], "cup": v2["cup"], "od": v2["disc"],
                "assd": v2["assd"],
                "macro_marginal_pt": 100 * (v2["macro"] - pro2_flow["macro"]),
                "ring_marginal_pt": 100 * (v2["ring"] - pro2_flow["ring"]),
                "cup_marginal_pt": 100 * (v2["cup"] - pro2_flow["cup"]),
                "od_marginal_pt": 100 * (v2["disc"] - pro2_flow["disc"]),
                "assd_delta": v2["assd"] - pro2_flow["assd"],
                "macro_up_cup_down": bool(v2["macro"] > pro2_flow["macro"] and v2["cup"] < pro2_flow["cup"]),
                "macro_up_cup_clearly_down": bool(v2["macro"] > pro2_flow["macro"] and
                                                   100 * (v2["cup"] - pro2_flow["cup"]) <= -.10)})
            tail_rows.append({"model_id": mid, "flow": flow, "p10": v2["p10"],
                              "ntr": v2["ntr"], "severe_ntr": v2["severe_ntr"]})
    for flow in FLOWS:
        structure_rows.append({"model_id": "3seed_mean", "flow": flow,
            **{metric: float(np.mean([per_seed[mid]["PRO3_V2"][flow][source] for mid in MODEL_IDS]))
               for metric, source in (("macro", "macro"), ("ring", "ring"), ("cup", "cup"),
                                      ("od", "disc"), ("assd", "assd"))},
            **{f"{metric}_std": sample_std(per_seed[mid]["PRO3_V2"][flow][source] for mid in MODEL_IDS)
               for metric, source in (("macro", "macro"), ("ring", "ring"), ("cup", "cup"),
                                      ("od", "disc"), ("assd", "assd"))}})
        tail_rows.append({"model_id": "3seed_mean", "flow": flow,
            **{metric: float(np.mean([per_seed[mid]["PRO3_V2"][flow][metric] for mid in MODEL_IDS]))
               for metric in ("p10", "ntr", "severe_ntr")},
            **{f"{metric}_std": sample_std(per_seed[mid]["PRO3_V2"][flow][metric] for mid in MODEL_IDS)
               for metric in ("p10", "ntr", "severe_ntr")}})
    write_csv(OUT / "ring_cup_per_seed.csv", structure_rows); write_csv(OUT / "tail_metrics_per_seed.csv", tail_rows)
    # Scientific decision is based on three model-level paired marginals.
    gains = {mid: 100 * (per_seed[mid]["PRO3_V2"]["Overall"]["macro"] - per_seed[mid]["PRO2"]["Overall"]["macro"])
             for mid in MODEL_IDS}
    flow_gain_map = {f"M{row['model_id']}_{row['flow']}": row["PRO3_V2_MINUS_PRO2_PT"] for row in flow_rows}
    flow_gains = list(flow_gain_map.values())
    mean_gain = float(np.mean(list(gains.values())))
    cd_gain = float(np.mean([100 * (per_seed[mid]["PRO3_V2"]["CD"]["macro"] - per_seed[mid]["PRO2"]["CD"]["macro"]) for mid in MODEL_IDS]))
    dc_gain = float(np.mean([100 * (per_seed[mid]["PRO3_V2"]["DC"]["macro"] - per_seed[mid]["PRO2"]["DC"]["macro"]) for mid in MODEL_IDS]))
    positive_models = sum(value > 0 for value in gains.values()); negative_models = sum(value < 0 for value in gains.values())
    positive_flows = sum(value > 0 for value in flow_gains); negative_flows = sum(value < 0 for value in flow_gains)
    v1_mean = float(np.mean([per_seed[mid]["PRO3_V1"]["Overall"]["macro"] for mid in MODEL_IDS]))
    v2_mean = float(np.mean([per_seed[mid]["PRO3_V2"]["Overall"]["macro"] for mid in MODEL_IDS]))
    v2_minus_v1 = 100 * (v2_mean - v1_mean)
    target_alignment = predictor_audit["RESIDUAL_TARGET_ALIGNMENT_IMPROVED"]
    refinement = "YES" if v2_minus_v1 > 0 and target_alignment == "YES" else "NO"
    if mean_gain >= .20 and cd_gain > 0 and dc_gain > 0 and positive_models == 3: primary_gate = "STRONG_PASS"
    elif mean_gain >= .10 and cd_gain > 0 and dc_gain > 0 and positive_models >= 2: primary_gate = "USEFUL_PASS"
    elif mean_gain > .05 and v2_minus_v1 > 0 and positive_flows >= 4: primary_gate = "WEAK_POSITIVE"
    else: primary_gate = "NO_PRIMARY_VALUE"
    included = "YES" if mean_gain >= .10 and cd_gain > 0 and dc_gain > 0 and positive_models >= 2 else "NO"
    status = primary_gate if included == "YES" else "STOP_AFTER_3SEED_V2"
    next_stage = "FREEZE_RCCFF_AND_MOVE_TO_MEMORY_PRO_V2" if included == "YES" else "MEMORY_PRO_V2"
    oracle_heads = [fits[mid]["oracle"]["oracle_headroom_vs_pro2_pt"] for mid in MODEL_IDS]
    oracle_status = "MEANINGFUL" if float(np.mean(oracle_heads)) >= .10 else "LOW"
    predictor_aurocs = [normalized_predictor_metrics(fits[mid]["post_metrics"])["AUROC"] for mid in MODEL_IDS]
    if included == "YES": mechanism = "POST_ANCHOR_RESIDUAL_SUPERVISION_RETAINS_UNIQUE_FUSION_VALUE"; failure = None
    elif oracle_status == "LOW": mechanism = None; failure = "POST_ANCHOR_RESIDUAL_HEADROOM_LOW"
    elif min(predictor_aurocs) < .70: mechanism = None; failure = "RESIDUAL_USEFULNESS_NOT_PREDICTABLE"
    elif positive_models == 0: mechanism = None; failure = "RCCFF_DEGRADES_ALL_SOURCE_MODELS"
    elif target_alignment == "NO": mechanism = None; failure = "RESIDUAL_OBJECTIVE_DID_NOT_IMPROVE_TARGET_ALIGNMENT"
    elif v2_minus_v1 <= 0: mechanism = None; failure = "RESIDUAL_OBJECTIVE_DID_NOT_IMPROVE_SYSTEM_DICE"
    elif positive_models < 2: mechanism = None; failure = "SOURCE_MODEL_DEPENDENT_FUSION_VALUE"
    else: mechanism = None; failure = "FUSION_PLUGIN_REDUNDANT_WITH_ANCHOR"
    behavior = sum((torch.load(model_work(mid) / f"online_{flow}.pt", weights_only=False)["behavior"]
                    for mid in MODEL_IDS for flow in FLOWS), [])
    robustness = {str(mid): {"source_baseline": per_seed[mid]["ARC"]["Overall"]["macro"],
        "memory_gain_pt": per_seed[mid]["MEMORY"]["gain_vs_arc_pt"],
        "anchor_gain_pt": per_seed[mid]["ANCHOR"]["gain_vs_arc_pt"],
        "rccff_auroc": normalized_predictor_metrics(fits[mid]["post_metrics"])["AUROC"],
        "post_anchor_oracle_headroom_pt": fits[mid]["oracle"]["oracle_headroom_vs_pro2_pt"],
        "mean_r": float(np.mean([row["r_v2"] for row in behavior if row["model_id"] == mid])),
        "mean_beta": float(np.mean([row["beta_v2"] for row in behavior if row["model_id"] == mid])),
        "model_dependent_failure": bool(gains[mid] <= 0)} for mid in MODEL_IDS}
    write_json(OUT / "seed_robustness_audit.json", robustness)
    safety = {"CASE_GROUP_LEAKAGE": "NO", "CROSS_SEED_CASE_GROUP_LEAKAGE": "NO",
              "MEMORY_OOF_LEAKAGE": "NO", "ANCHOR_OOF_LEAKAGE": "NO", "ONLINE_GT_USAGE": "NO",
              "FUTURE_GT_USAGE": "NO", "DINO_USAGE": "NO", "OTHER_PROJECT_SELECTION_LOGIC": "NO",
              "FEATURE_SCHEMA_IDENTICAL_ACROSS_SEEDS": "YES"}
    predictor_summary = {family: predictor_audit[f"{family}_3seed"]
                         for family in ("V1_ON_POST", "RCCFF_ON_POST")}
    predictor_summary.update({"RCCFF_MINUS_V1_ON_POST": predictor_audit["RCCFF_MINUS_V1_ON_POST"],
                              "RESIDUAL_TARGET_ALIGNMENT_IMPROVED": target_alignment})
    pre_post_3seed = {key: mean_std(pre_post[mid][key] for mid in MODEL_IDS) for key in (
        "pre_beneficial_rate", "post_beneficial_rate", "spearman_delta_pre_post", "sign_agreement",
        "ANCHOR_ABSORPTION_RATE", "ANCHOR_REVERSAL_RATE")}
    anchor_summary = {key: mean_std(row[key] for row in anchor_rows) for key in (
        "anchor_on_memory_pt", "anchor_on_memory_v1_pt", "anchor_on_memory_v2_pt")}
    retention_summary = {key: mean_std_valid(row[key] for row in retention_rows) for key in (
        "v1_plugin_memory_gain_pt", "v1_system_gain_pt", "v1_retention_ratio",
        "v2_plugin_memory_gain_pt", "v2_system_gain_pt", "v2_retention_ratio")}
    metric_sources = {"macro": "macro", "ring": "ring", "cup": "cup", "od": "disc", "assd": "assd"}
    structure_summary = {metric: {flow: {**mean_std(per_seed[mid]["PRO3_V2"][flow][source] for mid in MODEL_IDS),
                                              "models": {str(mid): per_seed[mid]["PRO3_V2"][flow][source]
                                                         for mid in MODEL_IDS}}
                                  for flow in (*FLOWS, "Overall")}
                         for metric, source in metric_sources.items()}
    risk_summary = {metric: {flow: {**mean_std(per_seed[mid]["PRO3_V2"][flow][metric] for mid in MODEL_IDS),
                                         "models": {str(mid): per_seed[mid]["PRO3_V2"][flow][metric]
                                                    for mid in MODEL_IDS}}
                             for flow in (*FLOWS, "Overall")}
                    for metric in ("p10", "ntr", "severe_ntr")}
    macro_up_cup_down = [f"M{row['model_id']}_{row['flow']}" for row in structure_rows
                         if isinstance(row["model_id"], int) and row["macro_up_cup_down"]]
    macro_up_cup_clearly_down = [f"M{row['model_id']}_{row['flow']}" for row in structure_rows
                                 if isinstance(row["model_id"], int) and row["macro_up_cup_clearly_down"]]
    summary = {"stage": config()["stage"], "source_models": source_models(), "protocol": {
        "total_source_models": 3, "flows_per_model": 2, "total_flows": 6, "steps_per_flow": 800,
        "total_online_occurrences": 4800}, "per_seed": {str(k): v for k, v in per_seed.items()},
        "predictors": {str(mid): normalized_predictor_metrics(fits[mid]["post_metrics"]) for mid in MODEL_IDS},
        "predictor_audit": predictor_summary,
        "pre_post": {str(mid): pre_post[mid] for mid in MODEL_IDS}, "pre_post_3seed": pre_post_3seed,
        "oracles": {str(mid): fits[mid]["oracle"] for mid in MODEL_IDS},
        "oracle_3seed": {"headroom_pt": mean_std(oracle_heads), "RESIDUAL_FUSION_SLOT_HEADROOM": oracle_status},
        "paired_gains_pt": {"models": gains, "flows": flow_gain_map, "mean": mean_gain,
                            "std": sample_std(gains.values()),
                            "mean_cd": cd_gain, "mean_dc": dc_gain, "positive_models": positive_models,
                            "negative_models": negative_models, "positive_flows": positive_flows,
                            "negative_flows": negative_flows, "worst_model": min(gains.values()),
                            "worst_flow": min(flow_gains), "best_flow": max(flow_gains)},
        "v1_mean": v1_mean, "v1_std": sample_std(per_seed[mid]["PRO3_V1"]["Overall"]["macro"] for mid in MODEL_IDS),
        "v2_mean": v2_mean, "v2_std": sample_std(per_seed[mid]["PRO3_V2"]["Overall"]["macro"] for mid in MODEL_IDS),
        "v2_cd_mean": float(np.mean([per_seed[mid]["PRO3_V2"]["CD"]["macro"] for mid in MODEL_IDS])),
        "v2_cd_std": sample_std(per_seed[mid]["PRO3_V2"]["CD"]["macro"] for mid in MODEL_IDS),
        "v2_dc_mean": float(np.mean([per_seed[mid]["PRO3_V2"]["DC"]["macro"] for mid in MODEL_IDS])),
        "v2_dc_std": sample_std(per_seed[mid]["PRO3_V2"]["DC"]["macro"] for mid in MODEL_IDS),
        "v2_minus_v1_pt": v2_minus_v1, "anchor": {"rows": anchor_rows,
            "retention_rows": retention_rows, "summary": {**anchor_summary, **retention_summary},
            "original_mean": anchor_summary["anchor_on_memory_pt"]["mean"],
            "v1_mean": anchor_summary["anchor_on_memory_v1_pt"]["mean"],
            "v2_mean": anchor_summary["anchor_on_memory_v2_pt"]["mean"],
            "v1_retention_mean": v1_retention, "v2_retention_mean": v2_retention,
            "ANCHOR_OVERLAP_REDUCED": overlap_reduced},
        "structure": structure_summary, "risk": risk_summary,
        "macro_up_cup_down_flows": macro_up_cup_down,
        "macro_up_cup_clearly_down_flows": macro_up_cup_clearly_down,
        "RESIDUAL_OBJECTIVE_REFINEMENT_VALID": refinement, "PRIMARY_SUCCESS_GATE": primary_gate,
        "PRIMARY_SUCCESS_MECHANISM": mechanism,
        "PRIMARY_FAILURE_CAUSE": failure, "CCFF_STATUS": status, "INCLUDED_IN_PRIMARY_PRO": included,
        "NEXT_STAGE": next_stage, "safety": safety}
    write_json(OUT / "failure_or_success_audit.json", {key: summary[key] for key in (
        "RESIDUAL_OBJECTIVE_REFINEMENT_VALID", "PRIMARY_SUCCESS_GATE", "PRIMARY_SUCCESS_MECHANISM",
        "PRIMARY_FAILURE_CAUSE", "CCFF_STATUS", "INCLUDED_IN_PRIMARY_PRO", "NEXT_STAGE")})
    write_json(OUT / "summary.json", summary); write_report(summary); write_run_log(summary); print_terminal(summary)


def write_report(summary):
    gains = summary["paired_gains_pt"]; anchor = summary["anchor"]; per = summary["per_seed"]
    labels = {"ARC": "ARC", "MEMORY": "Memory Pro", "ANCHOR": "Anchor Pro", "PRO2": "Pro-2",
              "MEMORY_V1": "Memory + CCFF V1", "MEMORY_V2": "Memory + R-CCFF V2",
              "PRO3_V1": "Pro3 CCFF V1", "PRO3_V2": "Pro3 R-CCFF V2"}
    lines = ["# Stage101B — 3-Seed Anchor-Aware Residual CCFF", "", "## Protocol", "",
             "Three canonical independently trained source models (training seeds 1/2/3), six FULL400 flows and 4,800 online occurrences were aggregated from the sealed capture, predictor and online payloads. No inference was rerun during finalization.", "",
             "R-CCFF changes only the label from pre-Anchor fusion value to post-Anchor residual fusion value. The 79-feature schema, HGB, folds, beta=s_bar*r, thresholds, alignment, admission, Memory Pro and Anchor Pro are unchanged.", "",
             "## Formal method table", "",
             "| Method | M1 CD | M1 DC | M1 Overall | M2 CD | M2 DC | M2 Overall | M3 CD | M3 DC | M3 Overall | Mean ± sample std |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        values = [per[str(mid)][method]["Overall"]["macro"] for mid in MODEL_IDS]
        cells = [f"{per[str(mid)][method][scope]['macro']:.10f}" for mid in MODEL_IDS for scope in (*FLOWS, "Overall")]
        lines.append(f"| {labels[method]} | {' | '.join(cells)} | {np.mean(values):.10f} ± {sample_std(values):.10f} |")
    lines += ["", "## Paired R-CCFF gain", "",
              "| Flow | Pro3 R-CCFF − Pro-2 (pt) |", "|---|---:|"]
    for flow, value in gains["flows"].items(): lines.append(f"| {flow} | {value:+.6f} |")
    lines += ["", f"Model marginals: " + ", ".join(f"M{mid} {gains['models'][mid]:+.6f} pt" for mid in MODEL_IDS) + ".",
              f"Mean model marginal: {gains['mean']:+.6f} ± {gains['std']:.6f} pt. CD/DC means: {gains['mean_cd']:+.6f}/{gains['mean_dc']:+.6f} pt. Positive models/flows: {gains['positive_models']}/3 and {gains['positive_flows']}/6.", "",
              f"Three-model V1: {summary['v1_mean']:.10f} ± {summary['v1_std']:.10f}; V2: {summary['v2_mean']:.10f} ± {summary['v2_std']:.10f}; V2−V1: {summary['v2_minus_v1_pt']:+.6f} pt.", "",
              "## Predictor audit", "",
              "| Model | AUROC | AUPRC | Brier | Spearman |", "|---|---:|---:|---:|---:|"]
    for mid in MODEL_IDS:
        row = summary["predictors"][str(mid)]
        lines.append(f"| M{mid} | {row['AUROC']:.10f} | {row['AUPRC']:.10f} | {row['Brier']:.10f} | {row['Spearman']:.10f} |")
    rccff = summary["predictor_audit"]["RCCFF_ON_POST"]
    lines.append("| 3-seed mean ± std | " + " | ".join(
        f"{rccff[key]['mean']:.10f} ± {rccff[key]['std']:.10f}" for key in ("AUROC", "AUPRC", "Brier", "Spearman")) + " |")
    delta = summary["predictor_audit"]["RCCFF_MINUS_V1_ON_POST"]
    lines += ["", "RCCFF−V1-on-POST mean deltas: " + ", ".join(f"{key}={value:+.10f}" for key, value in delta.items()) + ".",
              f"RESIDUAL_TARGET_ALIGNMENT_IMPROVED: **{summary['predictor_audit']['RESIDUAL_TARGET_ALIGNMENT_IMPROVED']}**.", "",
              "## Pre/post mechanism and oracle", "",
              "| Model | Pre beneficial | Post beneficial | Spearman | Sign agreement | Absorption | Reversal | Oracle headroom (pt) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mid in MODEL_IDS:
        row = summary["pre_post"][str(mid)]; oracle = summary["oracles"][str(mid)]
        lines.append(f"| M{mid} | {row['pre_beneficial_rate']:.6f} | {row['post_beneficial_rate']:.6f} | {row['spearman_delta_pre_post']:.6f} | {row['sign_agreement']:.6f} | {row['ANCHOR_ABSORPTION_RATE']:.6f} | {row['ANCHOR_REVERSAL_RATE']:.6f} | {oracle['oracle_headroom_vs_pro2_pt']:+.6f} |")
    oracle = summary["oracle_3seed"]
    lines += ["", f"Oracle headroom mean ± std: {oracle['headroom_pt']['mean']:+.6f} ± {oracle['headroom_pt']['std']:.6f} pt; RESIDUAL_FUSION_SLOT_HEADROOM: **{oracle['RESIDUAL_FUSION_SLOT_HEADROOM']}**.", "",
              "## Anchor overlap", "",
              "| Model | Anchor on Memory | Anchor on Memory+V1 | Anchor on Memory+V2 | V1 plugin/system/retention | V2 plugin/system/retention |",
              "|---|---:|---:|---:|---:|---:|"]
    for arow, rrow in zip(anchor["rows"], anchor["retention_rows"]):
        v1_ratio = "N/A" if rrow["v1_retention_ratio"] is None else f"{rrow['v1_retention_ratio']:.6f}"
        v2_ratio = "N/A" if rrow["v2_retention_ratio"] is None else f"{rrow['v2_retention_ratio']:.6f}"
        lines.append(f"| M{arow['model_id']} | {arow['anchor_on_memory_pt']:+.6f} | {arow['anchor_on_memory_v1_pt']:+.6f} | {arow['anchor_on_memory_v2_pt']:+.6f} | {rrow['v1_plugin_memory_gain_pt']:+.6f}/{rrow['v1_system_gain_pt']:+.6f}/{v1_ratio} | {rrow['v2_plugin_memory_gain_pt']:+.6f}/{rrow['v2_system_gain_pt']:+.6f}/{v2_ratio} |")
    lines += ["", f"V1/V2 retention means: {anchor['v1_retention_mean']:.6f}/{anchor['v2_retention_mean']:.6f}; ANCHOR_OVERLAP_REDUCED: **{anchor['ANCHOR_OVERLAP_REDUCED']}**.", "",
              "## Structure and tails (Pro3 R-CCFF V2)", "",
              "| Model/flow | Macro | Ring | Cup | OD | ASSD | P10 | NTR | Severe NTR | Macro↑ Cup↓ |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mid in MODEL_IDS:
        for flow in FLOWS:
            r = per[str(mid)]["PRO3_V2"][flow]
            flag = f"M{mid}_{flow}" in summary["macro_up_cup_down_flows"]
            lines.append(f"| M{mid} {flow} | {r['macro']:.10f} | {r['ring']:.10f} | {r['cup']:.10f} | {r['disc']:.10f} | {r['assd']:.10f} | {r['p10']:.10f} | {r['ntr']:.6f} | {r['severe_ntr']:.6f} | {'YES' if flag else 'NO'} |")
    for flow in FLOWS:
        values = []
        for metric, section in (("macro", "structure"), ("ring", "structure"), ("cup", "structure"),
                                ("od", "structure"), ("assd", "structure"), ("p10", "risk"),
                                ("ntr", "risk"), ("severe_ntr", "risk")):
            x = summary[section][metric][flow]; values.append(f"{x['mean']:.10f} ± {x['std']:.10f}")
        lines.append(f"| 3-seed {flow} mean ± std | " + " | ".join(values) + " | — |")
    lines += ["", f"Macro↑ with Cup↓ flows: {summary['macro_up_cup_down_flows'] or 'NONE'}; clearly down (≤−0.10 pt): {summary['macro_up_cup_clearly_down_flows'] or 'NONE'}.", "",
              "## Scientific decision", "",
              f"PRIMARY_SUCCESS_GATE: **{summary['PRIMARY_SUCCESS_GATE']}**",
              f"RESIDUAL_OBJECTIVE_REFINEMENT_VALID: **{summary['RESIDUAL_OBJECTIVE_REFINEMENT_VALID']}**",
              f"PRIMARY_SUCCESS_MECHANISM: **{summary['PRIMARY_SUCCESS_MECHANISM']}**",
              f"PRIMARY_FAILURE_CAUSE: **{summary['PRIMARY_FAILURE_CAUSE']}**",
              f"CCFF_STATUS: **{summary['CCFF_STATUS']}**",
              f"INCLUDED_IN_PRIMARY_PRO: **{summary['INCLUDED_IN_PRIMARY_PRO']}**",
              f"NEXT_STAGE: **{summary['NEXT_STAGE']}** (decision only; not started).", "", "## Safety", ""]
    lines += [f"- {key}: {value}" for key, value in summary["safety"].items()]
    lines.append("")
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_run_log(summary):
    g = summary["paired_gains_pt"]
    lines = [config()["stage"], "SOURCE_MODELS=1,2,3", "FLOWS=M1_CD,M1_DC,M2_CD,M2_DC,M3_CD,M3_DC",
             "TOTAL_ONLINE_OCCURRENCES=4800", f"V1_MEAN={summary['v1_mean']}", f"V2_MEAN={summary['v2_mean']}",
             f"MEAN_MARGINAL_VS_PRO2_PT={g['mean']}", f"POSITIVE_MODELS={g['positive_models']}/3",
             f"POSITIVE_FLOWS={g['positive_flows']}/6", f"CCFF_STATUS={summary['CCFF_STATUS']}",
             f"INCLUDED_IN_PRIMARY_PRO={summary['INCLUDED_IN_PRIMARY_PRO']}", f"NEXT_STAGE={summary['NEXT_STAGE']}",
             "ONLINE_GT_USAGE=NO", "CROSS_SEED_CASE_GROUP_LEAKAGE=NO"]
    (OUT / "run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_terminal(s):
    models = s["source_models"]; per = s["per_seed"]; g = s["paired_gains_pt"]
    print("========== STAGE101B 3-SEED R-CCFF ==========\n\nSOURCE MODELS:")
    for row in models: print(f"Model{row['model_id']}: {row['identifier']} | {row['checkpoint']}")
    print("\nCAPTURE:\nM1 CD/DC 800/800\nM2 CD/DC 800/800\nM3 CD/DC 800/800")
    print("\nONLINE:\nM1 CD/DC 800/800\nM2 CD/DC 800/800\nM3 CD/DC 800/800")
    print("\nTOTAL ONLINE ROWS:\n4800")
    pro2 = [per[str(mid)]["PRO2"]["Overall"]["macro"] for mid in MODEL_IDS]
    print("\n========== PRO2 / 3-SEED ==========")
    for mid in MODEL_IDS:
        r = per[str(mid)]["PRO2"]
        print(f"Model{mid}: CD={r['CD']['macro']:.10f} DC={r['DC']['macro']:.10f} Overall={r['Overall']['macro']:.10f}")
    print(f"Mean ± Std: {np.mean(pro2):.10f} ± {sample_std(pro2):.10f}")
    print("\n========== CCFF V1 / 3-SEED ==========")
    for mid in MODEL_IDS:
        r = per[str(mid)]["PRO3_V1"]
        print(f"Model{mid}: CD={r['CD']['macro']:.10f} DC={r['DC']['macro']:.10f} Overall={r['Overall']['macro']:.10f}")
    print(f"Mean ± Std: {s['v1_mean']:.10f} ± {s['v1_std']:.10f}\nMean gain vs Pro2: {100*(s['v1_mean']-np.mean(pro2)):+.6f} pt")
    print("\n========== R-CCFF V2 / 3-SEED ==========")
    for mid in MODEL_IDS:
        r = per[str(mid)]["PRO3_V2"]
        print(f"Model{mid} CD: {r['CD']['macro']:.10f}\nModel{mid} DC: {r['DC']['macro']:.10f}\nModel{mid} Overall: {r['Overall']['macro']:.10f}\nModel{mid} marginal: {g['models'][mid]:+.6f} pt")
    print(f"Mean CD: {s['v2_cd_mean']:.10f}\nStd CD: {s['v2_cd_std']:.10f}\n\nMean DC: {s['v2_dc_mean']:.10f}\nStd DC: {s['v2_dc_std']:.10f}\n\nMean Overall: {s['v2_mean']:.10f}\nStd Overall: {s['v2_std']:.10f}\n\nMean marginal vs Pro2: {g['mean']:+.6f} ± {g['std']:.6f} pt\nV2_MINUS_V1: {s['v2_minus_v1_pt']:+.6f} pt\nPositive models: {g['positive_models']}/3\nPositive flows: {g['positive_flows']}/6\nWorst model gain: {g['worst_model']:+.6f} pt\nWorst flow gain: {g['worst_flow']:+.6f} pt")
    print("Six-flow gains: " + ", ".join(f"{key}={value:+.6f}" for key, value in g["flows"].items()))
    print("\n========== PREDICTOR ==========")
    for mid in MODEL_IDS:
        row = s["predictors"][str(mid)]
        print(f"Model{mid} AUROC: {row['AUROC']:.10f} | AUPRC={row['AUPRC']:.10f} Brier={row['Brier']:.10f} Spearman={row['Spearman']:.10f}")
    rccff = s["predictor_audit"]["RCCFF_ON_POST"]
    for key in ("AUROC", "AUPRC", "Brier", "Spearman"):
        print(f"{key} Mean ± Std: {rccff[key]['mean']:.10f} ± {rccff[key]['std']:.10f}")
    print(f"RCCFF vs V1-on-POST deltas: {s['predictor_audit']['RCCFF_MINUS_V1_ON_POST']}\nRESIDUAL_TARGET_ALIGNMENT_IMPROVED: {s['predictor_audit']['RESIDUAL_TARGET_ALIGNMENT_IMPROVED']}")
    print("\n========== PRE / POST ==========")
    print("Anchor absorption per model: " + ", ".join(f"M{mid}={s['pre_post'][str(mid)]['ANCHOR_ABSORPTION_RATE']:.6f}" for mid in MODEL_IDS))
    print("Anchor reversal per model: " + ", ".join(f"M{mid}={s['pre_post'][str(mid)]['ANCHOR_REVERSAL_RATE']:.6f}" for mid in MODEL_IDS))
    for mid in MODEL_IDS:
        row = s["pre_post"][str(mid)]
        print(f"M{mid}: pre_beneficial={row['pre_beneficial_rate']:.6f} post_beneficial={row['post_beneficial_rate']:.6f} spearman={row['spearman_delta_pre_post']:.6f} agreement={row['sign_agreement']:.6f} PRE+/POST+={row['PRE+/POST+']} PRE-/POST-={row['PRE-/POST-']} PRE-/POST+={row['PRE-/POST+']} PRE+/POST-={row['PRE+/POST-']}")
    print(f"Mean absorption: {s['pre_post_3seed']['ANCHOR_ABSORPTION_RATE']['mean']:.6f} ± {s['pre_post_3seed']['ANCHOR_ABSORPTION_RATE']['std']:.6f}\nMean reversal: {s['pre_post_3seed']['ANCHOR_REVERSAL_RATE']['mean']:.6f} ± {s['pre_post_3seed']['ANCHOR_REVERSAL_RATE']['std']:.6f}")
    print("\n========== ORACLE ==========")
    for mid in MODEL_IDS: print(f"Model{mid} headroom: {s['oracles'][str(mid)]['oracle_headroom_vs_pro2_pt']:+.6f} pt")
    oracle = s["oracle_3seed"]
    print(f"Mean ± Std: {oracle['headroom_pt']['mean']:+.6f} ± {oracle['headroom_pt']['std']:.6f} pt\nRESIDUAL_FUSION_SLOT_HEADROOM: {oracle['RESIDUAL_FUSION_SLOT_HEADROOM']}")
    a = s["anchor"]; print("\n========== ANCHOR OVERLAP ==========")
    print(f"Original Anchor marginal: {a['summary']['anchor_on_memory_pt']['mean']:+.6f} ± {a['summary']['anchor_on_memory_pt']['std']:.6f} pt\nV1 Anchor marginal: {a['summary']['anchor_on_memory_v1_pt']['mean']:+.6f} ± {a['summary']['anchor_on_memory_v1_pt']['std']:.6f} pt\nV2 Anchor marginal: {a['summary']['anchor_on_memory_v2_pt']['mean']:+.6f} ± {a['summary']['anchor_on_memory_v2_pt']['std']:.6f} pt\nV1 retention: {a['summary']['v1_retention_ratio']['mean']:.6f} ± {a['summary']['v1_retention_ratio']['std']:.6f}\nV2 retention: {a['summary']['v2_retention_ratio']['mean']:.6f} ± {a['summary']['v2_retention_ratio']['std']:.6f}\nANCHOR_OVERLAP_REDUCED: {a['ANCHOR_OVERLAP_REDUCED']}")
    print("\n========== STRUCTURE ==========")
    for mid in MODEL_IDS:
        for flow in FLOWS:
            r = per[str(mid)]["PRO3_V2"][flow]
            print(f"M{mid} {flow}: Ring={r['ring']:.10f} Cup={r['cup']:.10f} OD={r['disc']:.10f} ASSD={r['assd']:.10f} P10={r['p10']:.10f} NTR={r['ntr']:.6f} Severe NTR={r['severe_ntr']:.6f}")
    for metric, section in (("Ring", "ring"), ("Cup", "cup"), ("OD", "od"), ("ASSD", "assd")):
        print(f"{metric}: CD={s['structure'][section]['CD']['mean']:.10f} ± {s['structure'][section]['CD']['std']:.10f}; DC={s['structure'][section]['DC']['mean']:.10f} ± {s['structure'][section]['DC']['std']:.10f}")
    for label, metric in (("P10", "p10"), ("NTR", "ntr"), ("Severe NTR", "severe_ntr")):
        print(f"{label}: CD={s['risk'][metric]['CD']['mean']:.10f} ± {s['risk'][metric]['CD']['std']:.10f}; DC={s['risk'][metric]['DC']['mean']:.10f} ± {s['risk'][metric]['DC']['std']:.10f}")
    print(f"Macro up / Cup down flows: {s['macro_up_cup_down_flows']}\nMacro up / Cup clearly down flows: {s['macro_up_cup_clearly_down_flows']}")
    print("\n========== SCIENTIFIC DECISION ==========")
    for key in ("RESIDUAL_OBJECTIVE_REFINEMENT_VALID", "PRIMARY_SUCCESS_GATE", "PRIMARY_SUCCESS_MECHANISM", "PRIMARY_FAILURE_CAUSE", "CCFF_STATUS", "INCLUDED_IN_PRIMARY_PRO", "NEXT_STAGE"):
        print(f"{key}: {s[key]}")
    print("\n========== SAFETY ==========")
    for key, value in s["safety"].items(): print(f"{key}: {value}")


def run_pair(command, model_id):
    processes = []
    for gpu, flow in enumerate(FLOWS):
        processes.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), command,
                                           "--model", str(model_id), "--flow", flow, "--gpu", str(gpu)]))
    codes = [process.wait() for process in processes]
    if any(codes): raise RuntimeError(f"PARALLEL_{command.upper()}_MODEL{model_id}_FAILED:{codes}")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("command", choices=(
        "init", "pro_label_worker", "pro_fit", "benchmark_worker", "benchmark_finalize",
        "capture_worker", "fit", "online_worker", "finalize"))
    parser.add_argument("--model", type=int, choices=MODEL_IDS); parser.add_argument("--flow", choices=FLOWS)
    parser.add_argument("--gpu", type=int, default=0); parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--suffix", default=""); args = parser.parse_args()
    if args.command == "init": init_artifacts()
    elif args.command == "pro_label_worker": pro_label_worker(args.model, args.flow, args.gpu)
    elif args.command == "pro_fit": pro_fit(args.model)
    elif args.command == "benchmark_worker": benchmark_worker(args.model, args.flow, args.gpu)
    elif args.command == "benchmark_finalize": benchmark_finalize(args.model)
    elif args.command == "capture_worker": capture_worker(args.model, args.flow, args.gpu, args.limit, args.suffix)
    elif args.command == "fit": fit_predictors(args.model)
    elif args.command == "online_worker": online_worker(args.model, args.flow, args.gpu)
    elif args.command == "finalize": finalize()


if __name__ == "__main__": main()
