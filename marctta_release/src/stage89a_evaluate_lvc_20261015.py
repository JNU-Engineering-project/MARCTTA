#!/usr/bin/env python3
"""GT-only oracle, predictability and safety evaluation for Stage89A LVC."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage76_p3_rim_anatomy_proxy as p3  # noqa: E402
from stage89a_lvc_common_20261015 import (  # noqa: E402
    anatomy_partition, anatomy_score, anatomy_values, boundary_smoothness,
    confidence, disagreement_components, entropy, grid_regions, js_divergence,
    margin, rle_mask, sha256, write_json,
)

CFG = REPO / "configs/stage89a_source_anchor_pro_lvc_v1.json"
OUT = REPO / "artifacts/stage89a_source_anchor_pro_lvc_v1"


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stream_rows(cfg, order):
    all_rows = p3.read_csv(p3.stream_manifest("N_cd" if order == "CD" else "N_dc"))
    by_id = {row["case_id"]: row for row in all_rows}
    first = json.loads(Path(cfg["development_c_manifest" if order == "CD" else
                                 "development_d_manifest"]).read_text())
    second = json.loads(Path(cfg["development_d_manifest" if order == "CD" else
                                  "development_c_manifest"]).read_text())
    ids = [x["case_id"] for x in first["cases"]] + [x["case_id"] for x in second["cases"]]
    if len(ids) != 672 or len(set(ids)) != 672:
        raise RuntimeError("DEVELOPMENT_MANIFEST_FAIL")
    return [by_id[x] for x in ids]


def confusion(pred, truth, mask=None):
    if mask is None:
        values = truth.astype(np.int16) * 3 + pred
    else:
        values = truth[mask].astype(np.int16) * 3 + pred[mask]
    return np.bincount(values.ravel(), minlength=9).reshape(3, 3)


def macro_from_confusion(matrix):
    scores = []
    for cls in (1, 2):
        den = int(matrix[cls, :].sum() + matrix[:, cls].sum())
        scores.append(float(2 * matrix[cls, cls] / den) if den else 1.0)
    return .5 * sum(scores)


def exact_macro(pred, truth):
    return macro_from_confusion(confusion(pred, truth))


def official(pred, truth):
    return p3.multiclass_metrics(pred.astype(np.uint8), truth.astype(np.uint8))


def aggregate(rows, prefix):
    keys = ("macro", "ring", "cup", "disc", "assd")
    return {key: float(np.mean([row[f"{prefix}_{key}" if prefix else key] for row in rows]))
            for key in keys}


def beam_region_oracle(base, source, candidate, truth, regions, actions, width=128):
    union = np.zeros(base.shape, bool)
    for _name, mask in regions:
        union |= mask
    outside = confusion(base, truth, ~union)
    beam = [(macro_from_confusion(outside), outside, [])]
    for region_id, mask in regions:
        choices = []
        for action in actions:
            pred = {"current": base, "source": source, "candidate": candidate}[action]
            choices.append((action, confusion(pred, truth, mask)))
        states = {}
        for _score, prior, selected in beam:
            for action, contribution in choices:
                matrix = prior + contribution
                key = matrix.tobytes()
                score = macro_from_confusion(matrix)
                record = selected + [(region_id, action)]
                previous = states.get(key)
                if previous is None or (score, tuple(record)) > (previous[0], tuple(previous[2])):
                    states[key] = (score, matrix, record)
        beam = sorted(states.values(), key=lambda x: (-x[0], tuple(x[2])))[:width]
    score, _matrix, selected = beam[0]
    final = base.copy()
    by_name = dict(regions)
    for region_id, action in selected:
        final[by_name[region_id]] = {"source": source, "candidate": candidate,
                                     "current": base}[action][by_name[region_id]]
    if abs(score - exact_macro(final, truth)) > 1e-12:
        raise RuntimeError("ORACLE_CONFUSION_PARITY_FAIL")
    return final, selected


def pixel_oracle(source, candidate, truth):
    final = source.copy()
    use_candidate = (candidate == truth) & (source != truth)
    final[use_candidate] = candidate[use_candidate]
    return final


def boundary_bands(truth):
    boundary = np.zeros(truth.shape, bool)
    structure = ndimage.generate_binary_structure(2, 1)
    for mask in (truth > 0, truth == 2):
        boundary |= mask ^ ndimage.binary_erosion(mask, structure=structure)
    distance = ndimage.distance_transform_edt(~boundary)
    return {"0-2px": distance <= 2, "2-8px": (distance > 2) & (distance <= 8),
            ">8px": distance > 8}


def fast_feature_state(prob, hard, shape_stats):
    values = anatomy_values(hard)
    return {
        "anatomy_score": anatomy_score(hard, shape_stats),
        "cup_disc_ratio": values["cup_disc_ratio"],
        "center_distance": values["center_distance"],
        "connected_components": values["disc_components"] + values["cup_components"],
        "entropy": float(entropy(prob).mean()),
        "confidence": float(confidence(prob).mean()),
        "boundary_smoothness": boundary_smoothness(hard),
        "disc_area": values["disc_area"], "cup_area": values["cup_area"],
        "probability_margin": float(margin(prob).mean()),
    }


def action_feature_row(order, case_id, domain, region_id, mask, action,
                       pf, ps, pc, truth, base_hard, base_state, base_macro, shape_stats):
    branch = ps if action == "source" else pc
    after = pf.copy()
    after[:, mask] = branch[:, mask]
    hard = base_hard.copy()
    hard[mask] = branch.argmax(0)[mask]
    state = fast_feature_state(after, hard, shape_stats)
    before_hard = base_hard
    local_before_disagreement = float(np.mean(before_hard[mask] != branch.argmax(0)[mask]))
    local_after_disagreement = float(np.mean(hard[mask] != branch.argmax(0)[mask]))
    js_before = float(js_divergence(pf, branch)[mask].mean())
    js_after = float(js_divergence(after, branch)[mask].mean())
    true_gain = exact_macro(hard, truth) - base_macro
    row = {"order": order, "case_id": case_id, "domain": domain,
           "region_id": region_id, "action": action, "pixels": int(mask.sum()),
           "true_gain": true_gain, "beneficial": int(true_gain > 1e-12),
           "before_anatomy_score": base_state["anatomy_score"],
           "after_anatomy_score": state["anatomy_score"]}
    for key in ("anatomy_score", "cup_disc_ratio", "center_distance",
                "connected_components", "entropy", "confidence",
                "boundary_smoothness", "disc_area", "cup_area",
                "probability_margin"):
        row[f"delta_{key}"] = state[key] - base_state[key]
    row.update({
        "delta_source_candidate_disagreement": local_after_disagreement-local_before_disagreement,
        "delta_memory_candidate_agreement": (float(np.mean(hard[mask] == pc.argmax(0)[mask])) -
                                               float(np.mean(before_hard[mask] == pc.argmax(0)[mask]))),
        "delta_ccd_source_js_proxy": js_before-js_after,
        "region_mean_source_candidate_js": float(js_divergence(ps, pc)[mask].mean()),
        "region_mean_entropy_difference": float((entropy(pc)-entropy(ps))[mask].mean()),
        "region_mean_confidence_difference": float((confidence(pc)-confidence(ps))[mask].mean()),
        "region_mean_margin_difference": float((margin(pc)-margin(ps))[mask].mean()),
        "region_disagreement_fraction": float(np.mean(ps.argmax(0)[mask] != pc.argmax(0)[mask])),
    })
    return row


def predictor_cv(rows, feature_names, folds, seed):
    X = np.asarray([[row[name] for name in feature_names] for row in rows], np.float64)
    y = np.asarray([row["beneficial"] for row in rows], np.int64)
    gain = np.asarray([row["true_gain"] for row in rows], np.float64)
    groups = np.asarray([row["case_id"] for row in rows])
    splitter = GroupKFold(n_splits=folds)
    predictions = {name: np.zeros(len(rows), np.float64) for name in ("Logistic", "Ridge", "HistGradientBoosting")}
    fold_rows = []
    for fold, (train, test) in enumerate(splitter.split(X, y, groups)):
        models = {
            "Logistic": make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=500, random_state=seed)),
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_depth=3, max_iter=100, learning_rate=.05, l2_regularization=1.0,
                random_state=seed),
        }
        for name, model in models.items():
            target = gain[train] if name == "Ridge" else y[train]
            model.fit(X[train], target)
            if name == "Ridge":
                score = model.predict(X[test])
                # Fixed monotone conversion; zero predicted gain maps to 0.5.
                prediction = 1.0 / (1.0 + np.exp(-1000.0 * score))
            else:
                prediction = model.predict_proba(X[test])[:, 1]
            predictions[name][test] = prediction
        fold_rows.append({"fold": fold, "train_rows": len(train), "test_rows": len(test),
                          "train_cases": len(set(groups[train])), "test_cases": len(set(groups[test]))})
    metrics = {}
    for name, pred in predictions.items():
        metrics[name] = {
            "AUROC": float(roc_auc_score(y, pred)),
            "AUPRC": float(average_precision_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred >= .5)),
            "gain_spearman": float(stats.spearmanr(pred, gain).statistic),
        }
    return predictions, metrics, fold_rows


def select_from_feature_rows(base, source, candidate, regions, feature_lookup,
                             score_lookup, selector):
    final = base.copy()
    actions = []
    for region_id, mask in regions:
        source_row = feature_lookup[(region_id, "source")]
        candidate_row = feature_lookup[(region_id, "candidate")]
        if selector == "confidence":
            values = [(0.0, "current"), (source_row["delta_confidence"], "source"),
                      (candidate_row["delta_confidence"], "candidate")]
        elif selector == "entropy":
            values = [(0.0, "current"), (-source_row["delta_entropy"], "source"),
                      (-candidate_row["delta_entropy"], "candidate")]
        elif selector == "anatomy":
            values = [(source_row["before_anatomy_score"], "current"),
                      (source_row["after_anatomy_score"], "source"),
                      (candidate_row["after_anatomy_score"], "candidate")]
        elif selector == "verifier":
            source_score = score_lookup[(region_id, "source")]
            candidate_score = score_lookup[(region_id, "candidate")]
            values = [(.5, "current"), (source_score, "source"),
                      (candidate_score, "candidate")]
        else:
            raise ValueError(selector)
        _value, action = max(values, key=lambda x: (x[0], {"current": 2, "source": 1, "candidate": 0}[x[1]]))
        if action != "current":
            final[mask] = (source if action == "source" else candidate)[mask]
        actions.append((region_id, action))
    return final, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cfg = json.loads(CFG.read_text())
    shape_stats = json.loads(Path(cfg["shape_stats"]).read_text())
    manifest_path = OUT / "region_manifest.json"
    receipt = json.loads((OUT / "region_manifest_receipt.json").read_text())
    if sha256(manifest_path) != receipt["sha256"] or receipt["GT_USED"]:
        raise RuntimeError("REGION_MANIFEST_FIREWALL_FAIL")
    manifest = json.loads(manifest_path.read_text())
    manifest_by_key = {(x["order"], x["case_id"]): x for x in manifest["cases"]}
    started = time.time()

    # Baseline is reproduced with the canonical saved hard mask and official evaluator first.
    baseline_rows = []
    for order in ("CD", "DC"):
        stream = stream_rows(cfg, order)
        cache = Path(cfg["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz"
        with np.load(cache, allow_pickle=False) as z:
            ids = z["case_ids"].astype(str).tolist()
            arc_hard = z["arc_hard"]
        if ids != [x["case_id"] for x in stream]:
            raise RuntimeError("BASELINE_CASE_ALIGNMENT_FAIL")
        for index, item in enumerate(stream):
            truth = p3.load_target(item)
            values = official(arc_hard[index], truth)
            baseline_rows.append({"order": order, "index": index, "case_id": item["case_id"], **values})
    baseline = {order: aggregate([r for r in baseline_rows if r["order"] == order], "")
                for order in ("CD", "DC")}
    baseline["Overall"] = {key: .5*(baseline["CD"][key]+baseline["DC"][key]) for key in baseline["CD"]}
    errors = {"CD": abs(baseline["CD"]["macro"]-cfg["baseline"]["arc_cd"]),
              "DC": abs(baseline["DC"]["macro"]-cfg["baseline"]["arc_dc"]),
              "Overall": abs(baseline["Overall"]["macro"]-cfg["baseline"]["arc_overall"])}
    baseline_pass = max(errors.values()) <= 1e-9
    write_json(OUT / "baseline_results.json", {"METRIC_NAME": cfg["metric_name"],
               "results": baseline, "absolute_errors": errors, "tolerance": 1e-9,
               "BASELINE_REPRODUCTION": "PASS" if baseline_pass else "FAILED",
               "FINAL_RESERVE_USED": False})
    write_csv(OUT / "baseline_results.csv", baseline_rows)
    if not baseline_pass:
        raise RuntimeError("BASELINE_REPRODUCTION_FAILED")

    case_rows, oracle_actions, feature_rows, region_stats = [], [], [], []
    hetero = defaultdict(Counter)
    band_acc = defaultdict(Counter)
    per_case = {}
    for order in ("CD", "DC"):
        stream = stream_rows(cfg, order)
        cache = Path(cfg["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz"
        with np.load(cache, allow_pickle=False) as z:
            ids = z["case_ids"].astype(str).tolist()
            ps_all, pc_all, pf_all = z["p_s"], z["p_c"], z["p_f"]
            arc_hard_all = z["arc_hard"]
            for index, item in enumerate(stream):
                case_id = item["case_id"]
                truth = p3.load_target(item)
                ps, pc, pf = (ps_all[index].astype(np.float32),
                              pc_all[index].astype(np.float32),
                              pf_all[index].astype(np.float32))
                sh, ch = ps.argmax(0).astype(np.uint8), pc.argmax(0).astype(np.uint8)
                base = arc_hard_all[index].astype(np.uint8)
                entry = manifest_by_key[(order, case_id)]
                anatomy = [(x["region_id"], rle_mask(x["rle"], base.shape))
                           for x in entry["regions"]["anatomy"]]
                grid8 = grid_regions(base.shape, tuple(cfg["primary_grid"]))
                grid4 = grid_regions(base.shape, (4, 4))
                grid16 = grid_regions(base.shape, (16, 16))
                components = [(x["region_id"], rle_mask(x["rle"], base.shape))
                              for x in entry["regions"]["components"]]
                predictions, selections = {}, {}
                for name, regions in (("anatomy_oracle", anatomy), ("grid8_oracle", grid8),
                                      ("grid4_oracle", grid4), ("grid16_oracle", grid16),
                                      ("component_oracle", components)):
                    if regions:
                        predictions[name], selections[name] = beam_region_oracle(
                            base, sh, ch, truth, regions, ("source", "candidate"),
                            cfg["oracle_beam_width"])
                    else:
                        predictions[name], selections[name] = base.copy(), []
                if components:
                    predictions["local_commit_oracle"], selections["local_commit_oracle"] = beam_region_oracle(
                        base, sh, ch, truth, components, ("current", "source", "candidate"),
                        cfg["oracle_beam_width"])
                else:
                    predictions["local_commit_oracle"], selections["local_commit_oracle"] = base.copy(), []
                predictions["pixel_oracle"] = pixel_oracle(sh, ch, truth)
                row = {"order": order, "index": index, "case_id": case_id,
                       "domain": case_id.split("/", 1)[0], "component_count": len(components)}
                for name, pred in {"original": base, "source": sh, "candidate": ch, **predictions}.items():
                    row.update({f"{name}_{key}": value for key, value in official(pred, truth).items()})
                case_rows.append(row)
                for oracle, choices in selections.items():
                    for region_id, action in choices:
                        oracle_actions.append({"order": order, "case_id": case_id,
                                               "oracle": oracle, "region_id": region_id,
                                               "action": action})
                # Pixel and region heterogeneity are post-hoc GT diagnostics.
                sb, cb = (sh == truth) & (ch != truth), (ch == truth) & (sh != truth)
                tie = ~(sb | cb)
                disc, cup = truth > 0, truth == 2
                bands = boundary_bands(truth)
                masks = {"overall": np.ones(truth.shape, bool), "boundary": bands["0-2px"],
                         "interior": bands[">8px"], "cup": cup, "disc": disc,
                         f"order_{order}": np.ones(truth.shape, bool)}
                for scope, mask in masks.items():
                    hetero[scope]["pixels"] += int(mask.sum())
                    hetero[scope]["source_better"] += int((sb & mask).sum())
                    hetero[scope]["candidate_better"] += int((cb & mask).sum())
                    hetero[scope]["tie"] += int((tie & mask).sum())
                base_macro = row["original_macro"]
                base_state = fast_feature_state(pf, base, shape_stats)
                for region_id, mask in components:
                    sg = exact_macro(np.where(mask, sh, base), truth) - base_macro
                    cg = exact_macro(np.where(mask, ch, base), truth) - base_macro
                    region_stats.append({"order": order, "case_id": case_id,
                                         "region_id": region_id, "pixels": int(mask.sum()),
                                         "source_gain": sg, "candidate_gain": cg,
                                         "source_better": int(sg > cg+1e-12),
                                         "candidate_better": int(cg > sg+1e-12),
                                         "tie": int(abs(sg-cg) <= 1e-12)})
                    for action in ("source", "candidate"):
                        feature_rows.append(action_feature_row(
                            order, case_id, row["domain"], region_id, mask, action,
                            pf, ps, pc, truth, base, base_state, base_macro, shape_stats))
                per_case[(order, case_id)] = {"truth": truth, "base": base, "source": sh,
                                              "candidate": ch, "pf": pf,
                                              "components": components,
                                              "oracle": predictions["local_commit_oracle"]}
                for band_name, mask in bands.items():
                    for method, pred in (("original", base), ("source", sh),
                                         ("candidate", ch), ("oracle_lvc", predictions["local_commit_oracle"])):
                        key = (band_name, method)
                        band_acc[key]["correct"] += int(((pred == truth) & mask).sum())
                        band_acc[key]["pixels"] += int(mask.sum())
                        band_acc[key]["confusion"] += confusion(pred, truth, mask)
                if (index + 1) % 32 == 0:
                    print(f"ORACLE_FEATURES_{order}={index+1}/672", flush=True)

    methods = ("original", "source", "candidate", "anatomy_oracle", "grid8_oracle",
               "grid4_oracle", "grid16_oracle", "component_oracle",
               "local_commit_oracle", "pixel_oracle")
    oracle_results = {}
    for method in methods:
        by_order = {order: aggregate([r for r in case_rows if r["order"] == order], method)
                    for order in ("CD", "DC")}
        overall = {key: .5*(by_order["CD"][key]+by_order["DC"][key]) for key in by_order["CD"]}
        oracle_results[method] = {"CD": by_order["CD"], "DC": by_order["DC"],
                                  "Overall": overall,
                                  "gain_vs_arc_pt": 100*(overall["macro"]-baseline["Overall"]["macro"]),
                                  "CD_gain_pt": 100*(by_order["CD"]["macro"]-baseline["CD"]["macro"]),
                                  "DC_gain_pt": 100*(by_order["DC"]["macro"]-baseline["DC"]["macro"])}
    write_json(OUT / "oracle_results.json", {"results": oracle_results,
               "primary": "component_oracle", "metric_name": cfg["metric_name"],
               "GT_used_only_for_oracle_selection_and_evaluation": True})
    write_csv(OUT / "oracle_case_results.csv", case_rows)
    write_csv(OUT / "region_statistics.csv", region_stats)
    hetero["component_regions"]["pixels"] = len(region_stats)
    hetero["component_regions"]["source_better"] = sum(r["source_better"] for r in region_stats)
    hetero["component_regions"]["candidate_better"] = sum(r["candidate_better"] for r in region_stats)
    hetero["component_regions"]["tie"] = sum(r["tie"] for r in region_stats)
    primary = oracle_results["component_oracle"]
    headroom_pass = primary["gain_vs_arc_pt"] >= .5
    bidirectional_headroom = primary["CD_gain_pt"] > 0 and primary["DC_gain_pt"] > 0

    # If Gate A fails, emit auditable empty predictor outputs and stop scientifically.
    if not headroom_pass:
        write_csv(OUT / "action_features.csv", [])
        write_json(OUT / "cv_predictability.json", {"status": "NOT_RUN_GATE_A_FAIL"})
        write_json(OUT / "gtfree_lvc_results.json", {"status": "NOT_RUN_GATE_A_FAIL"})
        write_csv(OUT / "harmful_action_audit.csv", [])
        write_csv(OUT / "boundary_band_audit.csv", [])
        finalize(cfg, baseline, oracle_results, hetero, None, None, None,
                 headroom_pass, bidirectional_headroom, started)
        return

    feature_names = [key for key in feature_rows[0] if key.startswith("delta_") or key.startswith("region_mean_") or key == "region_disagreement_fraction"]
    predictions, cv_metrics, folds = predictor_cv(feature_rows, feature_names,
                                                   cfg["cv_folds"], cfg["seed"])
    for index, row in enumerate(feature_rows):
        for model, values in predictions.items():
            row[f"oof_{model}"] = float(values[index])
    write_csv(OUT / "action_features.csv", feature_rows)
    write_json(OUT / "cv_predictability.json", {
        "feature_names": feature_names, "models": cv_metrics, "folds": folds,
        "primary_model": "HistGradientBoosting", "case_grouped": True,
        "formal_memory_feature_available": False,
        "formal_CCD_counterfactual_available": False,
        "proxies": ["delta_memory_candidate_agreement", "delta_ccd_source_js_proxy"]})

    feature_by_case = defaultdict(list)
    for row in feature_rows:
        feature_by_case[(row["order"], row["case_id"])].append(row)
    gtfree_case_rows, harmful_rows = [], []
    final_predictions = {}
    for key, data in per_case.items():
        order, case_id = key
        rows = feature_by_case[key]
        lookup = {(r["region_id"], r["action"]): r for r in rows}
        score_lookup = {(r["region_id"], r["action"]): r["oof_HistGradientBoosting"] for r in rows}
        outputs, decisions = {}, {}
        for selector in ("confidence", "entropy", "anatomy", "verifier"):
            outputs[selector], decisions[selector] = select_from_feature_rows(
                data["base"], data["source"], data["candidate"], data["components"],
                lookup, score_lookup, selector)
        outputs["oracle"] = data["oracle"]
        result = {"order": order, "case_id": case_id}
        for name, pred in outputs.items():
            values = official(pred, data["truth"])
            result.update({f"{name}_{k}": v for k, v in values.items()})
        gtfree_case_rows.append(result)
        final_predictions[key] = outputs
        for selector in ("confidence", "entropy", "anatomy", "verifier"):
            for region_id, action in decisions[selector]:
                if action == "current":
                    continue
                row = lookup[(region_id, action)]
                harmful_rows.append({"order": order, "case_id": case_id,
                                     "selector": selector, "region_id": region_id,
                                     "action": action, "true_gain": row["true_gain"],
                                     "beneficial": int(row["true_gain"] > 1e-12),
                                     "neutral": int(abs(row["true_gain"]) <= 1e-12),
                                     "harmful": int(row["true_gain"] < -1e-12)})

    selector_results = {}
    for selector in ("confidence", "entropy", "anatomy", "verifier", "oracle"):
        by_order = {order: aggregate([r for r in gtfree_case_rows if r["order"] == order], selector)
                    for order in ("CD", "DC")}
        overall = {k: .5*(by_order["CD"][k]+by_order["DC"][k]) for k in by_order["CD"]}
        selector_results[selector] = {"CD": by_order["CD"], "DC": by_order["DC"],
                                      "Overall": overall,
                                      "gain_vs_arc_pt": 100*(overall["macro"]-baseline["Overall"]["macro"]),
                                      "CD_gain_pt": 100*(by_order["CD"]["macro"]-baseline["CD"]["macro"]),
                                      "DC_gain_pt": 100*(by_order["DC"]["macro"]-baseline["DC"]["macro"])}
    best_static_name = max(("confidence", "entropy", "anatomy"),
                           key=lambda x: selector_results[x]["Overall"]["macro"])
    best_static = selector_results[best_static_name]
    verifier = selector_results["verifier"]
    oracle_gain = oracle_results["local_commit_oracle"]["gain_vs_arc_pt"]
    recovery = (verifier["gain_vs_arc_pt"] / oracle_gain if oracle_gain > 0 else 0.0)
    write_json(OUT / "gtfree_lvc_results.json", {
        "results": selector_results, "best_static_selector": best_static_name,
        "best_static_gain_pt": best_static["gain_vs_arc_pt"],
        "verifier_gain_over_best_static_pt": verifier["gain_vs_arc_pt"]-best_static["gain_vs_arc_pt"],
        "oracle_recovery_fraction": recovery,
        "target_supervised_grouped_CV_diagnostic": True,
        "runtime_features_GT_free": True})

    # Safety and boundary audits for actual OOF decisions.
    safety = {}
    for selector in ("confidence", "entropy", "anatomy", "verifier"):
        selected = [r for r in harmful_rows if r["selector"] == selector]
        safety[selector] = {"actions": len(selected),
                            "beneficial": sum(r["beneficial"] for r in selected),
                            "neutral": sum(r["neutral"] for r in selected),
                            "harmful": sum(r["harmful"] for r in selected),
                            "harmful_action_rate": (sum(r["harmful"] for r in selected)/max(1, len(selected)))}
        for action in ("source", "candidate"):
            action_rows = [r for r in selected if r["action"] == action]
            safety[selector][f"{action}_actions"] = len(action_rows)
            safety[selector][f"{action}_harmful"] = sum(r["harmful"] for r in action_rows)
            safety[selector][f"{action}_harmful_rate"] = (
                sum(r["harmful"] for r in action_rows) / max(1, len(action_rows)))
    recovery_pixels = harm_pixels = 0
    band_rows = []
    band_counts = defaultdict(Counter)
    for key, data in per_case.items():
        outputs = final_predictions[key]
        truth, base = data["truth"], data["base"]
        verifier_pred = outputs["verifier"]
        recovery_pixels += int(((base != truth) & (verifier_pred == truth)).sum())
        harm_pixels += int(((base == truth) & (verifier_pred != truth)).sum())
        for band_name, mask in boundary_bands(truth).items():
            for method, pred in (("original", base), ("source", data["source"]),
                                 ("candidate", data["candidate"]),
                                 ("gtfree_lvc", verifier_pred), ("oracle_lvc", outputs["oracle"])):
                counter = band_counts[(band_name, method)]
                counter["pixels"] += int(mask.sum())
                counter["correct"] += int(((pred == truth) & mask).sum())
                counter["confusion"] += confusion(pred, truth, mask)
    for (band_name, method), counter in band_counts.items():
        matrix = counter["confusion"]
        band_rows.append({"band": band_name, "method": method,
                          "pixels": counter["pixels"],
                          "accuracy": counter["correct"]/max(1, counter["pixels"]),
                          "macro_dice_within_band": macro_from_confusion(matrix)})
    safety["pixel"] = {"RECOVERY": recovery_pixels, "NEW_HARM": harm_pixels,
                       "RECOVERY_TO_HARM_RATIO": recovery_pixels/max(1, harm_pixels)}
    write_csv(OUT / "harmful_action_audit.csv", harmful_rows)
    write_csv(OUT / "boundary_band_audit.csv", band_rows)
    write_json(OUT / "harmful_action_summary.json", safety)
    write_csv(OUT / "gtfree_lvc_case_results.csv", gtfree_case_rows)
    finalize(cfg, baseline, oracle_results, hetero, cv_metrics,
             {"selector_results": selector_results, "best_static_name": best_static_name,
              "recovery": recovery}, safety, headroom_pass,
             bidirectional_headroom, started)


def finalize(cfg, baseline, oracle_results, hetero, cv_metrics, gtfree, safety,
             headroom_pass, bidirectional_headroom, started):
    heterogeneity = {}
    for scope, values in hetero.items():
        n = max(1, values["pixels"])
        heterogeneity[scope] = {"P_source_better": values["source_better"]/n,
                                "P_candidate_better": values["candidate_better"]/n,
                                "P_tie": values["tie"]/n, **dict(values)}
    # Pre-registered regions are the decision unit: both branches owning at
    # least 10% of component regions is substantial spatial heterogeneity.
    spatial_heterogeneity = (heterogeneity["component_regions"]["P_source_better"] >= .10 and
                             heterogeneity["component_regions"]["P_candidate_better"] >= .10)
    if gtfree is None:
        verifier_gain = static_gain = -1e9
        action_learnable = robust = consequence_useful = safety_pass = False
        next_stage = "MOVE_TO_MEMORY_PRO"
    else:
        selector = gtfree["selector_results"]
        verifier_gain = selector["verifier"]["gain_vs_arc_pt"]
        static_gain = selector[gtfree["best_static_name"]]["gain_vs_arc_pt"]
        action_learnable = verifier_gain >= .2 and verifier_gain-static_gain >= .1
        robust = selector["verifier"]["CD_gain_pt"] > 0 and selector["verifier"]["DC_gain_pt"] > 0
        harmful = safety["verifier"]["harmful_action_rate"]
        static_harmful = safety[gtfree["best_static_name"]]["harmful_action_rate"]
        a = safety["verifier"]; b = safety[gtfree["best_static_name"]]
        pvalue = float(stats.fisher_exact(
            [[a["harmful"], a["actions"]-a["harmful"]],
             [b["harmful"], b["actions"]-b["harmful"]]],
            alternative="greater").pvalue)
        safety["comparison_vs_best_static"] = {
            "best_static": gtfree["best_static_name"],
            "harmful_rate_difference": harmful-static_harmful,
            "one_sided_fisher_pvalue": pvalue,
            "verifier_significantly_higher_at_0.05": bool(harmful > static_harmful and pvalue < .05),
        }
        safety_pass = (safety["pixel"]["RECOVERY_TO_HARM_RATIO"] > 1.5 and
                       not safety["comparison_vs_best_static"]["verifier_significantly_higher_at_0.05"])
        consequence_useful = verifier_gain-static_gain >= .1
        next_stage = ("STAGE89B_SOURCE_ANCHOR_PRO_LVC_V1" if
                      headroom_pass and bidirectional_headroom and action_learnable and robust and safety_pass
                      else "MOVE_TO_MEMORY_PRO")
    summary = {
        "stage": cfg["stage"], "METRIC_NAME": cfg["metric_name"],
        "BASELINE_REPRODUCTION": "PASS", "baseline": baseline,
        "oracle_results": oracle_results, "primary_oracle": "component_oracle",
        "heterogeneity": heterogeneity,
        "SPATIAL_HETEROGENEITY": "YES" if spatial_heterogeneity else "NO",
        "cv_metrics": cv_metrics, "gtfree": gtfree, "safety": safety,
        "gates": {"LOCAL_SOURCE_ANCHOR_HEADROOM": "STRONG" if headroom_pass else "WEAK",
                  "LOCAL_ORACLE_GAIN_GE_0P5": "YES" if headroom_pass else "NO",
                  "BIDIRECTIONAL_HEADROOM": "YES" if bidirectional_headroom else "NO",
                  "ACTION_CONSEQUENCE_SIGNAL_USEFUL": "YES" if consequence_useful else "NO",
                  "ACTION_CONSEQUENCE_LEARNABLE": "YES" if action_learnable else "NO",
                  "ROBUST_BIDIRECTIONAL_GAIN": "YES" if robust else "NO",
                  "SAFETY_GATE": "PASS" if safety_pass else "FAIL"},
        "NEXT_STAGE": next_stage, "FINAL_RESERVE_USED": False,
        "total_elapsed_seconds": time.time()-started,
    }
    write_json(OUT / "stage89a_summary.json", summary)
    render_report(summary)
    print_terminal(summary)


def render_report(s):
    o, h, g = s["oracle_results"], s["heterogeneity"], s["gates"]
    lines = ["# ARC-TTA Pro Stage89A — Local Verified Commit", "",
             "This experiment asks whether the canonical case-level scalar source anchor wastes performance "
             "because source/candidate reliability is spatially heterogeneous. No large model was trained; "
             "all regions and runtime features are GT-free, while GT is used only for oracle selection, "
             "grouped-CV diagnostic targets, and final evaluation.", "",
             f"- Metric: **{s['METRIC_NAME']}**", "- Final Reserve used: **NO**",
             "- Effective Development: C336+D336 (the sealed C64/D64 subsets were excluded).", "",
             "## Local headroom", "",
             "| Method | Overall | Gain vs ARC (pt) | CD gain | DC gain |", "|---|---:|---:|---:|---:|"]
    for key, label in (("anatomy_oracle", "Anatomy"), ("grid8_oracle", "Grid8"),
                       ("component_oracle", "Disagreement component"),
                       ("local_commit_oracle", "Three-action local commit"),
                       ("pixel_oracle", "Pixel upper bound")):
        x = o[key]
        lines.append(f"| {label} | {x['Overall']['macro']:.9f} | {x['gain_vs_arc_pt']:+.4f} | {x['CD_gain_pt']:+.4f} | {x['DC_gain_pt']:+.4f} |")
    lines += ["", "## Spatial heterogeneity", "",
              f"- Overall P(source better): {h['overall']['P_source_better']:.6f}",
              f"- Overall P(candidate better): {h['overall']['P_candidate_better']:.6f}",
              f"- Boundary source/candidate better: {h['boundary']['P_source_better']:.6f} / {h['boundary']['P_candidate_better']:.6f}",
              f"- Interior source/candidate better: {h['interior']['P_source_better']:.6f} / {h['interior']['P_candidate_better']:.6f}",
              f"- Component regions source/candidate better: {h['component_regions']['P_source_better']:.6f} / {h['component_regions']['P_candidate_better']:.6f}",
              f"- SPATIAL_HETEROGENEITY: **{s['SPATIAL_HETEROGENEITY']}**", ""]
    if s["gtfree"] is not None:
        gt, cv, safety = s["gtfree"], s["cv_metrics"]["HistGradientBoosting"], s["safety"]
        selectors = gt["selector_results"]
        lines += ["## GT-free consequence-state diagnostic", "",
                  f"- Best static selector: {gt['best_static_name']} ({selectors[gt['best_static_name']]['gain_vs_arc_pt']:+.4f} pt)",
                  f"- Action-conditioned verifier: {selectors['verifier']['Overall']['macro']:.9f} ({selectors['verifier']['gain_vs_arc_pt']:+.4f} pt)",
                  f"- CD/DC verifier gain: {selectors['verifier']['CD_gain_pt']:+.4f} / {selectors['verifier']['DC_gain_pt']:+.4f} pt",
                  f"- AUROC/AUPRC/balanced accuracy/Spearman: {cv['AUROC']:.6f} / {cv['AUPRC']:.6f} / {cv['balanced_accuracy']:.6f} / {cv['gain_spearman']:.6f}",
                  f"- Local-commit Oracle recovery: {100*gt['recovery']:.4f}%", "",
                  "## Safety", "",
                  f"- Beneficial/harmful verifier actions: {safety['verifier']['beneficial']} / {safety['verifier']['harmful']}",
                  f"- Source rollback harmful rate: {safety['verifier']['source_harmful_rate']:.6f}",
                  f"- Candidate commit harmful rate: {safety['verifier']['candidate_harmful_rate']:.6f}",
                  f"- Recovery/New harm/ratio: {safety['pixel']['RECOVERY']} / {safety['pixel']['NEW_HARM']} / {safety['pixel']['RECOVERY_TO_HARM_RATIO']:.6f}",
                  f"- One-sided Fisher harmful-rate p-value vs best static: {safety['comparison_vs_best_static']['one_sided_fisher_pvalue']:.6f}", ""]
    lines += ["## Decision", ""]
    for key, value in g.items():
        lines.append(f"- {key}: **{value}**")
    lines += [f"- NEXT_STAGE: **{s['NEXT_STAGE']}**", "",
              "Stage89B/Memory Pro was not started."]
    (OUT / "stage89a_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def print_terminal(s):
    b, o, h = s["baseline"], s["oracle_results"], s["heterogeneity"]
    gt, cv, safety = s["gtfree"], s["cv_metrics"], s["safety"]
    print("========== ARC-TTA PRO / STAGE89A ==========")
    print("BASELINE_REPRODUCTION:", s["BASELINE_REPRODUCTION"])
    print("METRIC_NAME:", s["METRIC_NAME"])
    print("Original ARC CD:", b["CD"]["macro"])
    print("Original ARC DC:", b["DC"]["macro"])
    print("Original ARC Overall:", b["Overall"]["macro"])
    print("========== LOCAL HEADROOM ==========")
    for key in ("anatomy_oracle", "grid8_oracle", "component_oracle", "pixel_oracle"):
        print(key, o[key]["Overall"]["macro"])
    print("Best realizable-region Oracle:", o["component_oracle"]["Overall"]["macro"])
    print("Gain vs ARC:", o["component_oracle"]["gain_vs_arc_pt"])
    print("CD Oracle Gain:", o["component_oracle"]["CD_gain_pt"])
    print("DC Oracle Gain:", o["component_oracle"]["DC_gain_pt"])
    print("LOCAL_SOURCE_ANCHOR_HEADROOM:", s["gates"]["LOCAL_SOURCE_ANCHOR_HEADROOM"])
    print("========== SPATIAL HETEROGENEITY ==========")
    print("P(source better):", h["overall"]["P_source_better"])
    print("P(candidate better):", h["overall"]["P_candidate_better"])
    print("Boundary source-better:", h["boundary"]["P_source_better"])
    print("Boundary candidate-better:", h["boundary"]["P_candidate_better"])
    print("Interior source-better:", h["interior"]["P_source_better"])
    print("Interior candidate-better:", h["interior"]["P_candidate_better"])
    print("Cup source-better:", h["cup"]["P_source_better"])
    print("Cup candidate-better:", h["cup"]["P_candidate_better"])
    print("SPATIAL_HETEROGENEITY:", s["SPATIAL_HETEROGENEITY"])
    if gt is not None:
        primary = cv["HistGradientBoosting"]
        selectors = gt["selector_results"]
        print("========== GT-FREE CONSEQUENCE STATE ==========")
        print("Best static selector:", gt["best_static_name"], selectors[gt["best_static_name"]]["Overall"]["macro"])
        print("Action-conditioned verifier:", selectors["verifier"]["Overall"]["macro"])
        print("AUROC:", primary["AUROC"]); print("AUPRC:", primary["AUPRC"])
        print("Spearman:", primary["gain_spearman"])
        print("GT-free Overall:", selectors["verifier"]["Overall"]["macro"])
        print("GT-free Gain:", selectors["verifier"]["gain_vs_arc_pt"])
        print("GT-free CD Gain:", selectors["verifier"]["CD_gain_pt"])
        print("GT-free DC Gain:", selectors["verifier"]["DC_gain_pt"])
        print("Oracle Recovery %:", 100*gt["recovery"])
        print("ACTION_CONSEQUENCE_SIGNAL_USEFUL:", s["gates"]["ACTION_CONSEQUENCE_SIGNAL_USEFUL"])
        print("========== SAFETY ==========")
        print("Beneficial actions:", safety["verifier"]["beneficial"])
        print("Harmful actions:", safety["verifier"]["harmful"])
        print("Harmful action rate:", safety["verifier"]["harmful_action_rate"])
        print("Recovery:", safety["pixel"]["RECOVERY"])
        print("New harm:", safety["pixel"]["NEW_HARM"])
        print("Recovery/Harm ratio:", safety["pixel"]["RECOVERY_TO_HARM_RATIO"])
    print("========== SCIENTIFIC DECISION ==========")
    for key in ("LOCAL_ORACLE_GAIN_GE_0P5", "BIDIRECTIONAL_HEADROOM",
                "ACTION_CONSEQUENCE_LEARNABLE", "ROBUST_BIDIRECTIONAL_GAIN"):
        print(f"{key}:", s["gates"][key])
    print("NEXT_STAGE:", s["NEXT_STAGE"])


if __name__ == "__main__":
    main()
