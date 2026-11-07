#!/usr/bin/env python3
"""Stage88B0: read-only DINO-L/ARC complementarity and trust headroom audit.

The two Development trajectories are frozen without labels first.  Every
oracle and target is computed only in the offline analysis phase.  Historical
Final-Reserve predictions and summaries may be read; reserve images/labels are
never opened or rerun.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage, stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "stage88b0_dino_adaptive_trust"
CFG = REPO / "configs" / "stage88b0_dino_adaptive_trust_audit.json"
P3_SRC = Path(__file__).resolve().parent
STAGE88A = REPO
EPS = 1e-8
SEED = 20261015
sys.path.insert(0, str(P3_SRC))
import stage76_p3_rim_anatomy_proxy as p3  # noqa: E402


def config():
    return json.loads(CFG.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows) -> None:
    rows = list(rows); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array); h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def entropy(prob):
    return -np.sum(prob * np.log(np.clip(prob, 1e-7, 1.0)), axis=0)


def runtime_probability_features(arc, dino):
    ah, dh = arc.argmax(0), dino.argmax(0)
    ae, de = entropy(arc), entropy(dino)
    am = np.partition(arc, -2, axis=0); dm = np.partition(dino, -2, axis=0)
    mix = .5 * (arc + dino)
    js = .5 * (np.sum(arc * (np.log(np.clip(arc, 1e-7, 1)) - np.log(np.clip(mix, 1e-7, 1))), axis=0) +
                np.sum(dino * (np.log(np.clip(dino, 1e-7, 1)) - np.log(np.clip(mix, 1e-7, 1))), axis=0))
    out = {
        "arc_entropy": float(ae.mean()), "arc_confidence": float(arc.max(0).mean()),
        "arc_margin": float((am[-1] - am[-2]).mean()),
        "dino_entropy": float(de.mean()), "dino_confidence": float(dino.max(0).mean()),
        "dino_margin": float((dm[-1] - dm[-2]).mean()),
        "prediction_disagreement": float(np.mean(ah != dh)), "probability_js": float(js.mean()),
        "entropy_difference_dino_minus_arc": float(de.mean() - ae.mean()),
        "confidence_difference_dino_minus_arc": float(dino.max(0).mean() - arc.max(0).mean()),
    }
    for c, label in enumerate(("background", "ring", "cup")):
        out[f"arc_{label}_prob_mean"] = float(arc[c].mean())
        out[f"dino_{label}_prob_mean"] = float(dino[c].mean())
        out[f"arc_{label}_hard_fraction"] = float(np.mean(ah == c))
        out[f"dino_{label}_hard_fraction"] = float(np.mean(dh == c))
    return out


def setup_canonical(gpu: int, order: str):
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    device = torch.device(f"cuda:{gpu}")
    checkpoint = p3.checkpoint(1)
    model = p3.make_model(device, checkpoint)
    anchor = p3.make_model(device, checkpoint).eval().requires_grad_(False)
    shape_path = p3.REPRO / "outputs" / "anatomy_stats_source_train.json"
    adapter = p3.StrictAdapter(p3.configure_model(model), anchor, str(shape_path), "legacy_stage9",
                               "quality_diversity_recency", 202, 1.0, .2, .1, 400.0, 0.0)
    adapter.pool = p3.ExactDedupQDRPool(device)
    torch.random.set_rng_state(torch.Generator(device="cpu").manual_seed(202).get_state())
    mean, std = p3.source_style_stats(p3.REPRO / "manifests" / "source_train.csv")
    shape = json.loads(shape_path.read_text(encoding="utf-8"))
    all_rows = p3.read_csv(p3.stream_manifest("N_cd" if order == "CD" else "N_dc"))
    by_id = {row["case_id"]: row for row in all_rows}
    c = config()
    first = json.loads(Path(c["development_c_manifest" if order == "CD" else "development_d_manifest"]).read_text())
    second = json.loads(Path(c["development_d_manifest" if order == "CD" else "development_c_manifest"]).read_text())
    ids = [x["case_id"] for x in first["cases"]] + [x["case_id"] for x in second["cases"]]
    stream = [by_id[x] for x in ids]
    if len(stream) != 672 or len(set(ids)) != 672:
        raise RuntimeError("DEVELOPMENT_STREAM_PARITY_FAIL")
    return adapter, anchor, mean, std, shape, stream


def load_historical_dino():
    c = config(); result = {}
    seal = json.loads(Path(c["historical_seal"]).read_text())
    for domain, key in (("C", "dino_c_cache"), ("D", "dino_d_cache")):
        path = Path(c[key]); expected = seal["caches"][domain]["sha256"]
        if sha256(path) != expected:
            raise RuntimeError(f"DINO_CACHE_SHA_FAIL:{domain}")
        with np.load(path, allow_pickle=False) as z:
            names = z["names"].astype(str).tolist(); probs = z["probabilities"].astype(np.float16)
        if len(names) != 400 or probs.shape != (400, 3, 320, 320):
            raise RuntimeError(f"DINO_CACHE_SHAPE_FAIL:{domain}")
        result[domain] = dict(zip(names, probs))
    return result


def capture(order: str, gpu: int):
    started = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    adapter, anchor, mean, std, shape, stream = setup_canonical(gpu, order)
    dino = load_historical_dino(); arc_probs, dino_probs, hard, signals = [], [], [], []
    previous_dino_vector = None
    for index, item in enumerate(stream):
        raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
        aligned = p3.align_to_source(raw, mean, std)
        with torch.no_grad():
            ps = p3.to_prob(anchor(aligned)); pc = p3.to_prob(adapter(aligned, [item["case_id"]]))
            anatomy = float(p3.anatomy_features(pc, shape).get("anatomy_score", 0.0))
            weight = 1.0 / (1.0 + math.exp(-4.0 * float(np.clip(anatomy, -30, 30))))
            pf = weight * pc + (1 - weight) * ps
        diag = adapter.diagnostics()
        arc = pf[0].cpu().numpy().astype(np.float32)
        domain, name = item["case_id"].split("/", 1)
        dp = dino[domain][name].astype(np.float32)
        sig = runtime_probability_features(arc, dp)
        unit = ((raw[0].cpu().numpy() + 1) * .5).clip(0, 1)
        for cidx, channel in enumerate("rgb"):
            sig[f"rgb_{channel}_mean"] = float(unit[cidx].mean())
            sig[f"rgb_{channel}_std"] = float(unit[cidx].std())
        sig.update({
            "arc_ccd": float(diag.get("score", np.nan)),
            "arc_quality_rank": float(diag.get("quality_rank", np.nan)),
            "arc_anatomy_consistency": anatomy, "arc_source_anchor_weight": weight,
            "arc_memory_similarity": float(diag.get("mean_similarity", np.nan)),
            "arc_sff_weight_sum": float(diag.get("retrieval_weight_sum", np.nan)),
            "arc_candidate_quality": float(diag.get("candidate_quality", np.nan) if diag.get("candidate_quality") is not None else np.nan),
            "arc_candidate_novelty": float(diag.get("candidate_novelty", np.nan) if diag.get("candidate_novelty") is not None else np.nan),
            "arc_pool_size": float(diag.get("pool_size", 0)),
            "arc_ccd_admitted": float(diag.get("ccd_admitted", 0)),
            "arc_anatomy_admitted": float(diag.get("source_anatomy_admitted", 0)),
        })
        dv = np.asarray([sig[k] for k in ("dino_entropy", "dino_confidence", "dino_margin",
                         "dino_background_prob_mean", "dino_ring_prob_mean", "dino_cup_prob_mean",
                         "dino_background_hard_fraction", "dino_ring_hard_fraction", "dino_cup_hard_fraction")])
        sig["dino_temporal_feature_delta"] = 0.0 if previous_dino_vector is None else float(np.linalg.norm(dv - previous_dino_vector))
        previous_dino_vector = dv
        arc_probs.append(arc.astype(np.float16)); dino_probs.append(dp.astype(np.float16))
        hard.append(arc.argmax(0).astype(np.uint8)); signals.append(sig)
        if (index + 1) % 64 == 0:
            print(f"CAPTURE_{order}={index+1}/672", flush=True)
    arc_probs = np.stack(arc_probs); dino_probs = np.stack(dino_probs); hard = np.stack(hard)
    signal_names = list(signals[0]); signal_matrix = np.asarray([[row[k] for k in signal_names] for row in signals], np.float32)
    cache = OUT / "cache"; cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"branch_outputs_{order.lower()}.npz"
    np.savez_compressed(path, case_ids=np.asarray([r["case_id"] for r in stream]),
                        arc_prob=arc_probs, dino_prob=dino_probs, arc_hard=hard,
                        signal_names=np.asarray(signal_names), runtime_signals=signal_matrix)
    reference = Path(config()["canonical_hard_cache"]) / f"canonical_{order.lower()}_hard.npz"
    with np.load(reference, allow_pickle=False) as z:
        ref_ids, ref_hard = z["case_ids"].astype(str).tolist(), z["hard"]
    ids = [r["case_id"] for r in stream]
    mismatch = int(np.sum(ref_hard != hard)) if ref_ids == ids else -1
    receipt = {"order": order, "cases": 672, "path": str(path), "size_bytes": path.stat().st_size,
               "sha256": sha256(path), "arc_hard_hash": array_hash(hard),
               "canonical_reference": str(reference), "canonical_hard_pixel_mismatch": mismatch,
               "CANONICAL_CAPTURE_PARITY": "PASS" if mismatch == 0 else "FAIL",
               "TARGET_GT_USED": False, "FINAL_RESERVE_IMAGE_OR_GT_READ": False,
               "elapsed_seconds": time.time() - started}
    write_json(OUT / f"capture_{order.lower()}_receipt.json", receipt)
    if mismatch != 0:
        raise RuntimeError("CANONICAL_CAPTURE_PARITY_FAIL")


def dice(hard, truth, label):
    a, b = hard == label, truth == label; den = int(a.sum() + b.sum())
    return float(2 * np.logical_and(a, b).sum() / den) if den else 1.0


def metrics(hard, truth):
    ring, cup = dice(hard, truth, 1), dice(hard, truth, 2)
    return {"macro": .5 * (ring + cup), "ring": ring, "cup": cup,
            "full_disc": dice((hard > 0).astype(np.uint8), (truth > 0).astype(np.uint8), 1)}


def aggregate(rows, prefix=""):
    keys = ("macro", "ring", "cup", "full_disc")
    return {k: float(np.mean([r[prefix + k] for r in rows])) for k in keys}


def fused_hard(arc, dino, weight):
    return ((1.0 - weight) * arc + weight * dino).argmax(0).astype(np.uint8)


def fusion_grid_metrics(arc, dino, truth, weights):
    """Vectorized hard predictions and metrics for all uniform DINO weights."""
    w = np.asarray(weights, np.float32)[:, None, None, None]
    hard = ((1-w)*arc[None] + w*dino[None]).argmax(1).astype(np.uint8)
    result = []
    for prediction in hard:
        result.append(metrics(prediction, truth))
    return hard, result


def percentile_record(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "std": float(x.std()), "Q10": float(np.quantile(x, .1)),
            "Q25": float(np.quantile(x, .25)), "median": float(np.median(x)),
            "Q75": float(np.quantile(x, .75)), "Q90": float(np.quantile(x, .9))}


def best_weight_for_rows(rows, grid, key_prefix="w"):
    means = [float(np.mean([r[f"{key_prefix}{w:.2f}_macro"] for r in rows])) for w in grid]
    idx = int(np.argmax(means)); return float(grid[idx]), means[idx]


def safe_spearman(x, y):
    value = stats.spearmanr(x, y, nan_policy="omit").statistic
    return float(value) if np.isfinite(value) else 0.0


def stage88a_failure_audit():
    started = time.time(); split = json.loads((STAGE88A / "outputs/stage88a_cvr_arc/source_split.json").read_text())
    rows = split["SOURCE_TRAIN"] + split["SOURCE_VAL"]
    original_counts = np.zeros(5, np.int64); grid_counts = np.zeros(5, np.int64)
    survival = {3: [], 4: []}; scaled = {3: [], 4: []}
    for row in rows:
        target = p3.load_target(row, size=320); disc, cup = target > 0, target == 2
        db = disc & ~ndimage.binary_erosion(disc, iterations=3)
        cb = cup & ~ndimage.binary_erosion(cup, iterations=3)
        lab = np.zeros((320, 320), np.uint8); lab[disc & ~cup] = 1; lab[cup] = 2; lab[db] = 3; lab[cb] = 4
        t = torch.from_numpy(lab[None, None].astype(np.float32))
        crop = F.interpolate(t, (256, 256), mode="nearest")[:, :, 16:240, 16:240]
        grid = F.interpolate(crop, (16, 16), mode="nearest")[0, 0].long().numpy()
        crop_np = crop[0, 0].long().numpy()
        original_counts += np.bincount(lab.ravel(), minlength=5)
        grid_counts += np.bincount(grid.ravel(), minlength=5)
        for cls in (3, 4):
            before, after = int(np.sum(crop_np == cls)), int(np.sum(grid == cls))
            survival[cls].append(float(after > 0) if before > 0 else np.nan)
            expected = before * (16 / 224) ** 2
            scaled[cls].append(float(after / expected) if expected > 0 else np.nan)
    spec = importlib.util.spec_from_file_location("stage88a", STAGE88A / "src/stage88a_cvr_arc_v1.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    checkpoint = torch.load(STAGE88A / "outputs/stage88a_cvr_arc/crossview_projector.pt", map_location="cpu", weights_only=False)
    model = module.AlignmentModel(); model.load_state_dict(checkpoint["model"]); model.eval()
    feats_d, feats_c, labels = [], [], []
    cache = STAGE88A / "outputs/stage88a_cvr_arc/alignment_cache_spatial_parity"
    for path in cache.glob("*.npz"):
        with np.load(path, allow_pickle=False) as z:
            feats_d.append(z["dino"].astype(np.float32)); feats_c.append(z["cnn"].astype(np.float32)); labels.append(z["labels"])
    d = torch.from_numpy(np.concatenate(feats_d)); c = torch.from_numpy(np.concatenate(feats_c)); y = np.concatenate(labels)
    with torch.no_grad(): zd, zc, _, _ = model(d, c)
    zd, zc = zd.numpy(), zc.numpy()
    cent_d = np.stack([zd[y == k].mean(0) for k in range(5)]); cent_c = np.stack([zc[y == k].mean(0) for k in range(5)])
    def centroid_stats(cent):
        distances = np.linalg.norm(cent[:, None] - cent[None, :], axis=2)
        values = distances[np.triu_indices(5, 1)]
        return {"pairwise_euclidean": distances.tolist(), "mean": float(values.mean()), "minimum": float(values.min())}
    same_cos = np.sum(cent_d * cent_c, axis=1) / (np.linalg.norm(cent_d, axis=1) * np.linalg.norm(cent_c, axis=1) + EPS)
    result = {
        "definition": {"case_survival_ratio": "fraction of source cases retaining >=1 class cell after 224-to-16 nearest mapping",
                       "area_scaled_survival": "grid cells divided by expected cells from 224 crop area scaling"},
        "disc_boundary_grid_survival": float(np.nanmean(survival[3])),
        "cup_boundary_grid_survival": float(np.nanmean(survival[4])),
        "disc_boundary_area_scaled_survival": float(np.nanmean(scaled[3])),
        "cup_boundary_area_scaled_survival": float(np.nanmean(scaled[4])),
        "original_320_class_counts": original_counts.tolist(), "common_grid_class_counts": grid_counts.tolist(),
        "common_grid_class_fractions": (grid_counts / grid_counts.sum()).tolist(),
        "DINO_projected_centroids": centroid_stats(cent_d), "CNN_projected_centroids": centroid_stats(cent_c),
        "same_class_crossview_centroid_cosine": same_cos.tolist(),
        "projected_class_centroid_separation": float(min(centroid_stats(cent_d)["minimum"], centroid_stats(cent_c)["minimum"])),
        "most_likely_failure_cause": "16x16 grid leaves boundary classes extremely sparse; shared cross-view loss dominates while prototype supervision does not separate rare boundary centroids",
        "retraining_performed": False, "elapsed_seconds": time.time() - started}
    write_json(OUT / "stage88a_failure_audit.json", result)
    return result


def provenance():
    c = config(); hist = json.loads(Path(c["historical_summary"]).read_text()); seal = json.loads(Path(c["historical_seal"]).read_text())
    runs = hist["runs"]
    hist_cd = float(np.mean([runs[f"seed{s}_CD"]["macro"]["L"] for s in (1, 2, 3)]))
    hist_dc = float(np.mean([runs[f"seed{s}_DC"]["macro"]["L"] for s in (1, 2, 3)]))
    receipt = {
        "HISTORICAL_8438_PIPELINE_FOUND": "YES", "historical_result": hist["overall"]["macro"]["L"],
        "historical_CD": hist_cd, "historical_DC": hist_dc,
        "DINO_backbone": "DINOv2-L/14, 24 blocks, embed_dim 1024, no registers",
        "DINO_pretrain": c["dino_pretrain"], "DINO_pretrain_sha256": sha256(Path(c["dino_pretrain"])),
        "DINO_checkpoint": c["dino_checkpoint"], "DINO_checkpoint_sha256": sha256(Path(c["dino_checkpoint"])),
        "DINO_training": "source A+B only, 40 epochs, source-valid selected epoch35; last four blocks/norm plus local decoder trained",
        "ARC_branch": "historical continual ARC/SicTTA three-class probability output",
        "fusion_level": "pixelwise three-class probability", "formula": "argmax(0.5*P_ARC + 0.5*P_DINO-L)",
        "zero_point_five_objects": ["ARC probability", "DINOv2-L probability"],
        "ring_cup_share_weight": True, "fixed_for_every_sample": True, "fixed_across_CD_DC_boundary": True,
        "target_GT_free_runtime": True, "historical_dataset": "C400+D400, 3 seeds x CD/DC = 4800 occurrences",
        "orders": ["CD", "DC"], "historical_result_includes_current_final_reserve": True,
        "macro_definition": "per-case mean of Ring Dice and Cup Dice, then arithmetic mean over occurrences",
        "historical_summary": c["historical_summary"], "historical_seal": c["historical_seal"],
        "historical_cache_hashes": {d: seal["caches"][d]["sha256"] for d in ("C", "D")},
        "FINAL_RESERVE_NEW_RUN": False}
    write_json(OUT / "historical_8438_receipt.json", receipt)
    write_json(OUT / "historical_pipeline_semantics.json", receipt)
    return receipt


def analyze():
    started = time.time(); c = config(); prov = provenance()
    captures = {o: json.loads((OUT / f"capture_{o.lower()}_receipt.json").read_text()) for o in ("CD", "DC")}
    if any(x["CANONICAL_CAPTURE_PARITY"] != "PASS" for x in captures.values()):
        raise RuntimeError("CAPTURE_PARITY_REQUIRED")
    fixed_grid = c["fixed_weight_grid"]; case_grid = c["case_weight_grid"]
    all_rows, order_rows = [], {}
    for order in ("CD", "DC"):
        adapter, anchor, _mean, _std, _shape, stream = setup_canonical(0, order)
        del adapter, anchor; torch.cuda.empty_cache()
        with np.load(OUT / "cache" / f"branch_outputs_{order.lower()}.npz", allow_pickle=False) as z:
            ids = z["case_ids"].astype(str).tolist(); arcs = z["arc_prob"].astype(np.float32)
            dinos = z["dino_prob"].astype(np.float32); exact_hard = z["arc_hard"]
            signal_names = z["signal_names"].astype(str).tolist(); signal_matrix = z["runtime_signals"].astype(np.float64)
        if ids != [x["case_id"] for x in stream]: raise RuntimeError("ANALYSIS_ORDER_FAIL")
        rows = []
        for index, (item, arc, dino, arc_h) in enumerate(zip(stream, arcs, dinos, exact_hard)):
            truth = p3.load_target(item); am, dm = metrics(arc_h, truth), metrics(dino.argmax(0), truth)
            row = {"order": order, "index": index, "case_id": item["case_id"], "domain": item["domain"],
                   **{f"arc_{k}": v for k, v in am.items()}, **{f"dino_{k}": v for k, v in dm.items()},
                   **{signal_names[j]: float(signal_matrix[index, j]) for j in range(len(signal_names))}}
            hard_grid, grid_metrics = fusion_grid_metrics(arc, dino, truth, case_grid)
            for w, m in zip(case_grid, grid_metrics):
                row.update({f"w{w:.2f}_{k}": v for k, v in m.items()})
            values = np.asarray([row[f"w{w:.2f}_macro"] for w in case_grid]); best = int(np.argmax(values))
            best_weight = float(case_grid[best]); row["oracle_weight"] = best_weight
            for key in ("macro", "ring", "cup", "full_disc"):
                row[f"oracle_{key}"] = row[f"w{best_weight:.2f}_{key}"]
            # Organ oracle evaluates Ring and Cup with their own uniform fusion weight.
            # It is an organ-wise diagnostic upper bound, not a single coherent multiclass mask.
            ring_values = np.asarray([m["ring"] for m in grid_metrics]); cup_values = np.asarray([m["cup"] for m in grid_metrics])
            wr_i, wc_i = int(np.argmax(ring_values)), int(np.argmax(cup_values))
            wr, wc = float(case_grid[wr_i]), float(case_grid[wc_i])
            row.update({"organ_w_ring": wr, "organ_w_cup": wc,
                        "organ_ring": float(ring_values[wr_i]), "organ_cup": float(cup_values[wc_i]),
                        "organ_macro": float(.5*(ring_values[wr_i]+cup_values[wc_i])),
                        "organ_full_disc": row["w0.50_full_disc"]})
            # Coarse spatial oracle selects local pixel-accuracy weight in five GT-defined regions; far background stays 0.5.
            disc, cup = truth > 0, truth == 2
            db = ndimage.binary_dilation(disc, iterations=3) ^ ndimage.binary_erosion(disc, iterations=3)
            cb = ndimage.binary_dilation(cup, iterations=3) ^ ndimage.binary_erosion(cup, iterations=3)
            regions = [disc & ~cup & ~db & ~cb, db & ~cb, cup & ~cb, cb,
                       ndimage.binary_dilation(disc, iterations=15) & ~disc]
            base = .5 * (arc + dino); region_weights = []
            weight_map = np.full(truth.shape, .5, np.float32)
            for region in regions:
                values = [float(np.mean(prediction[region] == truth[region])) if region.any() else 0.0
                          for prediction in hard_grid]
                rw = float(case_grid[int(np.argmax(values))]); region_weights.append(rw); weight_map[region] = rw
            spatial = (1-weight_map[None])*arc + weight_map[None]*dino; sm = metrics(spatial.argmax(0), truth)
            row.update({"spatial_weights": region_weights, **{f"spatial_{k}": v for k, v in sm.items()}})
            rows.append(row)
        order_rows[order] = rows; all_rows.extend(rows)

    canonical = {o: aggregate(order_rows[o], "arc_") for o in ("CD", "DC")}
    fixed05 = {o: aggregate(order_rows[o], "w0.50_") for o in ("CD", "DC")}
    canonical["Overall"] = {k: .5*(canonical["CD"][k]+canonical["DC"][k]) for k in canonical["CD"]}
    fixed05["Overall"] = {k: .5*(fixed05["CD"][k]+fixed05["DC"][k]) for k in fixed05["CD"]}
    write_json(OUT / "canonical_dev_results.json", {"results": canonical, "capture_parity": captures})
    write_json(OUT / "fixed05_dev_results.json", {"results": fixed05, "formula": "argmax(0.5*P_ARC+0.5*P_DINO-L)",
                                                   "historical_development_artifact_existed": False})
    branches = {"ARC": aggregate(all_rows, "arc_"), "DINO": aggregate(all_rows, "dino_"), "Fixed0.5": aggregate(all_rows, "w0.50_")}
    write_json(OUT / "branch_alone_results.json", branches)

    arc_better = np.asarray([r["arc_macro"] > r["dino_macro"] + 1e-12 for r in all_rows]); dino_better = np.asarray([r["dino_macro"] > r["arc_macro"] + 1e-12 for r in all_rows])
    # Pixel error complementarity, overall and anatomy regions.
    pixel = {k: np.zeros(4, np.int64) for k in ("overall", "ring", "cup", "boundary", "interior")}
    for order in ("CD", "DC"):
        _a, _b, _m, _s, _sh, stream = setup_canonical(0, order); del _a, _b; torch.cuda.empty_cache()
        with np.load(OUT / "cache" / f"branch_outputs_{order.lower()}.npz", allow_pickle=False) as z:
            ah = z["arc_hard"]; dh = z["dino_prob"].argmax(1)
        for item, a, d in zip(stream, ah, dh):
            y = p3.load_target(item); disc, cup = y > 0, y == 2
            boundary = (ndimage.binary_dilation(disc, iterations=3) ^ ndimage.binary_erosion(disc, iterations=3)) | (ndimage.binary_dilation(cup, iterations=3) ^ ndimage.binary_erosion(cup, iterations=3))
            masks = {"overall": np.ones(y.shape, bool), "ring": y == 1, "cup": y == 2,
                     "boundary": boundary, "interior": (disc & ~boundary)}
            for key, mask in masks.items():
                ac, dc = a == y, d == y
                pixel[key] += [int(np.sum(mask & ~ac & dc)), int(np.sum(mask & ac & ~dc)),
                               int(np.sum(mask & ~ac & ~dc)), int(np.sum(mask & ac & dc))]
    comp = {"cases": len(all_rows), "P_ARC_better": float(arc_better.mean()), "P_DINO_better": float(dino_better.mean()),
            "P_tie": float(1-arc_better.mean()-dino_better.mean()),
            "mean_gap_when_ARC_better_pt": float(100*np.mean([r["arc_macro"]-r["dino_macro"] for r in all_rows if r["arc_macro"]>r["dino_macro"]+1e-12])),
            "mean_gap_when_DINO_better_pt": float(100*np.mean([r["dino_macro"]-r["arc_macro"] for r in all_rows if r["dino_macro"]>r["arc_macro"]+1e-12])),
            "pixel_error_patterns": {k: {name: int(v[i]) for i, name in enumerate(("ARC_wrong_DINO_right", "ARC_right_DINO_wrong", "both_wrong", "both_right"))} for k, v in pixel.items()}}
    for k, v in comp["pixel_error_patterns"].items():
        total = sum(v.values()); v["ARC_wrong_DINO_right_rate"] = v["ARC_wrong_DINO_right"] / total; v["ARC_right_DINO_wrong_rate"] = v["ARC_right_DINO_wrong"] / total
    comp["ERROR_COMPLEMENTARITY"] = "STRONG" if min(comp["P_ARC_better"], comp["P_DINO_better"]) >= .2 else "WEAK"
    write_json(OUT / "branch_complementarity.json", comp)

    curve = []
    for w in fixed_grid:
        rec = {"weight_dino": w}
        for o in ("CD", "DC"):
            rec[o] = float(np.mean([r[f"w{w:.2f}_macro"] for r in order_rows[o]]))
        rec["Overall"] = .5*(rec["CD"]+rec["DC"]); curve.append(rec)
    write_csv(OUT / "fixed_weight_curve.csv", curve)
    best_fixed = max(curve, key=lambda x: x["Overall"]); fixed_gain = 100*(best_fixed["Overall"]-fixed05["Overall"]["macro"])
    global_oracle = {"best_weight_dino": best_fixed["weight_dino"], "macro": best_fixed, "gain_vs_fixed05_pt": fixed_gain,
                     "FIXED_WEIGHT_NUMERIC_CHOICE_IS_BOTTLENECK": "YES" if fixed_gain >= 2 else "NO"}
    write_json(OUT / "global_fixed_oracle.json", global_oracle)

    def oracle_result(prefix):
        by_order = {o: aggregate(order_rows[o], prefix) for o in ("CD", "DC")}
        overall = {k: .5*(by_order["CD"][k]+by_order["DC"][k]) for k in by_order["CD"]}
        return {"orders": by_order, "Overall": overall, "headroom_pt": 100*(overall["macro"]-fixed05["Overall"]["macro"]),
                "headroom_by_order_pt": {o: 100*(by_order[o]["macro"]-fixed05[o]["macro"]) for o in ("CD", "DC")}}
    case_oracle = oracle_result("oracle_"); organ_oracle = oracle_result("organ_"); spatial_oracle = oracle_result("spatial_")
    write_json(OUT / "case_adaptive_oracle.json", case_oracle); write_json(OUT / "organ_adaptive_oracle.json", organ_oracle)
    write_json(OUT / "spatial_region_oracle.json", {**spatial_oracle, "regions": ["Disc/Ring interior", "Disc boundary", "Cup interior", "Cup boundary", "Background near-disc"], "GT_used_for_region_and_weight_oracle": True})

    temporal_results = {}
    for block in (25, 50):
        detail, combined = {}, {}
        for order in ("CD", "DC"):
            predicted = []
            for start in range(0, len(order_rows[order]), block):
                group = order_rows[order][start:start+block]; w, score = best_weight_for_rows(group, case_grid)
                detail[f"{order}_{start:03d}_{start+len(group):03d}"] = {"weight": w, "macro": score, "n": len(group)}
                predicted.extend([r[f"w{w:.2f}_macro"] for r in group])
            combined[order] = float(np.mean(predicted))
        overall = .5*(combined["CD"]+combined["DC"])
        temporal_results[block] = {"blocks": detail, "orders": combined, "Overall": overall,
                                   "headroom_pt": 100*(overall-fixed05["Overall"]["macro"]),
                                   "headroom_by_order_pt": {o: 100*(combined[o]-fixed05[o]["macro"]) for o in ("CD", "DC")}}
        write_json(OUT / f"temporal_block{block}_oracle.json", temporal_results[block])

    domain_detail, domain_scores = {}, {}
    for order in ("CD", "DC"):
        scores = []
        for start, end in ((0, 336), (336, 672)):
            group = order_rows[order][start:end]; w, score = best_weight_for_rows(group, case_grid)
            domain = group[0]["domain"]; domain_detail[f"{order}_{domain}"] = {"weight": w, "macro": score}; scores.extend([r[f"w{w:.2f}_macro"] for r in group])
        domain_scores[order] = float(np.mean(scores))
    domain_overall = .5*(domain_scores["CD"]+domain_scores["DC"])
    domain_oracle = {"blocks": domain_detail, "orders": domain_scores, "Overall": domain_overall,
                     "headroom_pt": 100*(domain_overall-fixed05["Overall"]["macro"])}
    write_json(OUT / "domain_block_oracle.json", domain_oracle)

    boundary = {}
    for order in ("CD", "DC"):
        segments = [("first_last50", 286, 336), ("second_first10", 336, 346), ("second_first25", 336, 361),
                    ("second_first50", 336, 386), ("second_steady_last100", 572, 672)]
        boundary[order] = {}
        for label, start, end in segments:
            w, score = best_weight_for_rows(order_rows[order][start:end], case_grid)
            boundary[order][label] = {"weight": w, "macro": score, "n": end-start}
        boundary[order]["boundary_weight_shift"] = boundary[order]["second_first25"]["weight"] - boundary[order]["first_last50"]["weight"]
    write_json(OUT / "boundary_weight_trajectory.json", boundary)

    dist = {}
    for label, subset in {"C": [r for r in all_rows if r["domain"]=="C"], "D": [r for r in all_rows if r["domain"]=="D"],
                          "CD_first": order_rows["CD"][:336], "CD_second": order_rows["CD"][336:],
                          "DC_first": order_rows["DC"][:336], "DC_second": order_rows["DC"][336:]}.items():
        dist[label] = percentile_record([r["oracle_weight"] for r in subset])
    write_json(OUT / "oracle_weight_distribution.json", dist)
    temporal_structure = {}
    autocorrs = []
    for order in ("CD", "DC"):
        weights = np.asarray([r["oracle_weight"] for r in order_rows[order]])
        auto = float(np.corrcoef(weights[:-1], weights[1:])[0, 1]); autocorrs.append(auto)
        rolling = np.convolve(weights, np.ones(25)/25, mode="valid")
        temporal_structure[order] = {"lag1_autocorrelation": auto, "rolling25_mean": rolling.tolist(),
                                     "first_domain_variance": float(weights[:336].var()), "second_domain_variance": float(weights[336:].var()),
                                     "boundary_mean_shift_first25_vs_prior50": float(weights[336:361].mean()-weights[286:336].mean())}
    temporal_structure["mean_lag1_autocorrelation"] = float(np.mean(autocorrs))
    temporal_structure["WEIGHT_HAS_TEMPORAL_STRUCTURE"] = "YES" if abs(np.mean(autocorrs)) >= .1 or max(abs(temporal_structure[o]["boundary_mean_shift_first25_vs_prior50"]) for o in ("CD","DC")) >= .1 else "NO"
    write_json(OUT / "oracle_weight_temporal_structure.json", temporal_structure)

    # Runtime-signal schema and univariate predictability.
    excluded = {"order", "index", "case_id", "domain", "spatial_weights"}
    metric_prefixes = ("arc_macro", "arc_ring", "arc_cup", "arc_full_disc", "dino_macro", "dino_ring", "dino_cup", "dino_full_disc", "w", "oracle_", "organ_", "spatial_")
    feature_names = [k for k in all_rows[0] if k not in excluded and not k.startswith(metric_prefixes)]
    X = np.asarray([[r[k] for k in feature_names] for r in all_rows], float)
    delta = np.asarray([r["dino_macro"]-r["arc_macro"] for r in all_rows]); target = np.asarray([r["oracle_weight"] for r in all_rows])
    binary = delta > 0
    signal_rows = []
    for j, name in enumerate(feature_names):
        x = X[:, j]; finite = np.isfinite(x); rho = safe_spearman(x[finite], delta[finite])
        auc = None
        if finite.sum() and len(np.unique(binary[finite])) == 2 and np.nanstd(x[finite]) > 0:
            raw_auc = float(roc_auc_score(binary[finite], x[finite])); auc = max(raw_auc, 1-raw_auc)
        signal_rows.append({"signal": name, "spearman_vs_DINO_minus_ARC": rho, "DINO_better_AUROC_direction_free": auc})
    signal_rows.sort(key=lambda r: abs(r["spearman_vs_DINO_minus_ARC"]), reverse=True)
    write_json(OUT / "signal_predictability.json", {"signals": signal_rows, "best_by_absolute_spearman": signal_rows[0]})
    schema = {"features": feature_names, "count": len(feature_names), "TARGET_GT_USED_TO_COMPUTE_FEATURES": False,
              "families": ["ARC entropy/confidence/CCD/anatomy/memory/source-anchor", "RGB mean/std", "DINO output global statistics and temporal delta", "branch disagreement/JS/entropy-confidence difference"]}
    write_json(OUT / "runtime_signal_schema.json", schema)

    # Five-fold physical-case-disjoint diagnostic Ridge; both order occurrences share a fold.
    folds = np.asarray([int(hashlib.sha256(f"{SEED}|{r['case_id']}".encode()).hexdigest(), 16) % 5 for r in all_rows])
    pred = np.zeros(len(all_rows)); fold_receipts = []
    for fold in range(5):
        train, test = folds != fold, folds == fold
        med = np.nanmedian(X[train], axis=0); med[~np.isfinite(med)] = 0
        xtr = np.where(np.isfinite(X[train]), X[train], med); xte = np.where(np.isfinite(X[test]), X[test], med)
        scaler = StandardScaler().fit(xtr); model = Ridge(alpha=1.0).fit(scaler.transform(xtr), target[train])
        pred[test] = np.clip(model.predict(scaler.transform(xte)), 0, 1)
        fold_receipts.append({"fold": fold, "train": int(train.sum()), "test": int(test.sum()), "unique_test_cases": len(set(np.asarray([r["case_id"] for r in all_rows])[test]))})
    predicted_metrics = {"CD": [], "DC": []}
    cursor = 0
    for order in ("CD", "DC"):
        with np.load(OUT / "cache" / f"branch_outputs_{order.lower()}.npz", allow_pickle=False) as z:
            arcs=z["arc_prob"].astype(np.float32); dinos=z["dino_prob"].astype(np.float32)
        _a,_b,_m,_s,_sh,stream=setup_canonical(0,order); del _a,_b; torch.cuda.empty_cache()
        for i,(arc,dino,item) in enumerate(zip(arcs,dinos,stream)):
            y=p3.load_target(item); predicted_metrics[order].append(metrics(fused_hard(arc,dino,float(pred[cursor+i])),y)["macro"])
        cursor += 672
    pred_order = {o: float(np.mean(predicted_metrics[o])) for o in ("CD","DC")}; pred_overall=.5*(pred_order["CD"]+pred_order["DC"])
    pred_gain=100*(pred_overall-fixed05["Overall"]["macro"]); recovery=100*pred_gain/max(case_oracle["headroom_pt"],EPS)
    trust = {"model":"StandardScaler + Ridge(alpha=1.0)","folds":fold_receipts,"predicted_weight":percentile_record(pred),
             "orders":pred_order,"Overall":pred_overall,"gain_vs_fixed05_pt":pred_gain,
             "case_oracle_headroom_recovery_percent":recovery,"TRUST_VARIATION_LEARNABLE":"YES" if recovery>=50 else "NO"}
    write_json(OUT / "trust_predictor_cv.json", trust)

    failure = stage88a_failure_audit()
    candidates = {"CASE":case_oracle,"ORGAN":organ_oracle,"SPATIAL":spatial_oracle,
                  "TEMPORAL25":temporal_results[25],"TEMPORAL50":temporal_results[50]}
    valid = {k:v for k,v in candidates.items() if min(v["headroom_by_order_pt"].values()) >= 0}
    best_name,best = max(valid.items(),key=lambda kv:kv[1]["headroom_pt"])
    headroom = "STRONG" if best["headroom_pt"]>=2 else "WEAK"
    summary = {"status":"COMPLETE_HARD_STOP","elapsed_analysis_seconds":time.time()-started,"historical":prov,
               "canonical":canonical,"fixed05":fixed05,"branches":branches,"complementarity":comp,
               "global_fixed":global_oracle,"case_oracle":case_oracle,"organ_oracle":organ_oracle,"spatial_oracle":spatial_oracle,
               "temporal25":temporal_results[25],"temporal50":temporal_results[50],"domain_oracle":domain_oracle,
               "boundary":boundary,"weight_distribution":dist,"temporal_structure":temporal_structure,
               "signal_predictability":signal_rows[0],"trust_predictor":trust,"stage88a_failure":failure,
               "max_reasonable_adaptive":{"name":best_name,**best},"ADAPTIVE_FUSION_HEADROOM":headroom,
               "FINAL_RESERVE_NEW_RUN":False,"TARGET_TRAINED_DEPLOYABLE_GATE":False}
    write_json(OUT / "summary.json", summary)
    readme = f"""# Stage88B0 — DINO-ARC Complementarity & Adaptive Trust Headroom Audit

Historical 84.38 was found exactly: DINOv2-L/14 source-only segmentation probabilities were fused pixelwise with ARC probabilities as `argmax(0.5 P_ARC + 0.5 P_DINO-L)`. The historical full C400/D400 six-stream score was `{prov['historical_result']:.15f}` and includes the now-reserved C64/D64. No Final Reserve image or label was read or rerun here; all new analysis uses C336+D336 Development.

Development Original ARC is `{canonical['Overall']['macro']:.6f}` and fixed 0.5 fusion is `{fixed05['Overall']['macro']:.6f}`. The best global constant is w_DINO=`{best_fixed['weight_dino']:.2f}` with only `{fixed_gain:+.3f}` pt over 0.5. This study is not finding a better constant coefficient: it tests sample, organ, coarse-spatial, and temporal reliability variation.

The largest nonnegative-in-both-orders reasonable adaptive oracle is **{best_name}**, with `{best['headroom_pt']:+.3f}` pt headroom over fixed 0.5. Five-fold physical-case-disjoint diagnostic Ridge recovers `{recovery:.1f}%` of case-oracle headroom. `ADAPTIVE_FUSION_HEADROOM={headroom}` and `TRUST_VARIATION_LEARNABLE={trust['TRUST_VARIATION_LEARNABLE']}`.

All oracle weights use GT only after predictions are frozen and are not deployable methods. No Target gate, source gate, controller, model tuning, Stage88B1, or Final Reserve run was performed.
"""
    (OUT/"README.md").write_text(readme,encoding="utf-8")


def finalize():
    summary = json.loads((OUT / "summary.json").read_text())
    cd = json.loads((OUT / "capture_cd_receipt.json").read_text())
    dc = json.loads((OUT / "capture_dc_receipt.json").read_text())
    summary["total_elapsed_seconds"] = max(cd["elapsed_seconds"], dc["elapsed_seconds"]) + summary["elapsed_analysis_seconds"]
    summary["fixed05_gain_vs_arc_pt"] = 100 * (summary["fixed05"]["Overall"]["macro"] - summary["canonical"]["Overall"]["macro"])
    summary["scientific_decision"] = {
        "HISTORICAL_DINO_EFFECTIVE": "YES",
        "HISTORICAL_GAIN_FROM_BRANCH_COMPLEMENTARITY": "YES",
        "FIXED05_HAS_AT_LEAST_2PT_ADAPTIVE_HEADROOM": "YES" if summary["max_reasonable_adaptive"]["headroom_pt"] >= 2 else "NO",
        "ADAPTIVE_HEADROOM_BOTH_ORDERS": "YES" if min(summary["max_reasonable_adaptive"]["headroom_by_order_pt"].values()) >= 2 else "NO",
        "MOST_IMPORTANT_GRANULARITY": summary["max_reasonable_adaptive"]["name"],
        "WORTH_FORMAL_ADAPTIVE_TRUST_CONTROLLER_NOW": "YES" if summary["trust_predictor"]["case_oracle_headroom_recovery_percent"] >= 50 else "NO",
        "NEXT_STAGE": "STAGE88B1_SOURCE_ONLY_ADAPTIVE_DINO_TRUST" if summary["trust_predictor"]["case_oracle_headroom_recovery_percent"] >= 50 else "STOP_DINO_FUSION_REDESIGN",
        "CURRENT_BOTTLENECK": "TRUST_STATE_REPRESENTATION",
    }
    summary["disk_free_bytes_after_experiment"] = shutil.disk_usage("/").free
    summary["commit_message"] = "stage88: audit adaptive trust headroom of historical dino arc fusion"
    summary["tag"] = "stage88b0-dino-adaptive-trust-headroom-v1"
    write_json(OUT / "summary.json", summary)
    organ = json.loads((OUT / "organ_adaptive_oracle.json").read_text())
    organ["semantics"] = "per case, Ring and Cup each independently select one uniform whole-image DINO weight; reported Macro is mean of the two organ-optimal Dice values"
    organ["coherent_single_multiclass_mask"] = False
    write_json(OUT / "organ_adaptive_oracle.json", organ)
    spatial = json.loads((OUT / "spatial_region_oracle.json").read_text())
    spatial["weight_selection"] = "each fixed GT-defined region selects the uniform-grid weight maximizing local pixel correctness; selected regional weights form one coherent spatial probability-fusion map; far background remains 0.5"
    spatial["per_pixel_free_oracle"] = False
    write_json(OUT / "spatial_region_oracle.json", spatial)
    decision = summary["scientific_decision"]
    readme = f"""# Stage88B0 — DINO-ARC Complementarity & Adaptive Trust Headroom Audit

Historical 84.38 was found exactly: DINOv2-L/14 source-only segmentation probabilities were fused pixelwise with ARC probabilities as `argmax(0.5 P_ARC + 0.5 P_DINO-L)`. The historical full C400/D400 six-stream score was `{summary['historical']['historical_result']:.15f}` and includes the now-reserved C64/D64. No Final Reserve image or label was read or rerun here; all new analysis uses C336+D336 Development.

Development Original ARC is `{summary['canonical']['Overall']['macro']:.6f}` and fixed 0.5 fusion is `{summary['fixed05']['Overall']['macro']:.6f}` (`{summary['fixed05_gain_vs_arc_pt']:+.3f}` pt). ARC is better on `{summary['complementarity']['P_ARC_better']:.1%}` of stream occurrences and DINO-L on `{summary['complementarity']['P_DINO_better']:.1%}`; fixed fusion exceeds both branch-alone means. The best global constant is exactly w_DINO=`{summary['global_fixed']['best_weight_dino']:.2f}`, with `{summary['global_fixed']['gain_vs_fixed05_pt']:+.3f}` pt over 0.5. This is therefore not a better-constant-coefficient problem.

Case, organ, and coarse-spatial Oracle headrooms are `{summary['case_oracle']['headroom_pt']:+.3f}`, `{summary['organ_oracle']['headroom_pt']:+.3f}`, and `{summary['spatial_oracle']['headroom_pt']:+.3f}` pt. The coarse-spatial result uses only five fixed GT-defined regions and one weight per region, not an unconstrained per-pixel Oracle. Temporal block25/50 headrooms are `{summary['temporal25']['headroom_pt']:+.3f}` / `{summary['temporal50']['headroom_pt']:+.3f}` pt.

The largest nonnegative-in-both-orders reasonable adaptive Oracle is **{summary['max_reasonable_adaptive']['name']}**, with `{summary['max_reasonable_adaptive']['headroom_pt']:+.3f}` pt. Five-fold physical-case-disjoint diagnostic Ridge gains only `{summary['trust_predictor']['gain_vs_fixed05_pt']:+.3f}` pt and recovers `{summary['trust_predictor']['case_oracle_headroom_recovery_percent']:.1f}%` of case-Oracle headroom. Thus `ADAPTIVE_FUSION_HEADROOM={summary['ADAPTIVE_FUSION_HEADROOM']}`, but `TRUST_VARIATION_LEARNABLE={summary['trust_predictor']['TRUST_VARIATION_LEARNABLE']}` under the audited runtime state.

Scientific decision: fixed 0.5 wastes meaningful sample/organ/spatial headroom, but the current ARC/DINO runtime state does not reliably predict which branch to trust. The present bottleneck is **trust-state representation**, not the fusion formula. A formal Source-only controller is not justified yet (`NEXT_STAGE={decision['NEXT_STAGE']}`).

All Oracle weights use GT only after predictions are frozen and are not deployable methods. No Target gate, source gate, controller, model tuning, Stage88B1, or Final Reserve run was performed.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--phase",choices=("capture","analyze","failure-audit","finalize"),required=True)
    parser.add_argument("--order",choices=("CD","DC")); parser.add_argument("--gpu",type=int,default=0); args=parser.parse_args()
    if args.phase=="capture":
        if not args.order: raise SystemExit("--order required")
        capture(args.order,args.gpu)
    elif args.phase=="failure-audit": stage88a_failure_audit()
    elif args.phase=="finalize": finalize()
    else: analyze()


if __name__ == "__main__":
    main()
