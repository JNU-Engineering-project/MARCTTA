#!/usr/bin/env python3
"""Frozen Phase-4 QDR/P3-pro runner with exact memory event traces.

The target mask is loaded only after the method has completed adaptation and
fusion.  This runner deliberately keeps the baseline arms separate: a FIFO
policy is never reported as Source-only or Official SicTTA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

import pressure_loader
import sictta_anatomy_v1_corrected as anatomy_v1
from stage3_transactional import (
    align_to_source,
    anatomy_features,
    capped_assd,
    make_model,
    source_style_stats,
    to_prob,
)
from strict_runner import P3ProAdapter, StrictAdapter
from strict_core import stage9_retrieve
from p3_pro_core import p3_pro_retrieve


METHODS = ("eviction_only_qdr", "p3_pro")
ADAIN_METHODS = set(METHODS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_target_after_prediction(row: dict) -> np.ndarray:
    """Evaluation-only label read; caller invokes this after prediction."""
    mask = np.asarray(Image.open(row["label"]).convert("RGB"), dtype=np.uint8)[..., 0]
    target = np.zeros(mask.shape, dtype=np.int64)
    target[mask == 128] = 1
    target[mask == 0] = 2
    height, width = target.shape
    return ndimage.zoom(target, [320 / height, 320 / width], order=0).astype(np.int64)


def dice_for_label(prediction: np.ndarray, target: np.ndarray, label: int) -> float:
    predicted, truth = prediction == label, target == label
    return float((2 * (predicted & truth).sum() + 1e-5) /
                 (predicted.sum() + truth.sum() + 1e-5))


def macro_dice(prob: torch.Tensor, target: np.ndarray) -> float:
    prediction = prob.argmax(1)[0].detach().cpu().numpy()
    return float(np.mean([dice_for_label(prediction, target, 1),
                          dice_for_label(prediction, target, 2)]))


def make_adapter(method: str, args: argparse.Namespace, device: torch.device):
    source = make_model(device, args.ckpt)
    anchor = make_model(device, args.ckpt).eval()
    if method == "eviction_only_qdr":
        adapter = StrictAdapter(
            anatomy_v1.configure_model(source), anchor, str(args.shape_stats),
            "low_discrepancy200", "quality_diversity_recency", args.sampling_seed,
            1.0, 0.2, 0.1, 400.0, 0.0)
        return adapter, anchor
    if method == "p3_pro":
        adapter = P3ProAdapter(
            anatomy_v1.configure_model(source), anchor, str(args.shape_stats),
            "low_discrepancy200", args.sampling_seed,
            1.0, 0.2, 0.1, 400.0, 0.0,
            0.5, 0.1, 0.1, 2, 0.0, 8.0)
        return adapter, anchor
    raise ValueError(method)


def names(adapter) -> list[str]:
    return list(getattr(getattr(adapter, "pool", None), "name_list", []))


def pool_values(adapter, field: str) -> list[float]:
    bank = getattr(getattr(adapter, "pool", None), field, None)
    return [float(x) for x in bank.detach().cpu().tolist()] if bank is not None and bank.numel() else []


class PoolTrace:
    """Observe calls and recompute deterministic retrieval weights for auditing."""

    def __init__(self, adapter, method: str):
        self.adapter, self.method = adapter, method
        self.block = False
        self.write_attempted = False
        self.selected: list[str] = []
        self.candidates: list[str] = []
        self.weights: list[float] = []
        self.similarities: list[float] = []
        self.victim_index = -1
        pool = adapter.pool
        original_get = pool.get_pool_feature
        original_replace = pool._replace

        def replace_traced(victim, quality):
            self.victim_index = int(victim)
            return original_replace(victim, quality)

        pool._replace = replace_traced

        def get_traced(query, mask=None, top_k=5):
            before = list(pool.name_list)
            candidate_names, selected_names, similarities, weights = [], [], [], []
            if before:
                cosine = torch.nn.functional.cosine_similarity(
                    query.unsqueeze(1), pool.feature_bank.unsqueeze(0), dim=2)[0]
                limit = int(top_k) * (2 if self.method == "p3_pro" else 1)
                candidates = cosine.argsort(descending=True)[:min(limit, len(before))].tolist()
                candidate_names = [before[i] for i in candidates]
            result = original_get(query, mask, top_k=top_k)
            actual = pool.diagnostics()
            selected_names = list(actual["retrieval_names"])
            similarities = [float(x) for x in actual["retrieval_similarities"]]
            if self.method == "p3_pro":
                _, indices, _, coefficients, _ = p3_pro_retrieve(
                    query, pool.feature_bank, pool.quality_bank, pool.age_bank,
                    top_k=top_k, candidate_multiplier=pool.retrieval_candidate_multiplier,
                    quality_weight=pool.retrieval_quality_weight,
                    diversity_weight=pool.retrieval_diversity_weight,
                    staleness_weight=pool.retrieval_staleness_weight,
                    age_horizon=pool.age_horizon,
                    similarity_floor=pool.retrieval_similarity_floor,
                    temperature=pool.retrieval_temperature)
            else:
                _, indices, _, coefficients = stage9_retrieve(query, pool.feature_bank, top_k)
            if indices is not None:
                recomputed = [before[i] for i in indices[0].detach().cpu().tolist()]
                if recomputed != selected_names:
                    raise RuntimeError("retrieval trace disagrees with actual pool")
                weights = [float(x) for x in coefficients.detach().cpu().tolist()]
            elif selected_names:
                raise RuntimeError("fallback retrieval has selected IDs")
            self.candidates, self.selected = candidate_names, selected_names
            self.similarities, self.weights = similarities, weights
            return result

        pool.get_pool_feature = get_traced
        for update_name in ("update_feature_pool", "update_image_pool", "update_mask_pool", "update_name_pool"):
            original = getattr(pool, update_name)

            def wrapper(*values, _original=original, _name=update_name):
                if self.block:
                    return None
                result = _original(*values)
                if _name == "update_name_pool":
                    self.write_attempted = True
                return result

            setattr(pool, update_name, wrapper)
    def begin(self, block: bool) -> None:
        self.block, self.write_attempted, self.victim_index = block, False, -1
        self.selected, self.candidates, self.weights, self.similarities = [], [], [], []


def pool_ages(adapter) -> list[float]:
    bank = getattr(getattr(adapter, "pool", None), "age_bank", None)
    return [float(x) for x in bank.detach().cpu().tolist()] if bank is not None and bank.numel() else []


def pool_size(adapter) -> int:
    if adapter is None:
        return 0
    pool = getattr(adapter, "pool", None)
    bank = getattr(pool, "feature_bank", None)
    return int(bank.shape[0]) if bank is not None and hasattr(bank, "shape") else 0


def diagnostic(adapter, method: str, before_pool: int, before_ccd: int,
               before_accept: int) -> dict:
    if adapter is None:
        return {
            "ccd_score": "", "ccd_admitted": 0, "source_anatomy_admitted": 0,
            "memory_admitted": 0, "policy_evaluated": 0,
            "pool_size": 0, "retrieval_fallback": 0,
        }
    values = {}
    try:
        values.update(adapter.diagnostics())
    except Exception:
        pass
    ccd = int(getattr(adapter, "ccd_pass", 0)) - before_ccd
    admitted = int(getattr(adapter, "pool_accept", 0)) - before_accept
    return {
        "ccd_score": values.get("score", values.get("p2_score", "")),
        "ccd_admitted": int(values.get("ccd_admitted", values.get("p2_ccd_admitted", ccd))),
        "source_anatomy_admitted": int(values.get("source_anatomy_admitted", values.get("anatomy_pass", 0))),
        "memory_admitted": int(values.get("memory_admitted", values.get("p3_memory_admitted", admitted))),
        "policy_evaluated": int(values.get("policy_evaluated", 1)),
        "pool_size": pool_size(adapter),
        "retrieval_fallback": int(bool(values.get("retrieval_fallback", False))),
        "quality_rank": values.get("quality_rank", ""),
        "ccd_threshold_fraction": values.get("ccd_threshold_fraction", ""),
        "candidate_quality": values.get("candidate_quality", ""),
        "candidate_novelty": values.get("candidate_novelty", ""),
        "candidate_utility": values.get("candidate_utility", ""),
        "min_pool_utility": values.get("min_pool_utility", ""),
        "victim_index": values.get("victim", -1),
        "victim_name": values.get("victim_name", ""),
        "retrieval_reason": values.get("retrieval_reason", ""),
        "retrieval_candidate_count": values.get("retrieval_candidate_count", ""),
        "retrieval_coefficient_sum": values.get("retrieval_coefficient_sum", ""),
    }


def run(args: argparse.Namespace) -> None:
    if args.method not in METHODS:
        raise ValueError(args.method)
    stream_rows = list(csv.DictReader(args.stream_manifest.open(encoding="utf-8", newline="")))
    required = {"stream_index", "segment", "segment_index", "domain", "role", "case_id", "image", "label", "transform"}
    if not stream_rows or not required.issubset(stream_rows[0]):
        raise RuntimeError("invalid pressure stream schema")
    if [int(row["stream_index"]) for row in stream_rows] != list(range(len(stream_rows))):
        raise RuntimeError("stream_index is not contiguous")
    if args.limit:
        stream_rows = stream_rows[:args.limit]
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("refusing non-empty output: " + str(args.output))
    random.seed(args.model_seed); np.random.seed(args.model_seed); torch.manual_seed(args.model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.model_seed)
    device = torch.device("cuda:" + str(args.gpu))
    source_mean, source_std = source_style_stats(args.source_manifest)
    shape_stats = json.loads(args.shape_stats.read_text(encoding="utf-8"))
    adapter, anchor = make_adapter(args.method, args, device)
    tracer = PoolTrace(adapter, args.method)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    events = []
    started = time.perf_counter()
    by_segment = defaultdict(list)
    for position, item in enumerate(stream_rows):
        before_names = names(adapter)
        before_ages = pool_ages(adapter)
        before_qualities = pool_values(adapter, "quality_bank")
        tracer.begin(item["role"] == args.block_write_role and bool(args.block_write_role))
        case_started = time.perf_counter()
        image = pressure_loader.load_image(item)
        corrected = align_to_source(image.to(device), source_mean, source_std) if args.method in ADAIN_METHODS else image.to(device)
        before_pool, before_ccd, before_accept = pool_size(adapter), int(getattr(adapter, "ccd_pass", 0)), int(getattr(adapter, "pool_accept", 0))
        with torch.no_grad():
            source_prob = to_prob(anchor(corrected))
            if adapter is None:
                candidate_prob = source_prob
            else:
                candidate_prob = to_prob(adapter(corrected, [item["case_id"]]))
        diag = diagnostic(adapter, args.method, before_pool, before_ccd, before_accept)
        if tracer.victim_index >= 0:
            diag["victim_index"] = tracer.victim_index
        after_names = names(adapter)
        if args.method in METHODS:
            anatomy_score = float(anatomy_features(candidate_prob, shape_stats).get("anatomy_score", 0.0))
            fusion_weight = float(1.0 / (1.0 + math.exp(-4.0 * np.clip(anatomy_score, -30.0, 30.0))))
            fused = fusion_weight * candidate_prob + (1.0 - fusion_weight) * source_prob
        else:
            anatomy_score, fusion_weight, fused = 0.0, 1.0, candidate_prob
        elapsed_ms = (time.perf_counter() - case_started) * 1000.0
        if len(after_names) != pool_size(adapter) or len(before_names) != before_pool:
            raise RuntimeError("pool name/feature length mismatch")
        admitted = int(diag["memory_admitted"])
        if admitted and not tracer.write_attempted:
            raise RuntimeError("admitted write had no name-pool call")
        if not admitted and after_names != before_names:
            raise RuntimeError("memory changed without a write")
        victim, victim_index = "", -1
        if admitted and len(before_names) < 40:
            if after_names != before_names + [item["case_id"]]:
                raise RuntimeError("append transition mismatch")
        elif admitted:
            victim_index = int(diag["victim_index"])
            if not (len(before_names) == len(after_names) == 40 and 0 <= victim_index < 40):
                raise RuntimeError("replacement index or capacity mismatch")
            victim = before_names[victim_index]
            expected_after = before_names.copy()
            expected_after[victim_index] = item["case_id"]
            if after_names != expected_after or diag["victim_name"] != victim:
                raise RuntimeError("replacement transition mismatch")
        event = {
            "stream_index": int(item["stream_index"]), "case_id": item["case_id"],
            "segment": item["segment"], "role": item["role"],
            "ccd_score": diag.get("ccd_score", diag.get("score", "")),
            "quality_rank": diag.get("quality_rank", ""),
            "ccd_threshold_fraction": diag.get("ccd_threshold_fraction", ""),
            "ccd_admitted": diag.get("ccd_admitted", 0),
            "source_anatomy_admitted": diag.get("source_anatomy_admitted", ""),
            "write_blocked": int(tracer.block), "write_attempted": int(tracer.write_attempted),
            "memory_admitted": admitted, "policy_evaluated": diag["policy_evaluated"],
            "candidate_quality": diag["candidate_quality"],
            "candidate_novelty": diag["candidate_novelty"],
            "candidate_utility": diag["candidate_utility"],
            "min_pool_utility": diag["min_pool_utility"],
            "victim_name": victim, "victim_index": victim_index,
            "pool_before": json.dumps(before_names), "pool_after": json.dumps(after_names),
            "pool_ages_before": json.dumps(before_ages), "pool_ages_after": json.dumps(pool_ages(adapter)),
            "pool_qualities_before": json.dumps(before_qualities),
            "pool_qualities_after": json.dumps(pool_values(adapter, "quality_bank")),
            "retrieval_candidates": json.dumps(tracer.candidates),
            "retrieval_names": json.dumps(tracer.selected),
            "retrieval_similarities": json.dumps(tracer.similarities),
            "retrieval_weights": json.dumps(tracer.weights),
            "retrieval_fallback": diag["retrieval_fallback"],
            "retrieval_reason": diag["retrieval_reason"],
            "retrieval_coefficient_sum": diag["retrieval_coefficient_sum"],
            "elapsed_ms": elapsed_ms,
        }
        events.append(event)
        # Strict evaluation boundary: no target field is accessed before here.
        target = load_target_after_prediction(item)
        prediction = fused.argmax(1)[0].detach().cpu().numpy()
        rec = {
            "stream_index": int(item["stream_index"]), "segment": item["segment"],
            "segment_index": int(item["segment_index"]), "domain": item["domain"],
            "role": item["role"], "case_id": item["case_id"], "transform": item["transform"],
            "method": args.method, "model_seed": args.model_seed, "sampling_seed": args.sampling_seed,
            "od_dice": dice_for_label(prediction, target, 1), "od_assd": capped_assd(prediction == 1, target == 1),
            "oc_dice": dice_for_label(prediction, target, 2), "oc_assd": capped_assd(prediction == 2, target == 2),
            "source_macro_dice": macro_dice(source_prob, target), "fused_macro_dice": macro_dice(fused, target),
            "candidate_anatomy_score": anatomy_score, "fusion_weight": fusion_weight,
            "elapsed_ms": elapsed_ms,
            **diag,
        }
        rows.append(rec); by_segment[rec["segment"]].append(rec)
        if (position + 1) % args.report_every == 0:
            mean = float(np.mean([r["fused_macro_dice"] for r in rows]))
            print("PRESSURE_METHOD_PROGRESS " + json.dumps({"run_id": args.run_id, "method": args.method, "case": position + 1, "total": len(stream_rows), "dice": mean, "pool_size": rec["pool_size"]}, sort_keys=True), flush=True)
    def metrics(items):
        return {"n": len(items), "macro_dice": float(np.mean([r["fused_macro_dice"] for r in items])),
                "od_dice": float(np.mean([r["od_dice"] for r in items])),
                "oc_dice": float(np.mean([r["oc_dice"] for r in items])),
                "capped_2d_assd": float(np.mean([(r["od_assd"] + r["oc_assd"]) / 2 for r in items])),
                "source_macro_dice": float(np.mean([r["source_macro_dice"] for r in items])),
                "negative_transfer_rate": float(np.mean([r["fused_macro_dice"] < r["source_macro_dice"] for r in items])),
                "p10_macro_dice": float(np.percentile([r["fused_macro_dice"] for r in items], 10)),
                "final_pool_size": int(items[-1]["pool_size"])}
    summary = {"schema": "ARC-SicTTA-pressure-phase4-v1", "run_id": args.run_id,
               "method": args.method, "protocol": args.protocol, "model_seed": args.model_seed,
               "sampling_seed": args.sampling_seed, "target_labels_used_for_adaptation": False,
               "target_labels_read_after_prediction": True, "memory_capacity": 40, "top_k": 5,
               "ccd_mode": "low_discrepancy200",
               "memory_policy": "quality_diversity_recency" if args.method == "eviction_only_qdr" else "p3_protected_utility",
               "block_write_role": args.block_write_role,
               "stream_manifest_sha256": sha256_file(args.stream_manifest), "checkpoint_sha256": sha256_file(args.ckpt),
               "segments": {key: metrics(value) for key, value in by_segment.items()},
               "overall": {**metrics(rows), "elapsed_seconds": float(time.perf_counter() - started)}}
    with (args.output / "per_case.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (args.output / "memory_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0])); writer.writeheader(); writer.writerows(events)
    windows = []
    for segment, items in by_segment.items():
        for start in range(0, len(items), 50):
            chunk = items[start:start + 50]
            if len(chunk) != 50:
                continue
            windows.append({"segment": segment, "window_index": start // 50,
                            "stream_start": chunk[0]["stream_index"], "stream_end": chunk[-1]["stream_index"],
                            **metrics(chunk)})
    with (args.output / "window_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(windows[0]) if windows else ["segment", "window_index"])
        writer.writeheader(); writer.writerows(windows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PRESSURE_METHOD_COMPLETE " + json.dumps({"run_id": args.run_id, "rows": len(rows), "method": args.method}, sort_keys=True), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--shape-stats", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--stream-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True); parser.add_argument("--protocol", required=True)
    parser.add_argument("--model-seed", type=int, required=True); parser.add_argument("--sampling-seed", type=int, default=101)
    parser.add_argument("--gpu", type=int, default=0); parser.add_argument("--report-every", type=int, default=20); parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--block-write-role", default="", choices=("", "contamination"))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
