#!/usr/bin/env python3
"""Strict P2/P3 runner with pre-run provenance and label isolation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

import sictta_anatomy_v1_corrected as anatomy_v1
from stage3_transactional import (
    align_to_source,
    anatomy_features,
    capped_assd,
    make_model,
    source_style_stats,
    to_prob,
)
from p3_pro_core import P3ProMemoryPool, P3_PRO_POLICY
from strict_core import (
    CCD_MODES,
    MEMORY_POLICIES,
    StrictMemoryPool,
    compute_ccd,
    rank_quality,
    rolling_admission,
)


ASSD_DISCLOSURE = (
    "capped 2D ASSD in resized-pixel space; not physical-unit ASSD or HD95"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_manifest(root: Path, manifest: Path) -> str:
    """Verify immutable source/config hashes before any output is created."""
    root = root.resolve()
    manifest = manifest.resolve()
    failures: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(None, 1)
        relative = relative.strip().lstrip("*")
        candidate = (root / relative).resolve()
        if not (str(candidate) == str(root) or
                str(candidate).startswith(str(root) + os.sep)):
            failures.append("outside-root:" + relative)
        elif not candidate.is_file():
            failures.append("missing:" + relative)
        elif sha256_file(candidate) != expected:
            failures.append("changed:" + relative)
    if failures:
        raise RuntimeError("frozen manifest verification failed: " + ", ".join(failures))
    return sha256_file(manifest)


def load_image(row: dict) -> torch.Tensor:
    """Load only the target image. Target labels are deliberately excluded."""
    image = np.asarray(Image.open(row["image"]).convert("RGB"), dtype=np.float32)
    tensor = (image / 255.0).transpose(2, 0, 1) * 2.0 - 1.0
    _, height, width = tensor.shape
    tensor = ndimage.zoom(
        tensor, [1, 320 / height, 320 / width], order=2).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0)


def load_target_after_prediction(row: dict) -> np.ndarray:
    """Evaluation-only read; call site is after all adaptation and fusion."""
    mask = np.asarray(Image.open(row["label"]).convert("RGB"), dtype=np.uint8)[..., 0]
    target = np.zeros(mask.shape, dtype=np.int64)
    target[mask == 128] = 1
    target[mask == 0] = 2
    height, width = target.shape
    return ndimage.zoom(
        target, [320 / height, 320 / width], order=0).astype(np.int64)


def gamma_view(x: torch.Tensor, gamma: float) -> torch.Tensor:
    unit = ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    return unit.pow(float(gamma)).clamp(0.0, 1.0) * 2.0 - 1.0


def probability_views(anchor, x: torch.Tensor, counterfactual: bool) -> list[torch.Tensor]:
    with torch.no_grad():
        original = to_prob(anchor(x))
        if not counterfactual:
            return [original]
        flipped = torch.flip(to_prob(anchor(torch.flip(x, dims=[3]))), dims=[3])
        darker = to_prob(anchor(gamma_view(x, 1.10)))
        lighter = to_prob(anchor(gamma_view(x, 0.90)))
    return [original, flipped, darker, lighter]


class StrictAdapter(anatomy_v1.TTA):
    """Stage9 adapter with factorized CCD and memory-policy interventions."""

    def __init__(self, model, model_anchor, shape_stats_path: str,
                 ccd_mode: str, memory_policy: str, sampling_seed: int,
                 quality_weight: float, diversity_weight: float,
                 recency_weight: float, age_horizon: float,
                 replacement_margin: float):
        super().__init__(model, model_anchor, shape_stats_path)
        if ccd_mode not in CCD_MODES:
            raise ValueError("unknown CCD mode: " + ccd_mode)
        if memory_policy not in MEMORY_POLICIES:
            raise ValueError("unknown memory policy: " + memory_policy)
        device = next(model.parameters()).device
        self.pool = StrictMemoryPool(
            device=device,
            policy=memory_policy,
            max_length=self.max_lens,
            quality_weight=quality_weight,
            diversity_weight=diversity_weight,
            recency_weight=recency_weight,
            age_horizon=age_horizon,
            replacement_margin=replacement_margin,
        )
        self.ccd_mode = ccd_mode
        self.memory_policy = memory_policy
        self.sampling_seed = int(sampling_seed)
        self.case_index = -1
        self.strict_last: dict = {}

    def get_fine_ccd(self, x, model_anchor, entropy_list, threshold=0.9):
        probs = probability_views(
            model_anchor.eval(), x, self.ccd_mode == "counterfactual")
        record = compute_ccd(
            probs, self.ccd_mode, self.sampling_seed, self.case_index)
        quality = rank_quality(record["score"], entropy_list)
        admitted = rolling_admission(
            record["score"], entropy_list, self.max_lens, threshold)
        self.pool.pending_quality = quality
        self.strict_last = {
            **record,
            "quality_rank": float(quality),
            "ccd_threshold_fraction": float(threshold),
            "ccd_admitted": int(admitted),
        }
        return admitted

    def forward_and_adapt(self, x, model, names):
        self.case_index += 1
        self.pool.begin_case()
        ccd_before = int(self.ccd_pass)
        anatomy_before = int(self.anatomy_pass)
        pool_before = int(self.pool_accept)
        outputs = super().forward_and_adapt(x, model, names)
        self.strict_last["ccd_admitted"] = int(self.ccd_pass) - ccd_before
        self.strict_last["source_anatomy_admitted"] = (
            int(self.anatomy_pass) - anatomy_before)
        self.strict_last["memory_admitted_counter"] = (
            int(self.pool_accept) - pool_before)
        self.pool.abort_pending()
        return outputs

    def diagnostics(self):
        values = super().diagnostics()
        values.update(self.strict_last)
        values.update(self.pool.diagnostics())
        values["ccd_mode"] = self.ccd_mode
        values["memory_policy"] = self.memory_policy
        return values


class P3ProAdapter(StrictAdapter):
    """StrictAdapter with retrieval-aware P3-pro memory only."""

    def __init__(self, model, model_anchor, shape_stats_path: str,
                 ccd_mode: str, sampling_seed: int,
                 quality_weight: float, diversity_weight: float,
                 recency_weight: float, age_horizon: float,
                 replacement_margin: float, retrieval_quality_weight: float,
                 retrieval_diversity_weight: float,
                 retrieval_staleness_weight: float,
                 retrieval_candidate_multiplier: int,
                 retrieval_similarity_floor: float,
                 retrieval_temperature: float):
        anatomy_v1.TTA.__init__(self, model, model_anchor, shape_stats_path)
        if ccd_mode not in CCD_MODES:
            raise ValueError("unknown CCD mode: " + ccd_mode)
        device = next(model.parameters()).device
        self.pool = P3ProMemoryPool(
            device=device,
            max_length=self.max_lens,
            retrieval_candidate_multiplier=retrieval_candidate_multiplier,
            quality_weight=quality_weight,
            diversity_weight=diversity_weight,
            recency_weight=recency_weight,
            age_horizon=age_horizon,
            replacement_margin=replacement_margin,
            retrieval_quality_weight=retrieval_quality_weight,
            retrieval_diversity_weight=retrieval_diversity_weight,
            retrieval_staleness_weight=retrieval_staleness_weight,
            retrieval_similarity_floor=retrieval_similarity_floor,
            retrieval_temperature=retrieval_temperature,
        )
        self.ccd_mode = ccd_mode
        self.memory_policy = P3_PRO_POLICY
        self.sampling_seed = int(sampling_seed)
        self.case_index = -1
        self.strict_last: dict = {}


def dice_for_label(prediction: np.ndarray, target: np.ndarray, label: int) -> float:
    predicted = prediction == label
    truth = target == label
    return float((2 * (predicted & truth).sum() + 1e-5) /
                 (predicted.sum() + truth.sum() + 1e-5))


def macro_dice(prob: torch.Tensor, target: np.ndarray) -> float:
    prediction = prob.argmax(1)[0].detach().cpu().numpy()
    return float(np.mean([
        dice_for_label(prediction, target, 1),
        dice_for_label(prediction, target, 2),
    ]))


def read_stream(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"stream_index", "segment", "segment_index", "domain",
                "role", "case_id", "image", "label"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("invalid strict stream manifest: " + str(path))
    if [int(row["stream_index"]) for row in rows] != list(range(len(rows))):
        raise RuntimeError("stream_index must be contiguous from zero")
    return rows


def optional_number(value):
    return "" if value is None else value


def trace_hash(rows: list[dict], include_policy: bool = False) -> str:
    keys = ["stream_index", "case_id", "ccd_score", "sampling_signature",
            "ccd_admitted", "source_anatomy_admitted"]
    if include_policy:
        keys.extend([
            "policy_evaluated", "memory_admitted", "victim_name",
            "retrieval_mode", "retrieval_names", "retrieval_utilities",
            "retrieval_fallback", "retrieval_coefficient_sum",
        ])
    lines = []
    for row in rows:
        values = []
        for key in keys:
            value = row[key]
            if isinstance(value, float):
                value = format(value, ".12g")
            values.append(str(value))
        lines.append("\t".join(values))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def metric_summary(rows: list[dict]) -> dict:
    macro = np.asarray([row["fused_macro_dice"] for row in rows], dtype=float)
    assd = np.asarray([(row["od_assd"] + row["oc_assd"]) / 2
                       for row in rows], dtype=float)
    return {
        "n": int(len(rows)),
        "macro_dice": float(macro.mean()),
        "capped_2d_assd": float(assd.mean()),
        "source_macro_dice": float(np.mean([
            row["source_macro_dice"] for row in rows])),
        "ccd_admission_rate": float(np.mean([
            row["ccd_admitted"] for row in rows])),
        "anatomy_admission_rate": float(np.mean([
            row["source_anatomy_admitted"] for row in rows])),
        "memory_admission_rate": float(np.mean([
            row["memory_admitted"] for row in rows])),
        "final_pool_size": int(rows[-1]["pool_size"]),
    }


def make_adapter(args, device):
    source = make_model(device, args.ckpt)
    anchor = make_model(device, args.ckpt).eval()
    source = anatomy_v1.configure_model(source)
    if args.memory_policy == P3_PRO_POLICY:
        adapter = P3ProAdapter(
            source, anchor, str(args.shape_stats), args.ccd_mode,
            args.sampling_seed, args.quality_weight, args.diversity_weight,
            args.recency_weight, args.age_horizon, args.replacement_margin,
            args.retrieval_quality_weight, args.retrieval_diversity_weight,
            args.retrieval_staleness_weight, args.retrieval_candidate_multiplier,
            args.retrieval_similarity_floor, args.retrieval_temperature,
        )
    else:
        adapter = StrictAdapter(
            source, anchor, str(args.shape_stats), args.ccd_mode,
            args.memory_policy, args.sampling_seed, args.quality_weight,
            args.diversity_weight, args.recency_weight, args.age_horizon,
            args.replacement_margin,
        )
    return adapter, anchor


def run(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    frozen_hash = verify_frozen_manifest(root, args.frozen_manifest)
    stream_rows = read_stream(args.stream_manifest)
    if args.limit:
        stream_rows = stream_rows[:args.limit]
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("refusing non-empty output: " + str(args.output))
    if args.dry_run:
        print("STRICT_RUNNER_DRY_RUN " + json.dumps({
            "rows": len(stream_rows), "ccd_mode": args.ccd_mode,
            "memory_policy": args.memory_policy,
            "stream_sha256": sha256_file(args.stream_manifest),
            "frozen_manifest_sha256": frozen_hash,
        }, sort_keys=True))
        return

    random.seed(args.model_seed)
    np.random.seed(args.model_seed)
    torch.manual_seed(args.model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.model_seed)
    device = torch.device("cuda:" + str(args.gpu))
    shape_stats = json.loads(args.shape_stats.read_text(encoding="utf-8"))
    source_mean, source_std = source_style_stats(args.source_manifest)
    adapter, anchor = make_adapter(args, device)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records: list[dict] = []

    for position, row in enumerate(stream_rows):
        # Adaptation path: image only.
        image = load_image(row)
        corrected = align_to_source(image.to(device), source_mean, source_std)
        with torch.no_grad():
            source_prob = to_prob(anchor(corrected))
            candidate_prob = to_prob(adapter(corrected, [row["case_id"]]))
        diag = adapter.diagnostics()
        candidate_anatomy = float(anatomy_features(
            candidate_prob, shape_stats).get("anatomy_score", 0.0))
        fusion_weight = float(1.0 / (1.0 + math.exp(
            -4.0 * np.clip(candidate_anatomy, -30.0, 30.0))))
        fused = fusion_weight * candidate_prob + (1.0 - fusion_weight) * source_prob

        # Evaluation boundary: the target label is first read here, after the
        # prediction, all admission decisions, memory mutation, and fusion.
        target = load_target_after_prediction(row)
        prediction = fused.argmax(1)[0].detach().cpu().numpy()
        record = {
            "stream_index": int(row["stream_index"]),
            "segment": row["segment"],
            "segment_index": int(row["segment_index"]),
            "domain": row["domain"],
            "role": row["role"],
            "case_id": row["case_id"],
            "occurrence": int(row.get("occurrence", 1)),
            "od_dice": dice_for_label(prediction, target, 1),
            "od_assd": capped_assd(prediction == 1, target == 1),
            "oc_dice": dice_for_label(prediction, target, 2),
            "oc_assd": capped_assd(prediction == 2, target == 2),
            "source_macro_dice": macro_dice(source_prob, target),
            "fused_macro_dice": macro_dice(fused, target),
            "candidate_anatomy_score": candidate_anatomy,
            "fusion_weight": fusion_weight,
            "ccd_mode": args.ccd_mode,
            "ccd_score": float(diag["score"]),
            "quality_rank": float(diag["quality_rank"]),
            "sampling_signature": diag["sampling_signature"],
            "sample_count": int(diag["sample_count"]),
            "ccd_admitted": int(diag["ccd_admitted"]),
            "source_anatomy_admitted": int(diag["source_anatomy_admitted"]),
            "memory_policy": args.memory_policy,
            "policy_evaluated": int(diag["policy_evaluated"]),
            "memory_admitted": int(diag["memory_admitted"]),
            "pool_size": int(diag["pool_size"]),
            "candidate_quality": optional_number(diag["candidate_quality"]),
            "candidate_novelty": optional_number(diag["candidate_novelty"]),
            "candidate_utility": optional_number(diag["candidate_utility"]),
            "min_pool_utility": optional_number(diag["min_pool_utility"]),
            "victim": int(diag["victim"]),
            "victim_name": diag["victim_name"],
            "retrieval_names": json.dumps(diag["retrieval_names"], separators=(",", ":")),
            "retrieval_similarities": json.dumps(
                diag["retrieval_similarities"], separators=(",", ":")),
            "retrieval_qualities": json.dumps(
                diag["retrieval_qualities"], separators=(",", ":")),
            "retrieval_utilities": json.dumps(
                diag.get("retrieval_utilities", []), separators=(",", ":")),
            "retrieval_mode": diag.get("retrieval_mode", "stage9_similarity"),
            "retrieval_fallback": int(bool(diag.get("retrieval_fallback", False))),
            "retrieval_reason": diag.get("retrieval_reason", "stage9_similarity"),
            "retrieval_candidate_count": int(diag.get("retrieval_candidate_count", 0)),
            "retrieval_coefficient_sum": float(diag.get("retrieval_coefficient_sum", 1.0)),
            "mean_similarity": float(diag["mean_similarity"]),
            "retrieval_weight_sum": float(diag["retrieval_weight_sum"]),
        }
        records.append(record)
        if (position + 1) % args.report_every == 0:
            elapsed = time.perf_counter() - started
            print("STRICT_PROGRESS " + json.dumps({
                "run_id": args.run_id, "case": position + 1,
                "total": len(stream_rows), "elapsed_seconds": elapsed,
                "pool_size": record["pool_size"],
            }, sort_keys=True), flush=True)

    elapsed_seconds = float(time.perf_counter() - started)
    by_segment: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_segment[record["segment"]].append(record)
    summary = {
        "schema": "ARC-SicTTA-strict-P2P3-run-v2",
        "run_id": args.run_id,
        "protocol": args.protocol,
        "model_seed": args.model_seed,
        "sampling_seed": args.sampling_seed,
        "ccd_mode": args.ccd_mode,
        "memory_policy": args.memory_policy,
        "target_labels_used_for_adaptation": False,
        "target_labels_read_after_prediction": True,
        "ccd_history_length": 40,
        "memory_capacity": 40,
        "top_k": 5,
        "utility": {
            "quality_weight": args.quality_weight,
            "diversity_weight": args.diversity_weight,
            "recency_weight": args.recency_weight,
            "age_horizon": args.age_horizon,
            "replacement_margin": args.replacement_margin,
            "age_term": "bounded staleness penalty; no positive age bonus",
        },
        "retrieval": {
            "quality_weight": args.retrieval_quality_weight,
            "diversity_weight": args.retrieval_diversity_weight,
            "staleness_weight": args.retrieval_staleness_weight,
            "candidate_multiplier": args.retrieval_candidate_multiplier,
            "similarity_floor": args.retrieval_similarity_floor,
            "temperature": args.retrieval_temperature,
        },
        "assd_disclosure": ASSD_DISCLOSURE,
        "stream_manifest": str(args.stream_manifest.resolve()),
        "stream_manifest_sha256": sha256_file(args.stream_manifest),
        "frozen_manifest": str(args.frozen_manifest.resolve()),
        "frozen_manifest_sha256_verified_before_run": frozen_hash,
        "checkpoint_sha256": sha256_file(args.ckpt),
        "ccd_decision_trace_sha256": trace_hash(records, include_policy=False),
        "memory_trace_sha256": trace_hash(records, include_policy=True),
        "segments": {key: metric_summary(value)
                     for key, value in by_segment.items()},
        "overall": {**metric_summary(records),
                    "elapsed_seconds": elapsed_seconds},
    }
    fields = list(records[0])
    with (args.output / "per_case.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STRICT_COMPLETE " + json.dumps({
        "run_id": args.run_id,
        "rows": len(records),
        "elapsed_seconds": elapsed_seconds,
        "ccd_decision_trace_sha256": summary["ccd_decision_trace_sha256"],
    }, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--shape-stats", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--stream-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--ccd-mode", choices=CCD_MODES, required=True)
    parser.add_argument("--memory-policy", choices=list(MEMORY_POLICIES) + [P3_PRO_POLICY], required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--diversity-weight", type=float, default=0.20)
    parser.add_argument("--recency-weight", type=float, default=0.10)
    parser.add_argument("--age-horizon", type=float, default=400.0)
    parser.add_argument("--replacement-margin", type=float, default=0.0)
    parser.add_argument("--retrieval-quality-weight", type=float, default=0.50)
    parser.add_argument("--retrieval-diversity-weight", type=float, default=0.10)
    parser.add_argument("--retrieval-staleness-weight", type=float, default=0.10)
    parser.add_argument("--retrieval-candidate-multiplier", type=int, default=2)
    parser.add_argument("--retrieval-similarity-floor", type=float, default=0.0)
    parser.add_argument("--retrieval-temperature", type=float, default=8.0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    return args


if __name__ == "__main__":
    run(parse_args())
