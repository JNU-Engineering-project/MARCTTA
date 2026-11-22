#!/usr/bin/env python3
"""Run formal GT-free Stage90 structure-wise ARC memory retrieval."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "stage90_structure_wise_memory_pro_v1"
CFG = REPO / "configs" / "stage90_structure_wise_memory_pro_v1.json"
sys.path.insert(0, str(REPO / "src"))
import stage88b0_dino_adaptive_trust_audit as stage88  # noqa: E402
from stage89a_lvc_common_20261015 import rle_mask  # noqa: E402
from stage90_structure_memory_common import (  # noqa: E402
    CUP_FALLBACK_SUM, deterministic_topk, reconstruct_structure_probability,
    sff_mix_from_selection, soft_organ_embeddings, topk_overlap,
)

p3 = stage88.p3
ExactDedupQDRPool = p3.ExactDedupQDRPool
VARIANTS = ("GLOBAL", "DISC_ONLY", "CUP_ONLY", "DISC_CUP_SPLIT")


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
                              ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_csv(path: Path, rows) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StructureWiseMemoryPool(ExactDedupQDRPool):
    """Exact QDR pool with synchronized global/disc/cup retrieval keys."""

    def __init__(self, device):
        super().__init__(device)
        self.z_global_bank = torch.empty((0, 0), device=device)
        self.z_disc_bank = torch.empty((0, 0), device=device)
        self.z_cup_bank = torch.empty((0, 0), device=device)
        self.pending_z_global = None
        self.pending_z_disc = None
        self.pending_z_cup = None
        self.last_cup_fallback = False

    def abort_pending(self):
        super().abort_pending()
        self.pending_z_global = self.pending_z_disc = self.pending_z_cup = None

    def update_structure_feature_pool(self, flat_feature, spatial_feature, source_probability):
        super().update_feature_pool(flat_feature)
        zg, zd, zc, fallback = soft_organ_embeddings(
            spatial_feature, source_probability, CUP_FALLBACK_SUM)
        self.pending_z_global = zg.detach().clone()
        self.pending_z_disc = zd.detach().clone()
        self.pending_z_cup = zc.detach().clone()
        self.last_cup_fallback = fallback

    def _append_bank(self, bank, value):
        return value.clone() if bank.numel() == 0 else torch.cat((bank, value), dim=0)

    def _append(self, quality):
        values = (self.pending_z_global, self.pending_z_disc, self.pending_z_cup)
        if any(value is None for value in values):
            raise RuntimeError("missing Stage90 retrieval embedding")
        super()._append(quality)
        self.z_global_bank = self._append_bank(self.z_global_bank, values[0])
        self.z_disc_bank = self._append_bank(self.z_disc_bank, values[1])
        self.z_cup_bank = self._append_bank(self.z_cup_bank, values[2])

    def _replace(self, victim, quality):
        values = (self.pending_z_global, self.pending_z_disc, self.pending_z_cup)
        if any(value is None for value in values):
            raise RuntimeError("missing Stage90 retrieval embedding")
        super()._replace(victim, quality)
        self.z_global_bank[victim] = values[0][0]
        self.z_disc_bank[victim] = values[1][0]
        self.z_cup_bank[victim] = values[2][0]

    def assert_synchronized(self):
        size = len(self.name_list)
        banks = (self.feature_bank, self.image_bank, self.mask_bank,
                 self.z_global_bank, self.z_disc_bank, self.z_cup_bank)
        if any(int(bank.shape[0]) != size for bank in banks):
            raise RuntimeError("Stage90 memory banks out of sync")


class StructureWiseAdapter(p3.StrictAdapter):
    """One canonical stream state producing all four fixed retrieval ablations."""

    def __init__(self, model, anchor, shape_stats_path, sampling_seed=202):
        super().__init__(p3.configure_model(model), anchor, shape_stats_path,
                         "legacy_stage9", "quality_diversity_recency", sampling_seed,
                         1.0, .2, .1, 400.0, 0.0)
        self.pool = StructureWiseMemoryPool(next(model.parameters()).device)

    @staticmethod
    def _flatten(feature):
        b, c, h, w = feature.shape
        return feature.reshape(b, c, 1, h, 1, w).permute(0, 2, 4, 1, 3, 5).reshape(b, -1)

    def _select(self, kind, query_global, query_disc, query_cup):
        if self.pool.feature_bank.numel() == 0:
            return None, torch.empty(0, device=query_global.device), 0.0, torch.empty(0, device=query_global.device)
        if kind == "global":
            similarities = F.cosine_similarity(
                query_global.unsqueeze(1), self.pool.feature_bank.unsqueeze(0), dim=2)[0]
            selected = similarities.argsort(descending=True)[:min(self.topk, len(self.pool.name_list))]
            selected_similarity = similarities[selected]
        else:
            query = query_disc if kind == "disc" else query_cup
            bank = self.pool.z_disc_bank if kind == "disc" else self.pool.z_cup_bank
            selected, selected_similarity = deterministic_topk(query, bank, self.topk)
        mixed, mean_similarity, weights = sff_mix_from_selection(
            query_global, self.pool.feature_bank, selected, selected_similarity)
        return selected, selected_similarity, mean_similarity, weights

    def _decode(self, x, spatial_shape, mixed, selected_images):
        if selected_images is None:
            return p3.to_prob(self.model_anchor(x))
        batch = torch.cat((x, selected_images), dim=0)
        feature = self.model.get_feature(batch, loc="med")
        feature[0:1] = mixed.reshape(1, spatial_shape[0], spatial_shape[1], spatial_shape[2])
        return self.model.get_output(feature, loc="med")[0:1].softmax(1)

    @torch.no_grad()
    def step(self, x, case_id, source_probability):
        self.case_index += 1
        self.pool.begin_case()
        ccd_before, anatomy_before, pool_before = self.ccd_pass, self.anatomy_pass, self.pool_accept
        spatial = self.model.get_feature(x, loc="med")
        flat = self._flatten(spatial)
        zg, zd, zc, cup_fallback = soft_organ_embeddings(spatial, source_probability)
        selections = {}
        for kind in ("global", "disc", "cup"):
            selected, sims, mean_sim, weights = self._select(kind, flat, zd, zc)
            selections[kind] = {
                "indices": selected,
                "similarities": sims,
                "mean_similarity": mean_sim,
                "weight_sum": float(weights.sum().item()) if weights.numel() else 0.0,
                "mixed": sff_mix_from_selection(flat, self.pool.feature_bank, selected, sims)[0],
                "images": (None if selected is None else self.pool.image_bank[selected].clone()),
                "names": ([] if selected is None else [self.pool.name_list[int(i)] for i in selected.cpu()]),
            }
        pool_size_before = len(self.pool.name_list)
        threshold = pool_size_before / self.topk if pool_size_before < self.topk else self.threshold
        fine = self.get_fine_ccd(x, self.model_anchor.eval(), self.entropy_list, threshold=threshold)
        if fine:
            self.ccd_pass += 1
            anchor_prediction = self.model_anchor.eval()(x).argmax(1)
            anatomy_fine = self.get_fine_anatomy(anchor_prediction)
            if anatomy_fine:
                self.anatomy_pass += 1
            fine = fine and anatomy_fine
        if fine:
            self.pool.update_structure_feature_pool(flat, spatial, source_probability)
            self.pool.update_image_pool(x)
            self.pool.update_mask_pool(self.model(x).softmax(1))
            self.pool.update_name_pool(case_id)
            self.pool_accept += 1
        self.strict_last["ccd_admitted"] = self.ccd_pass - ccd_before
        self.strict_last["source_anatomy_admitted"] = self.anatomy_pass - anatomy_before
        self.strict_last["memory_admitted_counter"] = self.pool_accept - pool_before
        self.pool.abort_pending(); self.pool.assert_synchronized()

        shape = (int(spatial.shape[1]), int(spatial.shape[2]), int(spatial.shape[3]))
        branches = {kind: self._decode(x, shape, data["mixed"], data["images"])
                    for kind, data in selections.items()}
        candidates = {
            "GLOBAL": reconstruct_structure_probability(branches["global"], branches["global"]),
            "DISC_ONLY": reconstruct_structure_probability(branches["disc"], branches["global"]),
            "CUP_ONLY": reconstruct_structure_probability(branches["global"], branches["cup"]),
            "DISC_CUP_SPLIT": reconstruct_structure_probability(branches["disc"], branches["cup"]),
        }
        return candidates, selections, {"cup_fallback": cup_fallback,
                                        "pool_size_before": pool_size_before,
                                        "pool_size_after": len(self.pool.name_list)}


def setup(gpu, order, cfg):
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    device = torch.device(f"cuda:{gpu}")
    checkpoint = p3.checkpoint(1)
    model = p3.make_model(device, checkpoint)
    anchor = p3.make_model(device, checkpoint).eval().requires_grad_(False)
    adapter = StructureWiseAdapter(model, anchor, cfg["shape_stats"], 202)
    torch.random.set_rng_state(torch.Generator(device="cpu").manual_seed(202).get_state())
    mean, std = p3.source_style_stats(p3.REPRO / "manifests" / "source_train.csv")
    shape = json.loads(Path(cfg["shape_stats"]).read_text())
    stream = development_stream(order, cfg)
    return adapter, anchor, mean, std, shape, stream


def development_stream(order, cfg):
    all_rows = p3.read_csv(p3.stream_manifest("N_cd" if order == "CD" else "N_dc"))
    by_id = {row["case_id"]: row for row in all_rows}
    first_key = "development_c_manifest" if order == "CD" else "development_d_manifest"
    second_key = "development_d_manifest" if order == "CD" else "development_c_manifest"
    first = json.loads(Path(cfg[first_key]).read_text()); second = json.loads(Path(cfg[second_key]).read_text())
    ids = [x["case_id"] for x in first["cases"]] + [x["case_id"] for x in second["cases"]]
    stream = [by_id[x] for x in ids]
    if len(stream) != 672 or len(set(ids)) != 672:
        raise RuntimeError("DEVELOPMENT_STREAM_PARITY_FAIL")
    return stream


def verify_final_reserve_firewall(cfg):
    roots = {Path(cfg["development_c_manifest"]).parent,
             Path(cfg["development_d_manifest"]).parent}
    if len(roots) != 1:
        raise RuntimeError("DEVELOPMENT_MANIFEST_ROOT_MISMATCH")
    receipt_path = roots.pop() / "final_reserve_integrity_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    required = {"FINAL_RESERVED_C": 64, "FINAL_RESERVED_D": 64,
                "FINAL_RESERVE_USED": False, "ID_MANIFEST_ONLY": True,
                "OVERLAP_WITH_DEVELOPMENT": 0}
    if any(receipt.get(key) != value for key, value in required.items()):
        raise RuntimeError("FINAL_RESERVE_FIREWALL_FAIL")
    for key, domain in (("development_c_manifest", "C"),
                        ("development_d_manifest", "D")):
        manifest = json.loads(Path(cfg[key]).read_text())
        if manifest.get("count") != 336 or manifest.get("domain") != domain or len(manifest.get("cases", [])) != 336:
            raise RuntimeError("DEVELOPMENT_MANIFEST_COUNT_FAIL")
    return {"path": str(receipt_path), "sha256": sha256(receipt_path), **receipt}


def source_anchor(source, candidate, shape_stats):
    anatomy = float(p3.anatomy_features(candidate, shape_stats).get("anatomy_score", 0.0))
    weight = 1.0 / (1.0 + math.exp(-4.0 * float(np.clip(anatomy, -30, 30))))
    return weight * candidate + (1.0 - weight) * source, anatomy, weight


def load_frozen_stage89a(cfg):
    root = Path(cfg["stage89a_artifact_root"])
    receipt = json.loads((root / "region_manifest_receipt.json").read_text())
    manifest_path = root / "region_manifest.json"
    if receipt["GT_USED"] or receipt["FINAL_RESERVE_USED"] or sha256(manifest_path) != receipt["sha256"]:
        raise RuntimeError("STAGE89A_FROZEN_MANIFEST_FAIL")
    manifest = json.loads(manifest_path.read_text())
    regions = {(x["order"], x["case_id"]): x["regions"]["components"] for x in manifest["cases"]}
    grouped = defaultdict(dict)
    with (root / "action_features.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped[(row["order"], row["case_id"])][(row["region_id"], row["action"])] = float(row["oof_HistGradientBoosting"])
    actions = {}
    for key, components in regions.items():
        choices = []
        for component in components:
            region_id = component["region_id"]
            values = [(0.5, "current"),
                      (grouped[key][(region_id, "source")], "source"),
                      (grouped[key][(region_id, "candidate")], "candidate")]
            action = max(values, key=lambda x: (x[0], {"current": 2, "source": 1, "candidate": 0}[x[1]]))[1]
            choices.append((component["rle"], action))
        actions[key] = choices
    return actions, receipt


def apply_frozen_lvc(base, source, candidate, choices):
    result = base.copy()
    for rle, action in choices:
        if action == "current":
            continue
        mask = rle_mask(rle, base.shape)
        result[mask] = (source if action == "source" else candidate)[mask]
    return result


def metrics(prediction, target):
    return p3.multiclass_metrics(prediction, target)


def aggregate(rows, prefix):
    values = {name: np.asarray([row[f"{prefix}_{name}"] for row in rows], float)
              for name in ("macro", "ring", "cup", "disc", "assd")}
    baseline = np.asarray([row["arc_macro"] for row in rows], float)
    macro = values["macro"]
    return {
        "n": len(rows), **{name: float(array.mean()) for name, array in values.items()},
        "p10": float(np.percentile(macro, 10)),
        "ntr": float(np.mean(macro < baseline - 1e-12)),
        "severe_ntr": float(np.mean(macro < baseline - 0.01)),
        "gain_vs_arc_pt": float(100.0 * np.mean(macro - baseline)),
    }


def summarize(rows, prefix):
    cd = aggregate([r for r in rows if r["order"] == "CD"], prefix)
    dc = aggregate([r for r in rows if r["order"] == "DC"], prefix)
    overall = aggregate(rows, prefix)
    return {"CD": cd, "DC": dc, "Overall": overall,
            "CD_gain_pt": cd["gain_vs_arc_pt"], "DC_gain_pt": dc["gain_vs_arc_pt"],
            "gain_vs_arc_pt": overall["gain_vs_arc_pt"]}


def reproduce_baseline(cfg):
    rows = []
    for order in ("CD", "DC"):
        stream = development_stream(order, cfg)
        with np.load(Path(cfg["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz", allow_pickle=False) as data:
            ids, hard = data["case_ids"].astype(str).tolist(), data["arc_hard"].copy()
        if ids != [x["case_id"] for x in stream]:
            raise RuntimeError("BASELINE_CASE_ALIGNMENT_FAIL")
        for item, prediction in zip(stream, hard):
            rows.append({"order": order, **metrics(prediction, p3.load_target(item))})
    result = {order: float(np.mean([r["macro"] for r in rows if r["order"] == order])) for order in ("CD", "DC")}
    result["Overall"] = .5 * (result["CD"] + result["DC"])
    expected = {"CD": cfg["baseline"]["arc_cd"], "DC": cfg["baseline"]["arc_dc"],
                "Overall": cfg["baseline"]["arc_overall"]}
    errors = {key: abs(result[key] - expected[key]) for key in result}
    payload = {"results": result, "expected": expected, "absolute_errors": errors,
               "tolerance": 1e-9, "BASELINE_REPRODUCTION": "PASS" if max(errors.values()) <= 1e-9 else "FAILED",
               "FINAL_RESERVE_USED": False}
    write_json(OUT / "baseline_reproduction.json", payload)
    if payload["BASELINE_REPRODUCTION"] != "PASS":
        raise RuntimeError("BASELINE_REPRODUCTION_FAILED")
    return payload


def code_audit(cfg):
    canonical = Path(cfg["canonical_arc_module"]); strict = Path(cfg["official_safe_commit"])
    text = f"""# Stage90 structure-wise memory code audit

- Global retrieval feature: ARC UNet `med` spatial map `[1,256,20,20]`, rearranged/flattened to `[1,102400]`; it is not GAP.
- Spatial retrieval feature map: ARC UNet `model.get_feature(x, loc='med')`, `[1,256,20,20]`.
- Existing memory entry: flattened med feature, aligned image, model probability mask, case name, QDR quality, age, exact-content digest and occurrence count.
- Added synchronized keys: L2-normalized `z_global`, soft source-prediction pooled `z_disc`, and `z_cup`.
- Original Top-K path: `TTA.forward_and_adapt -> pool.get_pool_feature -> strict_core.stage9_retrieve`.
- SABE/SFF: frozen `sictta_anatomy_v1_corrected.TTA.forward_and_adapt`; selected images are batched, target med feature is replaced by Stage9 SFF mixed feature, and the original decoder is reused.
- `p_s`: frozen source anchor after RGB source-stat alignment.
- `p_c`: candidate probability from memory-retrieved med features and the original decoder.
- Source anchor: case-scalar `sigmoid(4 * candidate_anatomy)` fusion, `p_f=w*p_c+(1-w)*p_s`.
- Memory write/update: unchanged legacy CCD + source-anatomy admission + exact dedup + QDR capacity-40 replacement.
- Structure-wise change: only Top-K similarity keys differ; selected resident spatial features still use original SFF algebra.
- Stage89A cumulative policy: frozen saved OOF action schedule and frozen saved disagreement masks; no selector fit or tuning in Stage90.
- Target GT first becomes visible after all prediction, retrieval, admission, mutation, reconstruction and source anchoring.
- Final Reserve image/GT used: **NO**.

## Provenance

- canonical module: `{canonical}`; SHA256 `{sha256(canonical)}`
- official safe commit: `{strict}`; SHA256 `{sha256(strict)}`
- source checkpoint: `{p3.checkpoint(1)}`; SHA256 `{sha256(p3.checkpoint(1))}`
"""
    (OUT / "code_audit.md").write_text(text, encoding="utf-8")


def run_streams(cfg, gpu):
    frozen_actions, stage89_receipt = load_frozen_stage89a(cfg)
    case_rows, retrieval_rows = [], []
    global_mismatch = 0
    for order in ("CD", "DC"):
        adapter, anchor, mean, std, shape_stats, stream = setup(gpu, order, cfg)
        with np.load(Path(cfg["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz", allow_pickle=False) as data:
            reference_ids = data["case_ids"].astype(str).tolist(); reference_hard = data["arc_hard"].copy()
        if reference_ids != [x["case_id"] for x in stream]:
            raise RuntimeError("REFERENCE_ALIGNMENT_FAIL")
        for index, item in enumerate(stream):
            raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
            aligned = p3.align_to_source(raw, mean, std)
            with torch.no_grad():
                source = p3.to_prob(anchor(aligned))
                candidates, selections, behavior = adapter.step(aligned, item["case_id"], source)
                finals, anatomy, weights = {}, {}, {}
                for variant, candidate in candidates.items():
                    finals[variant], anatomy[variant], weights[variant] = source_anchor(source, candidate, shape_stats)
            predictions = {variant: finals[variant][0].argmax(0).cpu().numpy().astype(np.uint8)
                           for variant in VARIANTS}
            global_mismatch += int(np.sum(predictions["GLOBAL"] != reference_hard[index]))
            target = p3.load_target(item)  # evaluation boundary
            arc = metrics(reference_hard[index], target)
            source_hard = source[0].argmax(0).cpu().numpy().astype(np.uint8)
            split_candidate_hard = candidates["DISC_CUP_SPLIT"][0].argmax(0).cpu().numpy().astype(np.uint8)
            cumulative = apply_frozen_lvc(
                predictions["DISC_CUP_SPLIT"], source_hard, split_candidate_hard,
                frozen_actions[(order, item["case_id"])])
            row = {"order": order, "stream_index": index, "case_id": item["case_id"],
                   "domain": item["case_id"].split("/", 1)[0]}
            for key, value in arc.items(): row[f"arc_{key}"] = value
            for variant, prediction in predictions.items():
                for key, value in metrics(prediction, target).items(): row[f"{variant}_{key}"] = value
            for key, value in metrics(cumulative, target).items(): row[f"CUMULATIVE_{key}"] = value
            case_rows.append(row)

            g, d, c = (selections[k]["names"] for k in ("global", "disc", "cup"))
            overlap = topk_overlap(d, c)
            retrieval_rows.append({
                "order": order, "stream_index": index, "case_id": item["case_id"],
                "pool_size": behavior["pool_size_before"], "cup_fallback": int(behavior["cup_fallback"]),
                "global_topk": json.dumps(g, separators=(",", ":")),
                "disc_topk": json.dumps(d, separators=(",", ":")),
                "cup_topk": json.dumps(c, separators=(",", ":")),
                "disc_cup_overlap": overlap["overlap"], "disc_cup_jaccard": overlap["jaccard"],
                "disc_cup_relation": overlap["relation"],
                "disc_changed_from_global": int(d != g), "cup_changed_from_global": int(c != g),
                "global_mean_cosine": selections["global"]["mean_similarity"],
                "disc_mean_cosine": selections["disc"]["mean_similarity"],
                "cup_mean_cosine": selections["cup"]["mean_similarity"],
            })
            if (index + 1) % 32 == 0:
                print(f"STAGE90_{order}={index+1}/672", flush=True)
        del adapter, anchor; torch.cuda.empty_cache()
    if global_mismatch:
        raise RuntimeError(f"GLOBAL_CANONICAL_PARITY_FAIL:{global_mismatch}")
    return case_rows, retrieval_rows, stage89_receipt


def behavior_summary(rows):
    n = max(1, len(rows))
    return {
        "cases": len(rows),
        "mean_disc_cup_topk_overlap": float(np.mean([r["disc_cup_overlap"] for r in rows])),
        "mean_jaccard": float(np.mean([r["disc_cup_jaccard"] for r in rows])),
        "exact_same_topk_rate": sum(r["disc_cup_relation"] == "exact_same" for r in rows) / n,
        "partial_overlap_rate": sum(r["disc_cup_relation"] == "partial" for r in rows) / n,
        "fully_different_rate": sum(r["disc_cup_relation"] == "fully_different" for r in rows) / n,
        "disc_only_changed_retrieval_case_rate": float(np.mean([r["disc_changed_from_global"] for r in rows])),
        "cup_only_changed_retrieval_case_rate": float(np.mean([r["cup_changed_from_global"] for r in rows])),
        "mean_global_cosine_similarity": float(np.mean([r["global_mean_cosine"] for r in rows])),
        "mean_disc_cosine_similarity": float(np.mean([r["disc_mean_cosine"] for r in rows])),
        "mean_cup_cosine_similarity": float(np.mean([r["cup_mean_cosine"] for r in rows])),
        "cup_fallback_rate": float(np.mean([r["cup_fallback"] for r in rows])),
    }


def make_report(summary):
    b, r, a = summary["baseline_reproduction"], summary["retrieval_behavior"], summary["ablations"]
    iso, cum = summary["isolated_memory_pro"], summary["cumulative_stage89a"]
    lines = ["# Stage90 Structure-Wise Memory Pro V1", "",
             "## Protocol", "",
             "C336+D336 Development only; C64/D64 Final Reserve was not read. TopK=5, capacity=40, source model, stream order, preprocessing, admission, dedup, QDR replacement, decoder and source anchor are unchanged. No DINO/SAM/LoRA/Mamba, selector training, oracle or target-GT tuning was used.", "",
             "## Baseline reproduction", "",
             f"- CD / DC / Overall: {b['results']['CD']:.15f} / {b['results']['DC']:.15f} / {b['results']['Overall']:.15f}.",
             f"- BASELINE_REPRODUCTION: **{b['BASELINE_REPRODUCTION']}**.", "",
             "## Retrieval behavior", "",
             f"- Mean Disc/Cup Top-K overlap: {r['mean_disc_cup_topk_overlap']:.6f}; mean Jaccard: {r['mean_jaccard']:.6f}.",
             f"- Exact same / partial / fully different: {r['exact_same_topk_rate']:.6f} / {r['partial_overlap_rate']:.6f} / {r['fully_different_rate']:.6f}.",
             f"- STRUCTURE_WISE_RETRIEVAL_ACTUALLY_DIFFERS: **{summary['STRUCTURE_WISE_RETRIEVAL_ACTUALLY_DIFFERS']}**.", "",
             "## Ablation", "", "| Variant | CD | DC | Overall | Gain vs ARC (pt) |", "|---|---:|---:|---:|---:|"]
    for name in VARIANTS:
        x = a[name]
        lines.append(f"| {name} | {x['CD']['macro']:.9f} | {x['DC']['macro']:.9f} | {x['Overall']['macro']:.9f} | {x['gain_vs_arc_pt']:+.4f} |")
    lines += ["", f"Best structure variant: **{summary['best_structure_variant']}**. Primary isolated policy remains the preregistered DISC_CUP_SPLIT.", "",
              "## Isolated and cumulative", "",
              f"- Memory Pro isolated: {iso['Overall']['macro']:.9f}, gain {iso['gain_vs_arc_pt']:+.4f} pt; status **{summary['MEMORY_PRO_STATUS']}**.",
              f"- CD/DC gain: {iso['CD_gain_pt']:+.4f} / {iso['DC_gain_pt']:+.4f} pt.",
              f"- Stage89A: {summary['stage89a_lvc']:.9f}; cumulative: {cum['Overall']['macro']:.9f}; delta {summary['cumulative_gain_vs_stage89a_pt']:+.4f} pt.",
              f"- COMPOSITION_VALUE: **{summary['COMPOSITION_VALUE']}**; COMPOSITION_INTERFERENCE: **{summary['COMPOSITION_INTERFERENCE']}**.", "",
              "The cumulative result freezes Stage89A's saved case-grouped OOF action scores and saved disagreement regions. Stage90 does not refit or retune the verifier; candidate actions consume the new structure-wise candidate. This is a fixed-protocol composition audit, not a newly trained deployable selector.", "",
              "## Decision", "", f"NEXT_STAGE: **{summary['NEXT_STAGE']}**.", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def print_summary(summary, runtime):
    b, r, a = summary["baseline_reproduction"], summary["retrieval_behavior"], summary["ablations"]
    iso, cum = summary["isolated_memory_pro"], summary["cumulative_stage89a"]
    print("========== ARC-TTA PRO / STAGE90 ==========")
    print("BASELINE_REPRODUCTION:", b["BASELINE_REPRODUCTION"])
    print("ARC CD:", b["results"]["CD"]); print("ARC DC:", b["results"]["DC"]); print("ARC Overall:", b["results"]["Overall"])
    print("========== RETRIEVAL BEHAVIOR ==========")
    print("Mean Disc/Cup TopK overlap:", r["mean_disc_cup_topk_overlap"]); print("Mean Jaccard:", r["mean_jaccard"]); print("Exact same TopK rate:", r["exact_same_topk_rate"])
    print("STRUCTURE_WISE_RETRIEVAL_ACTUALLY_DIFFERS:", summary["STRUCTURE_WISE_RETRIEVAL_ACTUALLY_DIFFERS"])
    print("========== ABLATION ==========")
    for name in VARIANTS: print(name.replace("_", " ").title()+":", a[name]["Overall"]["macro"])
    print("Best structure variant:", summary["best_structure_variant"])
    print("========== MEMORY PRO ISOLATED ==========")
    for key in ("CD", "DC", "Overall"): print(key+":", iso[key]["macro"])
    print("Gain vs ARC:", iso["gain_vs_arc_pt"])
    for key, label in (("ring","Ring"),("cup","Cup"),("disc","OD"),("assd","ASSD"),("p10","P10"),("ntr","NTR")): print(label+":", iso["Overall"][key])
    print("MEMORY_PRO_STATUS:", summary["MEMORY_PRO_STATUS"])
    print("========== CUMULATIVE ARC-TTA PRO ==========")
    print("Stage89A LVC:", summary["stage89a_lvc"]); print("Memory Pro + Frozen LVC:", cum["Overall"]["macro"])
    print("Gain vs ARC:", cum["gain_vs_arc_pt"]); print("Gain vs Stage89A:", summary["cumulative_gain_vs_stage89a_pt"])
    print("COMPOSITION_VALUE:", summary["COMPOSITION_VALUE"]); print("COMPOSITION_INTERFERENCE:", summary["COMPOSITION_INTERFERENCE"])
    print("========== SCIENTIFIC DECISION ==========")
    print("MEMORY_PRO_STATUS:", summary["MEMORY_PRO_STATUS"]); print("BIDIRECTIONAL_GAIN:", summary["BIDIRECTIONAL_GAIN"]); print("COMPOSITION_VALUE:", summary["COMPOSITION_VALUE"]); print("NEXT_STAGE:", summary["NEXT_STAGE"])
    print("Runtime:", runtime); print("Final Reserve used: NO")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--verify-firewall-only", action="store_true")
    args = parser.parse_args()
    started = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text())
    if cfg["final_reserve_used"] or cfg["top_k"] != 5 or cfg["memory_capacity"] != 40:
        raise RuntimeError("PROTOCOL_CONFIG_FAIL")
    firewall = verify_final_reserve_firewall(cfg)
    if args.verify_firewall_only:
        print("FINAL_RESERVE_FIREWALL=PASS " + json.dumps(firewall, sort_keys=True))
        return
    write_json(OUT / "config.json", cfg); code_audit(cfg)
    baseline = reproduce_baseline(cfg)
    rows, retrieval, stage89_receipt = run_streams(cfg, args.gpu)
    write_csv(OUT / "case_results.csv", rows); write_csv(OUT / "retrieval_behavior.csv", retrieval)
    ablations = {variant: summarize(rows, variant) for variant in VARIANTS}
    for variant, filename in (("GLOBAL", "global_results.json"), ("DISC_ONLY", "disc_only_results.json"),
                              ("CUP_ONLY", "cup_only_results.json"), ("DISC_CUP_SPLIT", "disc_cup_split_results.json")):
        write_json(OUT / filename, ablations[variant])
    isolated = ablations["DISC_CUP_SPLIT"]; cumulative = summarize(rows, "CUMULATIVE")
    write_json(OUT / "isolated_memory_pro_results.json", isolated)
    write_json(OUT / "cumulative_stage89a_results.json", cumulative)
    stream_rows = []
    for order in ("CD", "DC"):
        item = {"order": order}
        for variant in VARIANTS: item[f"{variant}_macro"] = ablations[variant][order]["macro"]
        item["CUMULATIVE_macro"] = cumulative[order]["macro"]
        stream_rows.append(item)
    write_csv(OUT / "stream_results.csv", stream_rows)
    behavior = behavior_summary(retrieval)
    differs = "YES" if behavior["exact_same_topk_rate"] < .99 else "NO"
    gain = isolated["gain_vs_arc_pt"]
    status = "STRONG_PASS" if gain >= .5 else ("CONDITIONAL_PASS" if gain >= .2 else "FAIL")
    bidirectional = "YES" if isolated["CD_gain_pt"] > 0 and isolated["DC_gain_pt"] > 0 else "NO"
    cumulative_delta = 100 * (cumulative["Overall"]["macro"] - cfg["baseline"]["stage89a_lvc"])
    composition = "YES" if cumulative_delta > 0 else "NO"
    interference = "YES" if gain >= .2 and composition == "NO" else "NO"
    if status == "STRONG_PASS" and bidirectional == "YES": next_stage = "MOVE_TO_ADMISSION_PRO"
    elif status == "CONDITIONAL_PASS": next_stage = "STAGE90B_MEMORY_PRO_REFINEMENT"
    else: next_stage = "FREEZE_MEMORY_PRO_AND_MOVE_TO_ADMISSION_PRO"
    summary = {
        "stage": cfg["stage"], "baseline_reproduction": baseline,
        "retrieval_behavior": behavior, "STRUCTURE_WISE_RETRIEVAL_ACTUALLY_DIFFERS": differs,
        "ablations": ablations, "best_structure_variant": max(VARIANTS, key=lambda x: ablations[x]["Overall"]["macro"]),
        "isolated_memory_pro": isolated, "cumulative_stage89a": cumulative,
        "stage89a_lvc": cfg["baseline"]["stage89a_lvc"],
        "cumulative_gain_vs_stage89a_pt": cumulative_delta,
        "MEMORY_PRO_STATUS": status, "BIDIRECTIONAL_GAIN": bidirectional,
        "COMPOSITION_VALUE": composition, "COMPOSITION_INTERFERENCE": interference,
        "NEXT_STAGE": next_stage, "GLOBAL_CANONICAL_PARITY": "PASS",
        "STAGE89A_FROZEN_POLICY_SHA256": stage89_receipt["sha256"],
        "GT_USED_FOR_TUNING_OR_RETRIEVAL": False, "FINAL_RESERVE_USED": False,
        "final_reserve_firewall": firewall,
        "runtime_seconds": time.time() - started,
    }
    write_json(OUT / "summary.json", summary); make_report(summary)
    print_summary(summary, summary["runtime_seconds"])


if __name__ == "__main__":
    main()
