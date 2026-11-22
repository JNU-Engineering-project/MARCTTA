#!/usr/bin/env python3
"""Formal Stage90D consequence-aware single-memory-swap experiment."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "stage90d_consequence_aware_memory_swap_v1"
CFG = REPO / "configs" / "stage90d_consequence_aware_memory_swap_v1.json"
sys.path.insert(0, str(REPO / "src"))
import stage90_structure_wise_memory_pro_v1 as s90  # noqa: E402
from stage90_structure_memory_common import reconstruct_structure_probability, soft_organ_embeddings  # noqa: E402
from stage90b_decoupled_sff_common import decoupled_sff_mix  # noqa: E402
from stage90c_gcsr_common import global_conditioned_rerank, stable_descending  # noqa: E402
from stage90d_cam_swap_common import (  # noqa: E402
    KEY_COLUMNS, assert_feature_discipline, canonical_global_pool,
    deterministic_group_folds, enumerate_single_swaps, inner_calibration_groups,
    leakage_audit, offline_action_utility, probability_is_valid,
    select_commit_threshold,
)

p3 = s90.p3
V2 = "V2_DECOUPLED_GLOBAL_SFF"
EPS = 1e-7
STRUCTURE = ndimage.generate_binary_structure(2, 1)
METRICS = ("macro", "ring", "cup", "disc", "assd")


def as_numpy(probability: torch.Tensor) -> np.ndarray:
    return probability[0].detach().float().cpu().numpy()


def safe_mean(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else 0.0


def canonical_case_group(case_id: str) -> str:
    """The manifest case_id is the canonical underlying image identity."""
    return str(case_id)


def rank_map(values: torch.Tensor) -> dict[int, int]:
    return {int(index): rank + 1 for rank, index in enumerate(stable_descending(values).cpu().tolist())}


def set_statistics(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, float)
    return {f"{prefix}_mean": float(values.mean()), f"{prefix}_min": float(values.min()),
            f"{prefix}_max": float(values.max()), f"{prefix}_std": float(values.std())}


def static_swap_features(pool, action: dict, global_similarity: torch.Tensor,
                         disc_similarity: torch.Tensor, cup_similarity: torch.Tensor,
                         base_selected: torch.Tensor) -> dict[str, float]:
    outgoing, incoming = int(action["outgoing"]), int(action["incoming"])
    global_values = global_similarity.detach().cpu().numpy()
    disc_values = disc_similarity.detach().cpu().numpy()
    cup_values = cup_similarity.detach().cpu().numpy()
    quality = pool.quality_bank.detach().cpu().numpy()
    age = pool.age_bank.detach().cpu().numpy()
    diversity = pool._incumbent_novelty().detach().cpu().numpy()
    global_ranks, disc_ranks, cup_ranks = (rank_map(global_similarity), rank_map(disc_similarity),
                                           rank_map(cup_similarity))
    occurrence = list(getattr(pool, "occurrence_counts", [1] * len(quality)))
    result = {}
    for label, index in (("incoming", incoming), ("outgoing", outgoing)):
        result.update({
            f"{label}_global_cosine": float(global_values[index]),
            f"{label}_disc_cosine": float(disc_values[index]),
            f"{label}_cup_cosine": float(cup_values[index]),
            f"{label}_quality": float(quality[index]),
            f"{label}_diversity": float(diversity[index]),
            f"{label}_age": float(age[index]),
            f"{label}_recency": float(1.0 - min(age[index] / float(pool.age_horizon), 1.0)),
            f"{label}_global_rank": float(global_ranks[index]),
            f"{label}_disc_rank": float(disc_ranks[index]),
            f"{label}_cup_rank": float(cup_ranks[index]),
            f"{label}_occurrence_count": float(occurrence[index]),
        })
    for name in ("global_cosine", "disc_cosine", "cup_cosine", "quality", "diversity",
                 "age", "recency", "global_rank", "disc_rank", "cup_rank",
                 "occurrence_count"):
        result[f"delta_{name}"] = result[f"incoming_{name}"] - result[f"outgoing_{name}"]
    before_indices = [int(x) for x in base_selected.cpu().tolist()]
    after_indices = list(action["selected"])
    before = set_statistics(global_values[before_indices], "set_before_global")
    after = set_statistics(global_values[after_indices], "set_after_global")
    result.update(before); result.update(after)
    for stat_name in ("mean", "min", "max", "std"):
        result[f"set_delta_global_{stat_name}"] = (
            result[f"set_after_global_{stat_name}"] - result[f"set_before_global_{stat_name}"])
    result["base_mean_disc_cosine"] = safe_mean(disc_values[before_indices])
    result["swap_mean_disc_cosine"] = safe_mean(disc_values[after_indices])
    result["set_delta_disc_cosine"] = result["swap_mean_disc_cosine"] - result["base_mean_disc_cosine"]
    result["base_mean_cup_cosine"] = safe_mean(cup_values[before_indices])
    result["swap_mean_cup_cosine"] = safe_mean(cup_values[after_indices])
    result["set_delta_cup_cosine"] = result["swap_mean_cup_cosine"] - result["base_mean_cup_cosine"]
    result["base_mean_quality"] = safe_mean(quality[before_indices])
    result["swap_mean_quality"] = safe_mean(quality[after_indices])
    result["set_delta_quality"] = result["swap_mean_quality"] - result["base_mean_quality"]
    result["base_mean_age"] = safe_mean(age[before_indices])
    result["swap_mean_age"] = safe_mean(age[after_indices])
    result["set_delta_age"] = result["swap_mean_age"] - result["base_mean_age"]
    return result


def binary_shape(mask: np.ndarray) -> dict[str, float]:
    mask = np.asarray(mask, bool)
    total = float(mask.size)
    labels, count = ndimage.label(mask, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel())[1:] if count else np.empty(0, dtype=int)
    area = float(mask.sum())
    lcc = float(sizes.max() / area) if area and sizes.size else 0.0
    if area:
        center = ndimage.center_of_mass(mask)
        cy, cx = float(center[0] / max(1, mask.shape[0] - 1)), float(center[1] / max(1, mask.shape[1] - 1))
    else:
        cy = cx = .5
    perimeter = float(np.logical_xor(mask, ndimage.binary_erosion(mask, STRUCTURE)).sum())
    compactness = float(4.0 * math.pi * area / max(perimeter * perimeter, 1.0))
    small_threshold = max(4, int(round(total * .001)))
    small = int(np.sum(sizes <= small_threshold)) if sizes.size else 0
    holes = np.logical_and(ndimage.binary_fill_holes(mask), ~mask)
    hole_count = int(ndimage.label(holes, structure=STRUCTURE)[1])
    return {"area": area / total, "center_y": cy, "center_x": cx,
            "lcc_ratio": lcc, "components": float(count), "perimeter": perimeter / total,
            "compactness": compactness, "small_components": float(small),
            "holes": float(hole_count)}


def anatomy_state(probability: np.ndarray) -> dict[str, float]:
    hard = np.asarray(probability).argmax(0)
    disc, cup = hard > 0, hard == 2
    ds, cs = binary_shape(disc), binary_shape(cup)
    radius = math.sqrt(max(ds["area"], EPS) / math.pi)
    center_distance = math.hypot(ds["center_y"] - cs["center_y"],
                                 ds["center_x"] - cs["center_x"])
    result = {f"disc_{key}": value for key, value in ds.items()}
    result.update({f"cup_{key}": value for key, value in cs.items()})
    result.update({"cup_disc_ratio": cs["area"] / max(ds["area"], EPS),
                   "cup_to_disc_center_distance": center_distance / max(radius, EPS),
                   "component_count": ds["components"] + cs["components"],
                   "boundary_length": ds["perimeter"] + cs["perimeter"]})
    return result


def probability_state(probability: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probability, float), EPS, 1.0)
    ordered = np.sort(p, axis=0)
    return {"mean_entropy": float((-p * np.log(p)).sum(0).mean()),
            "mean_confidence": float(p.max(0).mean()),
            "mean_margin": float((ordered[-1] - ordered[-2]).mean()),
            "ring_confidence": float(p[1].mean()), "cup_confidence": float(p[2].mean()),
            "disc_confidence": float((p[1] + p[2]).mean())}


def js_mean(left: np.ndarray, right: np.ndarray) -> float:
    p, q = np.clip(left, EPS, 1.0), np.clip(right, EPS, 1.0)
    m = .5 * (p + q)
    return float(.5 * ((p * (np.log(p) - np.log(m))).sum(0) +
                         (q * (np.log(q) - np.log(m))).sum(0)).mean())


def source_consistency(probability: np.ndarray, source: np.ndarray) -> dict[str, float]:
    return {"js_to_source": js_mean(probability, source),
            "argmax_disagreement_source": float(np.mean(probability.argmax(0) != source.argmax(0))),
            "probability_l1_source": float(np.abs(probability - source).mean())}


def consequence_features(base: np.ndarray, swap: np.ndarray, source: np.ndarray,
                         base_candidate: np.ndarray, swap_candidate: np.ndarray,
                         base_anatomy_score: float, swap_anatomy_score: float,
                         base_anchor_weight: float, swap_anchor_weight: float,
                         base_mean_similarity: float, swap_mean_similarity: float) -> dict[str, float]:
    before_shape, after_shape = anatomy_state(base), anatomy_state(swap)
    before_prob, after_prob = probability_state(base), probability_state(swap)
    before_source, after_source = source_consistency(base, source), source_consistency(swap, source)
    result = {}
    anatomy_names = ("disc_area", "cup_area", "cup_disc_ratio", "disc_lcc_ratio",
                     "cup_lcc_ratio", "component_count", "cup_to_disc_center_distance",
                     "disc_perimeter", "cup_perimeter", "disc_compactness", "cup_compactness",
                     "boundary_length", "disc_small_components", "cup_small_components",
                     "disc_holes", "cup_holes")
    for name in anatomy_names:
        result[f"delta_{name}"] = after_shape[name] - before_shape[name]
    result["disc_center_change"] = math.hypot(after_shape["disc_center_y"] - before_shape["disc_center_y"],
                                               after_shape["disc_center_x"] - before_shape["disc_center_x"])
    result["cup_center_change"] = math.hypot(after_shape["cup_center_y"] - before_shape["cup_center_y"],
                                              after_shape["cup_center_x"] - before_shape["cup_center_x"])
    for name in before_prob:
        result[f"delta_{name}"] = after_prob[name] - before_prob[name]
    for name in before_source:
        result[f"before_{name}"] = before_source[name]
        result[f"after_{name}"] = after_source[name]
        result[f"delta_{name}"] = after_source[name] - before_source[name]
    base_hard, swap_hard = base.argmax(0), swap.argmax(0)
    changed = base_hard != swap_hard
    result.update({
        "base_swap_mean_js": js_mean(base, swap),
        "base_swap_mean_absolute_probability_change": float(np.abs(base - swap).mean()),
        "changed_pixel_ratio": float(changed.mean()),
        "ring_changed_pixel_ratio": float(np.mean(changed & ((base_hard == 1) | (swap_hard == 1)))),
        "cup_changed_pixel_ratio": float(np.mean(changed & ((base_hard == 2) | (swap_hard == 2)))),
        "disc_changed_pixel_ratio": float(np.mean(changed & ((base_hard > 0) | (swap_hard > 0)))),
        "before_anatomy_score": float(base_anatomy_score),
        "after_anatomy_score": float(swap_anatomy_score),
        "delta_anatomy_score": float(swap_anatomy_score - base_anatomy_score),
        "before_source_anchor_weight": float(base_anchor_weight),
        "after_source_anchor_weight": float(swap_anchor_weight),
        "delta_source_anchor_weight": float(swap_anchor_weight - base_anchor_weight),
        "before_memory_mean_similarity": float(base_mean_similarity),
        "after_memory_mean_similarity": float(swap_mean_similarity),
        "delta_memory_mean_similarity": float(swap_mean_similarity - base_mean_similarity),
        "before_candidate_source_disagreement": float(np.mean(base_candidate.argmax(0) != source.argmax(0))),
        "after_candidate_source_disagreement": float(np.mean(swap_candidate.argmax(0) != source.argmax(0))),
    })
    result["delta_candidate_source_disagreement"] = (result["after_candidate_source_disagreement"] -
                                                        result["before_candidate_source_disagreement"])
    if not all(np.isfinite(value) for value in result.values()):
        raise RuntimeError("nonfinite consequence feature")
    return result


class CAMSwapAdapter(s90.StructureWiseAdapter):
    """Frozen ARC stream state with counterfactual single-swap decodes."""

    @staticmethod
    def _choice(flat, pool, selected, global_similarity):
        if selected is None or selected.numel() == 0:
            empty = torch.empty(0, device=flat.device)
            return {"selected": None, "similarities": empty, "mixed": flat,
                    "images": None, "mean_similarity": 0.0}
        similarities = global_similarity[selected]
        mixed, alpha, _weights = s90.sff_mix_from_selection(
            flat, pool.feature_bank, selected, similarities)
        return {"selected": selected.clone(), "similarities": similarities.clone(),
                "mixed": mixed.clone(), "images": pool.image_bank[selected].clone(),
                "mean_similarity": alpha}

    def _decode_choice(self, x, shape, choice):
        if choice["images"] is None:
            return p3.to_prob(self.model_anchor(x))
        # The original path encoded x plus selected memory images for every
        # counterfactual, then overwrote the latent features and consumed only
        # sample 0. Cache an x-repeated encoder batch once per query instead:
        # the batch shape and sample-0 computation stay the same, while the
        # discarded memory-image encodings are neither needed nor repeated.
        batch_size = int(choice["images"].shape[0]) + 1
        if (getattr(self, "_decode_template", None) is None or
                getattr(self, "_decode_template_batch_size", None) != batch_size):
            repeated_x = x.expand(batch_size, *x.shape[1:]).contiguous()
            self._decode_template = self.model.get_feature(repeated_x, loc="med")
            self._decode_template_batch_size = batch_size
        feature = self._decode_template.clone()
        mixed = choice["mixed"].reshape(1, shape[0], shape[1], shape[2])
        feature[:1] = mixed
        return self.model.get_output(feature, loc="med")[:1].softmax(1)

    @torch.no_grad()
    def step_gt_free(self, x, case_id, source_probability, shape_stats):
        self._decode_template = None
        self._decode_template_batch_size = None
        self.case_index += 1
        self.pool.begin_case()
        before_counters = (self.ccd_pass, self.anatomy_pass, self.pool_accept)
        spatial = self.model.get_feature(x, loc="med")
        flat = self._flatten(spatial)
        _zg, zd, zc, cup_fallback = soft_organ_embeddings(spatial, source_probability)
        pool_size_before = len(self.pool.name_list)
        empty = torch.empty(0, device=flat.device)
        if pool_size_before:
            global_similarity = F.cosine_similarity(flat, self.pool.feature_bank, dim=1)
            disc_similarity = F.cosine_similarity(zd, self.pool.z_disc_bank, dim=1)
            cup_similarity = F.cosine_similarity(zc, self.pool.z_cup_bank, dim=1)
            canonical, shortlist = canonical_global_pool(global_similarity, 10, 5)
            base_choice = self._choice(flat, self.pool, canonical, global_similarity)
            disc_result = global_conditioned_rerank(flat, self.pool.feature_bank, zd,
                                                     self.pool.z_disc_bank, 10, 5)
            disc_mixed, disc_alpha, _weights, checked = decoupled_sff_mix(
                flat, self.pool.feature_bank, disc_result["selected"],
                disc_result["selected_organ"], V2)
            # The same FP32 cosine is evaluated twice by the frozen Stage90D
            # implementation. A former-reserve FULL400 case exposes a harmless
            # last-bit CUDA reduction difference slightly above 1e-7. The tensor
            # actually used by V2 SFF remains ``checked`` exactly as before; this
            # guard change affects no action, feature, score, or state transition.
            if not torch.allclose(checked, disc_result["selected_global"], atol=1e-6, rtol=1e-6):
                delta=float(torch.max(torch.abs(checked-disc_result["selected_global"])).item())
                raise RuntimeError(f"STAGE90C_GLOBAL_SFF_MISMATCH:max_abs={delta:.9g}")
            disc_choice = {"selected": disc_result["selected"].clone(),
                           "similarities": checked.clone(), "mixed": disc_mixed.clone(),
                           "images": self.pool.image_bank[disc_result["selected"]].clone(),
                           "mean_similarity": disc_alpha}
            cup_result = global_conditioned_rerank(flat, self.pool.feature_bank, zc,
                                                    self.pool.z_cup_bank, 10, 5)
            swap_definitions = enumerate_single_swaps(canonical, shortlist) if canonical.numel() == 5 else []
            action_payloads = []
            for number, action in enumerate(swap_definitions):
                selected = torch.tensor(action["selected"], device=flat.device, dtype=torch.long)
                action_payloads.append({"number": number, "definition": action,
                                        "choice": self._choice(flat, self.pool, selected, global_similarity),
                                        "static": static_swap_features(
                                            self.pool, action, global_similarity, disc_similarity,
                                            cup_similarity, canonical)})
        else:
            global_similarity = disc_similarity = cup_similarity = empty
            canonical = shortlist = torch.empty(0, device=flat.device, dtype=torch.long)
            base_choice = disc_choice = {"selected": None, "similarities": empty,
                                         "mixed": flat, "images": None, "mean_similarity": 0.0}
            disc_result = cup_result = {"selected_global": empty, "selected_organ": empty}
            action_payloads = []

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
        self.strict_last["ccd_admitted"] = self.ccd_pass - before_counters[0]
        self.strict_last["source_anatomy_admitted"] = self.anatomy_pass - before_counters[1]
        self.strict_last["memory_admitted_counter"] = self.pool_accept - before_counters[2]
        self.pool.abort_pending(); self.pool.assert_synchronized()

        shape = tuple(int(value) for value in spatial.shape[1:])
        base_branch = self._decode_choice(x, shape, base_choice)
        disc_branch = self._decode_choice(x, shape, disc_choice)
        base_candidate = reconstruct_structure_probability(base_branch, base_branch)
        stage90c_candidate = reconstruct_structure_probability(disc_branch, base_branch)
        base_final, base_anatomy, base_weight = s90.source_anchor(
            source_probability, base_candidate, shape_stats)
        stage90c_final = s90.source_anchor(source_probability, stage90c_candidate, shape_stats)[0]
        if not probability_is_valid(as_numpy(base_final)) or not probability_is_valid(as_numpy(stage90c_final)):
            raise RuntimeError("invalid base probability")
        base_np, base_candidate_np, source_np = (as_numpy(base_final), as_numpy(base_candidate),
                                                  as_numpy(source_probability))
        actions = []
        for payload in action_payloads:
            branch = self._decode_choice(x, shape, payload["choice"])
            candidate = reconstruct_structure_probability(branch, branch)
            final, anatomy, weight = s90.source_anchor(source_probability, candidate, shape_stats)
            final_np, candidate_np = as_numpy(final), as_numpy(candidate)
            if not probability_is_valid(final_np):
                raise RuntimeError("invalid swap probability")
            consequence = consequence_features(
                base_np, final_np, source_np, base_candidate_np, candidate_np,
                base_anatomy, anatomy, base_weight, weight,
                base_choice["mean_similarity"], payload["choice"]["mean_similarity"])
            actions.append({**payload, "consequence": consequence,
                            # Stage92A instrumentation only: expose the already-computed
                            # tensors for fold-matched LVC composition. No scoring,
                            # feature, action, or state-transition logic is changed.
                            "probability": final_np,
                            "candidate_probability": candidate_np,
                            "hard": final_np.argmax(0).astype(np.uint8),
                            "candidate_hard": candidate_np.argmax(0).astype(np.uint8)})
        return {
            # Stage92A instrumentation; these are existing intermediates.
            "base_probability": base_np,
            "base_candidate_probability": base_candidate_np,
            "source_probability": source_np,
            "base_hard": base_np.argmax(0).astype(np.uint8),
            "base_candidate_hard": base_candidate_np.argmax(0).astype(np.uint8),
            "stage90c_hard": as_numpy(stage90c_final).argmax(0).astype(np.uint8),
            "actions": actions, "source_hard": source_np.argmax(0).astype(np.uint8),
            "pool_size_before": pool_size_before, "pool_size_after": len(self.pool.name_list),
            "cup_fallback": cup_fallback,
            "pareto": {
                "global_mean_global": safe_mean(base_choice["similarities"].cpu().numpy()),
                "global_mean_disc": safe_mean(disc_similarity[canonical].cpu().numpy()) if canonical.numel() else 0.0,
                "global_mean_cup": safe_mean(cup_similarity[canonical].cpu().numpy()) if canonical.numel() else 0.0,
                "disc_hier_mean_global": safe_mean(disc_result["selected_global"].cpu().numpy()),
                "disc_hier_mean_organ": safe_mean(disc_result["selected_organ"].cpu().numpy()),
                "cup_hier_mean_global": safe_mean(cup_result["selected_global"].cpu().numpy()),
                "cup_hier_mean_organ": safe_mean(cup_result["selected_organ"].cpu().numpy()),
            },
        }


def setup(gpu: int, order: str, cfg: dict):
    import random
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    device = torch.device(f"cuda:{gpu}")
    checkpoint = p3.checkpoint(1)
    model = p3.make_model(device, checkpoint)
    anchor = p3.make_model(device, checkpoint).eval().requires_grad_(False)
    adapter = CAMSwapAdapter(model, anchor, cfg["shape_stats"], 202)
    torch.random.set_rng_state(torch.Generator(device="cpu").manual_seed(202).get_state())
    mean, std = p3.source_style_stats(p3.REPRO / "manifests" / "source_train.csv")
    shape_stats = json.loads(Path(cfg["shape_stats"]).read_text())
    return adapter, anchor, mean, std, shape_stats, s90.development_stream(order, cfg)


def run_streams(cfg: dict, gpu: int):
    case_rows, manifest_rows, static_rows, consequence_rows, utility_rows, pareto_rows = ([] for _ in range(6))
    global_mismatch = 0
    for order in ("CD", "DC"):
        adapter, anchor, mean, std, shape_stats, stream = setup(gpu, order, cfg)
        with np.load(Path(cfg["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz",
                     allow_pickle=False) as reference:
            reference_ids = reference["case_ids"].astype(str).tolist()
            reference_hard = reference["arc_hard"].copy()
        if reference_ids != [item["case_id"] for item in stream]:
            raise RuntimeError("REFERENCE_ALIGNMENT_FAIL")
        for index, item in enumerate(stream):
            occurrence_id = f"{order}:{index:03d}"
            case_id = item["case_id"]
            case_group = canonical_case_group(case_id)
            raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
            aligned = p3.align_to_source(raw, mean, std)
            with torch.no_grad():
                source = p3.to_prob(anchor(aligned))
                result = adapter.step_gt_free(aligned, case_id, source, shape_stats)
            global_mismatch += int(np.sum(result["base_hard"] != reference_hard[index]))
            # All candidate construction, decoding and GT-free feature extraction is complete here.
            target = p3.load_target(item)
            arc_metrics = s90.metrics(reference_hard[index], target)
            base_metrics = s90.metrics(result["base_hard"], target)
            stage90c_metrics = s90.metrics(result["stage90c_hard"], target)
            case_row = {"occurrence_id": occurrence_id, "order": order,
                        "stream_index": index, "case_id": case_id, "case_group": case_group,
                        "pool_size_before": result["pool_size_before"],
                        "pool_size_after": result["pool_size_after"],
                        "swap_action_count": len(result["actions"]),
                        "cup_fallback": int(result["cup_fallback"])}
            for name, values in (("arc", arc_metrics), ("base", base_metrics),
                                 ("stage90c", stage90c_metrics)):
                for metric, value in values.items():
                    case_row[f"{name}_{metric}"] = value
            case_rows.append(case_row)
            pareto_rows.append({"occurrence_id": occurrence_id, "order": order,
                                "case_id": case_id, **result["pareto"]})
            for payload in result["actions"]:
                definition = payload["definition"]
                action_id = (f"{occurrence_id}:g{definition['outgoing_rank']}"
                             f"-to-g{definition['incoming_rank']}")
                keys = {"action_id": action_id, "occurrence_id": occurrence_id,
                        "order": order, "stream_index": index, "case_id": case_id,
                        "case_group": case_group}
                manifest_rows.append({**keys,
                    "outgoing_memory_index": definition["outgoing"],
                    "incoming_memory_index": definition["incoming"],
                    "outgoing_global_rank": definition["outgoing_rank"],
                    "incoming_global_rank": definition["incoming_rank"],
                    "selected_memory_indices": "|".join(map(str, definition["selected"])),
                    "topk_size": len(definition["selected"]),
                    "candidate_pool_size": min(10, result["pool_size_before"])})
                static_rows.append({**keys, **payload["static"]})
                consequence_rows.append({**keys, **payload["consequence"]})
                action_metrics = s90.metrics(payload["hard"], target)
                utility = offline_action_utility(action_metrics["macro"], base_metrics["macro"])
                label = ("BENEFICIAL" if utility > cfg["utility_epsilon"] else
                         "HARMFUL" if utility < -cfg["utility_epsilon"] else "NEUTRAL")
                utility_row = {**keys, "offline_utility": utility, "utility_label": label,
                               "base_macro": base_metrics["macro"]}
                for metric, value in action_metrics.items():
                    utility_row[f"swap_{metric}"] = value
                utility_rows.append(utility_row)
            if (index + 1) % 8 == 0:
                print(f"STAGE90D_{order}={index+1}/672", flush=True)
        del adapter, anchor
        torch.cuda.empty_cache()
    if global_mismatch:
        raise RuntimeError(f"GLOBAL_CANONICAL_PARITY_FAIL:{global_mismatch}")
    return case_rows, manifest_rows, static_rows, consequence_rows, utility_rows, pareto_rows


def stage90c_reproduction(cfg: dict, case_rows: list[dict], pareto_rows: list[dict]) -> dict:
    arc = safe_mean([row["arc_macro"] for row in case_rows])
    disc_hier = safe_mean([row["stage90c_macro"] for row in case_rows])
    global_g = safe_mean([row["global_mean_global"] for row in pareto_rows])
    values = {
        "ARC": arc, "DISC_HIER": disc_hier,
        "DISC_GLOBAL_RETENTION": safe_mean([row["disc_hier_mean_global"] for row in pareto_rows]) / global_g,
        "DISC_ORGAN_GAIN": (safe_mean([row["disc_hier_mean_organ"] for row in pareto_rows]) -
                            safe_mean([row["global_mean_disc"] for row in pareto_rows])),
        "CUP_GLOBAL_RETENTION": safe_mean([row["cup_hier_mean_global"] for row in pareto_rows]) / global_g,
        "CUP_ORGAN_GAIN": (safe_mean([row["cup_hier_mean_organ"] for row in pareto_rows]) -
                           safe_mean([row["global_mean_cup"] for row in pareto_rows])),
    }
    errors = {name: abs(values[name] - cfg["stage90c_expected"][name]) for name in values}
    tolerance = {"ARC": 1e-9, "DISC_HIER": 1e-9, "DISC_GLOBAL_RETENTION": 1e-8,
                 "DISC_ORGAN_GAIN": 1e-8, "CUP_GLOBAL_RETENTION": 1e-8,
                 "CUP_ORGAN_GAIN": 1e-8}
    passed = all(errors[name] <= tolerance[name] for name in values)
    return {"actual": values, "expected": cfg["stage90c_expected"],
            "absolute_errors": errors, "tolerance": tolerance,
            "STAGE90C_REPRODUCTION": "PASS" if passed else "FAILED",
            "FINAL_RESERVE_USED": False}


def feature_columns(rows: list[dict]) -> list[str]:
    excluded = set(KEY_COLUMNS)
    columns = sorted(key for key in rows[0] if key not in excluded)
    assert_feature_discipline(columns)
    return columns


def predictor_diagnostics(y: np.ndarray, prediction: np.ndarray, action_rows: list[dict],
                          epsilon: float) -> dict:
    beneficial = y > epsilon
    auroc = float(roc_auc_score(beneficial, prediction)) if len(np.unique(beneficial)) == 2 else None
    auprc = float(average_precision_score(beneficial, prediction)) if beneficial.any() else None
    spearman = stats.spearmanr(prediction, y).statistic
    grouped = defaultdict(list)
    for row, score, utility in zip(action_rows, prediction, y):
        grouped[row["occurrence_id"]].append((float(score), str(row["action_id"]), float(utility)))
    top = [max(values, key=lambda x: (x[0], x[1]))[2] for values in grouped.values()]
    return {"AUROC": auroc, "AUPRC": auprc,
            "Spearman": None if not np.isfinite(spearman) else float(spearman),
            "MAE": float(mean_absolute_error(y, prediction)),
            "top_action_beneficial_precision": float(np.mean(np.asarray(top) > epsilon)),
            "actions": len(y), "query_cases_with_actions": len(grouped),
            "beneficial_prevalence": float(beneficial.mean())}


def feature_group(name: str) -> str:
    lower = name.lower()
    if any(token in lower for token in ("perimeter", "compactness", "boundary", "small_component", "holes")):
        return "BOUNDARY_SHAPE"
    if any(token in lower for token in ("entropy", "confidence", "margin")):
        return "CONFIDENCE_CONSEQUENCE"
    if "source" in lower or "anchor" in lower:
        return "SOURCE_CONSISTENCY"
    if any(token in lower for token in ("base_swap", "changed_pixel")):
        return "PREDICTION_CHANGE"
    if any(token in lower for token in ("area", "center", "lcc", "component", "anatomy", "cup_disc")):
        return "ANATOMY_CONSEQUENCE"
    if any(token in lower for token in ("quality", "diversity", "age", "recency", "occurrence")):
        return "MEMORY_METADATA"
    return "STATIC_SIMILARITY"


def fit_oof_predictor(cfg: dict, action_rows: list[dict], columns: list[str],
                      fold_map: dict[str, int], method_name: str):
    X = np.asarray([[float(row[name]) for name in columns] for row in action_rows], dtype=np.float64)
    y = np.asarray([float(row["true_utility"]) for row in action_rows], dtype=np.float64)
    folds = np.asarray([fold_map[row["case_group"]] for row in action_rows], dtype=int)
    primary = np.full(len(action_rows), np.nan); ridge_prediction = np.full(len(action_rows), np.nan)
    logistic_prediction = np.full(len(action_rows), np.nan)
    threshold_rows, importance_rows = [], []
    thresholds = cfg["threshold_grid"]
    for fold in range(cfg["outer_folds"]):
        outer_test = folds == fold
        outer_train_groups = {row["case_group"] for row, test in zip(action_rows, outer_test) if not test}
        inner_groups, calibration_groups = inner_calibration_groups(
            outer_train_groups, fold, cfg["calibration_fraction"], cfg["seed"])
        inner = np.asarray([row["case_group"] in inner_groups for row in action_rows])
        calibration = np.asarray([row["case_group"] in calibration_groups for row in action_rows])
        if np.any(inner & outer_test) or np.any(calibration & outer_test):
            raise RuntimeError("OUTER_TEST_TRAINING_LEAKAGE")
        params = dict(cfg["hgb_parameters"])
        hgb = HistGradientBoostingRegressor(random_state=cfg["seed"] + fold, **params)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        logistic = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=cfg["seed"] + fold))
        hgb.fit(X[inner], y[inner]); ridge.fit(X[inner], y[inner])
        logistic.fit(X[inner], y[inner] > cfg["utility_epsilon"])
        primary[outer_test] = hgb.predict(X[outer_test])
        ridge_prediction[outer_test] = ridge.predict(X[outer_test])
        logistic_prediction[outer_test] = logistic.predict_proba(X[outer_test])[:, 1]
        calibration_prediction = hgb.predict(X[calibration])
        calibration_rows = []
        for row, score, utility in zip(np.asarray(action_rows, dtype=object)[calibration],
                                       calibration_prediction, y[calibration]):
            calibration_rows.append({"occurrence_id": row["occurrence_id"],
                                     "action_id": row["action_id"],
                                     "prediction": float(score), "true_utility": float(utility)})
        threshold = select_commit_threshold(calibration_rows, thresholds, cfg["utility_epsilon"])
        threshold_rows.append({"method": method_name, "outer_fold": fold,
                               "selected_tau": threshold["selected_tau"],
                               "inner_train_groups": len(inner_groups),
                               "calibration_groups": len(calibration_groups),
                               "outer_test_groups": len({row["case_group"] for row, flag in zip(action_rows, outer_test) if flag}),
                               "outer_test_used": False, "selection": threshold})
        if method_name == "CONSEQUENCE_AWARE":
            calibration_indices = np.flatnonzero(calibration)
            rng = np.random.default_rng(cfg["seed"] + fold)
            if calibration_indices.size > 5000:
                calibration_indices = np.sort(rng.choice(calibration_indices, 5000, replace=False))
            importance = permutation_importance(
                hgb, X[calibration_indices], y[calibration_indices],
                scoring="neg_mean_absolute_error", n_repeats=3,
                random_state=cfg["seed"] + fold, n_jobs=1)
            for name, mean_value, std_value in zip(columns, importance.importances_mean,
                                                    importance.importances_std):
                importance_rows.append({"fold": fold, "feature": name,
                                        "feature_group": feature_group(name),
                                        "importance": float(mean_value),
                                        "importance_std": float(std_value)})
    if not (np.isfinite(primary).all() and np.isfinite(ridge_prediction).all() and
            np.isfinite(logistic_prediction).all()):
        raise RuntimeError("INCOMPLETE_OOF_PREDICTION")
    primary_metrics = predictor_diagnostics(y, primary, action_rows, cfg["utility_epsilon"])
    ridge_metrics = predictor_diagnostics(y, ridge_prediction, action_rows, cfg["utility_epsilon"])
    beneficial = y > cfg["utility_epsilon"]
    logistic_metrics = {
        "AUROC": float(roc_auc_score(beneficial, logistic_prediction)),
        "AUPRC": float(average_precision_score(beneficial, logistic_prediction)),
        "MAE_to_beneficial_label": float(mean_absolute_error(beneficial, logistic_prediction)),
    }
    return {"primary": primary, "ridge": ridge_prediction, "logistic": logistic_prediction,
            "primary_metrics": primary_metrics, "ridge_metrics": ridge_metrics,
            "logistic_metrics": logistic_metrics,
            "threshold_rows": threshold_rows, "importance_rows": importance_rows}


def apply_oof_policy(cfg: dict, case_rows: list[dict], action_rows: list[dict],
                     predictions: np.ndarray, threshold_rows: list[dict], prefix: str):
    grouped = defaultdict(list)
    for row, prediction in zip(action_rows, predictions):
        grouped[row["occurrence_id"]].append((row, float(prediction)))
    tau_by_fold = {int(row["outer_fold"]): float(row["selected_tau"])
                   for row in threshold_rows}
    audit_rows = []
    for case in case_rows:
        actions = grouped.get(case["occurrence_id"], [])
        fold, tau = int(case["outer_fold"]), tau_by_fold[int(case["outer_fold"])]
        best = max(actions, key=lambda x: (x[1], str(x[0]["action_id"]))) if actions else None
        committed = bool(best is not None and best[1] > tau)
        if committed:
            selected, predicted = best
            utility = float(selected["true_utility"])
            for metric in METRICS:
                case[f"{prefix}_{metric}"] = float(selected[f"swap_{metric}"])
            action_id = selected["action_id"]
            label = selected["utility_label"]
        else:
            selected, predicted, utility = None, (best[1] if best else 0.0), 0.0
            for metric in METRICS:
                case[f"{prefix}_{metric}"] = float(case[f"base_{metric}"])
            action_id, label = "KEEP", "NEUTRAL"
        case[f"{prefix}_action"] = action_id
        case[f"{prefix}_committed"] = int(committed)
        case[f"{prefix}_predicted_utility"] = float(predicted)
        case[f"{prefix}_true_utility"] = utility
        audit = {"method": prefix, "occurrence_id": case["occurrence_id"],
                 "order": case["order"], "case_id": case["case_id"],
                 "case_group": case["case_group"], "outer_fold": fold, "tau": tau,
                 "selected_action": action_id, "committed": int(committed),
                 "predicted_utility": float(predicted), "true_utility": utility,
                 "utility_label": label}
        if selected is not None:
            for name in ("outgoing_global_rank", "incoming_global_rank", "delta_global_cosine",
                         "delta_disc_cosine", "delta_cup_cosine", "delta_quality", "delta_age",
                         "set_delta_global_mean", "set_delta_disc_cosine", "set_delta_cup_cosine",
                         "set_delta_quality", "set_delta_age"):
                audit[name] = selected.get(name)
        audit_rows.append(audit)
    return audit_rows


def apply_one_swap_oracle(cfg: dict, case_rows: list[dict], action_rows: list[dict]):
    grouped = defaultdict(list)
    for row in action_rows:
        grouped[row["occurrence_id"]].append(row)
    selected_rows = []
    for case in case_rows:
        actions = grouped.get(case["occurrence_id"], [])
        best = max(actions, key=lambda row: (float(row["true_utility"]), str(row["action_id"]))) if actions else None
        commit = bool(best is not None and float(best["true_utility"]) > cfg["utility_epsilon"])
        for metric in METRICS:
            case[f"ONE_SWAP_ORACLE_{metric}"] = (float(best[f"swap_{metric}"])
                                                   if commit else float(case[f"base_{metric}"]))
        case["ONE_SWAP_ORACLE_action"] = best["action_id"] if commit else "KEEP"
        case["ONE_SWAP_ORACLE_true_utility"] = float(best["true_utility"]) if commit else 0.0
        selected_rows.append({"occurrence_id": case["occurrence_id"],
                              "best_generated_action": best["action_id"] if best else None,
                              "committed_action": best["action_id"] if commit else "KEEP",
                              "best_true_utility": float(best["true_utility"]) if best else 0.0,
                              "committed_utility": float(best["true_utility"]) if commit else 0.0,
                              "generated_actions_only": True})
    return selected_rows


def summarize_method(case_rows: list[dict], prefix: str) -> dict:
    return s90.summarize(case_rows, prefix)


def safety_audit(cfg: dict, audit_rows: list[dict]) -> dict:
    committed = [row for row in audit_rows if row["committed"]]
    utilities = np.asarray([row["true_utility"] for row in committed], float)
    eps = cfg["utility_epsilon"]
    beneficial = int(np.sum(utilities > eps)); harmful = int(np.sum(utilities < -eps))
    neutral = int(len(utilities) - beneficial - harmful)
    return {"executed_swaps": len(committed), "beneficial_swaps": beneficial,
            "harmful_swaps": harmful, "neutral_swaps": neutral,
            "swap_coverage": len(committed) / max(1, len(audit_rows)),
            "beneficial_swap_rate": beneficial / max(1, len(committed)),
            "harmful_swap_rate": harmful / max(1, len(committed)),
            "neutral_swap_rate": neutral / max(1, len(committed)),
            "recovery_cases": beneficial, "new_harm_cases": harmful,
            "recovery_harm_ratio": (beneficial / harmful) if harmful else (None if beneficial == 0 else "INF"),
            "mean_true_utility_committed": float(utilities.mean()) if utilities.size else 0.0,
            "p10_true_utility_committed": float(np.percentile(utilities, 10)) if utilities.size else 0.0,
            "p90_true_utility_committed": float(np.percentile(utilities, 90)) if utilities.size else 0.0}


def swap_behavior(audit_rows: list[dict]) -> dict:
    committed = [row for row in audit_rows if row["committed"]]
    out_counts = Counter(int(row["outgoing_global_rank"]) for row in committed)
    in_counts = Counter(int(row["incoming_global_rank"]) for row in committed)
    def average(name):
        values = [float(row[name]) for row in committed if row.get(name) is not None]
        return safe_mean(values)
    return {"outgoing_global_rank_counts": {str(rank): out_counts.get(rank, 0) for rank in range(1, 6)},
            "incoming_global_rank_counts": {str(rank): in_counts.get(rank, 0) for rank in range(6, 11)},
            "mean_global_similarity_change": average("delta_global_cosine"),
            "mean_disc_similarity_change": average("delta_disc_cosine"),
            "mean_cup_similarity_change": average("delta_cup_cosine"),
            "mean_memory_quality_change": average("delta_quality"),
            "mean_age_change": average("delta_age")}


def hard_tail_audit(cfg: dict, case_rows: list[dict], audit_rows: list[dict], prefix: str):
    audit = {row["occurrence_id"]: row for row in audit_rows}
    ordered = sorted(case_rows, key=lambda row: (float(row["arc_macro"]), row["occurrence_id"]))
    n = len(ordered)
    boundaries = (("Bottom10", 0, .10), ("10-25", .10, .25), ("25-50", .25, .50),
                  ("50-75", .50, .75), ("Top25", .75, 1.0))
    rows = []
    for name, lower, upper in boundaries:
        subset = ordered[int(round(lower*n)):int(round(upper*n))]
        committed = [audit[row["occurrence_id"]] for row in subset if audit[row["occurrence_id"]]["committed"]]
        harmful = sum(row["true_utility"] < -cfg["utility_epsilon"] for row in committed)
        rows.append({"tail": name, "n": len(subset),
                     "swap_coverage": len(committed) / max(1, len(subset)),
                     "gain_pt": 100.0 * safe_mean([row[f"{prefix}_macro"] - row["arc_macro"] for row in subset]),
                     "harmful_swap_rate": harmful / max(1, len(committed)),
                     "arc_macro": safe_mean([row["arc_macro"] for row in subset]),
                     "method_macro": safe_mean([row[f"{prefix}_macro"] for row in subset])})
    return rows


def aggregate_importance(rows: list[dict]):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["feature"]].append(float(row["importance"]))
    result = [{"feature": name, "feature_group": feature_group(name),
               "importance_mean": safe_mean(values), "importance_std_across_folds": float(np.std(values)),
               "folds": len(values)} for name, values in grouped.items()]
    result.sort(key=lambda row: (-row["importance_mean"], row["feature"]))
    for rank, row in enumerate(result, 1):
        row["rank"] = rank
    group_values = defaultdict(float)
    for row in result:
        group_values[row["feature_group"]] += max(0.0, row["importance_mean"])
    groups = sorted(({"feature_group": name, "positive_importance_sum": value}
                     for name, value in group_values.items()),
                    key=lambda row: (-row["positive_importance_sum"], row["feature_group"]))
    return result, groups


def swap_space_summary(cfg: dict, case_rows: list[dict], action_rows: list[dict]) -> dict:
    labels = Counter(row["utility_label"] for row in action_rows)
    total = len(action_rows)
    per_case = [row["swap_action_count"] for row in case_rows]
    return {"total_query_cases": len(case_rows), "total_swap_actions": total,
            "mean_swaps_per_case": safe_mean(per_case), "maximum_swaps_per_case": max(per_case),
            "beneficial_swap_rate": labels["BENEFICIAL"] / max(1, total),
            "harmful_swap_rate": labels["HARMFUL"] / max(1, total),
            "neutral_swap_rate": labels["NEUTRAL"] / max(1, total)}


def optional_lvc_composition(cfg: dict, isolated: dict, gpu: int, audit_rows: list[dict]) -> dict:
    # The expensive frozen replay is intentionally gated before any Stage89A artifact is loaded.
    if isolated["Overall"]["macro"] <= cfg["composition_gate"]:
        return {"ran_frozen_stage89a": False,
                "reason": "isolated consequence-aware result did not exceed ARC +0.10 pt",
                "memory_pro_isolated": isolated["Overall"]["macro"],
                "stage89a_lvc": cfg["baseline"]["stage89a_lvc"]}
    frozen_actions, receipt = s90.load_frozen_stage89a(cfg)
    selected_schedule = {row["occurrence_id"]: row["selected_action"] for row in audit_rows}
    rows = []
    for order in ("CD", "DC"):
        adapter, anchor, mean, std, shape_stats, stream = setup(gpu, order, cfg)
        with np.load(Path(cfg["chain_cache_root"]) / f"arc_chain_{order.lower()}.npz",
                     allow_pickle=False) as reference:
            arc_hard = reference["arc_hard"].copy()
        for index, item in enumerate(stream):
            occurrence_id = f"{order}:{index:03d}"
            raw = p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
            aligned = p3.align_to_source(raw, mean, std)
            with torch.no_grad():
                source = p3.to_prob(anchor(aligned))
                result = adapter.step_gt_free(aligned, item["case_id"], source, shape_stats)
            action_id = selected_schedule[occurrence_id]
            base, candidate = result["base_hard"], result["base_candidate_hard"]
            if action_id != "KEEP":
                matches = []
                for payload in result["actions"]:
                    definition = payload["definition"]
                    candidate_id = (f"{occurrence_id}:g{definition['outgoing_rank']}"
                                    f"-to-g{definition['incoming_rank']}")
                    if candidate_id == action_id:
                        matches.append(payload)
                if len(matches) != 1:
                    raise RuntimeError("OPTIONAL_COMPOSITION_ACTION_ALIGNMENT_FAIL")
                base, candidate = matches[0]["hard"], matches[0]["candidate_hard"]
            composed = s90.apply_frozen_lvc(
                base, result["source_hard"], candidate,
                frozen_actions[(order, item["case_id"])])
            target = p3.load_target(item)
            row = {"order": order, "arc_macro": s90.metrics(arc_hard[index], target)["macro"]}
            for metric, value in s90.metrics(composed, target).items():
                row[f"LVC_{metric}"] = value
            rows.append(row)
        del adapter, anchor
        torch.cuda.empty_cache()
    summary = s90.summarize(rows, "LVC")
    return {"ran_frozen_stage89a": True, "memory_pro_isolated": isolated["Overall"]["macro"],
            "results": summary, "stage89a_lvc": cfg["baseline"]["stage89a_lvc"],
            "gain_vs_stage89a_pt": 100.0 * (summary["Overall"]["macro"] - cfg["baseline"]["stage89a_lvc"]),
            "frozen_policy_sha256": receipt["sha256"]}


def scientific_decision(cfg: dict, static_result: dict, consequence_result: dict,
                        static_metrics: dict, consequence_metrics: dict,
                        static_safety: dict, consequence_safety: dict,
                        oracle_result: dict, importance_groups: list[dict],
                        swap_space: dict) -> tuple[dict, dict]:
    gain = consequence_result["gain_vs_arc_pt"]
    gain_vs_static = 100.0 * (consequence_result["Overall"]["macro"] -
                              static_result["Overall"]["macro"])
    auroc_delta = ((consequence_metrics["AUROC"] - static_metrics["AUROC"])
                   if consequence_metrics["AUROC"] is not None and static_metrics["AUROC"] is not None else 0.0)
    harm_reduction = static_safety["harmful_swap_rate"] - consequence_safety["harmful_swap_rate"]
    gates = {
        "performance_gain_vs_static_pt": gain_vs_static,
        "beneficial_auroc_delta": auroc_delta,
        "harmful_swap_rate_reduction": harm_reduction,
        "performance_gate": gain_vs_static >= cfg["consequence_gain_gate_pt"],
        "auroc_gate": auroc_delta >= cfg["consequence_auroc_gate"],
        "harm_reduction_gate": (harm_reduction >= cfg["harm_rate_reduction_gate"] and
                                consequence_result["Overall"]["macro"] >= static_result["Overall"]["macro"]),
    }
    signal = any(gates[name] for name in ("performance_gate", "auroc_gate", "harm_reduction_gate"))
    oracle_gain = oracle_result["gain_vs_arc_pt"]
    cd_gain, dc_gain = consequence_result["CD_gain_pt"], consequence_result["DC_gain_pt"]
    bidirectional = cd_gain > 0 and dc_gain > 0
    if gain >= .50:
        status, next_stage = "STRONG_PASS", "FREEZE_MEMORY_PRO_AND_MOVE_TO_ADMISSION_PRO"
    elif gain >= .20:
        status, next_stage = "USEFUL_POSITIVE", "STAGE90E_CONSEQUENCE_MEMORY_REFINEMENT"
    elif gain > 0 and signal:
        status, next_stage = "WEAK_POSITIVE_MECHANISM_VALID", "STAGE90E_CONSEQUENCE_MEMORY_REFINEMENT"
    elif oracle_gain >= .20:
        status, next_stage = ("NEUTRAL" if abs(gain) < .02 else "NEGATIVE"), "STAGE90E_CONSEQUENCE_STATE_REPRESENTATION"
    else:
        status, next_stage = ("NEUTRAL" if abs(gain) < .02 else "NEGATIVE"), "STAGE90E_PERSISTENT_MEMORY_VALUE_AUDIT"

    group_total = sum(max(0.0, row["positive_importance_sum"]) for row in importance_groups)
    top_group = importance_groups[0]["feature_group"] if importance_groups else "NONE"
    dominance = (importance_groups[0]["positive_importance_sum"] / group_total
                 if importance_groups and group_total > 0 else 0.0)
    success_mapping = {"ANATOMY_CONSEQUENCE": "ANATOMY_CONSEQUENCE_DOMINANT",
                       "SOURCE_CONSISTENCY": "SOURCE_CONSISTENCY_DOMINANT",
                       "CONFIDENCE_CONSEQUENCE": "CONFIDENCE_CONSEQUENCE_DOMINANT",
                       "MEMORY_METADATA": "MEMORY_METADATA_DOMINANT"}
    audit = {"evidence": {"oracle_gain_vs_arc_pt": oracle_gain,
                           "swap_space": swap_space, "signal_gates": gates,
                           "consequence_predictor": consequence_metrics,
                           "static_predictor": static_metrics,
                           "consequence_safety": consequence_safety,
                           "importance_groups": importance_groups}}
    if gain > 0 and signal:
        mechanism = success_mapping.get(top_group, "MULTI_SIGNAL_COMPLEMENTARITY")
        if dominance < .5:
            mechanism = "MULTI_SIGNAL_COMPLEMENTARITY"
        audit["PRIMARY_SUCCESS_MECHANISM"] = mechanism
    else:
        if oracle_gain < .20:
            cause = "ONE_SWAP_ORACLE_HEADROOM_WEAK"
        elif swap_space["beneficial_swap_rate"] < .05:
            cause = "TOO_FEW_BENEFICIAL_SWAP_ACTIONS"
        elif gain > 0 and (cd_gain <= -.10 or dc_gain <= -.10):
            cause = "CD_DC_GENERALIZATION_GAP"
        elif consequence_metrics["AUROC"] is None or consequence_metrics["AUROC"] < .55:
            cause = "ACTION_FEATURES_NOT_PREDICTIVE"
        elif consequence_safety["swap_coverage"] < .01 or consequence_safety["mean_true_utility_committed"] <= 0:
            cause = "PREDICTIVE_BUT_THRESHOLD_CALIBRATION_WEAK"
        else:
            cause = "USEFULNESS_NON_ADDITIVE_ACROSS_MEMORY_SET"
        audit["PRIMARY_FAILURE_CAUSE"] = cause
    decision = {"ACTION_CONSEQUENCE_SIGNAL_USEFUL_FOR_MEMORY": "YES" if signal else "NO",
                "BIDIRECTIONAL_GAIN": "YES" if bidirectional else "NO",
                "MEMORY_PRO_STATUS": status, "NEXT_STAGE": next_stage,
                "gain_vs_arc_pt": gain, "gain_vs_static_pt": gain_vs_static,
                "cd_gain_pt": cd_gain, "dc_gain_pt": dc_gain, **gates}
    return decision, audit


def make_report(summary: dict) -> None:
    repro, swap = summary["stage90c_reproduction"], summary["swap_space"]
    static, consequence, oracle = (summary["static_result"], summary["consequence_result"],
                                   summary["one_swap_oracle"])
    sm, cm = summary["static_predictor_metrics"]["primary"], summary["consequence_predictor_metrics"]["primary"]
    safety, decision = summary["consequence_safety"], summary["decision"]
    audit = summary["failure_or_success_audit"]
    lines = ["# Stage90D Consequence-Aware Memory Swap Reranking", "",
             "## Protocol", "",
             "C336+D336 Development only; C64/D64 Final Reserve excluded. Each query uses canonical Global Top10, canonical Top5 plus at most 25 single-swap actions. Every action runs the frozen global SFF, decoder and source anchor. GT-free features are finalized before target loading. Grouped five-fold OOF keeps both CD/DC occurrences of a canonical case in one fold; tau is selected only inside an outer-training calibration split.", "",
             "## Stage90C reproduction", "",
             f"STAGE90C_REPRODUCTION: **{repro['STAGE90C_REPRODUCTION']}**. ARC {repro['actual']['ARC']:.15f}; DISC_HIER {repro['actual']['DISC_HIER']:.15f}.",
             f"Disc/Cup global retention: {repro['actual']['DISC_GLOBAL_RETENTION']:.6f}/{repro['actual']['CUP_GLOBAL_RETENTION']:.6f}; organ gain: {repro['actual']['DISC_ORGAN_GAIN']:+.6f}/{repro['actual']['CUP_ORGAN_GAIN']:+.6f}.", "",
             "## Swap space", "",
             f"{swap['total_swap_actions']} actions over {swap['total_query_cases']} queries ({swap['mean_swaps_per_case']:.3f}/query). Beneficial/harmful/neutral: {swap['beneficial_swap_rate']:.4f}/{swap['harmful_swap_rate']:.4f}/{swap['neutral_swap_rate']:.4f}.", "",
             "## OOF predictor and segmentation results", "",
             "| Method | AUROC | AUPRC | Spearman | MAE | CD | DC | Overall | Gain vs ARC (pt) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
             f"| STATIC_ONLY | {sm['AUROC']:.6f} | {sm['AUPRC']:.6f} | {sm['Spearman']:.6f} | {sm['MAE']:.6f} | {static['CD']['macro']:.9f} | {static['DC']['macro']:.9f} | {static['Overall']['macro']:.9f} | {static['gain_vs_arc_pt']:+.4f} |",
             f"| CONSEQUENCE_AWARE | {cm['AUROC']:.6f} | {cm['AUPRC']:.6f} | {cm['Spearman']:.6f} | {cm['MAE']:.6f} | {consequence['CD']['macro']:.9f} | {consequence['DC']['macro']:.9f} | {consequence['Overall']['macro']:.9f} | {consequence['gain_vs_arc_pt']:+.4f} |", "",
             f"ONE_SWAP_ORACLE Overall {oracle['results']['Overall']['macro']:.9f}; gain {oracle['gain_vs_arc_pt']:+.4f} pt.", "",
             "## Safety and behavior", "",
             f"Consequence-aware coverage {safety['swap_coverage']:.4f}; committed beneficial/harmful/neutral {safety['beneficial_swaps']}/{safety['harmful_swaps']}/{safety['neutral_swaps']}; harmful rate {safety['harmful_swap_rate']:.4f}; recovery/harm {safety['recovery_harm_ratio']}.",
             f"Mean committed true utility {safety['mean_true_utility_committed']:+.6f}; P10/P90 {safety['p10_true_utility_committed']:+.6f}/{safety['p90_true_utility_committed']:+.6f}.", "",
             "## Feature importance", ""]
    for row in summary["feature_importance_top20"][:20]:
        lines.append(f"- {row['rank']}. `{row['feature']}` ({row['feature_group']}): {row['importance_mean']:.8f}")
    lines += ["", "## Decision", "",
              f"ACTION_CONSEQUENCE_SIGNAL_USEFUL_FOR_MEMORY: **{decision['ACTION_CONSEQUENCE_SIGNAL_USEFUL_FOR_MEMORY']}**.",
              f"BIDIRECTIONAL_GAIN: **{decision['BIDIRECTIONAL_GAIN']}**.",
              f"MEMORY_PRO_STATUS: **{decision['MEMORY_PRO_STATUS']}**.",
              f"NEXT_STAGE: **{decision['NEXT_STAGE']}** (decision only; not executed)."]
    if "PRIMARY_FAILURE_CAUSE" in audit:
        lines.append(f"PRIMARY_FAILURE_CAUSE: **{audit['PRIMARY_FAILURE_CAUSE']}**.")
    else:
        lines.append(f"PRIMARY_SUCCESS_MECHANISM: **{audit['PRIMARY_SUCCESS_MECHANISM']}**.")
    lines += ["", "CASE_GROUP_LEAKAGE: **NO**. THRESHOLD_SELECTION_LEAKAGE: **NO**. Target GT was used only for offline action labels, calibration evaluation and final OOF evaluation.", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def print_summary(summary: dict) -> None:
    r, swap = summary["stage90c_reproduction"], summary["swap_space"]
    sm, cm = summary["static_predictor_metrics"]["primary"], summary["consequence_predictor_metrics"]["primary"]
    sr, cr, oracle = summary["static_result"], summary["consequence_result"], summary["one_swap_oracle"]
    safety, decision = summary["consequence_safety"], summary["decision"]
    importance, tail, comp = summary["feature_importance_top20"], summary["hard_tail_audit"], summary["optional_composition"]
    audit = summary["failure_or_success_audit"]
    print("========== ARC-TTA PRO / STAGE90D ==========")
    print("STAGE90C_REPRODUCTION:", r["STAGE90C_REPRODUCTION"]); print("ARC:", r["actual"]["ARC"]); print("Stage90C DISC_HIER:", r["actual"]["DISC_HIER"])
    print("========== SWAP SPACE ==========")
    print("Total query cases:", swap["total_query_cases"]); print("Total swap actions:", swap["total_swap_actions"]); print("Mean swaps per case:", swap["mean_swaps_per_case"])
    print("Beneficial swap rate:", swap["beneficial_swap_rate"]); print("Harmful swap rate:", swap["harmful_swap_rate"]); print("Neutral swap rate:", swap["neutral_swap_rate"])
    print("ONE_SWAP_ORACLE:", oracle["results"]["Overall"]["macro"]); print("ONE_SWAP_ORACLE_GAIN:", oracle["gain_vs_arc_pt"])
    print("========== STATIC PREDICTOR ==========")
    for name in ("AUROC", "AUPRC", "Spearman", "MAE"): print(name+":", sm[name])
    print("Static OOF Overall:", sr["Overall"]["macro"]); print("Static Gain vs ARC:", sr["gain_vs_arc_pt"])
    print("========== CONSEQUENCE PREDICTOR ==========")
    for name in ("AUROC", "AUPRC", "Spearman", "MAE"): print(name+":", cm[name])
    print("Consequence OOF Overall:", cr["Overall"]["macro"]); print("Gain vs ARC:", cr["gain_vs_arc_pt"])
    print("CD:", cr["CD"]["macro"]); print("CD Gain:", cr["CD_gain_pt"]); print("DC:", cr["DC"]["macro"]); print("DC Gain:", cr["DC_gain_pt"])
    print("Gain vs Static:", decision["gain_vs_static_pt"]); print("ACTION_CONSEQUENCE_SIGNAL_USEFUL_FOR_MEMORY:", decision["ACTION_CONSEQUENCE_SIGNAL_USEFUL_FOR_MEMORY"])
    print("========== COMMIT POLICY ==========")
    print("Mean selected tau:", summary["mean_selected_tau"]); print("Swap coverage:", safety["swap_coverage"])
    print("Beneficial committed:", safety["beneficial_swaps"]); print("Harmful committed:", safety["harmful_swaps"]); print("Harmful rate:", safety["harmful_swap_rate"]); print("Recovery/Harm:", safety["recovery_harm_ratio"])
    print("========== FEATURE IMPORTANCE ==========")
    print("Top feature:", importance[0]["feature"]); print("Top feature group:", importance[0]["feature_group"])
    print("Top5 feature groups:", [row["feature_group"] for row in summary["feature_importance_groups"][:5]])
    print("========== HARD TAIL ==========")
    bottom = next(row for row in tail if row["tail"] == "Bottom10")
    print("ARC P10:", summary["arc_result"]["Overall"]["p10"]); print("Stage90D P10:", cr["Overall"]["p10"])
    print("Bottom10 gain:", bottom["gain_pt"]); print("Bottom10 harmful rate:", bottom["harmful_swap_rate"])
    print("NTR:", cr["Overall"]["ntr"]); print("Severe NTR:", cr["Overall"]["severe_ntr"])
    print("========== OPTIONAL COMPOSITION ==========")
    print("Ran Frozen Stage89A:", comp["ran_frozen_stage89a"]); print("Memory Pro isolated:", cr["Overall"]["macro"])
    print("Memory + Stage89A:", comp.get("results", {}).get("Overall", {}).get("macro")); print("Gain vs Stage89A:", comp.get("gain_vs_stage89a_pt"))
    print("========== SCIENTIFIC DECISION ==========")
    print("BIDIRECTIONAL_GAIN:", decision["BIDIRECTIONAL_GAIN"])
    print("PRIMARY_FAILURE_CAUSE:", audit.get("PRIMARY_FAILURE_CAUSE")); print("PRIMARY_SUCCESS_MECHANISM:", audit.get("PRIMARY_SUCCESS_MECHANISM"))
    print("MEMORY_PRO_STATUS:", decision["MEMORY_PRO_STATUS"]); print("NEXT_STAGE:", decision["NEXT_STAGE"])
    print("========== REPRODUCIBILITY ==========")
    print("Development: C336+D336"); print("Final Reserve overlap: 0"); print("Final Reserve used: NO")
    print("CASE_GROUP_LEAKAGE:", summary["leakage_audit"]["CASE_GROUP_LEAKAGE"]); print("THRESHOLD_SELECTION_LEAKAGE:", summary["leakage_audit"]["THRESHOLD_SELECTION_LEAKAGE"])
    print("Branch: exp/stage90d-consequence-aware-memory-swap-v1"); print("Commit: pending formal Git commit"); print("Tag: stage90d-consequence-aware-memory-swap-v1")
    print("Runtime:", summary["runtime_seconds"]); print("Disk free:", summary["disk_free_bytes"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--verify-firewall-only", action="store_true")
    args = parser.parse_args()
    started = time.time()
    cfg = json.loads(CFG.read_text())
    if (cfg["memory_capacity"] != 40 or cfg["top_k"] != 5 or
            cfg["candidate_shortlist_size"] != 10 or cfg["max_swap_actions"] != 25 or
            cfg["outer_folds"] != 5 or cfg["final_reserve_used"] or
            cfg["gt_used_for_inference_features_or_scoring"] or
            cfg["threshold_grid"] != [0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01]):
        raise RuntimeError("PROTOCOL_CONFIG_FAIL")
    firewall = s90.verify_final_reserve_firewall(cfg)
    if args.verify_firewall_only:
        print("FINAL_RESERVE_FIREWALL=PASS " + json.dumps(firewall, sort_keys=True))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    s90.write_json(OUT / "config.json", cfg)
    case_rows, manifest_rows, static_rows, consequence_rows, utility_rows, pareto_rows = run_streams(cfg, args.gpu)
    reproduction = stage90c_reproduction(cfg, case_rows, pareto_rows)
    s90.write_json(OUT / "stage90c_reproduction.json", reproduction)
    if reproduction["STAGE90C_REPRODUCTION"] != "PASS":
        print("STAGE90C_REPRODUCTION = FAILED", flush=True)
        raise RuntimeError("STAGE90C_REPRODUCTION_FAILED")

    static_columns = feature_columns(static_rows)
    consequence_columns = feature_columns(consequence_rows)
    assert not set(static_columns) & set(consequence_columns), "feature namespaces must not overlap"
    static_by_id = {row["action_id"]: row for row in static_rows}
    consequence_by_id = {row["action_id"]: row for row in consequence_rows}
    utility_by_id = {row["action_id"]: row for row in utility_rows}
    if not (set(static_by_id) == set(consequence_by_id) == set(utility_by_id)):
        raise RuntimeError("ACTION_TABLE_ALIGNMENT_FAIL")
    action_rows = []
    for action_id in [row["action_id"] for row in manifest_rows]:
        static, consequence, utility = (static_by_id[action_id], consequence_by_id[action_id],
                                        utility_by_id[action_id])
        row = {key: static[key] for key in KEY_COLUMNS}
        row.update({name: static[name] for name in static_columns})
        row.update({name: consequence[name] for name in consequence_columns})
        row.update({"true_utility": utility["offline_utility"],
                    "utility_label": utility["utility_label"],
                    **{f"swap_{metric}": utility[f"swap_{metric}"] for metric in METRICS}})
        action_rows.append(row)

    groups = [row["case_group"] for row in case_rows]
    fold_map = deterministic_group_folds(groups, cfg["outer_folds"], cfg["seed"])
    fold_rows = []
    for row in case_rows:
        row["outer_fold"] = fold_map[row["case_group"]]
        fold_rows.append({"occurrence_id": row["occurrence_id"], "order": row["order"],
                          "case_id": row["case_id"], "case_group": row["case_group"],
                          "outer_fold": row["outer_fold"]})
    fold_manifest = {"seed": cfg["seed"], "n_splits": cfg["outer_folds"],
                     "group_to_fold": fold_map, "occurrences": fold_rows,
                     "canonical_groups": len(fold_map),
                     "same_group_across_cd_dc": True}

    static_fit = fit_oof_predictor(cfg, action_rows, static_columns, fold_map, "STATIC_ONLY")
    combined_columns = static_columns + consequence_columns
    consequence_fit = fit_oof_predictor(cfg, action_rows, combined_columns, fold_map,
                                         "CONSEQUENCE_AWARE")
    threshold_rows = static_fit["threshold_rows"] + consequence_fit["threshold_rows"]
    leakage = leakage_audit(fold_rows, threshold_rows)
    if leakage != {"CASE_GROUP_LEAKAGE": "NO", "THRESHOLD_SELECTION_LEAKAGE": "NO"}:
        raise RuntimeError("OOF_LEAKAGE_AUDIT_FAILED")

    prediction_rows = []
    for index, row in enumerate(action_rows):
        prediction_rows.append({key: row[key] for key in KEY_COLUMNS} | {
            "outer_fold": fold_map[row["case_group"]],
            "true_utility": row["true_utility"], "utility_label": row["utility_label"],
            "static_hgb_prediction": float(static_fit["primary"][index]),
            "static_ridge_prediction": float(static_fit["ridge"][index]),
            "static_logistic_beneficial_probability": float(static_fit["logistic"][index]),
            "consequence_hgb_prediction": float(consequence_fit["primary"][index]),
            "consequence_ridge_prediction": float(consequence_fit["ridge"][index]),
            "consequence_logistic_beneficial_probability": float(consequence_fit["logistic"][index]),
        })
    static_audit = apply_oof_policy(cfg, case_rows, action_rows, static_fit["primary"],
                                    static_fit["threshold_rows"], "STATIC_ONLY")
    consequence_audit = apply_oof_policy(cfg, case_rows, action_rows, consequence_fit["primary"],
                                         consequence_fit["threshold_rows"], "CONSEQUENCE_AWARE")
    oracle_rows = apply_one_swap_oracle(cfg, case_rows, action_rows)

    arc_result = summarize_method(case_rows, "arc")
    stage90c_result = summarize_method(case_rows, "stage90c")
    static_result = summarize_method(case_rows, "STATIC_ONLY")
    consequence_result = summarize_method(case_rows, "CONSEQUENCE_AWARE")
    oracle_result = summarize_method(case_rows, "ONE_SWAP_ORACLE")
    oracle_payload = {"results": oracle_result, "gain_vs_arc_pt": oracle_result["gain_vs_arc_pt"],
                      "selected_actions": oracle_rows, "generated_actions_only": True,
                      "gt_free_recovery_percentage": (100.0 * consequence_result["gain_vs_arc_pt"] /
                                                       oracle_result["gain_vs_arc_pt"]
                                                       if oracle_result["gain_vs_arc_pt"] > 0 else 0.0)}
    static_safety = safety_audit(cfg, static_audit)
    consequence_safety = safety_audit(cfg, consequence_audit)
    static_behavior = swap_behavior(static_audit)
    consequence_behavior = swap_behavior(consequence_audit)
    hard_tail = hard_tail_audit(cfg, case_rows, consequence_audit, "CONSEQUENCE_AWARE")
    importance, importance_groups = aggregate_importance(consequence_fit["importance_rows"])
    swap_space = swap_space_summary(cfg, case_rows, action_rows)
    decision, scientific_audit = scientific_decision(
        cfg, static_result, consequence_result,
        static_fit["primary_metrics"], consequence_fit["primary_metrics"],
        static_safety, consequence_safety, oracle_result, importance_groups, swap_space)
    composition = optional_lvc_composition(cfg, consequence_result, args.gpu, consequence_audit)

    static_predictor_payload = {"primary_model": cfg["primary_predictor"],
                                "feature_set": "STATIC_ONLY", "features": static_columns,
                                "primary": static_fit["primary_metrics"],
                                "ridge_control": static_fit["ridge_metrics"],
                                "logistic_control": static_fit["logistic_metrics"],
                                "segmentation": static_result, "safety": static_safety,
                                "behavior": static_behavior}
    consequence_predictor_payload = {"primary_model": cfg["primary_predictor"],
                                     "feature_set": "STATIC_PLUS_CONSEQUENCE",
                                     "static_features": static_columns,
                                     "consequence_features": consequence_columns,
                                     "primary": consequence_fit["primary_metrics"],
                                     "ridge_control": consequence_fit["ridge_metrics"],
                                     "logistic_control": consequence_fit["logistic_metrics"],
                                     "segmentation": consequence_result,
                                     "safety": consequence_safety,
                                     "behavior": consequence_behavior}

    s90.write_csv(OUT / "swap_manifest.csv", manifest_rows)
    s90.write_csv(OUT / "swap_ground_truth_utility.csv", utility_rows)
    s90.write_csv(OUT / "static_features.csv", static_rows)
    s90.write_csv(OUT / "consequence_features.csv", consequence_rows)
    s90.write_json(OUT / "fold_manifest.json", fold_manifest)
    s90.write_csv(OUT / "oof_action_predictions.csv", prediction_rows)
    s90.write_json(OUT / "static_predictor_metrics.json", static_predictor_payload)
    s90.write_json(OUT / "consequence_predictor_metrics.json", consequence_predictor_payload)
    s90.write_json(OUT / "threshold_selection.json", {"grid": cfg["threshold_grid"],
                                                       "folds": threshold_rows,
                                                       **leakage})
    s90.write_csv(OUT / "case_results.csv", case_rows)
    s90.write_csv(OUT / "swap_action_audit.csv", static_audit + consequence_audit)
    s90.write_csv(OUT / "hard_tail_audit.csv", hard_tail)
    s90.write_csv(OUT / "feature_importance.csv", importance)
    s90.write_json(OUT / "one_swap_oracle.json", oracle_payload)
    s90.write_json(OUT / "optional_lvc_composition.json", composition)
    s90.write_json(OUT / "failure_or_success_audit.json", scientific_audit)

    mean_tau = safe_mean([row["selected_tau"] for row in consequence_fit["threshold_rows"]])
    summary = {"stage": cfg["stage"], "stage90c_reproduction": reproduction,
               "swap_space": swap_space, "arc_result": arc_result,
               "stage90c_result": stage90c_result, "static_result": static_result,
               "consequence_result": consequence_result, "one_swap_oracle": oracle_payload,
               "static_predictor_metrics": static_predictor_payload,
               "consequence_predictor_metrics": consequence_predictor_payload,
               "static_safety": static_safety, "consequence_safety": consequence_safety,
               "static_behavior": static_behavior, "consequence_behavior": consequence_behavior,
               "mean_selected_tau": mean_tau, "hard_tail_audit": hard_tail,
               "feature_importance_top20": importance[:20],
               "feature_importance_groups": importance_groups,
               "optional_composition": composition,
               "failure_or_success_audit": scientific_audit, "decision": decision,
               "final_reserve_firewall": firewall, "FINAL_RESERVE_USED": False,
               "GT_USED_FOR_INFERENCE_FEATURES_OR_SCORING": False,
               "leakage_audit": leakage, "runtime_seconds": time.time() - started,
               "disk_free_bytes": shutil.disk_usage(REPO).free}
    s90.write_json(OUT / "summary.json", summary)
    make_report(summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
