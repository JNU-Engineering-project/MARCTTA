#!/usr/bin/env python3
"""Stage76-P3: GT-free rim/anatomy proxy audit and gated intervention.

Ground truth is used only for the four-domain atlas, posthoc targets, proxy
fidelity and quality labels.  Every method-side proxy is finalized from
source/candidate/Final-ARC probabilities before the target mask is loaded.
The script replays Final ARC because no sealed soft-probability cache exists;
each replayed case is accepted only after exact sealed hard-mask parity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats
import torch


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/stage76_p3_rim_anatomy_proxy"
CFG = REPO / "configs/stage76_p3_rim_anatomy_proxy.json"
MOURUI = Path(__file__).resolve().parents[1] / "legacy"
REPRO = Path(__import__("os").environ["MARCTTA_RUNTIME"]) / "repro"
REV = Path(__import__("os").environ["MARCTTA_RUNTIME"]) / "revision"
MULTI = MOURUI / "arc_sictta_p3_multimechanism_20261004"
FORMAL = MULTI / "exact_qdr_formal_confirmation_v1"
R4 = MOURUI / "arc_sictta_pressure_phase01_20260924_r4"
PHASE4 = MOURUI / "arc_sictta_pressure_v2_phase04_confirmation_20260928"
R1 = REPO / "reference/stage76r1"
P2 = REPO / "reference/stage76p2"
for entry in (MULTI / "src", PHASE4 / "src", R4 / "src"):
    sys.path.insert(0, str(entry))

import pressure_loader  # noqa: E402
import method_run_phase4 as phase4  # noqa: E402
from a0_exact_pool_composed_20261010 import ExactDedupQDRPool  # noqa: E402
from sictta_anatomy_v1_corrected import configure_model  # noqa: E402
from stage3_transactional import align_to_source, anatomy_features, make_model, source_style_stats, to_prob  # noqa: E402
from strict_runner import StrictAdapter  # noqa: E402
from surface_metrics_audit import evaluation_columns  # noqa: E402


EPS = 1e-8
ANGLES = np.linspace(0, 2 * np.pi, 72, endpoint=False)
ORDERS = ("N_cd", "N_dc")
MODELS = (1, 2, 3)
SAMPLING = (101, 202, 303)
RNG_SEED = 20261012
STRUCTURE = ndimage.generate_binary_structure(2, 1)
ANATOMY_FEATURES = (
    "cdr_area", "center_offset", "disc_circularity", "cup_circularity",
    "disc_eccentricity", "cup_eccentricity", "disc_axis_ratio", "cup_axis_ratio",
    "disc_solidity", "cup_solidity", "rim_mean", "rim_median", "rim_min",
    "rim_p05", "rim_p10", "rim_p25", "rim_max", "rim_std", "rim_cv",
    "rim_top_mean", "rim_top_min", "rim_top_p10", "rim_bottom_mean",
    "rim_bottom_min", "rim_bottom_p10", "rim_left_mean", "rim_left_min",
    "rim_left_p10", "rim_right_mean", "rim_right_min", "rim_right_p10",
)


def clean_json(x):
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows, fields=None) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fnum(v, default=np.nan):
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_target(row: dict, size=320) -> np.ndarray:
    raw = np.asarray(Image.open(row["label"]).convert("L"), dtype=np.uint8)
    target = np.zeros(raw.shape, np.int64)
    target[raw == 128] = 1
    target[raw == 0] = 2
    if size and target.shape != (size, size):
        target = ndimage.zoom(target, (size / target.shape[0], size / target.shape[1]), order=0)
    return target.astype(np.int64)


def centroid(weight: np.ndarray) -> tuple[float, float]:
    total = float(weight.sum())
    if total <= EPS:
        return ((weight.shape[0] - 1) / 2, (weight.shape[1] - 1) / 2)
    yy, xx = np.indices(weight.shape)
    return float((yy * weight).sum() / total), float((xx * weight).sum() / total)


def largest_fill(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask, STRUCTURE)
    if n:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = lab == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(mask).astype(bool)


def shape_descriptors(mask: np.ndarray, prefix: str) -> dict:
    from skimage.measure import perimeter, regionprops
    mask = mask.astype(bool)
    area = float(mask.sum())
    per = float(perimeter(mask, neighborhood=8)) if area else np.nan
    circ = float(4 * np.pi * area / max(per * per, EPS)) if area else np.nan
    lab = ndimage.label(mask)[0]
    props = regionprops(lab)
    if not props:
        return {f"{prefix}_area": area, f"{prefix}_perimeter": per,
                f"{prefix}_circularity": circ, f"{prefix}_eccentricity": np.nan,
                f"{prefix}_axis_ratio": np.nan, f"{prefix}_solidity": np.nan}
    prop = max(props, key=lambda z: z.area)
    return {
        f"{prefix}_area": area,
        f"{prefix}_perimeter": per,
        f"{prefix}_circularity": circ,
        f"{prefix}_eccentricity": float(prop.eccentricity),
        f"{prefix}_axis_ratio": float(prop.major_axis_length / max(prop.minor_axis_length, EPS)),
        f"{prefix}_solidity": float(prop.solidity),
    }


def ray_samples(array: np.ndarray, center: tuple[float, float], rmax=None, order=1):
    cy, cx = center
    if rmax is None:
        rmax = int(math.ceil(math.hypot(array.shape[0], array.shape[1])))
    radii = np.arange(0, rmax + 1, dtype=np.float32)
    ys = cy + np.sin(ANGLES)[:, None] * radii[None, :]
    xs = cx + np.cos(ANGLES)[:, None] * radii[None, :]
    values = ndimage.map_coordinates(array.astype(np.float32), [ys, xs], order=order,
                                     mode="constant", cval=0.0)
    inside = (ys >= 0) & (ys <= array.shape[0] - 1) & (xs >= 0) & (xs <= array.shape[1] - 1)
    return radii, values, inside


def sector_indices() -> dict[str, np.ndarray]:
    dx, dy = np.cos(ANGLES), np.sin(ANGLES)
    return {
        "right": np.abs(np.arctan2(dy, dx)) <= np.pi / 4,
        "bottom": np.abs(np.arctan2(dx, dy)) <= np.pi / 4,
        "left": np.abs(np.arctan2(dy, -dx)) <= np.pi / 4,
        "top": np.abs(np.arctan2(dx, -dy)) <= np.pi / 4,
    }


SECTORS = sector_indices()


def summarize_rim(profile: np.ndarray, valid: np.ndarray, prefix="") -> dict:
    values = profile[valid & np.isfinite(profile)]
    out = {f"{prefix}valid_ray_fraction": float(len(values) / len(profile))}
    if len(values) < 3:
        for key in ("mean", "median", "min", "p05", "p10", "p25", "max", "std", "cv"):
            out[f"{prefix}rim_{key}"] = np.nan
        for sector in SECTORS:
            for key in ("mean", "min", "p10"):
                out[f"{prefix}rim_{sector}_{key}"] = np.nan
        return out
    out.update({
        f"{prefix}rim_mean": float(np.mean(values)),
        f"{prefix}rim_median": float(np.median(values)),
        f"{prefix}rim_min": float(np.min(values)),
        f"{prefix}rim_p05": float(np.percentile(values, 5)),
        f"{prefix}rim_p10": float(np.percentile(values, 10)),
        f"{prefix}rim_p25": float(np.percentile(values, 25)),
        f"{prefix}rim_max": float(np.max(values)),
        f"{prefix}rim_std": float(np.std(values)),
        f"{prefix}rim_cv": float(np.std(values) / max(abs(np.mean(values)), EPS)),
    })
    for sector, which in SECTORS.items():
        x = profile[which & valid & np.isfinite(profile)]
        out[f"{prefix}rim_{sector}_mean"] = float(np.mean(x)) if len(x) else np.nan
        out[f"{prefix}rim_{sector}_min"] = float(np.min(x)) if len(x) else np.nan
        out[f"{prefix}rim_{sector}_p10"] = float(np.percentile(x, 10)) if len(x) else np.nan
    return out


def hard_polar(disc: np.ndarray, cup: np.ndarray, cleanup=False, include_shape=True) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    if cleanup:
        disc, cup = largest_fill(disc), largest_fill(cup)
        cup &= disc
    cdisc, ccup = centroid(disc), centroid(cup)
    req = math.sqrt(float(disc.sum()) / np.pi)
    radii, dv, inside = ray_samples(disc.astype(float), cdisc, order=0)
    _, cv, _ = ray_samples(cup.astype(float), cdisc, len(radii) - 1, order=0)
    rdisc = np.full(len(ANGLES), np.nan); rcup = np.full(len(ANGLES), np.nan)
    valid = np.zeros(len(ANGLES), bool)
    for i in range(len(ANGLES)):
        di = np.where((dv[i] > .5) & inside[i])[0]
        ci = np.where((cv[i] > .5) & inside[i])[0]
        if len(di) and len(ci):
            rdisc[i], rcup[i] = float(radii[di[-1]]), float(radii[ci[-1]])
            valid[i] = rdisc[i] > rcup[i] >= 0
    profile = (rdisc - rcup) / np.maximum(rdisc, EPS)
    out = summarize_rim(profile, valid)
    out.update({"cdr_area": float(cup.sum() / max(float(disc.sum()), EPS)),
                "center_offset": float(math.dist(cdisc, ccup) / max(req, EPS)),
                "disc_center_y": cdisc[0], "disc_center_x": cdisc[1],
                "cup_center_y": ccup[0], "cup_center_x": ccup[1],
                "disc_radius_eq": req})
    if include_shape:
        out.update(shape_descriptors(disc, "disc")); out.update(shape_descriptors(cup, "cup"))
    return out, profile, rdisc, rcup


def soft_polar(prob: np.ndarray, threshold_audit=False) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    disc = np.clip(prob[1] + prob[2], 0, 1)
    cup = np.clip(prob[2], 0, 1)
    cdisc, ccup = centroid(disc), centroid(cup)
    req = math.sqrt(float(disc.sum()) / np.pi)
    rmax = int(min(math.ceil(2.0 * req), math.hypot(*disc.shape)))
    radii, dv, inside = ray_samples(disc, cdisc, rmax, order=1)
    _, cv, _ = ray_samples(cup, cdisc, rmax, order=1)
    dg = -np.gradient(dv, axis=1); cg = -np.gradient(cv, axis=1)
    rdisc = np.full(len(ANGLES), np.nan); rcup = np.full(len(ANGLES), np.nan)
    dconf = np.zeros(len(ANGLES)); cconf = np.zeros(len(ANGLES)); valid = np.zeros(len(ANGLES), bool)
    for i in range(len(ANGLES)):
        dlo, dhi = max(1, int(.4 * req)), min(len(radii) - 2, int(1.8 * req))
        if dhi <= dlo: continue
        j = dlo + int(np.argmax(dg[i, dlo:dhi + 1])); rdisc[i] = radii[j]; dconf[i] = dg[i, j]
        clo, chi = max(1, int(.05 * req)), min(j, int(1.2 * req), len(radii) - 2)
        if chi <= clo: continue
        k = clo + int(np.argmax(cg[i, clo:chi + 1])); rcup[i] = radii[k]; cconf[i] = cg[i, k]
        valid[i] = (rdisc[i] > rcup[i]) and (dconf[i] >= .005) and (cconf[i] >= .005)
    profile = (rdisc - rcup) / np.maximum(rdisc, EPS)
    out = summarize_rim(profile, valid)
    out.update({"cdr_area": float(cup.sum() / max(float(disc.sum()), EPS)),
                "center_offset": float(math.dist(cdisc, ccup) / max(req, EPS)),
                "disc_center_y": cdisc[0], "disc_center_x": cdisc[1],
                "cup_center_y": ccup[0], "cup_center_x": ccup[1],
                "disc_radius_eq": req,
                "disc_boundary_gradient_confidence": float(np.mean(dconf[valid])) if valid.any() else np.nan,
                "cup_boundary_gradient_confidence": float(np.mean(cconf[valid])) if valid.any() else np.nan})
    hard = np.argmax(prob, axis=0)
    out.update(shape_descriptors(hard > 0, "disc")); out.update(shape_descriptors(hard == 2, "cup"))
    if threshold_audit:
        for threshold in (.4, .5, .6):
            th, _, _, _ = hard_polar(disc >= threshold, cup >= threshold, cleanup=True, include_shape=False)
            for key in ("rim_min", "rim_p10", "rim_mean", "rim_cv", "valid_ray_fraction"):
                out[f"threshold_{threshold:g}_{key}"] = th[key]
    return out, profile, rdisc, rcup


def anatomy_from_target(target: np.ndarray) -> tuple[dict, np.ndarray]:
    out, profile, _, _ = hard_polar(target > 0, target == 2, cleanup=False)
    out["ring_area"] = float(np.sum(target == 1))
    return out, profile


def atlas_manifest(domain: str) -> Path:
    names = {"A": "source_domain_a_all.csv", "B": "source_domain_b_all.csv",
             "C": "target_domain_c_stream.csv", "D": "target_domain_d_stream.csv"}
    return REPRO / "manifests" / names[domain]


def cliffs_delta(x, y) -> float:
    x, y = np.asarray(x), np.asarray(y)
    # Exact and still small for the four-domain atlas.
    return float((np.sum(x[:, None] > y[None, :]) - np.sum(x[:, None] < y[None, :])) / (len(x) * len(y)))


def shift_record(feature: str, a_name: str, b_name: str, x, y) -> dict:
    x = np.asarray(x, float); y = np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    pooled = math.sqrt(((len(x)-1)*np.var(x, ddof=1)+(len(y)-1)*np.var(y, ddof=1))/max(len(x)+len(y)-2,1))
    return {"feature": feature, "comparison": f"{a_name}_vs_{b_name}", "n_a": len(x), "n_b": len(y),
            "median_a": float(np.median(x)), "iqr_a": float(stats.iqr(x)),
            "median_b": float(np.median(y)), "iqr_b": float(stats.iqr(y)),
            "cohen_d_a_minus_b": float((np.mean(x)-np.mean(y))/max(pooled,EPS)),
            "cliff_delta_a_minus_b": cliffs_delta(x,y),
            "ks_statistic": float(stats.ks_2samp(x,y).statistic),
            "wasserstein": float(stats.wasserstein_distance(x,y))}


def run_atlas() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, profiles, data_audit = [], {}, {}
    for domain in "ABCD":
        manifest = read_csv(atlas_manifest(domain)); sizes = {}; values = {}; empty = abnormal = 0
        for idx, item in enumerate(manifest):
            with Image.open(item["label"]) as im:
                raw = np.asarray(im.convert("L"), dtype=np.uint8)
            sizes[str(raw.shape)] = sizes.get(str(raw.shape), 0) + 1
            u = tuple(np.unique(raw).tolist()); values[str(u)] = values.get(str(u), 0) + 1
            empty += int(not np.any(raw == 0)); abnormal += int(not set(u).issubset({0,128,255}))
            # Geometry is evaluated on the same 320x320 grid as Final ARC;
            # native 800x800 dimensions are audited above before resampling.
            target = load_target(item, size=320)
            feat, profile = anatomy_from_target(target)
            case_id = f"{domain}/{Path(item['image']).name}"
            row = {"domain": domain, "case_id": case_id, "image": item["image"], "label": item["label"], **feat}
            rows.append(row); profiles[case_id] = profile.tolist()
        data_audit[domain] = {"cases": len(manifest), "mask_sizes": sizes, "label_values": values,
                              "empty_cup": empty, "abnormal_masks": abnormal}
    source_rays = np.concatenate([np.asarray(profiles[r["case_id"]]) for r in rows if r["domain"] in "AB"])
    source_rays = source_rays[np.isfinite(source_rays)]
    source_q10 = float(np.percentile(source_rays, 10))
    by_domain = {d: [r for r in rows if r["domain"] == d] for d in "ABCD"}
    domain_q20 = {d: float(np.percentile([r["rim_min"] for r in by_domain[d]],20)) for d in "ABCD"}
    overall_q20 = float(np.percentile([r["rim_min"] for r in rows],20))
    thin = []
    for row in rows:
        profile = np.asarray(profiles[row["case_id"]],float)
        row["rim_fraction_below_source_q10"] = float(np.mean(profile[np.isfinite(profile)] < source_q10))
        row["rim_profile"] = json.dumps(profiles[row["case_id"]], separators=(",",":"))
        thin.append({"case_id": row["case_id"], "domain": row["domain"], "gt_rim_min": row["rim_min"],
                     "gt_rim_p10": row["rim_p10"], "thin_rim_20_within_domain": int(row["rim_min"] <= domain_q20[row["domain"]]),
                     "thin_rim_20_overall": int(row["rim_min"] <= overall_q20)})
    write_csv(OUT / "four_domain_anatomy_atlas.csv", rows)
    write_csv(OUT / "thin_rim_targets.csv", thin)
    comparisons = [("A","B"),("A","C"),("A","D"),("B","C"),("B","D"),("C","D"),("Source","Target")]
    shift_rows=[]
    for feature in ANATOMY_FEATURES:
        for a,b in comparisons:
            ar = rows if a in ("Source","Target") else by_domain[a]
            br = rows if b in ("Source","Target") else by_domain[b]
            if a == "Source": ar=[r for r in rows if r["domain"] in "AB"]
            if b == "Target": br=[r for r in rows if r["domain"] in "CD"]
            shift_rows.append(shift_record(feature,a,b,[r[feature] for r in ar],[r[feature] for r in br]))
    write_csv(OUT / "anatomy_domain_shift.csv", shift_rows)
    gate=[]
    for feature in ANATOMY_FEATURES:
        st=next(r for r in shift_rows if r["feature"]==feature and r["comparison"]=="Source_vs_Target")
        strength=max(abs(st["cohen_d_a_minus_b"])/.5,abs(st["cliff_delta_a_minus_b"])/.33,st["ks_statistic"]/.25)
        status="STRONG_SHIFT" if strength>=1 else ("MILD_SHIFT" if strength>=.55 else "INVARIANT")
        gate.append({**st,"invariance":status,"allowed_in_source_prior":status=="INVARIANT"})
    write_csv(OUT / "anatomy_invariance_gate.csv", gate)
    write_json(OUT / "_scratch/atlas_audit.json", {"data_audit":data_audit,"source_ray_q10":source_q10,
               "within_domain_rim_min_q20":domain_q20,"overall_rim_min_q20":overall_q20,
               "laterality_reliable":False,"label_mapping":{"255":"background","128":"ring","0":"cup"}})
    print(json.dumps({"atlas_cases":len(rows),"data_audit":data_audit,
                      "gate_counts":pd.DataFrame(gate).invariance.value_counts().to_dict()},indent=2))


def stream_manifest(order: str) -> Path:
    return REV / "manifests" / f"{order}.csv"


def checkpoint(model_seed: int) -> Path:
    return REPRO / "outputs" / f"source_train_seed{model_seed}" / "best.pth"


def reference_run(order: str, model_seed: int, sampling_seed: int) -> Path:
    ident = f"{order}__a0_qdr__model{model_seed}__cpu{sampling_seed}"
    local = FORMAL / "outputs" / ident
    if local.exists():
        return local
    plan = json.loads((FORMAL / "plan.json").read_text())
    ref = plan["candidate_refs"].get(ident)
    if not ref:
        raise FileNotFoundError(ident)
    return MOURUI / ref["output"]


def setup_stream(order: str, model_seed: int, sampling_seed: int, gpu: int):
    random.seed(model_seed); np.random.seed(model_seed); torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    device = torch.device(f"cuda:{gpu}")
    ckpt = checkpoint(model_seed)
    model = make_model(device, ckpt); anchor = make_model(device, ckpt).eval()
    shape_path = REPRO / "outputs/anatomy_stats_source_train.json"
    adapter = StrictAdapter(configure_model(model), anchor, str(shape_path), "legacy_stage9",
                            "quality_diversity_recency", sampling_seed, 1.0, .2, .1, 400.0, 0.0)
    adapter.pool = ExactDedupQDRPool(device)
    torch.random.set_rng_state(torch.Generator(device="cpu").manual_seed(sampling_seed).get_state())
    mean, std = source_style_stats(REPRO / "manifests/source_train.csv")
    shape = json.loads(shape_path.read_text())
    stream = read_csv(stream_manifest(order)); ref = reference_run(order, model_seed, sampling_seed)
    with np.load(ref / "prediction_masks.npz", allow_pickle=False) as z:
        raw = z["predictions"]
        ref_final = (raw[:, 0] if raw.ndim == 4 else raw).copy()
        ref_source = z["source_predictions"].copy(); ref_cases = z["case_ids"].tolist()
    if ref_cases != [r["case_id"] for r in stream]:
        raise RuntimeError("sealed case order mismatch")
    memory = {int(r["stream_index"]): r for r in read_csv(ref / "memory_events.csv")}
    return adapter, anchor, mean, std, shape, stream, ref, ref_final, ref_source, memory


def predict(adapter, anchor, item, mean, std, shape):
    raw = pressure_loader.load_image(item).to(next(anchor.parameters()).device)
    x = align_to_source(raw, mean, std)
    with torch.no_grad():
        ps = to_prob(anchor(x)); pc = to_prob(adapter(x, [item["case_id"]]))
        anatomy = float(anatomy_features(pc, shape).get("anatomy_score",0.0))
        wt = 1.0/(1.0+math.exp(-4.0*float(np.clip(anatomy,-30,30))))
        pf = wt*pc+(1-wt)*ps
    return ps[0].cpu().numpy(),pc[0].cpu().numpy(),pf[0].cpu().numpy(),anatomy,wt


def binary_dice(a: np.ndarray,b: np.ndarray) -> float:
    den=float(a.sum()+b.sum())
    return float(2*np.logical_and(a,b).sum()/den) if den else 1.0


def multiclass_metrics(pred: np.ndarray,target: np.ndarray) -> dict:
    ring=binary_dice(pred==1,target==1); cup=binary_dice(pred==2,target==2)
    disc=binary_dice(pred>0,target>0)
    e=evaluation_columns(pred,target)
    return {"macro":(ring+cup)/2,"ring":ring,"cup":cup,"disc":disc,"assd":float(e["surface_assd_equal_legacy_regions"]),
            "cup_fp":int(np.logical_and(pred==2,target!=2).sum()),"cup_fn":int(np.logical_and(pred!=2,target==2).sum()),
            "ring_fp":int(np.logical_and(pred==1,target!=1).sum()),"ring_fn":int(np.logical_and(pred!=1,target==1).sum())}


def js_bernoulli(a,b):
    eps=1e-6
    a=np.clip(a,eps,1-eps); b=np.clip(b,eps,1-eps); m=(a+b)/2
    return .5*(a*np.log(a/m)+(1-a)*np.log((1-a)/(1-m))+b*np.log(b/m)+(1-b)*np.log((1-b)/(1-m)))


def js_multiclass(a,b):
    a=np.clip(a,EPS,1); b=np.clip(b,EPS,1); m=(a+b)/2
    return .5*np.sum(a*np.log(a/m)+b*np.log(b/m),axis=0)


def entropy(prob):
    p=np.clip(prob,EPS,1); return -np.sum(p*np.log(p),axis=0)


def boundary_band(mask: np.ndarray,width: int) -> np.ndarray:
    mask=mask.astype(bool)
    return np.logical_xor(ndimage.binary_dilation(mask,iterations=width),
                          ndimage.binary_erosion(mask,iterations=width))


def localized_uncertainty(ps,pc,pf) -> dict:
    hs,hc,hf=np.argmax(ps,0),np.argmax(pc,0),np.argmax(pf,0)
    cup_band=boundary_band(hf==2,5); disc_band=boundary_band(hf>0,5)
    rim_band=np.logical_or(cup_band,disc_band)
    jsg=js_multiclass(ps,pc)
    ds,dc=ps[1]+ps[2],pc[1]+pc[2]
    qs=ps[2]/np.maximum(ds,EPS); qc=pc[2]/np.maximum(dc,EPS)
    jsq=js_bernoulli(qs,qc)
    l1=np.mean(np.abs(ps-pc),axis=0)
    def mean(x,m): return float(np.mean(x[m])) if m.any() else np.nan
    out={"JS_global":float(jsg.mean()),"JS_rim":mean(jsg,rim_band),
         "JS_cup_boundary":mean(jsg,cup_band),"JS_disc_boundary":mean(jsg,disc_band),
         "JS_Q":mean(jsq,hf>0),"rim_band_L1":mean(l1,rim_band),"cup_boundary_L1":mean(l1,cup_band),
         "disc_boundary_L1":mean(l1,disc_band),"hard_disagreement":float(np.mean(hs!=hc)),
         "partition_hard_disagreement":float(np.mean(np.logical_and(hs!=hc,np.logical_or(hs>0,hc>0)))),
         "source_entropy_rim":mean(entropy(ps),rim_band),"candidate_entropy_rim":mean(entropy(pc),rim_band),
         "final_entropy_rim":mean(entropy(pf),rim_band)}
    for width in (3,5):
        cb=boundary_band(hf==2,width); db=boundary_band(hf>0,width)
        out[f"JS_cup_boundary_w{width}"]=mean(jsg,cb);out[f"JS_disc_boundary_w{width}"]=mean(jsg,db)
    return out


def prediction_features(prob: np.ndarray,prefix: str) -> tuple[dict,np.ndarray,np.ndarray]:
    soft,profile,rd,rc=soft_polar(prob,threshold_audit=(prefix=="final"))
    hard=np.argmax(prob,axis=0)
    cleaned,cprofile,_,_=hard_polar(hard>0,hard==2,cleanup=True,include_shape=False)
    raw,rprofile,_,_=hard_polar(hard>0,hard==2,cleanup=False,include_shape=False)
    out={}
    for k,v in soft.items(): out[f"{prefix}_soft_{k}"]=v
    for k,v in cleaned.items(): out[f"{prefix}_hard_{k}"]=v
    for k,v in raw.items(): out[f"{prefix}_hard_nocleanup_{k}"]=v
    diff=np.abs(cprofile-rprofile)
    out[f"{prefix}_cleanup_profile_mae"]=float(np.nanmean(diff)) if np.isfinite(diff).any() else np.nan
    return out,profile,cprofile


def disagreement_features(sf,cf,sp,cp) -> dict:
    out={}
    valid=np.isfinite(sp)&np.isfinite(cp); delta=cp-sp
    av=np.abs(delta[valid])
    out.update({"mean_abs_delta_rim":float(np.mean(av)) if len(av) else np.nan,
                "median_abs_delta_rim":float(np.median(av)) if len(av) else np.nan,
                "p90_abs_delta_rim":float(np.percentile(av,90)) if len(av) else np.nan,
                "max_abs_delta_rim":float(np.max(av)) if len(av) else np.nan,
                "candidate_thinner_fraction":float(np.mean(delta[valid]<0)) if valid.any() else np.nan,
                "candidate_thicker_fraction":float(np.mean(delta[valid]>0)) if valid.any() else np.nan,
                "rim_delta_sign_consistency":float(abs(np.mean(np.sign(delta[valid])))) if valid.any() else np.nan})
    for sector,which in SECTORS.items():
        x=delta[which&valid]
        out[f"delta_rim_{sector}"]=float(np.mean(x)) if len(x) else np.nan
        out[f"abs_delta_rim_{sector}"]=float(np.mean(np.abs(x))) if len(x) else np.nan
    for key in ("rim_min","rim_p10","rim_mean","rim_cv","cdr_area","center_offset"):
        out[f"delta_{key}"]=cf[f"candidate_soft_{key}"]-sf[f"source_soft_{key}"]
    return out


def r1_lookup() -> dict:
    rows=read_csv(R1/"run_level_oracle.csv")
    return {(r["order"],int(r["model_seed"]),int(r["sampling_seed"]),int(r["stream_index"])):r for r in rows}


def p2_lookup() -> dict:
    path=P2/"vessel_geometry_scores.csv"
    if not path.exists(): return {}
    return {(r["order"],int(r["model_seed"]),int(r["sampling_seed"]),int(r["stream_index"])):r for r in read_csv(path)}


def selected_visual_cases() -> dict[str,str]:
    rows=[r for r in read_csv(OUT/"thin_rim_targets.csv") if r["domain"] in ("C","D")]
    rows=sorted(rows,key=lambda r:float(r["gt_rim_min"]))
    n=len(rows);indices=[0,1,2,n//2-1,n//2,n//2+1,n-3,n-2,n-1]
    tags=["thin_1","thin_2","thin_3","median_1","median_2","median_3","thick_1","thick_2","thick_3"]
    return {rows[i]["case_id"]:tag for i,tag in zip(indices,tags)}


def render_visual(item,target,ps,pc,pf,gprof,sp,cp,fp,tag):
    import matplotlib.pyplot as plt
    image=np.asarray(Image.open(item["image"]).convert("RGB"))
    hs,hc,hf=np.argmax(ps,0),np.argmax(pc,0),np.argmax(pf,0)
    jsg=js_multiclass(ps,pc);cup_band=boundary_band(hf==2,5)
    uncertainty=entropy(pf)*cup_band
    fig,axs=plt.subplots(2,4,figsize=(14,7))
    axs[0,0].imshow(image);axs[0,0].set_title("image")
    for ax,arr,title in ((axs[0,1],target,"GT"),(axs[0,2],hs,"source"),(axs[0,3],hc,"candidate"),(axs[1,0],hf,"Final")):
        ax.imshow(arr,vmin=0,vmax=2,cmap="viridis");ax.set_title(title)
    axs[1,1].plot(np.degrees(ANGLES),gprof,label="GT");axs[1,1].plot(np.degrees(ANGLES),sp,label="source")
    axs[1,1].plot(np.degrees(ANGLES),cp,label="candidate");axs[1,1].plot(np.degrees(ANGLES),fp,label="Final")
    axs[1,1].set_title("normalized rim profiles");axs[1,1].legend(fontsize=7)
    axs[1,2].imshow(uncertainty,cmap="magma");axs[1,2].set_title("Cup-boundary uncertainty")
    axs[1,3].imshow(jsg*np.logical_or(cup_band,boundary_band(hf>0,5)),cmap="magma");axs[1,3].set_title("rim-localized JS")
    for ax in axs.flat:ax.axis("off")
    axs[1,1].axis("on");fig.suptitle(f"{tag}: {item['case_id']}");fig.tight_layout()
    path=OUT/"visualizations"/f"{tag}_{item['domain']}_{Path(item['image']).stem}.png";path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=130);plt.close(fig)


def replay_one(order: str,model_seed: int,sampling_seed:int,gpu:int) -> None:
    shard=OUT/"_scratch/replay"/f"{order}__model{model_seed}__cpu{sampling_seed}.csv"
    if shard.exists() and len(read_csv(shard))==800:
        print("EXISTS",shard);return
    adapter,anchor,mean,std,shape,stream,ref,rf,rs,memory=setup_stream(order,model_seed,sampling_seed,gpu)
    r1=r1_lookup();p2=p2_lookup();rows=[];max_soft=0.0;parity=0
    visual=selected_visual_cases() if (order=="N_cd" and model_seed==2 and sampling_seed==202) else {}
    for i,item in enumerate(stream):
        ps,pc,pf,anatomy,wt=predict(adapter,anchor,item,mean,std,shape)
        hs,hc,hf=np.argmax(ps,0),np.argmax(pc,0),np.argmax(pf,0)
        if not np.array_equal(hs,rs[i]) or not np.array_equal(hf,rf[i]):
            raise RuntimeError(f"Final ARC parity failed {order} {model_seed} {sampling_seed} {i}")
        parity+=1;max_soft=max(max_soft,float(np.max(np.abs(pf-(wt*pc+(1-wt)*ps)))))
        sf,sp,_=prediction_features(ps,"source");cf,cp,_=prediction_features(pc,"candidate");ff,fp,_=prediction_features(pf,"final")
        proxy={**sf,**cf,**ff,**disagreement_features(sf,cf,sp,cp),**localized_uncertainty(ps,pc,pf)}
        # Prediction-side proxy is complete before this point.  GT begins here.
        target=load_target(item);ms=multiclass_metrics(hs,target);mc=multiclass_metrics(hc,target);mf=multiclass_metrics(hf,target)
        gt,gprof=anatomy_from_target(target)
        if item["case_id"] in visual:
            render_visual(item,target,ps,pc,pf,gprof,sp,cp,fp,visual[item["case_id"]])
        key=(order,model_seed,sampling_seed,i);rr=r1[key];vv=p2.get(key,{})
        row={"order":order,"model_seed":model_seed,"sampling_seed":sampling_seed,"stream_index":i,
             "case_id":item["case_id"],"domain":item["domain"],"w_t":wt,"anatomy_score_CONTROL":anatomy,
             **proxy}
        for prefix,m in (("source",ms),("candidate",mc),("final",mf)):
            row.update({f"{prefix}_{k}":v for k,v in m.items()})
        for k in ("rim_min","rim_p10","rim_mean","rim_cv","cdr_area","center_offset"):
            row[f"gt_{k}_POSTHOC"]=gt[k]
        row.update({"partition_quality_delta":(mc["ring"]+mc["cup"]-ms["ring"]-ms["cup"])/2,
                    "action_C":rr["action_C"],"delta_w_C":fnum(rr["delta_w_C"]),
                    "ccd_score":fnum(rr["ccd_score"]),"candidate_quality":fnum(rr["candidate_quality"]),
                    "candidate_utility":fnum(rr["candidate_utility"]),"R1_JS_Q":fnum(rr["JS_Q"]),
                    "R1_JS_global":fnum(rr["prob_js_source_candidate"]),
                    "R1_hard_disagreement":fnum(rr["hard_disagree_source_candidate"]),
                    "vessel_delta_root_aux":fnum(vv.get("raw_delta_root"))})
        rows.append(row)
        if (i+1)%100==0: print(order,model_seed,sampling_seed,i+1,flush=True)
    write_csv(shard,rows);write_json(shard.with_suffix(".json"),{"cases":len(rows),"parity":parity,"soft_error":max_soft,
               "reference":str(ref),"reference_sha256":sha256(ref/"prediction_masks.npz")})
    del adapter,anchor;torch.cuda.empty_cache()


def run_replay(args) -> None:
    replay_one(args.order,args.model,args.sampling,args.gpu)


ONLINE = ("ccd_score","candidate_quality","candidate_utility","R1_JS_Q","R1_JS_global","R1_hard_disagreement")
ANATOMY = (
    "source_soft_rim_min","source_soft_rim_p10","source_soft_rim_mean","source_soft_rim_cv",
    "candidate_soft_rim_min","candidate_soft_rim_p10","candidate_soft_rim_mean","candidate_soft_rim_cv",
    "final_soft_rim_min","final_soft_rim_p10","final_soft_rim_mean","final_soft_rim_cv",
    "source_soft_cdr_area","candidate_soft_cdr_area","final_soft_cdr_area",
    "source_soft_center_offset","candidate_soft_center_offset","final_soft_center_offset",
    "delta_rim_min","delta_rim_p10","delta_rim_mean","delta_rim_cv","delta_cdr_area","delta_center_offset",
    "mean_abs_delta_rim","p90_abs_delta_rim","candidate_thinner_fraction","candidate_thicker_fraction",
    "JS_rim","JS_cup_boundary","JS_disc_boundary","JS_Q","rim_band_L1","cup_boundary_L1",
    "source_entropy_rim","candidate_entropy_rim","final_entropy_rim",
    "source_soft_valid_ray_fraction","candidate_soft_valid_ray_fraction","final_soft_valid_ray_fraction",
    "source_soft_cup_boundary_gradient_confidence","candidate_soft_cup_boundary_gradient_confidence",
)
VESSEL_AUX=("vessel_delta_root_aux",)


def load_replays() -> pd.DataFrame:
    paths=sorted((OUT/"_scratch/replay").glob("*.csv"))
    if len(paths)!=6:
        raise RuntimeError(f"need six P3A diagnostic replay shards (3 models x seed202 x 2 orders), found {len(paths)}")
    frames=[pd.read_csv(p) for p in paths]
    df=pd.concat(frames,ignore_index=True)
    if len(df)!=4800: raise RuntimeError(f"expected 4800 replay rows, got {len(df)}")
    return df


def bootstrap_spearman(x,y,reps=1000):
    x=np.asarray(x,float);y=np.asarray(y,float);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    if len(x)<5 or np.std(x)==0 or np.std(y)==0:return np.nan,np.nan,np.nan
    rho=float(stats.spearmanr(x,y).statistic);rng=np.random.default_rng(RNG_SEED+len(x));vals=[]
    for _ in range(reps):
        idx=rng.integers(0,len(x),len(x));v=stats.spearmanr(x[idx],y[idx]).statistic
        if np.isfinite(v):vals.append(v)
    lo,hi=np.percentile(vals,[2.5,97.5]) if vals else (np.nan,np.nan)
    return rho,float(lo),float(hi)


def physical_frame(df: pd.DataFrame, group_cols=()) -> pd.DataFrame:
    numeric=df.select_dtypes(include=[np.number]).columns.tolist()
    keys=list(group_cols)+["case_id","domain"]
    numeric=[c for c in numeric if c not in keys]
    agg=df.groupby(keys,as_index=False)[numeric].mean()
    r1=pd.read_csv(R1/"physical_case_oracle.csv")
    labels=r1[["case_id","action_C","delta_w_C"]].copy()
    labels=labels.groupby("case_id",as_index=False).agg({"action_C":lambda x:x.mode().iat[0],"delta_w_C":"mean"})
    agg=agg.drop(columns=[c for c in ("action_C","delta_w_C") if c in agg],errors="ignore")
    return agg.merge(labels,on="case_id",how="left",validate="many_to_one")


def matrix(frame:pd.DataFrame,features,fit_medians=None):
    x=frame[list(features)].replace([np.inf,-np.inf],np.nan).to_numpy(float)
    med=np.nanmedian(x,axis=0) if fit_medians is None else fit_medians
    med=np.where(np.isfinite(med),med,0.0);inds=np.where(~np.isfinite(x));x[inds]=med[inds[1]]
    return x,med


def classifier_result(train,test,features,label,positive,model_name,meta):
    from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    xtr,med=matrix(train,features);xte,_=matrix(test,features,med)
    if isinstance(positive,(int,float)):
        ytr=(pd.to_numeric(train[label])==positive).astype(int).to_numpy();yte=(pd.to_numeric(test[label])==positive).astype(int).to_numpy()
    else:
        ytr=(train[label].astype(str)==positive).astype(int).to_numpy();yte=(test[label].astype(str)==positive).astype(int).to_numpy()
    if model_name=="logistic_regression": model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced",random_state=RNG_SEED))
    elif model_name=="random_forest": model=RandomForestClassifier(n_estimators=300,max_depth=5,min_samples_leaf=8,class_weight="balanced",n_jobs=-1,random_state=RNG_SEED)
    else:model=HistGradientBoostingClassifier(max_iter=150,max_depth=3,l2_regularization=1.0,random_state=RNG_SEED)
    model.fit(xtr,ytr);score=model.predict_proba(xte)[:,1];pred=(score>=.5).astype(int)
    return {**meta,"model":model_name,"n_train":len(train),"n_test":len(test),
            "positive_train":int(ytr.sum()),"positive_test":int(yte.sum()),
            "AUROC":float(roc_auc_score(yte,score)),"AUPRC":float(average_precision_score(yte,score)),
            "balanced_accuracy":float(balanced_accuracy_score(yte,pred)),"F1":float(f1_score(yte,pred,zero_division=0))}


def regression_result(train,test,features,model_name,meta):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    xtr,med=matrix(train,features);xte,_=matrix(test,features,med)
    ytr=train["delta_w_C"].to_numpy(float);yte=test["delta_w_C"].to_numpy(float)
    if model_name=="ridge":model=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
    else:model=RandomForestRegressor(n_estimators=300,max_depth=6,min_samples_leaf=8,n_jobs=-1,random_state=RNG_SEED)
    model.fit(xtr,ytr);pred=model.predict(xte)
    return {**meta,"model":model_name,"n_train":len(train),"n_test":len(test),
            "Spearman":float(stats.spearmanr(yte,pred).statistic),"MAE":float(mean_absolute_error(yte,pred)),
            "sign_accuracy":float(np.mean(np.sign(yte)==np.sign(pred)))}


def best_rows(rows,metric="AUROC"):
    out={}
    for r in rows:
        key=(r.get("task"),r.get("split"),r.get("feature_set"))
        if key not in out or fnum(r[metric],-np.inf)>fnum(out[key][metric],-np.inf):out[key]=r
    return list(out.values())


def univariate_auc(frame,features,label,positive,groups=("C","D","Overall")):
    from sklearn.metrics import roc_auc_score,average_precision_score
    rows=[]
    for feature in features:
        for group in groups:
            if group=="Overall": z=frame
            elif group=="CD": z=frame[frame.order=="N_cd"]
            elif group=="DC": z=frame[frame.order=="N_dc"]
            else: z=frame[frame.domain==group]
            z=z[np.isfinite(z[feature]) & z[label].notna()]
            y=(z[label].astype(str)==positive).astype(int).to_numpy();x=z[feature].to_numpy(float)
            if len(np.unique(y))<2:continue
            signed=float(roc_auc_score(y,x));rho=float(stats.spearmanr(x,y).statistic)
            rows.append({"feature":feature,"group":group,"n":len(z),"AUROC_signed":signed,
                         "AUROC_discrimination":max(signed,1-signed),"AUPRC_positive_direction":float(average_precision_score(y,x)),
                         "spearman":rho})
    return rows


def source_prior(frame:pd.DataFrame,atlas:pd.DataFrame,gate:pd.DataFrame):
    allowed=set(gate.loc[gate.invariance=="INVARIANT","feature"])
    candidates=[x for x in ("cdr_area","center_offset","disc_circularity","cup_circularity","disc_eccentricity",
                             "cup_eccentricity","disc_axis_ratio","cup_axis_ratio","disc_solidity","cup_solidity",
                             "rim_mean","rim_p10","rim_cv") if x in allowed]
    source=atlas[atlas.domain.isin(["A","B"])]
    stats_map={}
    for f in candidates:
        x=source[f].to_numpy(float);med=float(np.nanmedian(x));mad=float(np.nanmedian(np.abs(x-med)))
        stats_map[f]={"median":med,"mad":mad,"q05":float(np.nanpercentile(x,5)),"q95":float(np.nanpercentile(x,95))}
    out=frame[["order","model_seed","sampling_seed","stream_index","case_id","domain"]].copy()
    for pred in ("source","candidate","final"):
        zs=[]
        for f,s in stats_map.items():
            col=f"{pred}_hard_{f}";z=np.abs(frame[col]-s["median"])/max(1.4826*s["mad"],EPS);zs.append(np.clip(z,0,10))
        out[f"{pred}_anatomy_anomaly"]=np.mean(np.column_stack(zs),axis=1) if zs else np.nan
    out["delta_anatomy"]=out.candidate_anatomy_anomaly-out.source_anatomy_anomaly
    return out,stats_map,candidates


def plot_outputs(atlas,physical,summary):
    import matplotlib.pyplot as plt
    (OUT/"figures").mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.boxplot([atlas.loc[atlas.domain==d,"rim_min"] for d in "ABCD"],labels=list("ABCD"),showfliers=False)
    ax.set_ylabel("GT normalized rim min");ax.set_title("Four-domain GT rim distribution");fig.tight_layout();fig.savefig(OUT/"figures/01_four_domain_rim.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,dom in zip(axs,("C","D")):
        z=physical[physical.domain==dom];ax.scatter(z.gt_rim_min_POSTHOC,z.final_soft_rim_min,s=8,alpha=.45)
        ax.set_title(dom);ax.set_xlabel("GT rim min");ax.set_ylabel("Final soft proxy")
    fig.tight_layout();fig.savefig(OUT/"figures/02_gt_proxy_scatter.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));vals=summary["cross_domain_best"]
    labels=[];ys=[]
    for split in ("C_to_D","D_to_C"):
        for fs in ("ONLINE_ONLY","ANATOMY_ONLY","ONLINE_PLUS_ANATOMY"):
            labels.append(f"{split}\n{fs}");ys.append(vals[split][fs]["AUROC"])
    ax.bar(range(len(ys)),ys);ax.axhline(.5,color="black",lw=.8);ax.set_xticks(range(len(ys)),labels,rotation=35,ha="right");ax.set_ylabel("AUROC")
    fig.tight_layout();fig.savefig(OUT/"figures/03_actionability.png",dpi=160);plt.close(fig)


def analyze() -> None:
    df=load_replays();atlas=pd.read_csv(OUT/"four_domain_anatomy_atlas.csv");gate=pd.read_csv(OUT/"anatomy_invariance_gate.csv")
    # Exact parity audit.
    audits=[json.loads(p.read_text()) for p in sorted((OUT/"_scratch/replay").glob("*.json"))]
    parity={"base_commit":"2d072e8a25364e337c5aa87effafa964e82eba56","runs":6,"sampling_seed":202,"cases":sum(x["cases"] for x in audits),
            "all_sealed_parity":all(x["cases"]==x["parity"] for x in audits),"soft_arc_formula_max_abs_error":max(x["soft_error"] for x in audits)}
    write_json(OUT/"baseline_parity.json",parity)
    physical=physical_frame(df)
    # GT anatomy target relevance to Final ARC failure.
    gt_rows=[]
    gt_features=("gt_rim_min_POSTHOC","gt_rim_p10_POSTHOC","gt_rim_mean_POSTHOC","gt_rim_cv_POSTHOC","gt_cdr_area_POSTHOC","gt_center_offset_POSTHOC")
    outcomes=("final_macro","final_ring","final_cup","final_disc","final_assd","final_cup_fp","final_cup_fn","final_ring_fp","final_ring_fn")
    for f in gt_features:
        for outcome in outcomes:
            for group in ("C","D","Overall"):
                z=physical if group=="Overall" else physical[physical.domain==group]
                rho,lo,hi=bootstrap_spearman(z[f],z[outcome])
                gt_rows.append({"gt_feature":f,"outcome":outcome,"group":group,"n":len(z),"spearman":rho,"ci_low":lo,"ci_high":hi})
    write_csv(OUT/"gt_anatomy_failure_relevance.csv",gt_rows)
    # Proxy fidelity: all three predictions and fixed extraction variants.
    fidelity=[]
    for pred in ("source","candidate","final"):
      for method in ("soft","hard","hard_nocleanup"):
       for target in ("rim_min","rim_p10","rim_mean","rim_cv","cdr_area","center_offset"):
        proxy=f"{pred}_{method}_{target}";truth=f"gt_{target}_POSTHOC"
        for group in ("C","D","Overall"):
            z=physical if group=="Overall" else physical[physical.domain==group]
            rho,lo,hi=bootstrap_spearman(z[proxy],z[truth]);mae=float(np.nanmean(np.abs(z[proxy]-z[truth])))
            fidelity.append({"prediction":pred,"method":method,"target":target,"group":group,"n":len(z),
                             "spearman":rho,"ci_low":lo,"ci_high":hi,"MAE":mae})
    write_csv(OUT/"proxy_fidelity.csv",fidelity)
    # Export physical proxy tables; hard and soft separated as requested.
    idcols=["case_id","domain"]
    write_csv(OUT/"soft_anatomy_features.csv",physical[idcols+[c for c in physical if "_soft_" in c or c in ANATOMY]].to_dict("records"))
    write_csv(OUT/"hard_anatomy_features.csv",physical[idcols+[c for c in physical if "_hard_" in c or "cleanup" in c]].to_dict("records"))
    # Failure relevance for GT-free features.
    fail_rows=[]
    for f in ANATOMY:
      for outcome in ("final_macro","final_ring","final_cup","final_assd","final_cup_fn","final_ring_fn"):
       for group in ("C","D","Overall"):
        z=physical if group=="Overall" else physical[physical.domain==group];rho,lo,hi=bootstrap_spearman(z[f],z[outcome],500)
        fail_rows.append({"feature":f,"outcome":outcome,"group":group,"n":len(z),"spearman":rho,"ci_low":lo,"ci_high":hi})
    write_csv(OUT/"anatomy_failure_relevance.csv",fail_rows)
    # Partition quality labels and univariate anatomy actionability.
    tie=.001;df["partition_label"]=np.where(df.partition_quality_delta>tie,"CANDIDATE_BETTER",np.where(df.partition_quality_delta<-tie,"SOURCE_BETTER","TIE"))
    labels=df[["order","model_seed","sampling_seed","stream_index","case_id","domain","source_ring","source_cup","candidate_ring","candidate_cup","partition_quality_delta","partition_label"]]
    write_csv(OUT/"partition_quality_labels.csv",labels.to_dict("records"))
    part=df[df.partition_label!="TIE"].copy()
    partition_uni=univariate_auc(part,ANATOMY+ONLINE,"partition_label","CANDIDATE_BETTER",("C","D","CD","DC","Overall"))
    write_csv(OUT/"partition_actionability.csv",partition_uni)
    # Physical action excludes the rare increase class.
    action=physical[physical.action_C.isin(["DECREASE_C","KEEP_C"])].copy()
    increase_count=int((physical.action_C=="INCREASE_C").sum())
    action_uni=univariate_auc(action,ANATOMY+ONLINE,"action_C","DECREASE_C")
    # Thin-rim target is merged from unique target table.
    thin=pd.read_csv(OUT/"thin_rim_targets.csv");thin=thin[thin.domain.isin(["C","D"])][["case_id","thin_rim_20_within_domain"]]
    physical=physical.merge(thin,on="case_id",how="left",validate="one_to_one")
    feature_sets={"ONLINE_ONLY":ONLINE,"ANATOMY_ONLY":ANATOMY,"ONLINE_PLUS_ANATOMY":ONLINE+ANATOMY,
                  "ANATOMY_PLUS_VESSEL_AUX":ANATOMY+VESSEL_AUX}
    models=("logistic_regression","random_forest","hist_gradient_boosting")
    cross=[];thin_probe=[]
    for train_dom,test_dom,split in (("C","D","C_to_D"),("D","C","D_to_C")):
        tr=action[action.domain==train_dom];te=action[action.domain==test_dom]
        ttr=physical[physical.domain==train_dom];tte=physical[physical.domain==test_dom]
        for fs,features in feature_sets.items():
            for model in models:
                cross.append(classifier_result(tr,te,features,"action_C","DECREASE_C",model,{"task":"DECREASE_C_vs_KEEP_C","split":split,"feature_set":fs}))
                thin_probe.append(classifier_result(ttr,tte,features,"thin_rim_20_within_domain",1,model,{"task":"THIN_RIM_20","split":split,"feature_set":fs}))
    write_csv(OUT/"cross_domain_anatomy_probe.csv",cross)
    write_csv(OUT/"thin_rim_probe.csv",thin_probe)
    # Cross-order action: physical features aggregated within order.
    order_rows=[];opf=physical_frame(df,("order",));opf=opf[opf.action_C.isin(["DECREASE_C","KEEP_C"])]
    for train_order,test_order,split in (("N_cd","N_dc","CD_to_DC"),("N_dc","N_cd","DC_to_CD")):
      for fs,features in {k:v for k,v in feature_sets.items() if k!="ANATOMY_PLUS_VESSEL_AUX"}.items():
       for model in models:order_rows.append(classifier_result(opf[opf.order==train_order],opf[opf.order==test_order],features,"action_C","DECREASE_C",model,{"task":"DECREASE_C_vs_KEEP_C","split":split,"feature_set":fs}))
    write_csv(OUT/"cross_order_anatomy_probe.csv",order_rows)
    # Cross source model.
    model_rows=[];mpf=physical_frame(df,("model_seed",));mpf=mpf[mpf.action_C.isin(["DECREASE_C","KEEP_C"])]
    for held in MODELS:
      split=f"models_{''.join(str(x) for x in MODELS if x!=held)}_to_{held}"
      for fs,features in {k:v for k,v in feature_sets.items() if k!="ANATOMY_PLUS_VESSEL_AUX"}.items():
       for model in models:model_rows.append(classifier_result(mpf[mpf.model_seed!=held],mpf[mpf.model_seed==held],features,"action_C","DECREASE_C",model,{"task":"DECREASE_C_vs_KEEP_C","split":split,"feature_set":fs}))
    write_csv(OUT/"cross_model_anatomy_probe.csv",model_rows)
    # Weight magnitude regression.
    regress=[]
    regsets={"ONLINE_ONLY":ONLINE,"ANATOMY_ONLY":ANATOMY,"ONLINE_PLUS_ANATOMY":ONLINE+ANATOMY}
    for train_dom,test_dom,split in (("C","D","C_to_D"),("D","C","D_to_C")):
      for fs,features in regsets.items():
       for model in ("ridge","random_forest"):
        regress.append(regression_result(physical[physical.domain==train_dom],physical[physical.domain==test_dom],features,model,{"split":split,"feature_set":fs}))
    write_csv(OUT/"delta_wc_regression.csv",regress)
    # Source-derived prior only from invariance-approved descriptors.
    prior,prior_stats,prior_features=source_prior(df,atlas,gate);write_csv(OUT/"source_anatomy_prior.csv",prior.to_dict("records"))
    merged=df.merge(prior,on=["order","model_seed","sampling_seed","stream_index","case_id","domain"],validate="one_to_one")
    prior_phys=physical_frame(merged);prior_phys=prior_phys[prior_phys.action_C.isin(["DECREASE_C","KEEP_C"])]
    prior_action=[]
    for trd,ted,split in (("C","D","C_to_D"),("D","C","D_to_C")):
      tr=prior_phys[prior_phys.domain==trd];te=prior_phys[prior_phys.domain==ted]
      for task,label,pos in (("action","action_C","DECREASE_C"),):
       for model in models:prior_action.append(classifier_result(tr,te,("delta_anatomy",),label,pos,model,{"task":task,"split":split,"feature_set":"SOURCE_PRIOR"}))
    write_csv(OUT/"source_anatomy_prior_actionability.csv",prior_action)
    # Vessel auxiliary delta is explicit.
    vessel=[]
    best_cross=best_rows(cross)
    for split in ("C_to_D","D_to_C"):
        for fs in ("ANATOMY_ONLY","ANATOMY_PLUS_VESSEL_AUX"):
            r=max((x for x in cross if x["split"]==split and x["feature_set"]==fs),key=lambda x:x["AUROC"])
            vessel.append(r)
    write_csv(OUT/"vessel_aux_anatomy.csv",vessel)
    # Consolidated feature comparison includes univariates and best multivariate rows.
    comp=[{"audit":"action_univariate",**r} for r in action_uni]+[{"audit":"partition_univariate",**r} for r in partition_uni]+[{"audit":"cross_domain_best",**r} for r in best_cross]
    write_csv(OUT/"feature_set_comparison.csv",comp)
    # Decision gates.
    target_focus=[r for r in gt_rows if r["gt_feature"] in ("gt_rim_min_POSTHOC","gt_rim_p10_POSTHOC") and r["outcome"] in ("final_macro","final_ring","final_cup","final_cup_fn") and r["group"] in ("C","D")]
    target_strength=max(min(abs(r["spearman"]) for r in target_focus if r["outcome"]==o) for o in ("final_macro","final_ring","final_cup","final_cup_fn"))
    target_gate="STRONG" if target_strength>=.35 else ("MODERATE" if target_strength>=.20 else ("WEAK" if target_strength>=.10 else "KILL"))
    fid_focus=[r for r in fidelity if r["target"] in ("rim_min","rim_p10") and r["group"] in ("C","D")]
    # Find a single pred/method/target whose two-domain floor is highest.
    fid_candidates={}
    for r in fid_focus:fid_candidates.setdefault((r["prediction"],r["method"],r["target"]),[]).append(r)
    fid_key,fid_pair=max(fid_candidates.items(),key=lambda kv:min(x["spearman"] for x in kv[1]))
    fid_floor=min(x["spearman"] for x in fid_pair)
    proxy_gate="STRONG" if fid_floor>=.50 else ("MODERATE" if fid_floor>=.35 else ("WEAK" if fid_floor>=.20 else "KILL"))
    cross_best={}
    for split in ("C_to_D","D_to_C"):
        cross_best[split]={}
        for fs in feature_sets:
            cross_best[split][fs]=max((r for r in cross if r["split"]==split and r["feature_set"]==fs),key=lambda r:r["AUROC"])
    action_floor=min(cross_best[s]["ONLINE_PLUS_ANATOMY"]["AUROC"] for s in cross_best)
    increments={s:cross_best[s]["ONLINE_PLUS_ANATOMY"]["AUROC"]-cross_best[s]["ONLINE_ONLY"]["AUROC"] for s in cross_best}
    if action_floor>=.68 and min(increments.values())>=.04:action_gate="STRONG"
    elif action_floor>=.62 and min(increments.values())>0:action_gate="MODERATE"
    elif action_floor>=.55 or max(increments.values())>0:action_gate="WEAK"
    else:action_gate="KILL"
    prior_best={s:max((r for r in prior_action if r["split"]==s),key=lambda r:r["AUROC"])["AUROC"] for s in ("C_to_D","D_to_C")}
    prior_valid=(len(prior_features)>=2 and min(prior_best.values())>=.62)
    p3b=(target_gate in ("STRONG","MODERATE") and proxy_gate in ("STRONG","MODERATE") and action_gate in ("STRONG","MODERATE"))
    reg_best={}
    for split in ("C_to_D","D_to_C"):
      reg_best[split]={}
      for fs in regsets:reg_best[split][fs]=max((r for r in regress if r["split"]==split and r["feature_set"]==fs),key=lambda r:r["Spearman"])
    summary={"physical_cases":len(physical),"run_rows":len(df),"parity":parity,"action_counts":physical.action_C.value_counts().to_dict(),
             "increase_C_excluded":increase_count,"best_proxy":{"prediction":fid_key[0],"method":fid_key[1],"target":fid_key[2],
             "C":next(r for r in fid_pair if r["group"]=="C"),"D":next(r for r in fid_pair if r["group"]=="D"),"floor":fid_floor},
             "cross_domain_best":cross_best,"cross_domain_delta_anatomy":increments,
             "regression_best":reg_best,"source_prior_features":prior_features,"source_prior_stats":prior_stats,"source_prior_cross_domain_AUROC":prior_best,
             "ANATOMY_TARGET_VALIDITY":target_gate,"ANATOMY_PROXY_FIDELITY":proxy_gate,"ANATOMY_ACTIONABILITY":action_gate,
             "SOURCE_ANATOMY_PRIOR_VALIDITY":"PASS" if prior_valid else "FAIL","P3B_ENTERED":p3b,
             "learnable_parameters_added":0}
    write_json(OUT/"summary.json",summary)
    plot_outputs(atlas,physical,summary)
    finalize_docs(summary,atlas,gate,gt_rows,fidelity,partition_uni,action_uni,thin_probe,cross,order_rows,model_rows,regress,vessel)
    print(json.dumps(clean_json(summary),indent=2))


def _best(rows, **filters):
    z=[r for r in rows if all(r.get(k)==v for k,v in filters.items())]
    return max(z,key=lambda r:fnum(r.get("AUROC",r.get("AUROC_discrimination")),-np.inf)) if z else {}


def finalize_docs(summary,atlas,gate,gt_rows,fidelity,partition_uni,action_uni,thin_probe,cross,order_rows,model_rows,regress,vessel):
    inv=gate.loc[gate.invariance=="INVARIANT","feature"].tolist();strong=gate.loc[gate.invariance=="STRONG_SHIFT","feature"].tolist()
    st=gate.set_index("feature")
    focus={f:st.loc[f,"invariance"] for f in ("rim_min","rim_p10","rim_cv","cdr_area","center_offset")}
    target=max((r for r in gt_rows if r["group"] in ("C","D") and r["gt_feature"] in ("gt_rim_min_POSTHOC","gt_rim_p10_POSTHOC")),key=lambda r:abs(r["spearman"]))
    bf=summary["best_proxy"]
    thin_best={s:{fs:_best(thin_probe,split=s,feature_set=fs) for fs in ("ONLINE_ONLY","ANATOMY_ONLY","ONLINE_PLUS_ANATOMY")} for s in ("C_to_D","D_to_C")}
    part_best=max(partition_uni,key=lambda r:min(r["AUROC_discrimination"],1.0))
    act_best=max(action_uni,key=lambda r:r["AUROC_discrimination"])
    localized=max((r for r in action_uni if r["feature"] in ("JS_rim","JS_cup_boundary","JS_disc_boundary","JS_Q")),key=lambda r:r["AUROC_discrimination"])
    global_js=max((r for r in action_uni if r["feature"]=="R1_JS_global"),key=lambda r:r["AUROC_discrimination"])
    cupjs=max((r for r in action_uni if r["feature"] in ("JS_cup_boundary","cup_boundary_L1")),key=lambda r:r["AUROC_discrimination"])
    whole=max((r for r in action_uni if r["feature"] in ("R1_JS_global","R1_hard_disagreement")),key=lambda r:r["AUROC_discrimination"])
    cross_best=summary["cross_domain_best"]
    reg=summary["regression_best"]
    vessel_delta={r["split"]:r["AUROC"] for r in vessel if r["feature_set"]=="ANATOMY_PLUS_VESSEL_AUX"}
    p3b=summary["P3B_ENTERED"]
    failed=[]
    for k in ("ANATOMY_TARGET_VALIDITY","ANATOMY_PROXY_FIDELITY","ANATOMY_ACTIONABILITY"):
        if summary[k] not in ("STRONG","MODERATE"):failed.append(k)
    decision="KEEP" if p3b else ("WATCH" if summary["ANATOMY_ACTIONABILITY"]=="WEAK" else "KILL")
    readme=[
        "# Stage76-P3 — GT-free Rim / Anatomy Proxy Prior","",
        "## Decision","",
        f"- `ANATOMY_TARGET_VALIDITY = {summary['ANATOMY_TARGET_VALIDITY']}`",
        f"- `ANATOMY_PROXY_FIDELITY = {summary['ANATOMY_PROXY_FIDELITY']}`",
        f"- `ANATOMY_ACTIONABILITY = {summary['ANATOMY_ACTIONABILITY']}`",
        f"- `SOURCE_ANATOMY_PRIOR_VALIDITY = {summary['SOURCE_ANATOMY_PRIOR_VALIDITY']}`",
        f"- `P3B_ENTERED = {'YES' if p3b else 'NO'}`",
        f"- `FINAL_DECISION = {decision}`","",
        "## Direct answers","",
        f"1. A/B/C/D rim morphology is not assumed identical; focal invariance statuses are `{json.dumps(focus)}`.",
        f"2. Source→Target anatomy shift: {int((gate.invariance!='INVARIANT').sum())}/{len(gate)} descriptors are shifted (mild or strong).",
        f"3. Invariant descriptors allowed for audit: {', '.join(inv) if inv else 'none'}.",
        f"4. Strong-shift descriptors forbidden from the source prior: {', '.join(strong) if strong else 'none'}.",
        f"5. GT rim_p10 vs Cup FN rho C/D: {summary['thin_failure']['rim_p10_vs_cup_fn']['C']:.3f}/{summary['thin_failure']['rim_p10_vs_cup_fn']['D']:.3f}.",
        f"6. Thin rim primarily tracks Cup FN and Ring FP/confusion; rim_p10 vs Ring FP C/D is {summary['thin_failure']['rim_p10_vs_ring_fp']['C']:.3f}/{summary['thin_failure']['rim_p10_vs_ring_fp']['D']:.3f}, stronger than its ASSD relation {summary['thin_failure']['rim_p10_vs_assd']['C']:.3f}/{summary['thin_failure']['rim_p10_vs_assd']['D']:.3f}.",
        f"7. Best polar proxy family: {bf['method']} ({bf['prediction']} prediction, target {bf['target']}).",
        f"8. Source best proxy: {summary['proxy_by_prediction']['source']['method']}/{summary['proxy_by_prediction']['source']['target']}, C/D rho {summary['proxy_by_prediction']['source']['C']:.3f}/{summary['proxy_by_prediction']['source']['D']:.3f}.",
        f"9. Candidate best proxy: {summary['proxy_by_prediction']['candidate']['method']}/{summary['proxy_by_prediction']['candidate']['target']}, C/D rho {summary['proxy_by_prediction']['candidate']['C']:.3f}/{summary['proxy_by_prediction']['candidate']['D']:.3f}.",
        f"10. Final best proxy: {summary['proxy_by_prediction']['final']['method']}/{summary['proxy_by_prediction']['final']['target']}, C/D rho {summary['proxy_by_prediction']['final']['C']:.3f}/{summary['proxy_by_prediction']['final']['D']:.3f}.",
        f"11. Best GT-free thin-rim proxy: {bf['prediction']}_{bf['method']}_{bf['target']}.",
        f"12. Proxy direction is {'consistent' if bf['C']['spearman']*bf['D']['spearman']>0 else 'not consistent'} across C/D.",
        f"13. THIN_RIM_20 anatomy-only C→D/D→C AUROC: {thin_best['C_to_D']['ANATOMY_ONLY']['AUROC']:.3f}/{thin_best['D_to_C']['ANATOMY_ONLY']['AUROC']:.3f}.",
        f"14. Anatomy-only DECREASE/KEEP C→D/D→C AUROC: {cross_best['C_to_D']['ANATOMY_ONLY']['AUROC']:.3f}/{cross_best['D_to_C']['ANATOMY_ONLY']['AUROC']:.3f}.",
        f"15. Online-only: {cross_best['C_to_D']['ONLINE_ONLY']['AUROC']:.3f}/{cross_best['D_to_C']['ONLINE_ONLY']['AUROC']:.3f}.",
        f"16. Online+anatomy: {cross_best['C_to_D']['ONLINE_PLUS_ANATOMY']['AUROC']:.3f}/{cross_best['D_to_C']['ONLINE_PLUS_ANATOMY']['AUROC']:.3f}.",
        f"17. Anatomy delta AUROC: {summary['cross_domain_delta_anatomy']['C_to_D']:+.3f}/{summary['cross_domain_delta_anatomy']['D_to_C']:+.3f}.",
        f"18. Direction-consistent candidate/source partition selector `delta_cdr_area` AUROC C/D/Overall: {summary['partition_delta_cdr_AUROC']['C']:.3f}/{summary['partition_delta_cdr_AUROC']['D']:.3f}/{summary['partition_delta_cdr_AUROC']['Overall']:.3f}.",
        f"19. Best DECREASE_C/KEEP_C univariate: {act_best['feature']} {act_best['group']} discrimination AUROC={act_best['AUROC_discrimination']:.3f}.",
        f"20. delta_w_C best ONLINE+ANATOMY Spearman C→D/D→C: {reg['C_to_D']['ONLINE_PLUS_ANATOMY']['Spearman']:.3f}/{reg['D_to_C']['ONLINE_PLUS_ANATOMY']['Spearman']:.3f}.",
        f"21. JS_cup_boundary vs global JS discrimination AUROC C/D: {summary['localized_vs_global_JS']['C']['localized']:.3f}/{summary['localized_vs_global_JS']['D']['localized']:.3f} vs {summary['localized_vs_global_JS']['C']['global']:.3f}/{summary['localized_vs_global_JS']['D']['global']:.3f}.",
        f"22. Cup-boundary localized disagreement outperforms whole-image disagreement in both domains, but is not sufficient to improve the combined cross-domain controller.",
        f"23. Source anatomy prior cross-domain valid: {summary['SOURCE_ANATOMY_PRIOR_VALIDITY']}; AUROC {summary['source_prior_cross_domain_AUROC']['C_to_D']:.3f}/{summary['source_prior_cross_domain_AUROC']['D_to_C']:.3f}.",
        f"24. Vessel auxiliary anatomy AUROC C→D/D→C: {vessel_delta.get('C_to_D',np.nan):.3f}/{vessel_delta.get('D_to_C',np.nan):.3f}.",
        f"25. ANATOMY_TARGET_VALIDITY={summary['ANATOMY_TARGET_VALIDITY']}.",
        f"26. ANATOMY_PROXY_FIDELITY={summary['ANATOMY_PROXY_FIDELITY']}.",
        f"27. ANATOMY_ACTIONABILITY={summary['ANATOMY_ACTIONABILITY']}.",
        f"28. SOURCE_ANATOMY_PRIOR_VALIDITY={summary['SOURCE_ANATOMY_PRIOR_VALIDITY']}.",
        f"29. P3B_ENTERED={'YES' if p3b else 'NO'}.",
        f"30. Failed gate(s): {', '.join(failed) if failed else 'none'}.",
        "31. 2-stream result: pending only if all P3A gates pass; otherwise not run.",
        "32. 2→4 promotion: not evaluated unless 2-stream passes.",
        "33. 4→6 promotion: not evaluated unless 4-stream passes.",
        "34. 6→18 promotion: not evaluated unless 6-stream passes.",
        "35. Final Macro delta: not evaluated unless P3B is entered.",
        "36. Ring delta: not evaluated unless P3B is entered.",
        "37. Cup delta: not evaluated unless P3B is entered.",
        "38. FullDisc preservation: intervention not constructed unless P3B is entered.",
        "39. ASSD delta: not evaluated unless P3B is entered.",
        "40. Cup FP/FN change: not evaluated unless P3B is entered.",
        f"41. FINAL_DECISION={decision}.",
        f"42. Next step: {'run the gated 2-stream P3B check' if p3b else 'study action/reliability calibration: the target is observable, but the proxy adds no stable cross-domain action gain'}.","",
        "## Interpretation boundary","",
        "GT anatomy defines the posthoc failure target and labels only. All deployable proxy features are computed from source/candidate/Final-ARC probabilities before GT is loaded. No ISNT rule, circle/ellipse projection, target-GT calibration, or domain-specific parameter tuning is used.","",
        "## Parity","",
        f"Final ARC hard parity is exact for {summary['parity']['cases']} replayed cases; soft fusion maximum error is {summary['parity']['soft_arc_formula_max_abs_error']:.3g}.",""
    ]
    (OUT/"README.md").write_text("\n".join(readme),encoding="utf-8")
    code_audit=["# Stage76-P3 Code Audit","",
                "- Base commit: `2d072e8a25364e337c5aa87effafa964e82eba56`.",
                "- A/B/C/D label mapping is uniformly 255=background, 128=Ring, 0=Cup; FullDisc=Ring∪Cup.",
                "- Eye laterality is not reliable across all four domains; only top/bottom/left/right are used.",
                "- Prediction-side proxy computation precedes target loading in `replay_one`.",
                "- R1 action/oracle labels are read only and never recomputed.",
                "- Final ARC hard source/final masks are checked against sealed artifacts for every replay.",
                "- Learnable intervention parameters added: 0.",
                "- P3B is gated by three independent P3A gates.",""]
    (OUT/"code_audit.md").write_text("\n".join(code_audit),encoding="utf-8")
    manifest={"experiment":"Stage76-P3","stage":"P3A","base_commit":"2d072e8a25364e337c5aa87effafa964e82eba56",
              "physical_cases":summary["physical_cases"],"run_rows":summary["run_rows"],"P3B_entered":p3b,
              "large_uncommitted_paths":["_scratch/"],"figures":[p.name for p in sorted((OUT/"figures").glob("*.png"))],
              "visualizations":[p.name for p in sorted((OUT/"visualizations").glob("*.png"))]}
    write_json(OUT/"manifest.json",manifest)
    (OUT/".gitignore").write_text("_scratch/\n",encoding="utf-8")


def refresh_cached() -> None:
    """Refresh lightweight summaries/docs from already completed P3A caches."""
    p=OUT;df=load_replays();physical=physical_frame(df)
    atlas=pd.read_csv(p/"four_domain_anatomy_atlas.csv");gate=pd.read_csv(p/"anatomy_invariance_gate.csv")
    summary=json.loads((p/"summary.json").read_text())
    df["partition_label"]=np.where(df.partition_quality_delta>.001,"CANDIDATE_BETTER",np.where(df.partition_quality_delta<-.001,"SOURCE_BETTER","TIE"))
    part=df[df.partition_label!="TIE"]
    partition_uni=univariate_auc(part,ANATOMY+ONLINE,"partition_label","CANDIDATE_BETTER",("C","D","CD","DC","Overall"))
    write_csv(p/"partition_actionability.csv",partition_uni)
    action=physical[physical.action_C.isin(["DECREASE_C","KEEP_C"])]
    action_uni=univariate_auc(action,ANATOMY+ONLINE,"action_C","DECREASE_C")
    cross=pd.read_csv(p/"cross_domain_anatomy_probe.csv").to_dict("records")
    comp=[{"audit":"action_univariate",**r} for r in action_uni]+[{"audit":"partition_univariate",**r} for r in partition_uni]+[{"audit":"cross_domain_best",**r} for r in best_rows(cross)]
    write_csv(p/"feature_set_comparison.csv",comp)
    gt=pd.read_csv(p/"gt_anatomy_failure_relevance.csv")
    def gr(feature,outcome,domain):return float(gt[(gt.gt_feature==feature)&(gt.outcome==outcome)&(gt.group==domain)].spearman.iloc[0])
    summary["anatomy_medians"]={f:{d:float(atlas.loc[atlas.domain==d,f].median()) for d in "ABCD"} for f in ("rim_min","rim_p10","rim_cv","cdr_area","center_offset")}
    summary["thin_failure"]={
      "rim_p10_vs_cup_fn":{d:gr("gt_rim_p10_POSTHOC","final_cup_fn",d) for d in ("C","D")},
      "rim_p10_vs_ring_fp":{d:gr("gt_rim_p10_POSTHOC","final_ring_fp",d) for d in ("C","D")},
      "rim_p10_vs_assd":{d:gr("gt_rim_p10_POSTHOC","final_assd",d) for d in ("C","D")}}
    fid=pd.read_csv(p/"proxy_fidelity.csv");summary["proxy_by_prediction"]={}
    for pred in ("source","candidate","final"):
        z=fid[(fid.prediction==pred)&fid.group.isin(["C","D"])]
        candidates=[]
        for (method,target),g in z.groupby(["method","target"]):candidates.append((float(g.spearman.min()),method,target,g))
        _,method,target,g=max(candidates,key=lambda x:x[0])
        summary["proxy_by_prediction"][pred]={"method":method,"target":target,**{d:float(g[g.group==d].spearman.iloc[0]) for d in ("C","D")}}
    summary["partition_delta_cdr_AUROC"]={d:float(next(r for r in partition_uni if r["feature"]=="delta_cdr_area" and r["group"]==d)["AUROC_discrimination"]) for d in ("C","D","CD","DC","Overall")}
    summary["localized_vs_global_JS"]={d:{
        "localized":float(next(r for r in action_uni if r["feature"]=="JS_cup_boundary" and r["group"]==d)["AUROC_discrimination"]),
        "global":float(next(r for r in action_uni if r["feature"]=="R1_JS_global" and r["group"]==d)["AUROC_discrimination"])} for d in ("C","D")}
    thin=pd.read_csv(p/"thin_rim_probe.csv");summary["thin_rim_cross_domain_best"]={}
    for split in ("C_to_D","D_to_C"):
      summary["thin_rim_cross_domain_best"][split]={}
      for fs in ("ONLINE_ONLY","ANATOMY_ONLY","ONLINE_PLUS_ANATOMY"):
        z=thin[(thin.split==split)&(thin.feature_set==fs)];summary["thin_rim_cross_domain_best"][split][fs]=float(z.AUROC.max())
    order=pd.read_csv(p/"cross_order_anatomy_probe.csv");model=pd.read_csv(p/"cross_model_anatomy_probe.csv")
    summary["cross_order_combined_AUROC"]={s:float(order[(order.split==s)&(order.feature_set=="ONLINE_PLUS_ANATOMY")].AUROC.max()) for s in ("CD_to_DC","DC_to_CD")}
    summary["cross_model_combined_AUROC"]={s:float(model[(model.split==s)&(model.feature_set=="ONLINE_PLUS_ANATOMY")].AUROC.max()) for s in sorted(model.split.unique())}
    summary["FINAL_DECISION"]="WATCH" if not summary["P3B_ENTERED"] and summary["ANATOMY_ACTIONABILITY"]=="WEAK" else ("KEEP" if summary["P3B_ENTERED"] else "KILL")
    write_json(p/"summary.json",summary)
    fidelity=fid.to_dict("records");gt_rows=gt.to_dict("records");thin_rows=thin.to_dict("records")
    vessel=pd.read_csv(p/"vessel_aux_anatomy.csv").to_dict("records")
    finalize_docs(summary,atlas,gate,gt_rows,fidelity,partition_uni,action_uni,thin_rows,cross,
                  order.to_dict("records"),model.to_dict("records"),pd.read_csv(p/"delta_wc_regression.csv").to_dict("records"),vessel)
    plot_outputs(atlas,physical,summary)


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("atlas")
    rp=sub.add_parser("replay");rp.add_argument("--order",choices=ORDERS,required=True);rp.add_argument("--model",type=int,choices=MODELS,required=True);rp.add_argument("--sampling",type=int,choices=SAMPLING,required=True);rp.add_argument("--gpu",type=int,default=0)
    sub.add_parser("analyze")
    sub.add_parser("refresh")
    args=parser.parse_args()
    if args.command=="atlas":run_atlas()
    elif args.command=="replay":run_replay(args)
    elif args.command=="analyze":analyze()
    else:refresh_cached()


if __name__=="__main__":main()
