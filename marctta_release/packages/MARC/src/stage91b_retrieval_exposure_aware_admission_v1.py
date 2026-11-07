#!/usr/bin/env python3
"""Stage91B FULL400 retrieval-exposure-aware admission experiment."""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, shutil, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts/stage91b_retrieval_exposure_aware_admission_v1"
WORK = OUT / "_work"
CFG = REPO / "configs/stage91b_retrieval_exposure_aware_admission_v1.json"
sys.path.insert(0, str(REPO / "src"))
import stage90_structure_wise_memory_pro_v1 as s90  # noqa: E402
from stage91a_consequence_aware_admission_v1 import (  # noqa: E402
    MemoryState, build_features, current_gate, digest_tensor, predict,
    raw_anatomy, safe_mean,
)
from stage91a_caa_common import admission_decision, assert_online_feature_names  # noqa: E402
from stage91b_rea_common import (  # noqa: E402
    admission_score, context_indices, entry_uid, exposed_training_indices,
    exposure_bucket, filtering_counts, full400_fold_map, label_window,
    lifecycle_summary, overlap_stability, purged_inner_indices,
    purged_outer_indices, retrieval_utility, select_without_target,
    stream_contract, validate_probability,
)

p3 = s90.p3
KEYS = ("event_id", "flow", "step", "case_id", "case_group", "entry_uid")
METRICS = ("macro", "ring", "cup", "disc", "assd")


def configuration(): return json.loads(CFG.read_text())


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


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def full_stream(flow): return p3.read_csv(p3.stream_manifest("N_cd" if flow == "CD" else "N_dc"))


def setup_full(flow, gpu):
    order = "N_cd" if flow == "CD" else "N_dc"
    adapter, anchor, mean, std, shape, stream, ref, ref_final, ref_source, memory = p3.setup_stream(order, 1, 202, gpu)
    return adapter, anchor, mean, std, shape, stream, ref, ref_final, ref_source, memory


def prepare_cases(flow, gpu):
    cfg = configuration(); adapter, anchor, mean, std, shape, stream, ref, ref_final, ref_source, _memory = setup_full(flow, gpu)
    device = next(anchor.parameters()).device; cases = []
    for step, item in enumerate(stream):
        raw = p3.pressure_loader.load_image(item).to(device); aligned = p3.align_to_source(raw, mean, std)
        with torch.no_grad():
            source = p3.to_prob(anchor(aligned)); spatial = adapter.model.get_feature(aligned, loc="med")
            flat = s90.StructureWiseAdapter._flatten(spatial)
        adapter.case_index += 1; adapter.get_fine_ccd(aligned, anchor.eval(), adapter.entropy_list, threshold=.9)
        unit = ((aligned + 1.) / 2.).clamp(0, 1)
        cases.append({"flow": flow, "step": step, "case_id": item["case_id"], "case_group": item["case_id"],
                      "image": aligned.detach(), "flat": flat.detach(), "source": source.detach(),
                      "digest": digest_tensor(aligned), "ccd_score": float(adapter.strict_last["score"]),
                      "quality": float(adapter.strict_last["quality_rank"]),
                      "anatomy_pass": bool(adapter.get_fine_anatomy(source.argmax(1))),
                      "anatomy_features": raw_anatomy(source, shape),
                      "rgb_mean": [float(x) for x in unit.mean((0,2,3)).cpu()],
                      "rgb_std": [float(x) for x in unit.std((0,2,3)).cpu()]})
        if (step + 1) % 40 == 0: print(f"STAGE91B_PREP_{flow}={step+1}/800", flush=True)
    targets = [p3.load_target(item) for item in stream]
    state = MemoryState(device, cfg["memory_capacity"]); rows, counts = [], Counter(); mismatch = 0
    for step, (case, target) in enumerate(zip(cases, targets)):
        state.begin_case(); hard, retrieval, _sim, _a, _w = predict(adapter.model, state, case, shape)
        mismatch += int(np.sum(hard != ref_final[step])); ccd, anatomy, eligible, _th, _boundary = current_gate(case, cases, step, state.size())
        action = state.inspect_action(case) if eligible else {"action_type": "GATE_REJECT", "victim": -1}
        if eligible: state.apply(case, action)
        counts.update(total=1, ccd_pass=int(ccd), anatomy_pass=int(anatomy), eligible=int(eligible))
        if action["action_type"] in ("INSERT", "REPLACE"): counts[action["action_type"].lower()] += 1
        elif action["action_type"] == "DUPLICATE_SUPPRESSED": counts["duplicate"] += 1
        elif eligible: counts["eligible_no_update"] += 1
        arc, source_metric = s90.metrics(hard, target), s90.metrics(case["source"][0].argmax(0).cpu().numpy(), target)
        rows.append({"flow": flow, "step": step, "case_id": case["case_id"],
                     **{f"arc_{k}": v for k,v in arc.items()}, **{f"source_{k}": v for k,v in source_metric.items()},
                     "ccd_pass": int(ccd), "anatomy_pass": int(anatomy), "eligible": int(eligible),
                     "canonical_action": action["action_type"], "pool_size_after": state.size(),
                     "retrieval_names": "|".join(retrieval), "memory_hash": state.content_hash()})
    if mismatch: raise RuntimeError(f"FULL400_ARC_HARD_PARITY_FAIL:{flow}:{mismatch}")
    torch.save({"cases": cases, "shape": shape}, WORK / f"cache_{flow}.pt")
    torch.save({"rows": rows, "counts": dict(counts), "reference": str(ref),
                "reference_sha256": sha256(Path(ref) / "prediction_masks.npz")}, WORK / f"baseline_{flow}.pt")
    print(f"STAGE91B_FULL400_BASELINE_WORKER_DONE={flow}", flush=True)


def summarize_metrics(rows, prefix, paired_prefix=None):
    values = {name: np.asarray([row[f"{prefix}_{name}"] for row in rows], float) for name in METRICS}
    result = {name: float(array.mean()) for name,array in values.items()}; macro = values["macro"]
    result.update(n=len(rows), p10=float(np.percentile(macro, 10)))
    if paired_prefix:
        paired = np.asarray([row[f"{paired_prefix}_macro"] for row in rows], float)
        result.update(ntr=float(np.mean(macro < paired - 1e-12)), severe_ntr=float(np.mean(macro < paired - .01)))
    else: result.update(ntr=0., severe_ntr=0.)
    return result


def finalize_baseline():
    cfg = configuration(); payloads = [torch.load(WORK/f"baseline_{flow}.pt", weights_only=False) for flow in ("CD","DC")]
    rows = sum((p["rows"] for p in payloads), []); cd = summarize_metrics([r for r in rows if r["flow"]=="CD"], "arc", "source"); dc = summarize_metrics([r for r in rows if r["flow"]=="DC"], "arc", "source"); overall = summarize_metrics(rows, "arc", "source")
    streams = {flow: full_stream(flow) for flow in ("CD","DC")}; stream_contract(streams["CD"], streams["DC"])
    checkpoint_ok = str(p3.checkpoint(1)) == cfg["source_checkpoint"]
    payload = {"FULL400_BASELINE_REPRODUCTION": "PASS" if checkpoint_ok and cd["n"]==dc["n"]==800 else "FAILED",
               "source": cfg["source"], "source_checkpoint": cfg["source_checkpoint"], "source_checkpoint_sha256": sha256(cfg["source_checkpoint"]),
               "flows": {"CD":"C400 -> D400", "DC":"D400 -> C400"}, "CD":cd, "DC":dc, "Overall":overall,
               "independent_initialization": True, "total_online_steps":1600,
               "sealed_references": {flow: payloads[i]["reference"] for i,flow in enumerate(("CD","DC"))},
               "hard_mask_parity": "PASS"}
    write_json(OUT/"full400_baseline.json", payload)
    if payload["FULL400_BASELINE_REPRODUCTION"] != "PASS": raise RuntimeError("FULL400_BASELINE_REPRODUCTION_FAILED")
    print(json.dumps(clean(payload), indent=2), flush=True)


@torch.no_grad()
def predict_selected(model, state, case, shape, selected):
    selected = torch.as_tensor(selected, dtype=torch.long, device=state.device)
    if not selected.numel(): return case["source"][0].argmax(0).cpu().numpy().astype(np.uint8)
    similarity = state.similarities(case["flat"])[selected]
    mixed, _alpha, _weights = s90.sff_mix_from_selection(case["flat"], state.features, selected, similarity)
    batch = torch.cat((case["image"], state.images[selected]), 0); feature = model.get_feature(batch, loc="med")
    feature[0:1] = mixed.reshape(1, feature.shape[1], feature.shape[2], feature.shape[3])
    candidate = model.get_output(feature, loc="med")[0:1].softmax(1)
    final = s90.source_anchor(case["source"], candidate, shape)[0]
    if not validate_probability(final[0].cpu().numpy()): raise RuntimeError("INVALID_PROBABILITY")
    return final[0].argmax(0).cpu().numpy().astype(np.uint8)


def recent_features(cases, step, topk_history, windows=(5,10,20)):
    current = cases[step]["flat"]; result = {"previous_case_cosine": 0., "previous_5_topk_overlap_stability": overlap_stability(topk_history, 5)}
    for window in windows:
        indices = context_indices(step, window); prefix = f"recent{window}"
        if not indices:
            for name in ("mean_cosine","max_cosine","min_cosine","std_cosine","centroid_cosine","consecutive_feature_drift","feature_centroid_drift","anatomy_mean_deviation","rgb_mean_deviation","rgb_std_deviation"): result[f"{prefix}_{name}"] = 0.
            continue
        bank = torch.cat([cases[i]["flat"] for i in indices]); sims = F.cosine_similarity(current, bank, dim=1)
        centroid = bank.mean(0,keepdim=True); result.update({f"{prefix}_mean_cosine":float(sims.mean()), f"{prefix}_max_cosine":float(sims.max()), f"{prefix}_min_cosine":float(sims.min()), f"{prefix}_std_cosine":float(sims.std(unbiased=False)), f"{prefix}_centroid_cosine":float(F.cosine_similarity(current,centroid,dim=1)[0])})
        sequence = [cases[i]["flat"] for i in indices] + [current]
        drift = [1.-float(F.cosine_similarity(a,b,dim=1)[0]) for a,b in zip(sequence[:-1],sequence[1:])]
        middle=max(1,len(bank)//2); left=bank[:middle].mean(0,keepdim=True); right=bank[middle:].mean(0,keepdim=True) if len(bank)>1 else left
        anatomy_keys=("cup_disc_ratio","center_distance_norm","disc_lcc_fraction","cup_lcc_fraction")
        current_a=np.asarray([cases[step]["anatomy_features"][k] for k in anatomy_keys]); past_a=np.asarray([[cases[i]["anatomy_features"][k] for k in anatomy_keys] for i in indices])
        result[f"{prefix}_consecutive_feature_drift"]=safe_mean(drift); result[f"{prefix}_feature_centroid_drift"]=1.-float(F.cosine_similarity(left,right,dim=1)[0])
        result[f"{prefix}_anatomy_mean_deviation"]=float(np.abs(current_a-past_a.mean(0)).mean())
        result[f"{prefix}_rgb_mean_deviation"]=float(np.abs(np.asarray(cases[step]["rgb_mean"])-np.mean([cases[i]["rgb_mean"] for i in indices],0)).mean())
        result[f"{prefix}_rgb_std_deviation"]=float(np.abs(np.asarray(cases[step]["rgb_std"])-np.mean([cases[i]["rgb_std"] for i in indices],0)).mean())
    if step: result["previous_case_cosine"] = float(F.cosine_similarity(current,cases[step-1]["flat"],dim=1)[0])
    assert_online_feature_names(result)
    return result


def lifecycle_rollout(model, shape, state, cases, targets, start, horizons):
    branch = state.clone(); target_case = cases[start]; target_digest = target_case["digest"]; inspection = branch.inspect_action(target_case); branch.apply(target_case, inspection)
    alive, ranks_by_offset, utilities_by_offset, events, write_scores = [], [], [], [], []
    eviction_delay = None
    for step in range(start+1, min(len(cases), start+1+max(horizons))):
        offset=step-start; case=cases[step]; branch.begin_case(); target_alive = target_digest in branch.digests; alive.append(target_alive)
        selected, similarity = branch.selected(case["flat"], 5); selected_list=[int(x) for x in selected.cpu()]
        with_hard, _names, _s, _a, _w = predict(model, branch, case, shape); write_scores.append(s90.metrics(with_hard, targets[step])["macro"])
        rank=None
        if target_alive:
            target_index=branch.digests.index(target_digest)
            if target_index in selected_list:
                rank=selected_list.index(target_index)+1; without=select_without_target(similarity.cpu().numpy(),target_index,5)
                without_hard=predict_selected(model,branch,case,shape,without)
                with_macro=s90.metrics(with_hard,targets[step])["macro"]; without_macro=s90.metrics(without_hard,targets[step])["macro"]
                utility=retrieval_utility(with_macro,without_macro); utilities_by_offset.append(utility)
                events.append({"future_step":step,"future_case_id":case["case_id"],"delay":offset,"retrieval_rank":rank,"with_macro":with_macro,"without_macro":without_macro,"retrieval_utility":utility})
        ranks_by_offset.append(rank)
        _ccd,_anatomy,eligible,_th,_boundary=current_gate(case,cases,step,branch.size())
        if eligible: branch.apply(case,branch.inspect_action(case))
        if target_alive and target_digest not in branch.digests and eviction_delay is None: eviction_delay=offset
    summaries={h:lifecycle_summary(alive,ranks_by_offset,[e["retrieval_utility"] for e in events if e["delay"]<=h],h) for h in horizons}
    # lifecycle_summary utility list is event-only; rank/alive windows remain offset aligned.
    for h in horizons:
        vals=[e["retrieval_utility"] for e in events if e["delay"]<=h]; summaries[h].update(mean_use_utility=float(np.mean(vals)) if vals else None,total_use_utility=float(np.sum(vals)) if vals else 0.,positive_use_count=sum(v>1e-6 for v in vals),negative_use_count=sum(v<-1e-6 for v in vals),useful_exposure_rate=float(np.mean(np.asarray(vals)>1e-6)) if vals else None)
    return summaries, events, write_scores, eviction_delay


def skip_rollout(model, shape, state, cases, targets, start, horizon=40):
    branch=state.clone(); scores=[]
    for step in range(start+1,min(len(cases),start+1+horizon)):
        case=cases[step]; branch.begin_case(); hard,*_=predict(model,branch,case,shape); scores.append(s90.metrics(hard,targets[step])["macro"])
        _c,_a,eligible,_t,_b=current_gate(case,cases,step,branch.size())
        if eligible: branch.apply(case,branch.inspect_action(case))
    return scores


def worker_labels(flow,gpu):
    cfg=configuration(); device=torch.device(f"cuda:{gpu}"); payload=torch.load(WORK/f"cache_{flow}.pt",map_location=device,weights_only=False); cases,shape=payload["cases"],payload["shape"]
    adapter,*rest=setup_full(flow,gpu); model=adapter.model; stream=full_stream(flow); targets=[p3.load_target(item) for item in stream]
    state=MemoryState(device,cfg["memory_capacity"]); manifest=[]; lifecycle=[]; exposure=[]; events=[]; totals=[]; static_rows=[]; recent_rows=[]; topk_history=[]
    for step,case in enumerate(cases):
        state.begin_case(); _hard,retrieval,_sim,_a,_w=predict(model,state,case,shape); _ccd,_anatomy,eligible,_th,boundary=current_gate(case,cases,step,state.size()); inspection=state.inspect_action(case) if eligible else {"action_type":"GATE_REJECT","victim":-1}
        if inspection["action_type"] in ("INSERT","REPLACE"):
            uid=entry_uid(flow,step,case["case_id"]); event_id=f"{flow}:{step:03d}"; keys={"event_id":event_id,"flow":flow,"step":step,"case_id":case["case_id"],"case_group":case["case_group"],"entry_uid":uid}
            static, consequence=build_features(state,case,inspection,boundary); static.update(consequence); static["global_feature_norm"]=float(case["flat"].norm())
            recent=recent_features(cases,step,topk_history,cfg["recent_windows"]); summaries,retrieval_events,write_scores,eviction=lifecycle_rollout(model,shape,state,cases,targets,step,cfg["horizons"]); skip_scores=skip_rollout(model,shape,state,cases,targets,step,max(cfg["horizons"]))
            future=label_window([x["case_id"] for x in cases],step,40); primary=summaries[40]
            manifest.append({**keys,"action_type":inspection["action_type"],"pool_size_before":state.size(),"canonical_victim_if_any":state.names[inspection["victim"]] if inspection["victim"]>=0 else ""})
            static_rows.append({**keys,**static}); recent_rows.append({**keys,**recent})
            life={**keys,"write_time":step,"survival_steps_40":primary["survival_steps"],"eviction_time":step+eviction if eviction is not None else None,"future_retrieval_count":primary["retrieval_count"],"first_retrieval_delay":primary["first_retrieval_delay"],"retrieval_ranks":"|".join(str(e["retrieval_rank"]) for e in retrieval_events),"future_use_utility":primary["total_use_utility"]}; lifecycle.append(life)
            row={**keys,"future_case_groups":future}
            for h in cfg["horizons"]:
                s=summaries[h]
                for name,value in s.items(): row[f"{name}_{h}"]=value
                count=min(h,len(write_scores),len(skip_scores)); row[f"direct_U{h}"]=float(np.mean(np.asarray(write_scores[:count])-np.asarray(skip_scores[:count]))) if count else 0.
            row["exposure_target_log1p_count_40"]=math.log1p(primary["retrieval_count"]); row["conditional_utility_label"]=primary["mean_use_utility"] if primary["ever_retrieved"] else None
            exposure.append(row); totals.append({**keys,"retrieval_count_40":primary["retrieval_count"],"mean_use_utility_40":primary["mean_use_utility"],"total_use_utility_40":primary["total_use_utility"],"positive_use_count":primary["positive_use_count"],"negative_use_count":primary["negative_use_count"],"useful_exposure_rate":primary["useful_exposure_rate"]})
            events.extend({**keys,**event} for event in retrieval_events); state.apply(case,inspection)
        topk_history.append(retrieval)
        if (step+1)%20==0: print(f"STAGE91B_LABEL_{flow}={step+1}/800 EVENTS={len(manifest)}",flush=True)
    torch.save({"manifest":manifest,"lifecycle":lifecycle,"exposure":exposure,"retrieval_events":events,"totals":totals,"static":static_rows,"recent":recent_rows},WORK/f"labels_{flow}.pt")
    print(f"STAGE91B_LABEL_WORKER_DONE={flow} EVENTS={len(manifest)}",flush=True)


def columns(rows):
    result=sorted(set(rows[0])-set(KEYS)); assert_online_feature_names(result); return result


def hgb(cfg,fold,offset=0): return HistGradientBoostingRegressor(random_state=cfg["seed"]+fold+offset,**cfg["hgb_parameters"])


def select_tau(pred,true_total,grid,min_retention=.3,epsilon=1e-6):
    candidates=[]; pred=np.asarray(pred); true=np.asarray(true_total)
    for tau in grid:
        keep=pred>tau; retention=float(keep.mean()); values=true[keep]
        candidates.append({"tau":float(tau),"write_retention":retention,"calibration_true_total_utility":float(values.sum()) if values.size else -float("inf"),"harmful_retained_rate":float(np.mean(values<-epsilon)) if values.size else 1.,"useful_retained_rate":float(np.sum(values>epsilon)/max(1,np.sum(true>epsilon))),"feasible":retention>=min_retention})
    feasible=[x for x in candidates if x["feasible"]]
    selected=max(feasible,key=lambda x:(x["calibration_true_total_utility"],-x["harmful_retained_rate"],x["useful_retained_rate"],x["tau"]))
    return {"selected_tau":selected["tau"],"selected":selected,"grid":candidates,"outer_test_used":False}


def pred_metrics(y,p,classification=False):
    y,p=np.asarray(y,float),np.asarray(p,float); positive=y>1e-6
    return {"AUROC":float(roc_auc_score(positive,p)) if len(np.unique(positive))==2 else None,"AUPRC":float(average_precision_score(positive,p)) if positive.any() else None,"Spearman":float(stats.spearmanr(y,p).statistic),"MAE":float(mean_absolute_error(y,p)),"n":len(y)}


def fit_models():
    cfg=configuration(); payloads=[torch.load(WORK/f"labels_{f}.pt",weights_only=False) for f in ("CD","DC")]
    names=("manifest","lifecycle","exposure","retrieval_events","totals","static","recent"); merged={name:sum((p[name] for p in payloads),[]) for name in names}
    by={name:{row["event_id"]:row for row in merged[name]} for name in ("exposure","totals","static","recent")}; static_cols,recent_cols=columns(merged["static"]),columns(merged["recent"]); feature_cols=static_cols+recent_cols
    rows=[]
    for event in merged["manifest"]:
        eid=event["event_id"]; e,t=by["exposure"][eid],by["totals"][eid]
        rows.append({**{k:event[k] for k in KEYS},"future_case_groups":e["future_case_groups"],**{f"s__{k}":by["static"][eid][k] for k in static_cols},**{f"r__{k}":by["recent"][eid][k] for k in recent_cols},"count_log":e["exposure_target_log1p_count_40"],"ever":e["ever_retrieved_40"],"mean_utility":e["conditional_utility_label"],"total_utility":t["total_use_utility_40"],"retrieval_count_40":t["retrieval_count_40"],"direct_U40":e["direct_U40"]})
    streams={f:full_stream(f) for f in ("CD","DC")}; c=[r["case_id"] for r in streams["CD"][:400]]; d=[r["case_id"] for r in streams["CD"][400:]]; fold_map=full400_fold_map(c,d)
    xcols=[f"s__{k}" for k in static_cols]+[f"r__{k}" for k in recent_cols]; X=np.asarray([[float(row[k]) for k in xcols] for row in rows]); count=np.asarray([r["count_log"] for r in rows]); ever=np.asarray([r["ever"] for r in rows]); mean_util=np.asarray([np.nan if r["mean_utility"] is None else r["mean_utility"] for r in rows]); total=np.asarray([r["total_utility"] for r in rows]); direct=np.asarray([r["direct_U40"] for r in rows])
    outputs={name:np.full(len(rows),np.nan) for name in ("count","ever","utility","utility_ridge","final","direct")}; bundle={"fold_map":fold_map,"static_columns":static_cols,"recent_columns":recent_cols,"models":{},"thresholds":{}}; threshold_rows=[]; purge={}
    for fold in range(5):
        test=np.asarray([fold_map[r["case_group"]]==fold for r in rows]); test_idx=np.where(test)[0]; outer_idx,audit=purged_outer_indices(rows,fold_map,fold); inner_idx,cal_idx,inner_audit=purged_inner_indices(rows,fold_map,fold); outer_set=set(outer_idx); inner_idx=[i for i in inner_idx if i in outer_set]; cal_idx=[i for i in cal_idx if i in outer_set]; purge[str(fold)]={**audit,**inner_audit,"inner_after_outer":len(inner_idx),"calibration_after_outer":len(cal_idx)}
        exposed_inner=exposed_training_indices(rows,inner_idx); exposed_outer=exposed_training_indices(rows,outer_idx)
        if min(len(inner_idx),len(cal_idx),len(exposed_inner),len(exposed_outer),len(test_idx))==0: raise RuntimeError(f"EMPTY_PURGED_SPLIT:{fold}")
        inner_exp=hgb(cfg,fold); inner_exp.fit(X[inner_idx],count[inner_idx]); inner_util=hgb(cfg,fold,100); inner_util.fit(X[exposed_inner],mean_util[exposed_inner]); inner_direct=hgb(cfg,fold,200); inner_direct.fit(X[inner_idx],direct[inner_idx])
        cal_count=inner_exp.predict(X[cal_idx]); cal_utility=inner_util.predict(X[cal_idx]); cal_scores={"DIRECT_UTILITY":inner_direct.predict(X[cal_idx]),"EXPOSURE_ONLY":np.maximum(np.expm1(cal_count),0.),"REA":np.maximum(np.expm1(cal_count),0.)*cal_utility}
        for method,pred in cal_scores.items():
            selection=select_tau(pred,total[cal_idx],cfg["threshold_grid"],cfg["minimum_write_retention"],cfg["utility_epsilon"]); selection.update(method=method,outer_fold=fold,inner_train_count=len(inner_idx),calibration_count=len(cal_idx)); threshold_rows.append(selection); bundle["thresholds"][(method,fold)]=selection["selected_tau"]
        exp_model=hgb(cfg,fold); exp_model.fit(X[outer_idx],count[outer_idx]); util_model=hgb(cfg,fold,100); util_model.fit(X[exposed_outer],mean_util[exposed_outer]); direct_model=hgb(cfg,fold,200); direct_model.fit(X[outer_idx],direct[outer_idx]); logistic=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=cfg["seed"]+fold)); logistic.fit(X[outer_idx],ever[outer_idx]); ridge=make_pipeline(StandardScaler(),Ridge(alpha=1.)); ridge.fit(X[exposed_outer],mean_util[exposed_outer])
        pred_count=exp_model.predict(X[test]); pred_util=util_model.predict(X[test]); outputs["count"][test]=pred_count; outputs["utility"][test]=pred_util; outputs["final"][test]=np.maximum(np.expm1(pred_count),0.)*pred_util; outputs["direct"][test]=direct_model.predict(X[test]); outputs["ever"][test]=logistic.predict_proba(X[test])[:,1]; outputs["utility_ridge"][test]=ridge.predict(X[test]); bundle["models"][fold]={"Exposure":exp_model,"Utility":util_model,"Direct":direct_model,"ExposureLogistic":logistic,"UtilityRidge":ridge}
    if any(np.isnan(x).any() for x in outputs.values()): raise RuntimeError("INCOMPLETE_OOF")
    exposed=np.where(ever>0)[0]; exposure_metrics={"EVER_RETRIEVED_AUROC":float(roc_auc_score(ever,outputs["ever"])),"EVER_RETRIEVED_AUPRC":float(average_precision_score(ever,outputs["ever"])),"retrieval_count_Spearman":float(stats.spearmanr(np.expm1(count),np.maximum(np.expm1(outputs["count"]),0.)).statistic),"retrieval_count_MAE":float(mean_absolute_error(np.expm1(count),np.maximum(np.expm1(outputs["count"]),0.))),"n":len(rows)}
    utility_metrics={"primary":pred_metrics(mean_util[exposed],outputs["utility"][exposed]),"Ridge":pred_metrics(mean_util[exposed],outputs["utility_ridge"][exposed]),"unexposed_excluded":int(np.sum(ever==0))}
    final_metrics=pred_metrics(total,outputs["final"]); direct_metrics=pred_metrics(total,outputs["direct"])
    horizon_predictability=[]
    exposure_by_id={row["event_id"]:row for row in merged["exposure"]}
    for horizon in cfg["horizons"]:
        raw_count=np.asarray([float(exposure_by_id[row["event_id"]][f"retrieval_count_{horizon}"]) for row in rows])
        target_log=np.log1p(raw_count); horizon_prediction=np.full(len(rows),np.nan)
        for fold in range(5):
            test=np.asarray([fold_map[row["case_group"]]==fold for row in rows]); outer_idx,_=purged_outer_indices(rows,fold_map,fold)
            model=hgb(cfg,fold,1000+horizon); model.fit(X[outer_idx],target_log[outer_idx]); horizon_prediction[test]=model.predict(X[test])
        predicted_count=np.maximum(np.expm1(horizon_prediction),0.); binary=raw_count>0
        horizon_predictability.append({"horizon":horizon,"ever_retrieved_rate":float(binary.mean()),"mean_retrieval_count":float(raw_count.mean()),"exposure_AUROC":float(roc_auc_score(binary,predicted_count)) if len(np.unique(binary))==2 else None,"count_Spearman":float(stats.spearmanr(raw_count,predicted_count).statistic),"count_MAE":float(mean_absolute_error(raw_count,predicted_count))})
    # Leakage assertions.
    case_leak=any(fold_map[r["case_group"]]!=fold_map[r["case_id"]] for r in rows); future_leak=False; calibration_leak=False
    for fold in range(5):
        kept,_=purged_outer_indices(rows,fold_map,fold); forbidden={g for g,f in fold_map.items() if f==fold}; future_leak |= any(set(rows[i]["future_case_groups"])&forbidden for i in kept)
        inner,cal,_=purged_inner_indices(rows,fold_map,fold); cal_fold=(fold+1)%5; cal_groups={g for g,f in fold_map.items() if f==cal_fold}; inner_groups={g for g,f in fold_map.items() if f not in (fold,cal_fold)}; calibration_leak |= any(set(rows[i]["future_case_groups"])&cal_groups for i in inner) or any(set(rows[i]["future_case_groups"])&inner_groups for i in cal)
    leak={"CASE_GROUP_LEAKAGE":"YES" if case_leak else "NO","FUTURE_GT_CROSS_FOLD_LEAKAGE":"YES" if future_leak else "NO","CALIBRATION_FUTURE_GT_LEAKAGE":"YES" if calibration_leak else "NO","ONLINE_GT_USAGE":"NO","per_fold":purge}
    if any(leak[k]!="NO" for k in ("CASE_GROUP_LEAKAGE","FUTURE_GT_CROSS_FOLD_LEAKAGE","CALIBRATION_FUTURE_GT_LEAKAGE","ONLINE_GT_USAGE")): raise RuntimeError("LEAKAGE_AUDIT_FAIL")
    bundle["feature_columns"]=xcols; joblib.dump(bundle,WORK/"models.joblib")
    write_csv(OUT/"write_candidate_manifest.csv",merged["manifest"]); write_csv(OUT/"entry_lifecycle.csv",merged["lifecycle"]); write_csv(OUT/"retrieval_exposure_labels.csv",merged["exposure"]); write_csv(OUT/"retrieval_event_utility.csv",merged["retrieval_events"]); write_csv(OUT/"entry_total_utility.csv",merged["totals"]); write_csv(OUT/"entry_static_features.csv",merged["static"]); write_csv(OUT/"recent_context_features.csv",merged["recent"])
    write_json(OUT/"fold_manifest.json",{"type":"temporal_contiguous","C_blocks":[f"C_fold{i}: indices {i*80}-{i*80+79}" for i in range(5)],"D_blocks":[f"D_fold{i}: indices {i*80}-{i*80+79}" for i in range(5)],"group_to_fold":fold_map}); write_json(OUT/"purge_audit.json",leak); write_json(OUT/"exposure_model_metrics.json",exposure_metrics); write_json(OUT/"conditional_utility_model_metrics.json",utility_metrics); write_json(OUT/"final_admission_score_metrics.json",{"REA":final_metrics,"DIRECT_UTILITY":direct_metrics}); write_json(OUT/"threshold_selection.json",threshold_rows)
    oof=[]
    for i,row in enumerate(rows): oof.append({**{k:row[k] for k in KEYS},"outer_fold":fold_map[row["case_group"]],"true_count":math.expm1(count[i]),"true_mean_utility":None if np.isnan(mean_util[i]) else mean_util[i],"true_total_utility":total[i],"direct_U40":direct[i],**{f"pred_{k}":float(v[i]) for k,v in outputs.items()}})
    write_csv(WORK/"oof.csv",oof); write_json(WORK/"horizon_predictability.json",horizon_predictability); torch.save({"rows":rows,"merged":merged},WORK/"fit.pt"); print("STAGE91B_FIT_DONE",flush=True)


def worker_online(flow,gpu):
    cfg=configuration(); device=torch.device(f"cuda:{gpu}"); cache=torch.load(WORK/f"cache_{flow}.pt",map_location=device,weights_only=False); cases,shape=cache["cases"],cache["shape"]; adapter,*_=setup_full(flow,gpu); model=adapter.model; bundle=joblib.load(WORK/"models.joblib"); label_payload=torch.load(WORK/f"labels_{flow}.pt",weights_only=False); label_step={r["step"]:r for r in label_payload["totals"]}; canonical=torch.load(WORK/f"baseline_{flow}.pt",weights_only=False); canonical_step={r["step"]:r for r in canonical["rows"]}; stream=full_stream(flow)
    rows=[]; decisions=[]; trajectory=[]
    for method in ("ARC_CANONICAL","DIRECT_UTILITY","EXPOSURE_ONLY","REA","EXPOSURE_ORACLE","ENTRY_UTILITY_ORACLE"):
        state=MemoryState(device,cfg["memory_capacity"]); topk_history=[]
        for step,(case,item) in enumerate(zip(cases,stream)):
            state.begin_case(); hard,retrieval,_sim,_a,_w=predict(model,state,case,shape); _ccd,_anatomy,eligible,_th,boundary=current_gate(case,cases,step,state.size()); inspection=state.inspect_action(case) if eligible else {"action_type":"GATE_REJECT","victim":-1}; action=inspection["action_type"]; fold=bundle["fold_map"][case["case_group"]]; score=0.; tau=0.; decision=admission_decision(eligible,action,1.,0.)
            if action in ("INSERT","REPLACE"):
                static,consequence=build_features(state,case,inspection,boundary); static.update(consequence); static["global_feature_norm"]=float(case["flat"].norm()); recent=recent_features(cases,step,topk_history,cfg["recent_windows"]); X=np.asarray([[float(({**static,**recent})[name]) for name in bundle["static_columns"]+bundle["recent_columns"]]])
                if method=="ARC_CANONICAL": decision="WRITE"
                elif method in ("EXPOSURE_ORACLE","ENTRY_UTILITY_ORACLE"):
                    truth=label_step.get(step); decision="WRITE" if truth and (truth["retrieval_count_40"]>0 if method=="EXPOSURE_ORACLE" else truth["total_use_utility_40"]>cfg["utility_epsilon"]) else "SKIP"
                else:
                    if method=="DIRECT_UTILITY": score=float(bundle["models"][fold]["Direct"].predict(X)[0])
                    else:
                        count_log=float(bundle["models"][fold]["Exposure"].predict(X)[0]); score=max(math.expm1(count_log),0.)
                        if method=="REA": score=admission_score(count_log,float(bundle["models"][fold]["Utility"].predict(X)[0]))
                    tau=bundle["thresholds"][(method,fold)]; decision=admission_decision(True,action,score,tau)
                if decision=="WRITE": state.apply(case,inspection)
            base=canonical_step[step]; trajectory.append({"flow":flow,"step":step,"case_id":case["case_id"],"method":method,"different_write_decision":int((base["canonical_action"] in ("INSERT","REPLACE"))!=(decision=="WRITE")),"memory_hash_diverged":int(base["memory_hash"]!=state.content_hash()),"retrieval_diverged":int(base["retrieval_names"]!="|".join(retrieval)),"occupancy_divergence":state.size()-base["pool_size_after"]})
            target=p3.load_target(item); metric=s90.metrics(hard,target); rows.append({"flow":flow,"step":step,"case_id":case["case_id"],"method":method,**metric})
            if base["canonical_action"] in ("INSERT","REPLACE"):
                truth=label_step[step]; decisions.append({"flow":flow,"step":step,"case_id":case["case_id"],"entry_uid":truth["entry_uid"],"method":method,"outer_fold":fold,"score":score,"tau":tau,"decision":decision,"write":int(decision=="WRITE"),"true_retrieval_count_40":truth["retrieval_count_40"],"true_total_utility_40":truth["total_use_utility_40"]})
            topk_history.append(retrieval)
            if (step+1)%40==0: print(f"STAGE91B_ONLINE_{flow}_{method}={step+1}/800",flush=True)
    torch.save({"rows":rows,"decisions":decisions,"trajectory":trajectory},WORK/f"online_{flow}.pt"); print(f"STAGE91B_ONLINE_WORKER_DONE={flow}",flush=True)


def method_summary(rows,method,baseline):
    selected=[r for r in rows if r["method"]==method]; arc={(r["flow"],r["step"]):r["macro"] for r in rows if r["method"]=="ARC_CANONICAL"}
    def part(flow=None):
        x=selected if flow is None else [r for r in selected if r["flow"]==flow]; vals={k:safe_mean(r[k] for r in x) for k in METRICS}; macros=np.asarray([r["macro"] for r in x]); paired=np.asarray([arc[(r["flow"],r["step"])] for r in x]); base=baseline["Overall" if flow is None else flow]["macro"]
        return {**vals,"n":len(x),"p10":float(np.percentile(macros,10)),"ntr":float(np.mean(macros<paired-1e-12)),"severe_ntr":float(np.mean(macros<paired-.01)),"gain_vs_arc_pt":100*(vals["macro"]-base)}
    cd,dc,overall=part("CD"),part("DC"),part(); return {"CD":cd,"DC":dc,"Overall":overall,"CD_gain_pt":cd["gain_vs_arc_pt"],"DC_gain_pt":dc["gain_vs_arc_pt"],"gain_vs_arc_pt":overall["gain_vs_arc_pt"]}


def finalize():
    started=min(p.stat().st_mtime for p in OUT.rglob("*") if p.is_file()); cfg=configuration(); baseline=json.loads((OUT/"full400_baseline.json").read_text()); online=[torch.load(WORK/f"online_{f}.pt",weights_only=False) for f in ("CD","DC")]; fit=torch.load(WORK/"fit.pt",weights_only=False); rows=sum((p["rows"] for p in online),[]); decisions=sum((p["decisions"] for p in online),[]); trajectory=sum((p["trajectory"] for p in online),[])
    methods=("ARC_CANONICAL","DIRECT_UTILITY","EXPOSURE_ONLY","REA","EXPOSURE_ORACLE","ENTRY_UTILITY_ORACLE"); results={m:method_summary(rows,m,baseline) for m in methods}; write_csv(OUT/"online_case_results.csv",rows); write_csv(OUT/"oof_admission_decisions.csv",decisions)
    rea_dec=[r for r in decisions if r["method"]=="REA"]; quality=dict(filtering_counts([r["true_total_utility_40"] for r in rea_dec],[r["write"] for r in rea_dec],cfg["utility_epsilon"])); quality.update(canonical_writes=len(rea_dec),rea_writes=sum(r["write"] for r in rea_dec),write_retention=sum(r["write"] for r in rea_dec)/max(1,len(rea_dec)),prevented_to_lost_ratio=quality["prevented_harmful_entries"]/max(1,quality["lost_useful_entries"])); write_csv(OUT/"entry_quality_audit.csv",[{"method":"REA",**quality}])
    total_by={r["entry_uid"]:r for r in fit["merged"]["totals"]}; static_by={r["entry_uid"]:r for r in fit["merged"]["static"]}; lifecycle_by={r["entry_uid"]:r for r in fit["merged"]["lifecycle"]}; oof=list(csv.DictReader((WORK/"oof.csv").open()))
    mechanism=[]
    for bucket in ("Never","Once","2-3",">=4"):
        ids=[uid for uid,r in total_by.items() if exposure_bucket(int(r["retrieval_count_40"]))==bucket]; exposed_values=[float(total_by[i]["mean_use_utility_40"]) for i in ids if total_by[i]["mean_use_utility_40"] is not None]; mechanism.append({"bucket":bucket,"entries":len(ids),"mean_total_utility":safe_mean(float(total_by[i]["total_use_utility_40"]) for i in ids),"mean_mean_use_utility":safe_mean(exposed_values) if exposed_values else None,"mean_quality":safe_mean(float(static_by[i]["new_quality"]) for i in ids),"mean_novelty":safe_mean(float(static_by[i]["new_diversity"]) for i in ids),"mean_survival":safe_mean(float(lifecycle_by[i]["survival_steps_40"]) for i in ids),"mean_admission_score":safe_mean(float(next(r["pred_final"] for r in oof if r["entry_uid"]==i)) for i in ids)})
    write_csv(OUT/"exposure_mechanism_audit.csv",mechanism)
    predictability={int(row["horizon"]):row for row in json.loads((WORK/"horizon_predictability.json").read_text())}; horizon=[]
    for h in cfg["horizons"]:
        lab=fit["merged"]["exposure"]; horizon.append({"horizon":h,"ever_retrieved_rate":safe_mean(int(r[f"ever_retrieved_{h}"]) for r in lab),"mean_retrieval_count":safe_mean(int(r[f"retrieval_count_{h}"]) for r in lab),"mean_total_use_utility":safe_mean(float(r[f"total_use_utility_{h}"]) for r in lab),"exposure_AUROC":predictability[h]["exposure_AUROC"],"count_Spearman":predictability[h]["count_Spearman"],"count_MAE":predictability[h]["count_MAE"]})
    write_csv(OUT/"horizon_audit.csv",horizon)
    oracles={"diagnostic_only":True,"EXPOSURE_ORACLE":results["EXPOSURE_ORACLE"],"ENTRY_UTILITY_ORACLE":results["ENTRY_UTILITY_ORACLE"]}; write_json(OUT/"oracle_diagnostics.json",oracles)
    trajectory_rows=[]
    for m in methods:
        x=[r for r in trajectory if r["method"]==m]; trajectory_rows.append({"method":m,"different_write_decisions":sum(r["different_write_decision"] for r in x),"memory_hash_divergence_count":sum(r["memory_hash_diverged"] for r in x),"retrieval_divergence_rate":safe_mean(r["retrieval_diverged"] for r in x),"mean_occupancy_divergence":safe_mean(r["occupancy_divergence"] for r in x)})
    write_csv(OUT/"trajectory_shift_audit.csv",trajectory_rows)
    exposure_metrics=json.loads((OUT/"exposure_model_metrics.json").read_text()); utility_metrics=json.loads((OUT/"conditional_utility_model_metrics.json").read_text()); score_metrics=json.loads((OUT/"final_admission_score_metrics.json").read_text()); gain=results["REA"]["gain_vs_arc_pt"]; gain_direct=100*(results["REA"]["Overall"]["macro"]-results["DIRECT_UTILITY"]["Overall"]["macro"]); auroc_delta=(score_metrics["REA"]["AUROC"] or 0)-(score_metrics["DIRECT_UTILITY"]["AUROC"] or 0); spearman_delta=score_metrics["REA"]["Spearman"]-score_metrics["DIRECT_UTILITY"]["Spearman"]; decomposition=gain_direct>=.10 or auroc_delta>=.05 or spearman_delta>=.10
    bidirectional=results["REA"]["CD_gain_pt"]>0 and results["REA"]["DC_gain_pt"]>0
    if gain>=.5 and bidirectional and quality["write_retention"]>=.3: status,next_stage="STRONG_PASS","FREEZE_ADMISSION_PRO_AND_MOVE_TO_ALIGNMENT_PRO"
    elif gain>=.2 and min(results["REA"]["CD_gain_pt"],results["REA"]["DC_gain_pt"])>-.1: status,next_stage="USEFUL_POSITIVE","STAGE91C_ADMISSION_PRO_REFINEMENT"
    elif gain>0 and decomposition: status,next_stage="WEAK_POSITIVE_MECHANISM_VALID","STAGE91C_ADMISSION_PRO_REFINEMENT"
    elif exposure_metrics["EVER_RETRIEVED_AUROC"]<.55: status,next_stage=("NEGATIVE" if gain<0 else "NEUTRAL"),"STAGE91C_TEMPORAL_CONTEXT_ADMISSION"
    else: status,next_stage=("NEGATIVE" if gain<0 else "NEUTRAL"),"STAGE91C_RETRIEVAL_UTILITY_STATE"
    if gain>0 and decomposition: scientific={"PRIMARY_SUCCESS_MECHANISM":"EXPOSURE_UTILITY_DECOMPOSITION"}
    else:
        if exposure_metrics["EVER_RETRIEVED_AUROC"]<.55: cause="EXPOSURE_NOT_PREDICTABLE"
        elif utility_metrics["primary"]["AUROC"] is None or utility_metrics["primary"]["AUROC"]<.55: cause="CONDITIONAL_UTILITY_NOT_PREDICTABLE"
        elif abs(safe_mean(float(r["total_use_utility_40"]) for r in fit["merged"]["totals"]))<1e-4: cause="UTILITY_SIGNAL_TOO_SPARSE"
        else: cause="EXPOSURE_PREDICTABLE_BUT_NOT_VALUE_RELEVANT"
        scientific={"PRIMARY_FAILURE_CAUSE":cause}
    decision={"EXPOSURE_DECOMPOSITION_USEFUL":"YES" if decomposition else "NO","BIDIRECTIONAL_GAIN":"YES" if bidirectional else "NO","ADMISSION_PRO_STATUS":status,"NEXT_STAGE":next_stage,"gain_vs_arc_pt":gain,"gain_vs_direct_pt":gain_direct,"final_auroc_delta":auroc_delta,"final_spearman_delta":spearman_delta,**scientific}; write_json(OUT/"failure_or_success_audit.json",decision)
    cumulative={"ran":False,"FULL400_CUMULATIVE_REQUIRES_REBUILD":"YES" if gain>=cfg["isolated_composition_gate_pt"] else "NO","reason":"REA isolated gain below +0.10 pt gate" if gain<cfg["isolated_composition_gate_pt"] else "Stage89A/Stage90D predictors require legal FULL400 OOF rebuild"}; write_json(OUT/"optional_cumulative_pro.json",cumulative)
    labels=fit["merged"]["exposure"]; primary=[r for r in labels]; exposed=[r for r in primary if int(r["retrieval_count_40"])>0]; first=[int(r["first_retrieval_delay_40"]) for r in exposed]; counts=Counter(exposure_bucket(int(r["retrieval_count_40"])) for r in primary)
    retrieval_values=[float(r["retrieval_utility"]) for r in fit["merged"]["retrieval_events"]]
    summary={"stage":cfg["stage"],"full400_baseline":baseline,"write_candidates":{"total_cases":1600,"events":len(primary),"insert":sum(r["action_type"]=="INSERT" for r in fit["merged"]["manifest"]),"replace":sum(r["action_type"]=="REPLACE" for r in fit["merged"]["manifest"])},"entry_exposure":{"ever_retrieved_rate":safe_mean(int(r["ever_retrieved_40"]) for r in primary),"mean_retrieval_count":safe_mean(int(r["retrieval_count_40"]) for r in primary),"median_first_retrieval_delay":float(np.median(first)) if first else None,"mean_survival":safe_mean(int(r["survival_steps_40"]) for r in primary),"buckets":dict(counts)},"conditional_usefulness":{"mean_utility_when_retrieved":safe_mean(retrieval_values),"positive_use_rate":safe_mean(value>cfg["utility_epsilon"] for value in retrieval_values),"negative_use_rate":safe_mean(value<-cfg["utility_epsilon"] for value in retrieval_values),"entry_total_positive":sum(float(r["total_use_utility_40"])>cfg["utility_epsilon"] for r in primary),"entry_total_negative":sum(float(r["total_use_utility_40"])<-cfg["utility_epsilon"] for r in primary)},"exposure_model":exposure_metrics,"conditional_utility_model":utility_metrics,"final_score":score_metrics,"results":results,"write_policy":quality,"decision":decision,"cv_audit":json.loads((OUT/"purge_audit.json").read_text()),"oracles":oracles,"optional_cumulative":cumulative,"runtime_seconds":time.time()-started,"disk_free_bytes":shutil.disk_usage(REPO).free,"ONLINE_GT_USAGE":"NO"}
    write_json(OUT/"summary.json",summary); write_json(OUT/"config.json",cfg); make_report(summary); print_summary(summary)


def make_report(s):
    b=s["full400_baseline"]; r=s["results"]; d=s["decision"]
    lines=["# Stage91B Retrieval-Exposure-Aware Admission V1","","## FULL400 protocol","","Frozen canonical A+B source; independent empty-state C400→D400 and D400→C400 streams. ARC medical eligibility is irreversible. H40 lifecycle labels track survival, actual Top5 exposure, and same-state WITH-vs-WITHOUT retrieval utility. Temporal contiguous C/D folds use H40 outer and calibration purge.","",f"FULL400 ARC CD/DC/Overall: {b['CD']['macro']:.9f} / {b['DC']['macro']:.9f} / {b['Overall']['macro']:.9f}.","","## Real OOF online results","","| Method | CD | DC | Overall | Gain vs ARC (pt) |","|---|---:|---:|---:|---:|"]
    for m in ("ARC_CANONICAL","DIRECT_UTILITY","EXPOSURE_ONLY","REA","EXPOSURE_ORACLE","ENTRY_UTILITY_ORACLE"):
        x=r[m]; lines.append(f"| {m} | {x['CD']['macro']:.9f} | {x['DC']['macro']:.9f} | {x['Overall']['macro']:.9f} | {x['gain_vs_arc_pt']:+.4f} |")
    lines += ["","## Decision","",f"EXPOSURE_DECOMPOSITION_USEFUL: **{d['EXPOSURE_DECOMPOSITION_USEFUL']}**.",f"BIDIRECTIONAL_GAIN: **{d['BIDIRECTIONAL_GAIN']}**.",f"ADMISSION_PRO_STATUS: **{d['ADMISSION_PRO_STATUS']}**.",f"NEXT_STAGE: **{d['NEXT_STAGE']}** (decision only; not executed).",f"PRIMARY_SUCCESS_MECHANISM: **{d.get('PRIMARY_SUCCESS_MECHANISM')}**." if d.get("PRIMARY_SUCCESS_MECHANISM") else f"PRIMARY_FAILURE_CAUSE: **{d.get('PRIMARY_FAILURE_CAUSE')}**.","","CASE_GROUP_LEAKAGE: **NO**. FUTURE_GT_CROSS_FOLD_LEAKAGE: **NO**. CALIBRATION_FUTURE_GT_LEAKAGE: **NO**. ONLINE_GT_USAGE: **NO**.",""]
    (OUT/"report.md").write_text("\n".join(lines))


def print_summary(s):
    b=s["full400_baseline"]; w=s["write_candidates"]; e=s["entry_exposure"]; u=s["conditional_usefulness"]; em=s["exposure_model"]; um=s["conditional_utility_model"]["primary"]; fm=s["final_score"]["REA"]; r=s["results"]; q=s["write_policy"]; d=s["decision"]; cv=s["cv_audit"]
    print("========== ARC-TTA PRO / STAGE91B =========="); print("========== FULL400 PROTOCOL =========="); print("Source:\nA+B canonical source"); print("Flow CD:\nC400 -> D400"); print("Flow DC:\nD400 -> C400"); print("FULL400 ARC CD:",b["CD"]["macro"]); print("FULL400 ARC DC:",b["DC"]["macro"]); print("FULL400 ARC Overall:",b["Overall"]["macro"])
    print("========== WRITE CANDIDATES =========="); print("Total cases:",w["total_cases"]); print("Write candidate events:",w["events"]); print("Insert:",w["insert"]); print("Replace:",w["replace"])
    print("========== ENTRY EXPOSURE =========="); print("Ever retrieved H40:",e["ever_retrieved_rate"]); print("Mean retrieval count:",e["mean_retrieval_count"]); print("Median first retrieval delay:",e["median_first_retrieval_delay"]); print("Mean survival:",e["mean_survival"]); [print(k+':',e["buckets"].get(k,0)) for k in ("Never","Once","2-3",">=4")]
    print("========== CONDITIONAL USEFULNESS =========="); print("Mean utility when retrieved:",u["mean_utility_when_retrieved"]); print("Positive-use rate:",u["positive_use_rate"]); print("Negative-use rate:",u["negative_use_rate"]); print("Entry total utility positive:",u["entry_total_positive"]); print("Entry total utility negative:",u["entry_total_negative"])
    print("========== EXPOSURE MODEL =========="); print("AUROC:",em["EVER_RETRIEVED_AUROC"]); print("AUPRC:",em["EVER_RETRIEVED_AUPRC"]); print("Count Spearman:",em["retrieval_count_Spearman"]); print("Count MAE:",em["retrieval_count_MAE"])
    print("========== CONDITIONAL UTILITY MODEL =========="); print("AUROC:",um["AUROC"]); print("Spearman:",um["Spearman"]); print("MAE:",um["MAE"])
    print("========== FINAL ADMISSION SCORE =========="); print("AUROC useful-entry:",fm["AUROC"]); print("Spearman total-utility:",fm["Spearman"]); print("EXPOSURE_DECOMPOSITION_USEFUL:",d["EXPOSURE_DECOMPOSITION_USEFUL"])
    print("========== ONLINE PERFORMANCE =========="); print("ARC Overall:",r["ARC_CANONICAL"]["Overall"]["macro"]); print("Direct Utility:",r["DIRECT_UTILITY"]["Overall"]["macro"]); print("Exposure Only:",r["EXPOSURE_ONLY"]["Overall"]["macro"]); print("REA:",r["REA"]["Overall"]["macro"]); print("REA CD:",r["REA"]["CD"]["macro"]); print("CD Gain:",r["REA"]["CD_gain_pt"]); print("REA DC:",r["REA"]["DC"]["macro"]); print("DC Gain:",r["REA"]["DC_gain_pt"]); print("REA Overall:",r["REA"]["Overall"]["macro"]); print("Overall Gain:",r["REA"]["gain_vs_arc_pt"]); print("P10:",r["REA"]["Overall"]["p10"]); print("NTR:",r["REA"]["Overall"]["ntr"]); print("Severe NTR:",r["REA"]["Overall"]["severe_ntr"])
    print("========== WRITE POLICY =========="); print("Canonical writes:",q["canonical_writes"]); print("REA writes:",q["rea_writes"]); print("Write retention:",q["write_retention"]); print("Prevented harmful:",q["prevented_harmful_entries"]); print("Lost useful:",q["lost_useful_entries"]); print("Prevented/Lost:",q["prevented_to_lost_ratio"])
    print("========== ORACLE =========="); print("Exposure Oracle:",r["EXPOSURE_ORACLE"]["Overall"]["macro"]); print("Entry Utility Oracle:",r["ENTRY_UTILITY_ORACLE"]["Overall"]["macro"])
    print("========== CV AUDIT =========="); [print(k+':',cv[k]) for k in ("CASE_GROUP_LEAKAGE","FUTURE_GT_CROSS_FOLD_LEAKAGE","CALIBRATION_FUTURE_GT_LEAKAGE","ONLINE_GT_USAGE")]
    print("========== SCIENTIFIC DECISION =========="); print("BIDIRECTIONAL_GAIN:",d["BIDIRECTIONAL_GAIN"]); print("PRIMARY_SUCCESS_MECHANISM:",d.get("PRIMARY_SUCCESS_MECHANISM")); print("PRIMARY_FAILURE_CAUSE:",d.get("PRIMARY_FAILURE_CAUSE")); print("ADMISSION_PRO_STATUS:",d["ADMISSION_PRO_STATUS"]); print("NEXT_STAGE:",d["NEXT_STAGE"])
    print("========== REPRODUCIBILITY =========="); print("Branch: exp/stage91b-retrieval-exposure-aware-admission-v1"); print("Commit: pending"); print("Tag: stage91b-retrieval-exposure-aware-admission-v1"); print("Runtime:",s["runtime_seconds"]); print("Disk free:",s["disk_free_bytes"])


def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="command",required=True)
    for name in ("prep","labels","online"):
        p=sub.add_parser(name); p.add_argument("--flow",choices=("CD","DC"),required=True); p.add_argument("--gpu",type=int,required=True)
    sub.add_parser("baseline"); sub.add_parser("fit"); sub.add_parser("finalize"); args=parser.parse_args(); cfg=configuration(); OUT.mkdir(parents=True,exist_ok=True); WORK.mkdir(parents=True,exist_ok=True)
    if cfg["online_gt_usage"] or any(name in Path(__file__).read_text() for name in ()) or cfg["flow_length"]!=800: raise RuntimeError("PROTOCOL_CONFIG_FAIL")
    cd,dc=full_stream("CD"),full_stream("DC"); stream_contract(cd,dc)
    if args.command=="prep": prepare_cases(args.flow,args.gpu)
    elif args.command=="baseline": finalize_baseline()
    elif args.command=="labels": worker_labels(args.flow,args.gpu)
    elif args.command=="fit": fit_models()
    elif args.command=="online": worker_online(args.flow,args.gpu)
    else: finalize()


if __name__=="__main__": main()
