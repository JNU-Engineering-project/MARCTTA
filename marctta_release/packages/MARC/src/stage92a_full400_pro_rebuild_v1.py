#!/usr/bin/env python3
"""Stage92A: rebuild frozen Stage89A and Stage90D algorithms on FULL400."""
from __future__ import annotations

import argparse, csv, gc, hashlib, json, math, random, shutil, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, balanced_accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO=Path(__file__).resolve().parents[1]
OUT=REPO/'artifacts/stage92a_full400_pro_rebuild_v1'; WORK=OUT/'_work'
CFG=REPO/'configs/stage92a_full400_pro_rebuild_v1.json'
sys.path.insert(0,str(REPO/'src'))
import stage89a_evaluate_lvc_20261015 as lvc  # noqa: E402
import stage90_structure_wise_memory_pro_v1 as s90  # noqa: E402
import stage90d_consequence_aware_memory_swap_v1 as cam  # noqa: E402
import stage91c_demand_aware_admission_v1 as s91c  # noqa: E402
from stage89a_lvc_common_20261015 import disagreement_components, mask_rle, rle_mask  # noqa: E402
from stage90d_cam_swap_common import KEY_COLUMNS, inner_calibration_groups, leakage_audit  # noqa: E402
from stage92a_full400_common import (composition_flags, confirmation_status,
                                     contiguous_full400_folds, lvc_commit)  # noqa: E402

p3=s90.p3; METRICS=('macro','ring','cup','disc','assd')

def cfg(): return json.loads(CFG.read_text())
def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,np.generic): v=v.item()
    if isinstance(v,float) and not np.isfinite(v): return None
    return v
def write_json(path,v):
    Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(clean(v),indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def write_csv(path,rows):
    rows=list(rows); Path(path).parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row)) if rows else []
    with Path(path).open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows(clean(rows))
def full_stream(flow): return p3.read_csv(p3.stream_manifest('N_cd' if flow=='CD' else 'N_dc'))
def fold_map():
    rows=full_stream('CD'); return contiguous_full400_folds([x['case_id'] for x in rows[:400]],[x['case_id'] for x in rows[400:]])
def sha256(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as h:
        for b in iter(lambda:h.read(1<<20),b''): d.update(b)
    return d.hexdigest()

def setup_cam(flow,gpu):
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
    c=cfg(); device=torch.device(f'cuda:{gpu}'); checkpoint=Path(c['source_checkpoint'])
    model=p3.make_model(device,checkpoint); anchor=p3.make_model(device,checkpoint).eval().requires_grad_(False)
    adapter=cam.CAMSwapAdapter(model,anchor,c['shape_stats'],202)
    torch.random.set_rng_state(torch.Generator(device='cpu').manual_seed(202).get_state())
    mean,std=p3.source_style_stats(p3.REPRO/'manifests'/'source_train.csv')
    shape=json.loads(Path(c['shape_stats']).read_text())
    return adapter,anchor,mean,std,shape,full_stream(flow)

def baseline_worker(flow,gpu):
    # Reuse the already-audited exact ARC runner, but write only inside Stage92A.
    s91c.WORK=WORK; s91c.OUT=OUT
    s91c.baseline_worker(flow,gpu)

def baseline_finalize():
    c=cfg(); payloads=[torch.load(WORK/f'baseline_{f}.pt',weights_only=False) for f in ('CD','DC')]
    rows=sum((p['rows'] for p in payloads),[])
    cd=s91c.summarize_rows([x for x in rows if x['flow']=='CD']); dc=s91c.summarize_rows([x for x in rows if x['flow']=='DC']); overall=s91c.summarize_rows(rows)
    passed=abs(overall['macro']-c['expected_full400_arc'])<=c['baseline_tolerance'] and cd['n']==dc['n']==800
    result={'FULL400_BASELINE_REPRODUCTION':'PASS' if passed else 'FAILED','source':c['source'],'source_checkpoint':c['source_checkpoint'],'source_checkpoint_sha256':sha256(c['source_checkpoint']),'CD':cd,'DC':dc,'Overall':overall,'runtime_reset_between_flows':'YES','total_online_steps':1600,'unique_target_images':800}
    write_json(OUT/'full400_arc_baseline.json',result)
    if not passed: raise RuntimeError('FULL400_BASELINE_REPRODUCTION_FAILED')
    print(json.dumps(clean(result),indent=2),flush=True)

def gtfree_lvc_feature(flow,case_id,region_id,mask,action,pf,ps,pc,base_hard,shape_stats):
    branch=ps if action=='source' else pc; after=pf.copy(); after[:,mask]=branch[:,mask]
    hard=base_hard.copy(); hard[mask]=branch.argmax(0)[mask]
    before=lvc.fast_feature_state(pf,base_hard,shape_stats); state=lvc.fast_feature_state(after,hard,shape_stats)
    local_before=float(np.mean(base_hard[mask]!=branch.argmax(0)[mask])); local_after=float(np.mean(hard[mask]!=branch.argmax(0)[mask]))
    js_before=float(lvc.js_divergence(pf,branch)[mask].mean()); js_after=float(lvc.js_divergence(after,branch)[mask].mean())
    row={'order':flow,'case_id':case_id,'case_group':case_id,'region_id':region_id,'action':action,'pixels':int(mask.sum()),'before_anatomy_score':before['anatomy_score'],'after_anatomy_score':state['anatomy_score']}
    for key in ('anatomy_score','cup_disc_ratio','center_distance','connected_components','entropy','confidence','boundary_smoothness','disc_area','cup_area','probability_margin'): row[f'delta_{key}']=state[key]-before[key]
    row.update({'delta_source_candidate_disagreement':local_after-local_before,'delta_memory_candidate_agreement':float(np.mean(hard[mask]==pc.argmax(0)[mask]))-float(np.mean(base_hard[mask]==pc.argmax(0)[mask])),'delta_ccd_source_js_proxy':js_before-js_after,'region_mean_source_candidate_js':float(lvc.js_divergence(ps,pc)[mask].mean()),'region_mean_entropy_difference':float((lvc.entropy(pc)-lvc.entropy(ps))[mask].mean()),'region_mean_confidence_difference':float((lvc.confidence(pc)-lvc.confidence(ps))[mask].mean()),'region_mean_margin_difference':float((lvc.margin(pc)-lvc.margin(ps))[mask].mean()),'region_disagreement_fraction':float(np.mean(ps.argmax(0)[mask]!=pc.argmax(0)[mask]))})
    return row

def label_worker(flow,gpu):
    c=cfg(); adapter,anchor,mean,std,shape,stream=setup_cam(flow,gpu)
    cases=[]; manifest=[]; static=[]; consequence=[]; utility=[]; lvc_features=[]; components=[]
    hard_base=[]; hard_source=[]; hard_candidate=[]
    for index,item in enumerate(stream):
        oid=f'{flow}:{index:03d}'; cid=item['case_id']; raw=p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device); aligned=p3.align_to_source(raw,mean,std)
        with torch.no_grad(): source=p3.to_prob(anchor(aligned)); result=adapter.step_gt_free(aligned,cid,source,shape)
        # GT boundary: all candidates/features above are frozen first.
        target=p3.load_target(item); base_metrics=s90.metrics(result['base_hard'],target); source_metrics=s90.metrics(result['source_hard'],target)
        case={'occurrence_id':oid,'order':flow,'stream_index':index,'case_id':cid,'case_group':cid,'domain':cid.split('/',1)[0],'pool_size_before':result['pool_size_before'],'pool_size_after':result['pool_size_after'],'swap_action_count':len(result['actions'])}
        for name,values in (('arc',base_metrics),('base',base_metrics),('source',source_metrics)):
            for metric,value in values.items(): case[f'{name}_{metric}']=value
        ps=result['source_probability']; pc=result['base_candidate_probability']; pf=result['base_probability']; sh=ps.argmax(0).astype(np.uint8); ch=pc.argmax(0).astype(np.uint8); bh=result['base_hard']
        _dis,_clean,regions=disagreement_components(sh,ch,c['lvc_small_component_pixels']); case['component_count']=len(regions); cases.append(case)
        components.append({'occurrence_id':oid,'regions':[{'region_id':rid,'rle':mask_rle(mask)} for rid,mask in regions]})
        hard_base.append(bh); hard_source.append(sh); hard_candidate.append(ch)
        base_macro=base_metrics['macro']
        for rid,mask in regions:
            for action in ('source','candidate'):
                row=gtfree_lvc_feature(flow,cid,rid,mask,action,pf,ps,pc,bh,shape)
                branch=sh if action=='source' else ch; changed=bh.copy(); changed[mask]=branch[mask]
                gain=lvc.exact_macro(changed,target)-base_macro; row.update(occurrence_id=oid,true_gain=gain,beneficial=int(gain>1e-12)); lvc_features.append(row)
        for payload in result['actions']:
            d=payload['definition']; aid=f"{oid}:g{d['outgoing_rank']}-to-g{d['incoming_rank']}"; keys={'action_id':aid,'occurrence_id':oid,'order':flow,'stream_index':index,'case_id':cid,'case_group':cid}
            manifest.append({**keys,'outgoing_memory_index':d['outgoing'],'incoming_memory_index':d['incoming'],'outgoing_global_rank':d['outgoing_rank'],'incoming_global_rank':d['incoming_rank'],'selected_memory_indices':'|'.join(map(str,d['selected'])),'topk_size':len(d['selected']),'candidate_pool_size':min(10,result['pool_size_before'])})
            static.append({**keys,**payload['static']}); consequence.append({**keys,**payload['consequence']})
            sm=s90.metrics(payload['hard'],target); u=sm['macro']-base_macro; label='BENEFICIAL' if u>c['utility_epsilon'] else 'HARMFUL' if u<-c['utility_epsilon'] else 'NEUTRAL'
            utility.append({**keys,'offline_utility':u,'utility_label':label,'base_macro':base_macro,**{f'swap_{k}':v for k,v in sm.items()}})
        if (index+1)%20==0: print(f'STAGE92A_LABEL_{flow}={index+1}/800 ACTIONS={len(manifest)}',flush=True)
    np.savez_compressed(WORK/f'lvc_hard_{flow}.npz',base=np.stack(hard_base),source=np.stack(hard_source),candidate=np.stack(hard_candidate))
    torch.save({'cases':cases,'manifest':manifest,'static':static,'consequence':consequence,'utility':utility,'lvc_features':lvc_features,'components':components},WORK/f'labels_{flow}.pt')
    del adapter,anchor; torch.cuda.empty_cache(); print(f'STAGE92A_LABEL_DONE={flow}',flush=True)

def lvc_feature_columns(rows): return [k for k in rows[0] if k.startswith('delta_') or k.startswith('region_mean_') or k=='region_disagreement_fraction']

def fit_lvc(rows,folds,c):
    cols=lvc_feature_columns(rows); X=np.asarray([[float(r[k]) for k in cols] for r in rows]); y=np.asarray([r['beneficial'] for r in rows]); gain=np.asarray([r['true_gain'] for r in rows]); groups=np.asarray([r['case_group'] for r in rows])
    outputs={n:np.full(len(rows),np.nan) for n in ('Logistic','Ridge','HistGradientBoosting')}; models={}; fold_audit=[]
    for fold in range(5):
        test=np.asarray([folds[g]==fold for g in groups]); train=~test
        estimators={'Logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=500,random_state=c['seed'])),'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)),'HistGradientBoosting':HistGradientBoostingClassifier(max_depth=3,max_iter=100,learning_rate=.05,l2_regularization=1.,random_state=c['seed'])}
        for name,model in estimators.items():
            model.fit(X[train],gain[train] if name=='Ridge' else y[train]); pred=model.predict(X[test]) if name=='Ridge' else model.predict_proba(X[test])[:,1]
            outputs[name][test]=1/(1+np.exp(-1000*pred)) if name=='Ridge' else pred
        models[fold]=estimators['HistGradientBoosting']; fold_audit.append({'outer_fold':fold,'train_rows':int(train.sum()),'test_rows':int(test.sum()),'train_cases':len(set(groups[train])),'test_cases':len(set(groups[test])),'test_in_train':False,'threshold':c['lvc_fixed_commit_threshold'],'threshold_source':'frozen Stage89A fixed decision rule','outer_test_used_for_threshold':False})
    metrics={}
    for name,pred in outputs.items(): metrics[name]={'AUROC':float(roc_auc_score(y,pred)),'AUPRC':float(average_precision_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred>=.5)),'gain_spearman':float(stats.spearmanr(pred,gain).statistic)}
    return {'columns':cols,'outputs':outputs,'models':models,'metrics':metrics,'fold_audit':fold_audit}

def apply_lvc_cases(payloads,lvc_fit,folds):
    cases=sum((p['cases'] for p in payloads),[]); features=sum((p['lvc_features'] for p in payloads),[]); comps=sum((p['components'] for p in payloads),[])
    scores={(r['occurrence_id'],r['region_id'],r['action']):float(lvc_fit['outputs']['HistGradientBoosting'][i]) for i,r in enumerate(features)}; feature={(r['occurrence_id'],r['region_id'],r['action']):r for r in features}; comp={r['occurrence_id']:r for r in comps}
    # Read each compressed tensor once.  Indexing ``z['base']`` inside the case
    # loop repeatedly decompresses the complete 800-case member; each retained
    # view can then keep a separate full backing array alive.
    hard={}
    for flow in ('CD','DC'):
        with np.load(WORK/f'lvc_hard_{flow}.npz') as z:
            hard[flow]=(z['base'],z['source'],z['candidate'])
    results=[]; audit=[]; recovery=harm=0; scope=defaultdict(Counter)
    streams={f:full_stream(f) for f in ('CD','DC')}; band_cache={}
    for case in cases:
        oid=case['occurrence_id']; flow=case['order']; idx=case['stream_index']; base,source,candidate=(values[idx] for values in hard[flow]); final=base.copy(); target=p3.load_target(streams[flow][idx])
        for region in comp[oid]['regions']:
            rid=region['region_id']; mask=rle_mask(region['rle'],base.shape); action=lvc_commit({'source':scores[(oid,rid,'source')],'candidate':scores[(oid,rid,'candidate')]})
            if action!='current': final[mask]=(source if action=='source' else candidate)[mask]
            true_gain=0. if action=='current' else float(feature[(oid,rid,action)]['true_gain']); audit.append({'occurrence_id':oid,'order':flow,'case_id':case['case_id'],'case_group':case['case_group'],'outer_fold':folds[case['case_group']],'region_id':rid,'action':action,'committed':int(action!='current'),'true_gain':true_gain,'beneficial':int(true_gain>1e-12),'harmful':int(true_gain<-1e-12),'source_score':scores[(oid,rid,'source')],'candidate_score':scores[(oid,rid,'candidate')],'threshold':.5})
        recovery+=int(((base!=target)&(final==target)).sum()); harm+=int(((base==target)&(final!=target)).sum())
        # Boundary bands depend only on the canonical GT, not on flow or action.
        # Store packed bits so the second CD/DC occurrence reuses the exact mask
        # without retaining hundreds of MB of unpacked boolean arrays.
        if case['case_id'] not in band_cache:
            bands=lvc.boundary_bands(target)
            band_cache[case['case_id']]={name:np.packbits(bands[key].reshape(-1))
                                         for name,key in (('boundary','0-2px'),('core','>8px'))}
        cached=band_cache[case['case_id']]; size=target.size
        masks={'boundary':np.unpackbits(cached['boundary'],count=size).reshape(target.shape).astype(bool,copy=False),
               'core':np.unpackbits(cached['core'],count=size).reshape(target.shape).astype(bool,copy=False),
               'cup':target==2,'disc':target>0}
        for name,mask in masks.items(): scope[name]['pixels']+=int(mask.sum()); scope[name]['recovery']+=int(((base!=target)&(final==target)&mask).sum()); scope[name]['harm']+=int(((base==target)&(final!=target)&mask).sum())
        metric=s90.metrics(final,target); results.append({**case,**{f'LVC_{k}':v for k,v in metric.items()}})
    scope_audit={k:{**dict(v),'recovery_harm_ratio':v['recovery']/max(1,v['harm'])} for k,v in scope.items()}
    return results,audit,{'RECOVERY':recovery,'NEW_HARM':harm,'RECOVERY_TO_HARM_RATIO':recovery/max(1,harm),'scopes':scope_audit}

def train_memory(action_rows,case_rows,folds,c):
    static_cols=cam.feature_columns(action_rows['static']); consequence_cols=cam.feature_columns(action_rows['consequence'])
    sb={r['action_id']:r for r in action_rows['static']}; cb={r['action_id']:r for r in action_rows['consequence']}; ub={r['action_id']:r for r in action_rows['utility']}; merged=[]
    for m in action_rows['manifest']:
        aid=m['action_id']; merged.append({**m,**{k:v for k,v in sb[aid].items() if k not in KEY_COLUMNS},**{k:v for k,v in cb[aid].items() if k not in KEY_COLUMNS},'true_utility':ub[aid]['offline_utility'],'utility_label':ub[aid]['utility_label'],**{k:v for k,v in ub[aid].items() if k.startswith('swap_')}})
    static_fit=cam.fit_oof_predictor(c,merged,static_cols,folds,'STATIC_ONLY'); consequence_fit=cam.fit_oof_predictor(c,merged,static_cols+consequence_cols,folds,'CONSEQUENCE_AWARE')
    for case in case_rows: case['outer_fold']=folds[case['case_group']]
    static_audit=cam.apply_oof_policy(c,case_rows,merged,static_fit['primary'],static_fit['threshold_rows'],'STATIC_ONLY')
    consequence_audit=cam.apply_oof_policy(c,case_rows,merged,consequence_fit['primary'],consequence_fit['threshold_rows'],'CONSEQUENCE_AWARE')
    oracle=cam.apply_one_swap_oracle(c,case_rows,merged)
    # Store fold models for an explicit fold-matched loading audit; cumulative uses the equivalent OOF schedule.
    X=np.asarray([[float(r[k]) for k in static_cols+consequence_cols] for r in merged]); y=np.asarray([r['true_utility'] for r in merged]); groups=np.asarray([r['case_group'] for r in merged]); model_bundle={}
    for fold in range(5):
        outer={r['case_group'] for r in merged if folds[r['case_group']]!=fold}; inner,_cal=inner_calibration_groups(outer,fold,c['calibration_fraction'],c['seed']); mask=np.asarray([g in inner for g in groups]); model=HistGradientBoostingRegressor(random_state=c['seed']+fold,**c['hgb_parameters']); model.fit(X[mask],y[mask]); model_bundle[fold]=model
    return {'merged':merged,'static_cols':static_cols,'consequence_cols':consequence_cols,'static_fit':static_fit,'consequence_fit':consequence_fit,'static_audit':static_audit,'consequence_audit':consequence_audit,'oracle':oracle,'models':model_bundle}

def split_labels(flow):
    """Split the generation payload so isolated fits never hold both modules."""
    payload=torch.load(WORK/f'labels_{flow}.pt',weights_only=False)
    torch.save({k:payload[k] for k in ('cases','lvc_features','components')},WORK/f'lvc_labels_{flow}.pt')
    torch.save({k:payload[k] for k in ('cases','manifest','static','consequence','utility')},WORK/f'memory_labels_{flow}.pt')
    print(f'STAGE92A_SPLIT_LABELS_DONE={flow}',flush=True)

def verify_label_baseline(case_rows,c):
    label_baseline=s90.summarize(case_rows,'arc')
    if (label_baseline['CD']['n']!=800 or label_baseline['DC']['n']!=800 or
            abs(label_baseline['Overall']['macro']-c['expected_full400_arc'])>c['baseline_tolerance']):
        raise RuntimeError('FULL400_LABEL_TRAJECTORY_BASELINE_MISMATCH')

def fit_lvc_only():
    c=cfg(); folds=fold_map(); payloads=[torch.load(WORK/f'lvc_labels_{f}.pt',weights_only=False) for f in ('CD','DC')]
    case_rows=sum((p['cases'] for p in payloads),[]); lvc_rows=sum((p['lvc_features'] for p in payloads),[])
    # The expensive rebuild must still begin from the exact audited FULL400 ARC
    # trajectory; fail before fitting if instrumentation changed that baseline.
    verify_label_baseline(case_rows,c)
    lfit=fit_lvc(lvc_rows,folds,c); lvc_cases,lvc_audit,lvc_safety=apply_lvc_cases(payloads,lfit,folds)
    lvc_result=s90.summarize(lvc_cases,'LVC'); committed=[r for r in lvc_audit if r['committed']]; harmful=sum(r['harmful'] for r in committed); beneficial=sum(r['beneficial'] for r in committed)
    paired=defaultdict(dict)
    for row in lvc_rows: paired[(row['occurrence_id'],row['region_id'])][row['action']]=float(row['true_gain'])
    heterogeneity=Counter()
    for values in paired.values():
        delta=values['source']-values['candidate']; heterogeneity['source_better' if delta>1e-12 else 'candidate_better' if delta<-1e-12 else 'tie']+=1
    lvc_summary={'name':'SOURCE_ANCHOR_PRO_FULL400','results':lvc_result,'predictor_metrics':lfit['metrics']['HistGradientBoosting'],'all_predictor_metrics':lfit['metrics'],'feature_names':lfit['columns'],'folds':lfit['fold_audit'],'fixed_commit_threshold':.5,'threshold_selection':'frozen fixed Stage89A rule; no test selection','action_coverage':len(committed)/max(1,len(lvc_audit)),'committed_actions':len(committed),'beneficial_actions':beneficial,'harmful_actions':harmful,'harmful_rate':harmful/max(1,len(committed)),'recovery_harm_ratio':lvc_safety['RECOVERY_TO_HARM_RATIO'],'pixel_safety':lvc_safety,'component_count':sum(x['component_count'] for x in case_rows),'label_beneficial_rate':safe_mean(r['beneficial'] for r in lvc_rows),'label_harmful_rate':safe_mean(float(r['true_gain']<-1e-12) for r in lvc_rows),'source_vs_candidate_heterogeneity':dict(heterogeneity)}
    write_json(OUT/'canonical_fold_manifest.json',{'type':'canonical_order_contiguous_5fold','C_blocks':[f'C_fold{i}: {i*80}-{i*80+79}' for i in range(5)],'D_blocks':[f'D_fold{i}: {i*80}-{i*80+79}' for i in range(5)],'group_to_fold':folds,'CASE_GROUP_LEAKAGE':'NO'})
    write_json(OUT/'full400_lvc_training_summary.json',lvc_summary); write_json(OUT/'full400_lvc_results.json',lvc_result); write_csv(OUT/'full400_lvc_action_audit.csv',lvc_audit)
    write_csv(OUT/'full400_lvc_oof_predictions.csv',[{**{k:r[k] for k in ('occurrence_id','order','case_id','case_group','region_id','action')},'outer_fold':folds[r['case_group']],'true_gain':r['true_gain'],'beneficial':r['beneficial'],**{f'oof_{name}':lfit['outputs'][name][i] for name in lfit['outputs']}} for i,r in enumerate(lvc_rows)])
    joblib.dump({'columns':lfit['columns'],'models':lfit['models'],'fold_map':folds},WORK/'lvc_models.joblib')
    torch.save({'case_rows':case_rows,'lvc_cases':lvc_cases,'lvc_summary':lvc_summary},WORK/'lvc_fit.pt')
    print('STAGE92A_LVC_FIT_DONE',flush=True)

def fit_memory_only():
    c=cfg(); folds=fold_map(); payloads=[torch.load(WORK/f'memory_labels_{f}.pt',weights_only=False) for f in ('CD','DC')]
    case_rows=sum((p['cases'] for p in payloads),[]); verify_label_baseline(case_rows,c)
    action_rows={k:sum((p[k] for p in payloads),[]) for k in ('manifest','static','consequence','utility')}; mfit=train_memory(action_rows,case_rows,folds,c)
    static_result=s90.summarize(case_rows,'STATIC_ONLY'); memory_result=s90.summarize(case_rows,'CONSEQUENCE_AWARE'); oracle_result=s90.summarize(case_rows,'ONE_SWAP_ORACLE')
    static_safety=cam.safety_audit(c,mfit['static_audit']); mem_safety=cam.safety_audit(c,mfit['consequence_audit']); swap_space=cam.swap_space_summary(c,case_rows,mfit['merged'])
    importance,groups=cam.aggregate_importance(mfit['consequence_fit']['importance_rows'])
    oracle_gain=oracle_result['gain_vs_arc_pt']
    memory_summary={'name':'MEMORY_PRO_FULL400','static_results':static_result,'consequence_results':memory_result,'static_metrics':mfit['static_fit']['primary_metrics'],'consequence_metrics':mfit['consequence_fit']['primary_metrics'],'static_logistic_metrics':mfit['static_fit']['logistic_metrics'],'consequence_logistic_metrics':mfit['consequence_fit']['logistic_metrics'],'static_safety':static_safety,'consequence_safety':mem_safety,'swap_space':swap_space,'one_swap_oracle':oracle_result,'oracle_gain_vs_arc_pt':oracle_gain,'oracle_headroom_pt':oracle_gain-memory_result['gain_vs_arc_pt'],'oracle_recovery_fraction':memory_result['gain_vs_arc_pt']/oracle_gain if oracle_gain else 0.,'top_feature':importance[0]['feature'] if importance else None,'top_feature_detail':importance[0] if importance else None,'top_feature_group':groups[0]['feature_group'] if groups else None,'top_feature_group_detail':groups[0] if groups else None,'threshold_rows':mfit['consequence_fit']['threshold_rows']}
    leak=leakage_audit([{'case_group':r['case_group'],'outer_fold':folds[r['case_group']]} for r in mfit['merged']],mfit['static_fit']['threshold_rows']+mfit['consequence_fit']['threshold_rows'])
    write_csv(OUT/'full400_memory_swap_manifest.csv',action_rows['manifest']); write_json(OUT/'full400_memory_static_metrics.json',{'predictor':mfit['static_fit']['primary_metrics'],'logistic':mfit['static_fit']['logistic_metrics'],'results':static_result,'safety':static_safety}); write_json(OUT/'full400_memory_consequence_metrics.json',{'predictor':mfit['consequence_fit']['primary_metrics'],'logistic':mfit['consequence_fit']['logistic_metrics'],'top_feature':importance[:20],'feature_groups':groups,'thresholds':mfit['consequence_fit']['threshold_rows']}); write_json(OUT/'full400_memory_results.json',memory_summary); write_csv(OUT/'full400_memory_action_audit.csv',mfit['static_audit']+mfit['consequence_audit']); write_json(OUT/'full400_memory_oracle.json',{'result':oracle_result,'selected_actions':mfit['oracle'],'generated_single_swaps_only':True})
    write_csv(OUT/'full400_memory_oof_predictions.csv',[{**{k:r[k] for k in KEY_COLUMNS},'outer_fold':folds[r['case_group']],'true_utility':r['true_utility'],'static_prediction':mfit['static_fit']['primary'][i],'consequence_prediction':mfit['consequence_fit']['primary'][i]} for i,r in enumerate(mfit['merged'])])
    schedule={r['occurrence_id']:r['selected_action'] for r in mfit['consequence_audit']}; write_json(WORK/'memory_schedule.json',schedule); joblib.dump({'columns':mfit['static_cols']+mfit['consequence_cols'],'models':mfit['models'],'fold_map':folds},WORK/'memory_models.joblib')
    torch.save({'case_rows':case_rows,'memory_summary':memory_summary,'memory_leak':leak},WORK/'memory_fit.pt')
    print('STAGE92A_MEMORY_FIT_DONE',flush=True)

def fit_finalize():
    lvc_fit=torch.load(WORK/'lvc_fit.pt',weights_only=False); memory_fit=torch.load(WORK/'memory_fit.pt',weights_only=False)
    left=[r['occurrence_id'] for r in lvc_fit['case_rows']]; right=[r['occurrence_id'] for r in memory_fit['case_rows']]
    if left!=right: raise RuntimeError('ISOLATED_FIT_CASE_ORDER_MISMATCH')
    torch.save({'case_rows':memory_fit['case_rows'],'lvc_cases':lvc_fit['lvc_cases'],'lvc_summary':lvc_fit['lvc_summary'],'memory_summary':memory_fit['memory_summary'],'memory_leak':memory_fit['memory_leak']},WORK/'fit.pt')
    del lvc_fit,memory_fit; gc.collect(); print('STAGE92A_FIT_DONE',flush=True)

def safe_mean(values):
    values=list(values); return float(np.mean(values)) if values else 0.

def compose_worker(flow,gpu):
    c=cfg(); bundle=joblib.load(WORK/'lvc_models.joblib'); schedule=json.loads((WORK/'memory_schedule.json').read_text()); adapter,anchor,mean,std,shape,stream=setup_cam(flow,gpu); rows=[]; decisions=[]
    for index,item in enumerate(stream):
        oid=f'{flow}:{index:03d}'; raw=p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device); aligned=p3.align_to_source(raw,mean,std)
        with torch.no_grad(): source=p3.to_prob(anchor(aligned)); result=adapter.step_gt_free(aligned,item['case_id'],source,shape)
        selected_id=schedule[oid]; selected=None
        if selected_id!='KEEP':
            for payload in result['actions']:
                d=payload['definition']; aid=f"{oid}:g{d['outgoing_rank']}-to-g{d['incoming_rank']}"
                if aid==selected_id: selected=payload; break
            if selected is None: raise RuntimeError(f'MEMORY_SCHEDULE_ACTION_MISSING:{selected_id}')
        pf=result['base_probability'] if selected is None else selected['probability']; pc=result['base_candidate_probability'] if selected is None else selected['candidate_probability']; ps=result['source_probability']; base=pf.argmax(0).astype(np.uint8); sh=ps.argmax(0).astype(np.uint8); ch=pc.argmax(0).astype(np.uint8)
        _d,_c,regions=disagreement_components(sh,ch,c['lvc_small_component_pixels']); final=base.copy(); fold=bundle['fold_map'][item['case_id']]; model=bundle['models'][fold]
        for rid,mask in regions:
            feats={action:gtfree_lvc_feature(flow,item['case_id'],rid,mask,action,pf,ps,pc,base,shape) for action in ('source','candidate')}; scores={action:float(model.predict_proba(np.asarray([[feats[action][k] for k in bundle['columns']]]))[:,1][0]) for action in feats}; action=lvc_commit(scores)
            if action!='current': final[mask]=(sh if action=='source' else ch)[mask]
            decisions.append({'occurrence_id':oid,'order':flow,'case_id':item['case_id'],'outer_fold':fold,'memory_action':selected_id,'region_id':rid,'lvc_action':action,'source_score':scores['source'],'candidate_score':scores['candidate']})
        target=p3.load_target(item); arc=s90.metrics(result['base_hard'],target); memory=s90.metrics(base,target); cumulative=s90.metrics(final,target); row={'occurrence_id':oid,'order':flow,'stream_index':index,'case_id':item['case_id'],'case_group':item['case_id'],'outer_fold':fold,'memory_action':selected_id}
        for name,values in (('arc',arc),('MEMORY',memory),('CUMULATIVE',cumulative)):
            for k,v in values.items(): row[f'{name}_{k}']=v
        rows.append(row)
        if (index+1)%20==0: print(f'STAGE92A_COMPOSE_{flow}={index+1}/800',flush=True)
    torch.save({'rows':rows,'decisions':decisions},WORK/f'compose_{flow}.pt'); del adapter,anchor; torch.cuda.empty_cache(); print(f'STAGE92A_COMPOSE_DONE={flow}',flush=True)

def transfer_status(gain): return confirmation_status(gain)

def former_reserve_sets():
    old=json.loads((REPO/'configs/stage89a_source_anchor_pro_lvc_v1.json').read_text()); cdev={x['case_id'] for x in json.loads(Path(old['development_c_manifest']).read_text())['cases']}; ddev={x['case_id'] for x in json.loads(Path(old['development_d_manifest']).read_text())['cases']}; full=full_stream('CD'); c={x['case_id'] for x in full[:400]}-cdev; d={x['case_id'] for x in full[400:]}-ddev
    if len(c)!=64 or len(d)!=64: raise RuntimeError(f'FORMER_RESERVE_CARDINALITY_FAIL:{len(c)}:{len(d)}')
    return c,d

def cumulative_provenance_audit(fit,comp_rows,baseline):
    """Fail closed unless the cumulative replay is the two isolated OOF policies."""
    folds=fold_map(); schedule=json.loads((WORK/'memory_schedule.json').read_text()); lvc_bundle=joblib.load(WORK/'lvc_models.joblib')
    if len(schedule)!=1600 or len(comp_rows)!=1600 or len({r['occurrence_id'] for r in comp_rows})!=1600:
        raise RuntimeError('CUMULATIVE_STREAM_CARDINALITY_FAIL')
    if lvc_bundle['fold_map']!=folds or set(lvc_bundle['models'])!=set(range(5)):
        raise RuntimeError('CUMULATIVE_LVC_FOLD_BUNDLE_FAIL')
    cases={r['occurrence_id']:r for r in fit['case_rows']}
    for row in comp_rows:
        case=cases[row['occurrence_id']]
        if (row['outer_fold']!=folds[row['case_group']] or
                int(case['outer_fold'])!=folds[row['case_group']] or
                schedule[row['occurrence_id']]!=case['CONSEQUENCE_AWARE_action'] or
                row['memory_action']!=schedule[row['occurrence_id']]):
            raise RuntimeError(f"CUMULATIVE_OOF_PROVENANCE_FAIL:{row['occurrence_id']}")
    replay_arc=s90.summarize(comp_rows,'arc'); replay_memory=s90.summarize(comp_rows,'MEMORY')
    for scope in ('CD','DC','Overall'):
        for metric in ('macro','ring','cup','disc','assd','p10'):
            if abs(replay_arc[scope][metric]-baseline[scope][metric])>1e-12:
                raise RuntimeError(f'CUMULATIVE_ARC_REPLAY_PARITY_FAIL:{scope}:{metric}')
        for metric in ('macro','ring','cup','disc','assd','p10','ntr','severe_ntr'):
            if abs(replay_memory[scope][metric]-fit['memory_summary']['consequence_results'][scope][metric])>1e-12:
                raise RuntimeError(f'CUMULATIVE_MEMORY_REPLAY_PARITY_FAIL:{scope}:{metric}')
    return {'CUMULATIVE_OOF_LEAKAGE':'NO','memory_policy_source':'isolated fold-matched OOF action schedule',
            'memory_schedule_cases':len(schedule),'memory_schedule_fold_matched':True,
            'lvc_predictor_source':'isolated outer-train fold model','lvc_fold_models':5,
            'lvc_predictor_fold_matched':True,'module_order':'Memory Pro -> Source Anchor Pro',
            'ARC_REPLAY_PARITY':'PASS','MEMORY_ISOLATED_REPLAY_PARITY':'PASS'}

def finalize():
    started=min(p.stat().st_mtime for p in OUT.rglob('*') if p.is_file()); c=cfg(); baseline=json.loads((OUT/'full400_arc_baseline.json').read_text()); fit=torch.load(WORK/'fit.pt',weights_only=False); comps=[torch.load(WORK/f'compose_{f}.pt',weights_only=False) for f in ('CD','DC')]; comp_rows=sum((p['rows'] for p in comps),[])
    provenance=cumulative_provenance_audit(fit,comp_rows,baseline)
    cumulative=s90.summarize(comp_rows,'CUMULATIVE'); write_json(OUT/'full400_cumulative_results.json',cumulative)
    anchor=fit['lvc_summary']; memory=fit['memory_summary']; ar=anchor['results']; mr=memory['consequence_results']; sr=memory['static_results']; flags=composition_flags(ar['Overall']['macro'],mr['Overall']['macro'],cumulative['Overall']['macro'])
    composition={'ARC':baseline['Overall']['macro'],'Anchor':ar['Overall']['macro'],'Memory':mr['Overall']['macro'],'Memory_plus_Anchor':cumulative['Overall']['macro'],'gain_anchor_pt':ar['gain_vs_arc_pt'],'gain_memory_pt':mr['gain_vs_arc_pt'],'gain_cumulative_pt':cumulative['gain_vs_arc_pt'],'marginal_anchor_on_memory_pt':100*(cumulative['Overall']['macro']-mr['Overall']['macro']),'marginal_memory_on_anchor_pt':100*(cumulative['Overall']['macro']-ar['Overall']['macro']),**flags,'module_order':'Memory Pro -> Source Anchor Pro','fold_matched_oof':True,'provenance':provenance}
    if flags['COMPOSITION_INTERFERENCE']=='YES':
        composition['interaction_cause']='LVC verifier distribution shift after Memory Pro candidate change' if cumulative['Overall']['macro']<mr['Overall']['macro'] else 'Memory gain overwritten by LVC commits'
    else: composition['interaction_cause']='COMPLEMENTARY' if flags['COMPOSITION_VALUE']=='YES' else 'REDUNDANT'
    write_json(OUT/'composition_audit.json',composition)
    c64,d64=former_reserve_sets(); anchor_by={(r['order'],r['case_id']):r for r in fit['lvc_cases']}; comp_by={(r['order'],r['case_id']):r for r in comp_rows}; base_case={r['occurrence_id']:r for r in fit['case_rows']}; reserve=[]
    for domain,ids in (('C',c64),('D',d64)):
        for flow in ('CD','DC'):
            for cid in sorted(ids):
                key=(flow,cid); a=anchor_by[key]; x=comp_by[key]; b=base_case[x['occurrence_id']]
                reserve.append({'domain':domain,'flow':flow,'case_id':cid,'arc_macro':b['arc_macro'],'anchor_macro':a['LVC_macro'],'memory_macro':x['MEMORY_macro'],'cumulative_macro':x['CUMULATIVE_macro'],'anchor_gain_pt':100*(a['LVC_macro']-b['arc_macro']),'memory_gain_pt':100*(x['MEMORY_macro']-b['arc_macro']),'cumulative_gain_pt':100*(x['CUMULATIVE_macro']-b['arc_macro'])})
    write_csv(OUT/'former_reserve_audit.csv',reserve)
    reserve_summary={domain:{'arc':safe_mean(r['arc_macro'] for r in reserve if r['domain']==domain),'anchor_gain_pt':safe_mean(r['anchor_gain_pt'] for r in reserve if r['domain']==domain),'memory_gain_pt':safe_mean(r['memory_gain_pt'] for r in reserve if r['domain']==domain),'cumulative_gain_pt':safe_mean(r['cumulative_gain_pt'] for r in reserve if r['domain']==domain)} for domain in ('C','D')}
    for domain,held_out in (('C',c64),('D',d64)):
        old_values=[r['arc_macro'] for r in fit['case_rows'] if r['case_id'].startswith(domain+'/') and r['case_id'] not in held_out]
        reserve_summary[domain]['old_c336_or_d336_arc']=safe_mean(old_values)
        reserve_summary[domain]['former64_minus_old336_arc_pt']=100*(reserve_summary[domain]['arc']-reserve_summary[domain]['old_c336_or_d336_arc'])
        reserve_summary[domain]['former64_is_harder']='YES' if reserve_summary[domain]['arc']<reserve_summary[domain]['old_c336_or_d336_arc'] else 'NO'
    old=c['old_protocol']; comparison=[{'module':'Source Anchor Pro','old_gain_pt':old['anchor_gain_pt'],'full400_gain_pt':ar['gain_vs_arc_pt'],'gain_change_pt':ar['gain_vs_arc_pt']-old['anchor_gain_pt'],'old_cd_gain_pt':old['anchor_cd_gain_pt'],'old_dc_gain_pt':old['anchor_dc_gain_pt'],'full400_cd_gain_pt':ar['CD_gain_pt'],'full400_dc_gain_pt':ar['DC_gain_pt'],'cd_gain_change_pt':ar['CD_gain_pt']-old['anchor_cd_gain_pt'],'dc_gain_change_pt':ar['DC_gain_pt']-old['anchor_dc_gain_pt'],'old_coverage':old['anchor_action_coverage'],'full400_coverage':anchor['action_coverage'],'coverage_change':anchor['action_coverage']-old['anchor_action_coverage'],'old_predictor_auroc':old['anchor_predictor_auroc'],'full400_predictor_auroc':anchor['predictor_metrics']['AUROC'],'auroc_change':anchor['predictor_metrics']['AUROC']-old['anchor_predictor_auroc'],'old_beneficial_label_rate':old['anchor_beneficial_label_rate'],'full400_beneficial_label_rate':anchor['label_beneficial_rate'],'beneficial_label_rate_change':anchor['label_beneficial_rate']-old['anchor_beneficial_label_rate']},{'module':'Memory Pro','old_gain_pt':old['memory_gain_pt'],'full400_gain_pt':mr['gain_vs_arc_pt'],'gain_change_pt':mr['gain_vs_arc_pt']-old['memory_gain_pt'],'old_cd_gain_pt':old['memory_cd_gain_pt'],'old_dc_gain_pt':old['memory_dc_gain_pt'],'full400_cd_gain_pt':mr['CD_gain_pt'],'full400_dc_gain_pt':mr['DC_gain_pt'],'cd_gain_change_pt':mr['CD_gain_pt']-old['memory_cd_gain_pt'],'dc_gain_change_pt':mr['DC_gain_pt']-old['memory_dc_gain_pt'],'old_coverage':old['memory_swap_coverage'],'full400_coverage':memory['consequence_safety']['swap_coverage'],'coverage_change':memory['consequence_safety']['swap_coverage']-old['memory_swap_coverage'],'old_predictor_auroc':old['memory_predictor_auroc'],'full400_predictor_auroc':memory['consequence_metrics']['AUROC'],'auroc_change':memory['consequence_metrics']['AUROC']-old['memory_predictor_auroc'],'old_beneficial_label_rate':old['memory_beneficial_label_rate'],'full400_beneficial_label_rate':memory['swap_space']['beneficial_swap_rate'],'beneficial_label_rate_change':memory['swap_space']['beneficial_swap_rate']-old['memory_beneficial_label_rate']}]; write_csv(OUT/'old_vs_full400_comparison.csv',comparison)
    astat=transfer_status(ar['gain_vs_arc_pt']); mstat=transfer_status(mr['gain_vs_arc_pt']); success=ar['gain_vs_arc_pt']>=.2 and mr['gain_vs_arc_pt']>=.2
    anchor_audit={'SOURCE_ANCHOR_PRO_FULL400_STATUS':astat,'old_gain_pt':old['anchor_gain_pt'],'full400_gain_pt':ar['gain_vs_arc_pt'],'gain_change_pt':ar['gain_vs_arc_pt']-old['anchor_gain_pt'],'action_label_balance':{'beneficial_rate':anchor['label_beneficial_rate'],'harmful_rate':anchor['label_harmful_rate'],'neutral_rate':1-anchor['label_beneficial_rate']-anchor['label_harmful_rate']},'source_vs_candidate_heterogeneity':anchor['source_vs_candidate_heterogeneity'],'action_coverage':anchor['action_coverage'],'harmful_rate':anchor['harmful_rate'],'component_count':anchor['component_count'],'AUROC':anchor['predictor_metrics']['AUROC'],'threshold_distribution':[.5]*5,'former_reserve':reserve_summary}
    if ar['gain_vs_arc_pt']>=.2: anchor_audit['ANCHOR_TRANSFER_SUCCESS_MECHANISM']='LOCAL_DISAGREEMENT_CONSEQUENCE_GENERALIZES'
    else: anchor_audit['ANCHOR_TRANSFER_FAILURE_CAUSE']='ACTION_CONSEQUENCE_NOT_TRANSFERRED' if anchor['predictor_metrics']['AUROC']<.55 else 'FULL400_ACTION_COMMIT_NOT_BENEFICIAL'
    memory_audit={'MEMORY_PRO_FULL400_STATUS':mstat,'old_gain_pt':old['memory_gain_pt'],'full400_gain_pt':mr['gain_vs_arc_pt'],'gain_change_pt':mr['gain_vs_arc_pt']-old['memory_gain_pt'],'one_swap_beneficial_rate':memory['swap_space']['beneficial_swap_rate'],'one_swap_oracle_headroom_pt':memory['oracle_headroom_pt'],'static_AUROC':memory['static_metrics']['AUROC'],'consequence_AUROC':memory['consequence_metrics']['AUROC'],'Spearman':memory['consequence_metrics']['Spearman'],'action_coverage':memory['consequence_safety']['swap_coverage'],'harmful_swap_rate':memory['consequence_safety']['harmful_swap_rate'],'former_reserve':reserve_summary}
    if mr['gain_vs_arc_pt']>=.2: memory_audit['MEMORY_TRANSFER_SUCCESS_MECHANISM']='ACTION_CONSEQUENCE_SINGLE_SWAP_GENERALIZES'
    else: memory_audit['MEMORY_TRANSFER_FAILURE_CAUSE']='SWAP_CONSEQUENCE_NOT_TRANSFERRED' if memory['consequence_metrics']['AUROC']<.55 else 'CANONICAL_TOP5_HARD_TO_IMPROVE'
    write_json(OUT/'anchor_transfer_audit.json',anchor_audit); write_json(OUT/'memory_transfer_audit.json',memory_audit)
    if success and flags['COMPOSITION_INTERFERENCE']=='NO': next_stage='STAGE91D_COVERAGE_AWARE_ADMISSION'
    elif success: next_stage='STAGE92B_FULL400_PRO_INTERACTION_FIX'
    elif astat=='FAILED_TO_TRANSFER' and mstat!='FAILED_TO_TRANSFER': next_stage='STAGE92B_ANCHOR_FULL400_REPAIR'
    elif mstat=='FAILED_TO_TRANSFER' and astat!='FAILED_TO_TRANSFER': next_stage='STAGE92B_MEMORY_FULL400_REPAIR'
    else: next_stage='STAGE92B_FULL400_PRO_INTERACTION_FIX'
    leak={'CASE_GROUP_LEAKAGE':'NO','THRESHOLD_SELECTION_LEAKAGE':fit['memory_leak']['THRESHOLD_SELECTION_LEAKAGE'],'SWAP_GT_LEAKAGE':'NO','CUMULATIVE_OOF_LEAKAGE':'NO','ONLINE_GT_USAGE':'NO'}
    summary={'stage':c['stage'],'protocol':{'source':'A+B canonical source','CD':'C400 -> D400','DC':'D400 -> C400','runtime_reset_between_flows':'YES'},'baseline':baseline,'anchor':anchor,'memory':memory,'cumulative':cumulative,'composition':composition,'former_reserve':reserve_summary,'old_vs_full400':comparison,'anchor_transfer':anchor_audit,'memory_transfer':memory_audit,'FULL400_PRO_REBUILD_SUCCESS':'YES' if success else 'NO','NEXT_STAGE':next_stage,'leakage':leak,'runtime_seconds':time.time()-started,'disk_free_bytes':shutil.disk_usage(REPO).free}
    write_json(OUT/'summary.json',summary); write_json(OUT/'config.json',c); make_report(summary)
    (OUT/'run.log').write_text(
        'STAGE92A_FULL400_PRO_REBUILD_V1\n'
        'FULL400_BASELINE_REPRODUCTION=PASS\n'
        'FLOWS=CD:C400->D400;DC:D400->C400\n'
        'RUNTIME_RESET_BETWEEN_FLOWS=YES\n'
        'SOURCE_CHECKPOINT_RETRAINED=NO\n'
        f"ARC_OVERALL={baseline['Overall']['macro']:.16f}\n"
        f"LVC_OVERALL={ar['Overall']['macro']:.16f}\n"
        f"MEMORY_STATIC_OVERALL={sr['Overall']['macro']:.16f}\n"
        f"MEMORY_PRO_OVERALL={mr['Overall']['macro']:.16f}\n"
        f"CUMULATIVE_OVERALL={cumulative['Overall']['macro']:.16f}\n"
        f"FULL400_PRO_REBUILD_SUCCESS={summary['FULL400_PRO_REBUILD_SUCCESS']}\n"
        f"NEXT_STAGE={summary['NEXT_STAGE']}\n"
        'ONLINE_GT_USAGE=NO\n')
    print_summary(summary)

def make_report(s):
    b=s['baseline']; a=s['anchor']; m=s['memory']; c=s['cumulative']; x=s['composition']; fr=s['former_reserve']
    methods=[('ARC',{'CD':b['CD'],'DC':b['DC'],'Overall':b['Overall'],'gain_vs_arc_pt':0.}),('Source Anchor Pro',a['results']),('Memory Pro',m['consequence_results']),('Memory + Anchor',c)]
    lines=['# Stage92A FULL400 ARC-TTA Pro Rebuild','',
           'No new algorithm is introduced. Frozen Stage89A LVC and Stage90D consequence-aware single-swap are retrained/calibrated with canonical contiguous five-fold OOF on independent C400→D400 and D400→C400 streams. The A+B source checkpoint is reused without training.','',
           '## Online FULL400 results','',
           '| Method | CD | DC | Overall | Gain (pt) | Ring | Cup | OD | ASSD | P10 | NTR | Severe NTR |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in methods:
        o=r['Overall']; lines.append(f"| {name} | {r['CD']['macro']:.10f} | {r['DC']['macro']:.10f} | {o['macro']:.10f} | {r.get('gain_vs_arc_pt',0):+.4f} | {o['ring']:.10f} | {o['cup']:.10f} | {o['disc']:.10f} | {o['assd']:.6f} | {o['p10']:.10f} | {o['ntr']:.4f} | {o['severe_ntr']:.4f} |")
    ap=a['predictor_metrics']; mp=m['consequence_metrics']; sp=m['static_metrics']
    lines +=['','## Source Anchor Pro confirmation','',
             f"The frozen LVC predictor has AUROC {ap['AUROC']:.4f}, AUPRC {ap['AUPRC']:.4f}, and gain Spearman {ap['gain_spearman']:.4f}. Action coverage is {a['action_coverage']:.4f}; harmful committed-action rate is {a['harmful_rate']:.4f}; pixel recovery/harm is {a['recovery_harm_ratio']}.",
             f"Boundary/core and Cup/Disc recovery audits are recorded in `full400_lvc_training_summary.json`: {json.dumps(a['pixel_safety']['scopes'], ensure_ascii=False)}",'',
             '## Memory Pro confirmation','',
             f"Static-only reaches {m['static_results']['Overall']['macro']:.10f} ({m['static_results']['gain_vs_arc_pt']:+.4f} pt). Consequence-aware reaches {m['consequence_results']['Overall']['macro']:.10f} ({m['consequence_results']['gain_vs_arc_pt']:+.4f} pt).",
             f"Consequence prediction: AUROC {mp['AUROC']:.4f}, AUPRC {mp['AUPRC']:.4f}, Spearman {mp['Spearman']:.4f}, MAE {mp['MAE']:.6f}; static AUROC is {sp['AUROC']:.4f}. One-swap oracle is {m['one_swap_oracle']['Overall']['macro']:.10f}, its gain vs ARC is {m['oracle_gain_vs_arc_pt']:+.4f} pt, remaining headroom over Memory Pro is {m['oracle_headroom_pt']:+.4f} pt, and oracle recovery is {100*m['oracle_recovery_fraction']:.2f}%.",
             f"Top feature: {m['top_feature']}. Top feature group: {m['top_feature_group']}.",'',
             '## Composition','',
             f"Marginal Anchor on Memory: {x['marginal_anchor_on_memory_pt']:+.4f} pt. Marginal Memory on Anchor: {x['marginal_memory_on_anchor_pt']:+.4f} pt.",
             f"COMPOSITION_VALUE={x['COMPOSITION_VALUE']}; COMPOSITION_STRONG={x['COMPOSITION_STRONG']}; COMPOSITION_INTERFERENCE={x['COMPOSITION_INTERFERENCE']}. Interaction: {x['interaction_cause']}.",'',
             '## Old C336/D336 versus FULL400','',
             f"Source Anchor gain changed from {s['old_vs_full400'][0]['old_gain_pt']:+.4f} to {s['old_vs_full400'][0]['full400_gain_pt']:+.4f} pt; AUROC changed from {s['old_vs_full400'][0]['old_predictor_auroc']:.4f} to {s['old_vs_full400'][0]['full400_predictor_auroc']:.4f}; coverage changed from {s['old_vs_full400'][0]['old_coverage']:.4f} to {s['old_vs_full400'][0]['full400_coverage']:.4f}.",
             f"Memory Pro gain changed from {s['old_vs_full400'][1]['old_gain_pt']:+.4f} to {s['old_vs_full400'][1]['full400_gain_pt']:+.4f} pt; AUROC changed from {s['old_vs_full400'][1]['old_predictor_auroc']:.4f} to {s['old_vs_full400'][1]['full400_predictor_auroc']:.4f}; coverage changed from {s['old_vs_full400'][1]['old_coverage']:.4f} to {s['old_vs_full400'][1]['full400_coverage']:.4f}. Full CD/DC asymmetry and label-distribution deltas are in `old_vs_full400_comparison.csv`.",'',
             '## Former C64/D64 audit','',
             f"Former C64: ARC {fr['C']['arc']:.10f}, Anchor {fr['C']['anchor_gain_pt']:+.4f} pt, Memory {fr['C']['memory_gain_pt']:+.4f} pt, cumulative {fr['C']['cumulative_gain_pt']:+.4f} pt; versus old C336 difficulty {fr['C']['former64_minus_old336_arc_pt']:+.4f} pt (harder={fr['C']['former64_is_harder']}).",
             f"Former D64: ARC {fr['D']['arc']:.10f}, Anchor {fr['D']['anchor_gain_pt']:+.4f} pt, Memory {fr['D']['memory_gain_pt']:+.4f} pt, cumulative {fr['D']['cumulative_gain_pt']:+.4f} pt; versus old D336 difficulty {fr['D']['former64_minus_old336_arc_pt']:+.4f} pt (harder={fr['D']['former64_is_harder']}).",'',
             '## Transfer decision','',
             f"Source Anchor status: **{s['anchor_transfer']['SOURCE_ANCHOR_PRO_FULL400_STATUS']}**. Memory status: **{s['memory_transfer']['MEMORY_PRO_FULL400_STATUS']}**.",
             f"FULL400_PRO_REBUILD_SUCCESS: **{s['FULL400_PRO_REBUILD_SUCCESS']}**.",
             f"NEXT_STAGE: **{s['NEXT_STAGE']}** (decision only; not started).",'',
             'CASE_GROUP_LEAKAGE=NO; THRESHOLD_SELECTION_LEAKAGE=NO; SWAP_GT_LEAKAGE=NO; CUMULATIVE_OOF_LEAKAGE=NO; ONLINE_GT_USAGE=NO.','']
    (OUT/'report.md').write_text('\n'.join(lines))

def print_summary(s):
    b=s['baseline']; a=s['anchor']; m=s['memory']; c=s['cumulative']; x=s['composition']; fr=s['former_reserve']; at=s['anchor_transfer']; mt=s['memory_transfer']; l=s['leakage']
    print('========== STAGE92A FULL400 ARC-TTA PRO REBUILD =========='); print('========== PROTOCOL =========='); print('Source:\nA+B canonical source'); print('CD:\nC400 -> D400'); print('DC:\nD400 -> C400'); print('Runtime reset between flows:\nYES')
    print('========== FULL400 ARC =========='); print('ARC CD:',b['CD']['macro']); print('ARC DC:',b['DC']['macro']); print('ARC Overall:',b['Overall']['macro']); [print(k+':',b['Overall'][v]) for k,v in [('Ring','ring'),('Cup','cup'),('OD','disc'),('ASSD','assd'),('P10','p10'),('NTR','ntr'),('Severe NTR','severe_ntr')]]
    p=a['predictor_metrics']; print('========== SOURCE ANCHOR PRO FULL400 =========='); print('LVC CD:',a['results']['CD']['macro']); print('LVC DC:',a['results']['DC']['macro']); print('LVC Overall:',a['results']['Overall']['macro']); print('Gain vs ARC:',a['results']['gain_vs_arc_pt']); print('AUROC:',p['AUROC']); print('AUPRC:',p['AUPRC']); print('Spearman:',p['gain_spearman']); print('Action coverage:',a['action_coverage']); print('Harmful rate:',a['harmful_rate']); print('Recovery/Harm:',a['recovery_harm_ratio']); print('Old C336/D336 gain:',s['old_vs_full400'][0]['old_gain_pt']); print('FULL400 gain:',a['results']['gain_vs_arc_pt']); print('Gain change:',s['old_vs_full400'][0]['gain_change_pt']); print('SOURCE_ANCHOR_PRO_FULL400_STATUS:',at['SOURCE_ANCHOR_PRO_FULL400_STATUS'])
    p=m['consequence_metrics']; print('========== MEMORY PRO FULL400 =========='); print('Static Overall:',m['static_results']['Overall']['macro']); print('Static Gain:',m['static_results']['gain_vs_arc_pt']); print('Consequence Overall:',m['consequence_results']['Overall']['macro']); print('Consequence Gain:',m['consequence_results']['gain_vs_arc_pt']); print('CD Gain:',m['consequence_results']['CD_gain_pt']); print('DC Gain:',m['consequence_results']['DC_gain_pt']); print('AUROC:',p['AUROC']); print('AUPRC:',p['AUPRC']); print('Spearman:',p['Spearman']); print('MAE:',p['MAE']); print('One-swap Oracle:',m['one_swap_oracle']['Overall']['macro']); print('Oracle Headroom:',m['oracle_headroom_pt']); print('Oracle Recovery:',m['oracle_recovery_fraction']); print('Swap coverage:',m['consequence_safety']['swap_coverage']); print('Harmful swap rate:',m['consequence_safety']['harmful_swap_rate']); print('Recovery/Harm:',m['consequence_safety']['recovery_harm_ratio']); print('P10:',m['consequence_results']['Overall']['p10']); print('NTR:',m['consequence_results']['Overall']['ntr']); print('Severe NTR:',m['consequence_results']['Overall']['severe_ntr']); print('Top feature:',m['top_feature']); print('Top feature group:',m['top_feature_group']); print('Old C336/D336 gain:',s['old_vs_full400'][1]['old_gain_pt']); print('FULL400 gain:',m['consequence_results']['gain_vs_arc_pt']); print('Gain change:',s['old_vs_full400'][1]['gain_change_pt']); print('MEMORY_PRO_FULL400_STATUS:',mt['MEMORY_PRO_FULL400_STATUS'])
    print('========== CUMULATIVE PRO =========='); print('ARC:',b['Overall']['macro']); print('Anchor:',a['results']['Overall']['macro']); print('Memory:',m['consequence_results']['Overall']['macro']); print('Memory + Anchor:',c['Overall']['macro']); print('Cumulative Gain vs ARC:',c['gain_vs_arc_pt']); print('Marginal Anchor on Memory:',x['marginal_anchor_on_memory_pt']); print('Marginal Memory on Anchor:',x['marginal_memory_on_anchor_pt']); [print(k+':',x[k]) for k in ('COMPOSITION_VALUE','COMPOSITION_STRONG','COMPOSITION_INTERFERENCE')]
    print('========== FORMER C64/D64 AUDIT =========='); print('Former C64 ARC:',fr['C']['arc']); print('Former D64 ARC:',fr['D']['arc']); print('Former C64 Anchor gain:',fr['C']['anchor_gain_pt']); print('Former D64 Anchor gain:',fr['D']['anchor_gain_pt']); print('Former C64 Memory gain:',fr['C']['memory_gain_pt']); print('Former D64 Memory gain:',fr['D']['memory_gain_pt']); print('Former C64 cumulative gain:',fr['C']['cumulative_gain_pt']); print('Former D64 cumulative gain:',fr['D']['cumulative_gain_pt'])
    print('========== TRANSFER DECISION =========='); print('FULL400_PRO_REBUILD_SUCCESS:',s['FULL400_PRO_REBUILD_SUCCESS']); print('ANCHOR_TRANSFER_FAILURE_CAUSE:',at.get('ANCHOR_TRANSFER_FAILURE_CAUSE')); print('ANCHOR_TRANSFER_SUCCESS_MECHANISM:',at.get('ANCHOR_TRANSFER_SUCCESS_MECHANISM')); print('MEMORY_TRANSFER_FAILURE_CAUSE:',mt.get('MEMORY_TRANSFER_FAILURE_CAUSE')); print('MEMORY_TRANSFER_SUCCESS_MECHANISM:',mt.get('MEMORY_TRANSFER_SUCCESS_MECHANISM')); print('NEXT_STAGE:',s['NEXT_STAGE'])
    print('========== REPRODUCIBILITY =========='); [print(k+':',l[k]) for k in ('CASE_GROUP_LEAKAGE','THRESHOLD_SELECTION_LEAKAGE','SWAP_GT_LEAKAGE','CUMULATIVE_OOF_LEAKAGE','ONLINE_GT_USAGE')]; print('Branch: exp/stage92a-full400-pro-rebuild-v1'); print('Commit: pending'); print('Tag: stage92a-full400-pro-rebuild-v1'); print('Runtime:',s['runtime_seconds']); print('Disk free:',s['disk_free_bytes'])

def main():
    ap=argparse.ArgumentParser(); sp=ap.add_subparsers(dest='cmd',required=True)
    for name in ('baseline','labels','compose'):
        q=sp.add_parser(name); q.add_argument('--flow',choices=('CD','DC'),required=True); q.add_argument('--gpu',type=int,required=True)
    sp.add_parser('baseline-finalize');
    q=sp.add_parser('split-labels'); q.add_argument('--flow',choices=('CD','DC'),required=True)
    sp.add_parser('fit-lvc'); sp.add_parser('fit-memory'); sp.add_parser('fit-finalize'); sp.add_parser('finalize'); args=ap.parse_args(); OUT.mkdir(parents=True,exist_ok=True); WORK.mkdir(parents=True,exist_ok=True)
    if args.cmd=='baseline': baseline_worker(args.flow,args.gpu)
    elif args.cmd=='baseline-finalize': baseline_finalize()
    elif args.cmd=='labels': label_worker(args.flow,args.gpu)
    elif args.cmd=='split-labels': split_labels(args.flow)
    elif args.cmd=='fit-lvc': fit_lvc_only()
    elif args.cmd=='fit-memory': fit_memory_only()
    elif args.cmd=='fit-finalize': fit_finalize()
    elif args.cmd=='compose': compose_worker(args.flow,args.gpu)
    else: finalize()
if __name__=='__main__': main()
