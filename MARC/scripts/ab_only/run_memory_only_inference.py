#!/usr/bin/env python3
"""Single-method, single-seed inference over the frozen 1,600-step C/D stream.

The input manifest contains C/D images, and a file-open guard rejects
target mask paths. Metrics are computed by a separate post-run scorer.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,sys,time
from pathlib import Path
import joblib
import numpy as np
import torch

REPO=Path(__file__).resolve().parents[2]
RUNTIME=Path(os.environ.get('MARCTTA_RUNTIME',str(REPO/'.runtime_ab_only')))
os.environ['MARCTTA_RUNTIME']=str(RUNTIME)
sys.path[:0]=[str(REPO/'src'),str(REPO/'src/runtime_support'),str(REPO/'third_party'),str(REPO/'scripts')]
MANIFEST=REPO/'manifests/CD_only_M123_1600.csv'
MANIFEST_SHA='4f52a962b313c459cd0d26e254ca43f3f2255bd2a71691b4c8e516d145678afe'
ROUTING=REPO/'manifests/CD_case_fold_map.csv'
ROUTING_SHA='81eaeae188a3fae21c0dd9ded75a2b50ea5a0ada859494c6b835c87012b18a62'
SOURCE_TRAIN=REPO/'manifests/AB_source_train.csv'
SOURCE_TRAIN_SHA='4b6041967e72dba2da6381a44268a7f4f2fad222edb35e03f25b0006eb672df4'
DATA_ROOT=Path(os.environ.get('MARC_DATA_ROOT','')).expanduser()
SHAPE=REPO/'configs/anatomy_stats_source_train.json'
ABLATION_ROOT=REPO/'artifacts/ab_only_rebuild/ablation_seed1'
TMUX_REQUIRED=True

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def readcsv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def verify_manifest():
    if not os.environ.get('MARC_DATA_ROOT') or not DATA_ROOT.is_dir():raise RuntimeError('SET_MARC_DATA_ROOT_TO_FUNDUS_DOFE_ROOT')
    if sha(MANIFEST)!=MANIFEST_SHA:raise RuntimeError('FROZEN_CD_MANIFEST_HASH_MISMATCH')
    rows=readcsv(MANIFEST)
    for row in rows:
        image_path=Path(row['image'])
        row['image']=str((image_path if image_path.is_absolute() else DATA_ROOT/image_path).resolve())
    if len(rows)!=1600 or {r['domain'] for r in rows}!={'C','D'}:raise RuntimeError('CD_FLOW_CARDINALITY_OR_DOMAIN_FAIL')
    ids={r['case_id'] for r in rows}
    if len(ids)!=800 or any(sum(x['case_id']==case for x in rows)!=2 for case in ids):raise RuntimeError('CD_FLOW_REPEAT_COUNT_FAIL')
    by_case={}
    for row in rows:
        prior=by_case.setdefault(row['case_id'],row)
        if any(prior[k]!=row[k] for k in ('image','image_sha256','transform','group_id','domain')):
            raise RuntimeError(f"repeat visit input mismatch:{row['case_id']}")
    for row in rows:
        if not Path(row['image']).is_file() or sha(row['image'])!=row['image_sha256']:
            raise RuntimeError(f"CD_IMAGE_HASH_MISMATCH:{row['case_id']}")
    if sha(ROUTING) != ROUTING_SHA:
        raise RuntimeError('FROZEN_C_D_ROUTING_HASH_MISMATCH')
    routing={r['formal_case_id']:int(r['routed_fold']) for r in readcsv(ROUTING)}
    if set(routing) != ids or set(routing.values()) != set(range(5)):
        raise RuntimeError('FROZEN_C_D_ROUTING_CASE_OR_FOLD_MISMATCH')
    return rows,routing

def install_no_target_gt_guard():
    blocked=[]
    bad=('/domain3/train/rois/mask/','/domain3/test/rois/mask/',
         '/domain4/train/rois/mask/','/domain4/test/rois/mask/',
         '/evaluation_only/','/evaluation_cache/','/target_gt/')
    def guard(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        name=os.fsdecode(args[0]).replace('\\','/').lower()
        if any(token in name for token in bad):
            blocked.append(name);raise RuntimeError('C_D_GT_READ_BLOCKED:'+name)
    sys.addaudithook(guard)
    return blocked

def prepare_ab_source_manifest():
    """Resolve only the A/B images used for source RGB statistics."""
    if sha(SOURCE_TRAIN) != SOURCE_TRAIN_SHA:
        raise RuntimeError('FROZEN_AB_SOURCE_MANIFEST_HASH_MISMATCH')
    domain_dirs = {'A': 'Domain1', 'B': 'Domain2'}
    images = []
    for row in readcsv(SOURCE_TRAIN):
        domain = row['domain']
        if row['source_split_verified'] != 'source_train' or domain not in domain_dirs:
            raise RuntimeError('AB_SOURCE_TRAIN_SPLIT_REQUIRED')
        image = (DATA_ROOT / row['image_path']).resolve()
        if not image.is_relative_to((DATA_ROOT / domain_dirs[domain]).resolve()):
            raise RuntimeError(f'AB_SOURCE_DOMAIN_PATH_MISMATCH:{image}')
        images.append({'image': str(image), 'domain': domain})
    target = RUNTIME / 'repro/manifests/AB_style_images.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image', 'domain'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(images)
    return target

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def build_marctta(seed,device):
    import stage76_p3_rim_anatomy_proxy as p3
    from frozen_cam import FrozenCAMAdapter
    source_manifest=json.loads((REPO/'reference/source_v2_manifest.json').read_text())
    source=next(x for x in source_manifest['seeds'] if int(x['seed'])==seed)
    checkpoint=REPO/'checkpoints'/f'seed{seed}'/'source.pt'
    if sha(checkpoint)!=source['sha256']:raise RuntimeError('MARC_SOURCE_V2_HASH_MISMATCH')
    folder=REPO/'artifacts/ab_only_rebuild/frozen_pro'/f'seed{seed}'
    mpath=folder/'mar'/f'mar_seed{seed}_five_fold_hgb.joblib'
    mr=json.loads((folder/'mar/training_receipt.json').read_text())
    if (mr['module']!='MAR' or int(mr['source_seed'])!=seed
        or mr['label_domain']!=['A','B'] or mr['label_source']!='AB_GT_OFFLINE_ONLY'
        or mr['target_domains_accessed'] or sha(mpath)!=mr['model_bundle_sha256']
        or sha(REPO/'audit/memory_oof_predictions.jsonl')!=mr['oof_predictions_sha256']):
        raise RuntimeError('AB_ONLY_MEMORY_RECEIPT_GATE_FAIL')
    memory=joblib.load(mpath)
    tau={int(x['outer_fold']):float(x['selected_tau']) for x in mr['threshold_rows']}
    if len(memory['columns'])!=108 or set(memory['models'])!=set(range(5)) or set(tau)!=set(range(5)):
        raise RuntimeError('AB_ONLY_MEMORY_PRO_INFERENCE_SCHEMA_OR_FOLD_FAIL')
    model=p3.make_model(device,checkpoint);anchor=p3.make_model(device,checkpoint).eval().requires_grad_(False)
    adapter=FrozenCAMAdapter(model,anchor,SHAPE,202)
    torch.random.set_rng_state(torch.Generator(device='cpu').manual_seed(202).get_state())
    mean,std=p3.source_style_stats(prepare_ab_source_manifest())
    shape=json.loads(SHAPE.read_text())
    return (adapter,anchor,mean,std,shape,checkpoint,memory,tau,
            {'native_method':'MARC-TTA A/B-only','source_weight_role':'Source V2 seed checkpoint',
             'memory_bundle_sha256':sha(mpath),
             'memory_training_receipt_sha256':sha(folder/'mar/training_receipt.json'),
             'memory_pro_enabled':True,'lvc_enabled':False})

def run(seed,gpu):
    if TMUX_REQUIRED and not os.environ.get('TMUX'):raise RuntimeError('OFFICIAL_RUN_REQUIRES_DEDICATED_TMUX')
    rows,routing=verify_manifest();device=torch.device(f'cuda:{gpu}')
    run_id=f"CDONLY_MARCTTA_SEED{seed}_ABL_MEMORY_ONLY"
    out=Path(os.environ.get('MARC_RUN_OUTPUT',str(ABLATION_ROOT/run_id))).expanduser().resolve()
    if out.exists():
        receipt_path=out/'inference_receipt.json'
        if receipt_path.is_file():
            receipt=json.loads(receipt_path.read_text())
            if (receipt.get('steps')==1600 and receipt.get('unique_cases')==800
                and receipt.get('flow_manifest_sha256')==MANIFEST_SHA
                and receipt.get('target_gt_read_during_prediction') is False
                and receipt.get('blocked_target_gt_paths')==[]):
                print(f'REUSE_VERIFIED_EXISTING_ABLATION_RECEIPT {receipt_path}',flush=True)
                return
            raise RuntimeError(f'EXISTING_ABLATION_RECEIPT_INVALID:{receipt_path}')
        print(f'WAITING_FOR_IDENTICAL_ABLATION_RUN {out}',flush=True)
        deadline=time.time()+6*60*60
        while time.time()<deadline:
            if receipt_path.is_file():
                receipt=json.loads(receipt_path.read_text())
                if (receipt.get('steps')==1600 and receipt.get('unique_cases')==800
                    and receipt.get('flow_manifest_sha256')==MANIFEST_SHA
                    and receipt.get('target_gt_read_during_prediction') is False
                    and receipt.get('blocked_target_gt_paths')==[]):
                    print(f'REUSE_VERIFIED_EXISTING_ABLATION_RECEIPT {receipt_path}',flush=True)
                    return
                raise RuntimeError(f'EXISTING_ABLATION_RECEIPT_INVALID:{receipt_path}')
            time.sleep(30)
        raise TimeoutError(f'EXISTING_ABLATION_RUN_DID_NOT_FINISH:{out}')
    out.mkdir(parents=True)
    blocked=install_no_target_gt_guard();start=time.time();seed_everything(202)
    import stage76_p3_rim_anatomy_proxy as p3
    adapter,anchor,mean,std,shape,checkpoint,memory,tau,details=build_marctta(seed,device)
    def image_tensor(item):
        import pressure_loader
        return p3.align_to_source(pressure_loader.load_image({'image':item['image'],'transform':'clean'}).to(device),mean,std)
    if adapter.pool.max_length!=40 or adapter.topk!=5:raise RuntimeError('MARC_MEMORY_CONFIGURATION_MISMATCH')
    predictions=[];events=[];case_ids=[]
    with torch.inference_mode():
        for index,item in enumerate(rows):
            x=image_tensor(item);case_id=item['case_id'];fold=routing[case_id]
            source=p3.to_prob(anchor(x))
            occurrence=f'{run_id}:{index:04d}'
            result=adapter.step_selected_gt_free(x,case_id,source,shape,occurrence,memory,tau[fold],fold)
            selected=result['selected'];fused=result['base_probability'] if selected is None else selected['probability']
            selected_id=result['selected_id'];selected_score=float(result['selected_score'])
            candidate_count=len(result['actions'])
            # The original fixed Source Anchor is applied inside the native
            # Stage90 path that creates base_probability and action scores.
            hard=fused.argmax(0).astype(np.uint8)
            event={'step':index,'case_id':case_id,'domain':item['domain'],'segment':item['segment'],
                   'group_id':item['group_id'],'memory_size':len(adapter.pool.name_list),
                   'memory_action':selected_id,'memory_score':selected_score,
                   'memory_candidates':candidate_count,'outer_fold':fold,
                   'memory_pro_enabled':True,'lvc_enabled':False,
                   'source_anchor':'native_fixed'}
            predictions.append(hard);case_ids.append(case_id);events.append(event)
            if (index+1)%100==0 or index+1==len(rows):
                print(f'{run_id} {index+1}/1600 elapsed={time.time()-start:.1f}s',flush=True)
    if len(predictions)!=1600 or blocked:raise RuntimeError('CD_ONLY_INFERENCE_CARDINALITY_OR_GT_ACCESS_FAIL')
    pred_path=out/'predictions.npz';np.savez_compressed(pred_path,case_ids=np.asarray(case_ids),predictions=np.asarray(predictions,dtype=np.uint8))
    event_path=out/'events.jsonl'
    with event_path.open('w',encoding='utf-8') as f:
        for row in events:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    receipt={'run_id':run_id,'method':'MARC-TTA A/B-only Memory Pro + native Source Anchor','seed':seed,'steps':len(rows),'unique_cases':len(set(case_ids)),
      'flow_manifest':str(MANIFEST.resolve()),'flow_manifest_sha256':MANIFEST_SHA,
      'source_checkpoint':str(checkpoint.resolve()),'source_checkpoint_sha256':sha(checkpoint),
      'ccd_sampling_seed':202,'memory_capacity':40,'topk':5,'batch_size':1,
      'domain_switch_resets_memory':False,'target_gt_read_during_prediction':False,
      'blocked_target_gt_paths':blocked,'prediction_file':str(pred_path.resolve()),
      'prediction_sha256':sha(pred_path),'events_file':str(event_path.resolve()),'events_sha256':sha(event_path),
      'details':details,'ablation':'memory_only',
      'source_anchor':'native_fixed',
      'memory_pro_enabled':True,'lvc_enabled':False,'elapsed_seconds':time.time()-start}
    (out/'inference_receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'output':str(out.resolve()),'receipt':receipt},indent=2,ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(1,),default=1);p.add_argument('--gpu',type=int,default=0);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:raise RuntimeError('pass --run from the official dedicated tmux session')
    run(a.seed,a.gpu)
if __name__=='__main__':main()
