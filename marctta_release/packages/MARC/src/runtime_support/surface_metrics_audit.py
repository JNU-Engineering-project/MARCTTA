"""Independent surface-distance evaluation; never used by online decisions.

Primary correction retains legacy equal-direction means, connectivity=1,
unit pixel spacing, cap applied after averaging, and empty-mask policy.
Point-weighted ASSD is logged separately; OD union is explicitly additional.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

DEFINITION = {
    'primary': 'surface-to-surface; equal-direction mean; 4-neighbour boundary',
    'spacing': [1.0, 1.0], 'unit': 'pixel on resized 320x320 grid',
    'cap_after_average': 10.0, 'both_empty': 0.0, 'one_empty': 10.0,
    'secondary': 'surface-point-weighted symmetric mean',
    'regions': {'rim': 'class==1', 'cup': 'class==2', 'disc_union': 'class>0'},
    'reference': 'https://loli.github.io/medpy/_modules/medpy/metric/binary.html',
}

def surface_scores(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('need aligned 2D binary masks')
    if not a.any() and not b.any():
        return 0., 0.
    if not a.any() or not b.any():
        return 10., 10.
    st = ndimage.generate_binary_structure(2, 1)
    ae = a ^ ndimage.binary_erosion(a, st, border_value=0)
    be = b ^ ndimage.binary_erosion(b, st, border_value=0)
    ab = ndimage.distance_transform_edt(~be)[ae]
    ba = ndimage.distance_transform_edt(~ae)[be]
    return min(10., float((ab.mean()+ba.mean())/2)), min(10., float((ab.sum()+ba.sum())/(len(ab)+len(ba))))

def binary_dice(a, b):
    return float((2*np.count_nonzero(a & b)+1e-5)/(np.count_nonzero(a)+np.count_nonzero(b)+1e-5))

def evaluation_columns(pred, target):
    out = {}
    for name, a, b in [('rim',pred==1,target==1),('cup',pred==2,target==2),
                       ('disc_union',pred>0,target>0)]:
        equal, weighted = surface_scores(a,b)
        out[name+'_surface_assd_equal'] = equal
        out[name+'_surface_assd_point'] = weighted
        out[name+'_dice'] = binary_dice(a,b)
    out['surface_assd_equal_legacy_regions'] = (out['rim_surface_assd_equal']+out['cup_surface_assd_equal'])/2
    out['surface_assd_equal_disc_cup'] = (out['disc_union_surface_assd_equal']+out['cup_surface_assd_equal'])/2
    out['dice_disc_cup'] = (out['disc_union_dice']+out['cup_dice'])/2
    return out

def _manual_boundary(a):
    # Independent implementation, without scipy erosion or distance transform.
    points = []
    for y,x in zip(*np.where(a)):
        if any(ny<0 or nx<0 or ny>=a.shape[0] or nx>=a.shape[1] or not a[ny,nx]
               for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1))):
            points.append((y,x))
    return np.asarray(points,dtype=float)

def _brute(a,b):
    if not a.any() and not b.any(): return 0.,0.
    if not a.any() or not b.any(): return 10.,10.
    aa,bb = _manual_boundary(a),_manual_boundary(b)
    distances = np.sqrt(((aa[:,None]-bb[None,:])**2).sum(-1))
    ab,ba = distances.min(1),distances.min(0)
    return min(10.,float((ab.mean()+ba.mean())/2)),min(10.,float((ab.sum()+ba.sum())/(len(ab)+len(ba))))

def numerical_audit(legacy_file):
    legacy_bytes = legacy_file.read_bytes()
    tree = ast.parse(legacy_bytes)
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='capped_assd')
    namespace = {'ndimage':ndimage}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(legacy_file),'exec'),namespace)
    legacy = namespace['capped_assd']
    small=np.zeros((17,17),bool); small[6:11,6:11]=True
    large=np.zeros_like(small); large[3:14,3:14]=True
    empty=np.zeros_like(small)
    shifted=np.zeros_like(small);shifted[7:12,8:13]=True
    island=small.copy();island[1,1]=True
    edge=np.zeros_like(small);edge[0:4,0:4]=True
    tests=[('identical',small,small),('nested',small,large),('translation',small,shifted),
           ('island',small,island),('edge',small,edge),('empty_both',empty,empty),('empty_one',small,empty)]
    rng=np.random.default_rng(20261005)
    tests += [(f'random{i}',rng.random((12,12))>.8,rng.random((12,12))>.8) for i in range(12)]
    records=[]
    for name,a,b in tests:
        actual=surface_scores(a,b);expected=_brute(a,b)
        assert np.allclose(actual,expected,atol=1e-12,rtol=0), (name,actual,expected)
        assert np.allclose(actual,surface_scores(b,a),atol=1e-12,rtol=0)
        records.append({'case':name,'legacy':legacy(a,b),'surface_equal':actual[0],
                        'surface_point':actual[1],'independent_brute_passed':True})
    nested=next(r for r in records if r['case']=='nested')
    assert nested['surface_equal']>nested['legacy']
    return {'passed':True,'cases':records,'definition':DEFINITION,
            'legacy_file':str(legacy_file),'legacy_sha256':hashlib.sha256(legacy_bytes).hexdigest(),
            'evaluation_module_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'confirmed_legacy_distance_to_region_instead_of_surface':True}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--legacy-file',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    report=numerical_audit(args.legacy_file)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
