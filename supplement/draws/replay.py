"""Authorized use only. Produces confidential intermediate arrays in a NEW directory."""
import argparse
import csv
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
from inputs import PANELS, SETS, read_manifest, one_fit, seeds, roster, align, need
from kernels import load_library, weights, reference, direct, combine, quadratic, compare_paths

def write_csv(p,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def spec(panel):
    if panel=='keen':
        return [('original',(1.,0.,-1.)),('repair',(0.,1.,-1.))]
    if panel=='denoise':
        return [(a,(1.,-1.)) for a in SETS[panel][1:]]
    return [(panel,(.5,.5,-1.) if panel=='sparsekt' else (1.,-1.))]

def replay(task):
    (panel,ds),fits,maps,libpath,dest=task
    lib=load_library(libpath)
    streams=json.loads((HERE/'streams.json').read_bytes())
    unit=roster(panel,ds,maps)
    n=unit['size']
    first=weights(2027,streams[panel+'-'+ds],n,2000)
    full=np.vstack([np.ones((1,n),dtype=np.int32),first])
    shared=ds=='nips_task34' and panel in ('sparsekt','atdkt')
    if shared:
        full=np.vstack([full,weights(2027,streams['shared-'+ds],n,2000)])
    groups={}
    for a in SETS[panel]:
        groups[a]=[]
        for fold,seed in itertools.product(range(5),seeds(a)):
            v=one_fit(fits[ds,a,fold,seed],unit)
            gap=abs(reference(v['y'],v['p'])-v['score'])
            need(gap<=.0002,'full-event score mismatch '+panel+' '+ds+' '+a)
            v['gap']=gap
            groups[a].append(v)
    support=[];folds=[];tallies=[];overlap=[]
    seen={}
    aggregate=None
    for contrast,coeff in spec(panel):
        arms=('denoisekt',contrast) if panel=='denoise' else SETS[panel]
        tag=panel+'-'+ds+'-'+contrast
        if panel!='keen' or aggregate is None:
            keys,owner,y,probs,meta=align(groups,arms)
            aggregate=direct(lib,y,owner,probs,full,panel=='denoise')
        scores,mat,cross=aggregate
        delta,means,perfold=combine(scores,coeff)
        payload=dict(observed=delta[0],folds=perfold[:,0],original=delta[1:2001])
        if shared:
            payload['shared']=delta[2001:]
        agree=''
        if panel=='denoise':
            agree=compare_paths(delta,quadratic(mat,y,owner,full))
            for label,seed in [('streamA',202701),('streamB',202702)]:
                extra=weights(seed,streams[panel+'-'+ds],n,25000)
                b=quadratic(mat,y,owner,extra)
                # Re-evaluate any ties or near-zero contrasts by the original reduction.
                # A short fixed subsample also checks each new stream against a direct pass.
                take=np.union1d([0,len(b)-1],np.flatnonzero(np.abs(b)<1e-12))
                for offset in range(0,len(take),2000):
                    sub=take[offset:offset+2000]
                    test,_,_=direct(lib,y,owner,probs,np.vstack([full[:1],extra[sub]]),False)
                    exact=combine(test,coeff)[0][1:]
                    need(np.allclose(exact,b[sub],rtol=0,atol=1e-12,equal_nan=True),'stream mismatch')
                    b[sub]=exact
                payload[label]=b
            payload['pooled']=np.concatenate((payload['streamA'],payload['streamB']))
        np.savez(dest/(tag+'.npz'),**payload)
        support.append(dict(cell=tag,roster=n,contributing=len(np.unique(owner)),events=len(y),
                            positives=int(y.sum()),negatives=len(y)-int(y.sum()),**meta,
                            max_direct_gap=cross,max_quadratic_gap=agree))
        for a,c in zip(arms,coeff):
            ai=arms.index(a)
            for f in range(5):
                block=groups[a][3*f:3*f+3]
                counts=[len(x['y']) for x in block]
                folds.append(dict(cell=tag,arm=a,coefficient=c,fold=f,
                                  score_mean=means[ai,f,0],fold_difference=perfold[f,0],
                                  first_score=scores[15*ai+3*f,0],second_score=scores[15*ai+3*f+1,0],
                                  third_score=scores[15*ai+3*f+2,0],
                                  before_first=counts[0],before_second=counts[1],before_third=counts[2],
                                  min_lost=min(counts)-len(y),max_lost=max(counts)-len(y),
                                  skipped_sequences=sum(x['bad'] for x in block),
                                  skipped_positions=sum(x['skipped'] for x in block),
                                  max_record_gap=max(x['gap'] for x in block)))
        for other,(k,own,lab) in seen.items():
            _,a,b=np.intersect1d(k,keys,assume_unique=True,return_indices=True)
            overlap.append(dict(left=other,right=tag,shared_events=len(a),
                                left_only=len(k)-len(a),right_only=len(keys)-len(a),
                                common_contributors=len(np.intersect1d(own,owner)),
                                label_disagreements=int((lab[a]!=y[b]).sum())))
        seen[tag]=(keys,owner,y)
        tallies.append(dict(cell=tag,contrasts_scored=len(delta)-1,models=len(scores),
                            extra_draws=50000 if panel=='denoise' else 0))
        if panel=='denoise':
            del extra
    return support,folds,tallies,overlap

def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('root','inventory','library','work'):
        ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--workers',type=int,choices=(1,2,3,4),default=1)
    cfg=ap.parse_args()
    cfg.work.mkdir(mode=0o700,exist_ok=False)
    fits,maps=read_manifest(cfg.root,cfg.inventory)
    priority=[('denoise','nips_task34'),('sparsekt','assist2015'),('atdkt','bridge2algebra2006'),('sparsekt','nips_task34')]
    order=priority+[p for p in PANELS if p not in priority]
    tasks=[(p,fits,maps,cfg.library,cfg.work) for p in order]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        results=dict(zip(order,pool.map(replay,tasks)))
    for j,name in enumerate(('support','folds','tallies','overlap')):
        write_csv(cfg.work/(name+'.csv'),[x for p in PANELS for x in results[p][j]])

if __name__=='__main__':
    main()
