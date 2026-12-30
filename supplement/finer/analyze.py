"""Aggregate a completed paired run. Keep the work directory private."""
import json
from pathlib import Path
import argparse, itertools
import numpy as np
from sklearn.metrics import roc_auc_score
from holder import emit, subsets, scores, ARMS, FITS, SPLITS
def probability_delta(p,q,m):
    d=np.abs(p[m].astype(float)-q[m].astype(float))
    return dict(n=int(d.size),unequal=int((d!=0).sum()),moved=int((d>1e-6).sum()),
                mae=float(d.mean()) if d.size else None,maximum=float(d.max()) if d.size else None,
                flip=int(((p[m]>=.5)!=(q[m]>=.5)).sum()))
def order(p,y):
    k=np.argsort(p,kind='stable')
    edges=np.flatnonzero(np.r_[True,p[k][1:]!=p[k][:-1]])
    def evaluate(weight):
        total=np.add.reduceat(weight[k],edges)
        pos=np.add.reduceat(weight[k]*y[k],edges)
        neg=total-pos
        den=pos.sum()*neg.sum()
        return ((2*neg.cumsum()-neg)*pos).sum()/(2*den) if den else np.nan
    assert abs(evaluate(np.ones(len(y),np.int64))-roc_auc_score(y,p))<1e-12
    return evaluate
def interval(y,p,q,id):
    _,ix=np.unique(id,return_inverse=True)
    n=int(ix.max()+1)
    l=order(p,y)
    r=order(q,y)
    rng=np.random.default_rng(1644877)
    draws=[]
    for _ in range(2000):
        weight=np.bincount(rng.integers(n,size=n),minlength=n)[ix]
        draws.append(100*(l(weight)-r(weight)))
    valid=np.isfinite(draws)
    bounds=np.quantile(np.asarray(draws)[valid],[.025,.975],method='linear').tolist() if valid.any() else [None,None]
    return dict(clusters=n,draws=len(draws),omitted=int((~valid).sum()),lower=bounds[0],upper=bounds[1],
                points=float(100*(roc_auc_score(y,p)-roc_auc_score(y,q))))
def run(work,private=None):
    priv=private if private is not None else work/'private'
    dest=work/'out'
    with np.load(priv/'test.npz',allow_pickle=False) as a:q,qa,sid=a['q'],a['qa'],a['sid']
    results=json.loads((dest/'scores.json').read_text())
    train=json.loads((dest/'training.json').read_text())
    assert train['reuse']['init']==train['adapter']['init']
    for arm in FITS:
        rec=train[arm]
        assert len(rec['epochs'])==25 and max(rec['epochs'],key=lambda t:t['valid'])['epoch']==rec['best_epoch']
    y=qa>110
    repeat=(q==np.roll(q,1,1))&(q==np.roll(q,2,1))&(np.arange(q.shape[1])>=2)&(qa>0)
    history=2*np.roll(y,2,1).astype(int)+np.roll(y,1,1)
    exposed=repeat&((history==0)|(history==3))
    fired=exposed&(np.roll(y,1,1)==y)
    assert set(results)=={a+'_'+b for a in FITS for b in ARMS}
    routes={tag:{k:np.load(priv/(k+tag+'.npy'),allow_pickle=False) for k in results}
            for tag in ('','_main')}
    for tag,route in routes.items():
        for p in route.values():
            assert p.shape==q.shape
            if tag:
                use=subsets(qa)['main']
                assert np.isfinite(p[use]).all() and np.isnan(p[~use]).all()
            else:assert np.isfinite(p).all()
    zero={}
    for arm in ARMS:
        with np.load(priv/('test_'+arm+'.npz'),allow_pickle=False) as d:zero[arm]=d['arr_4'].any((-1,-2))
    multiple={}
    for view,m in subsets(qa).items():
        pred=routes["_main" if view=="main" else ""]
        ids=np.broadcast_to(sid[:,None],qa.shape)
        conditional={}
        for head in range(4):
            for tail in (None,0,1):
                suffix='' if tail is None else str(tail)
                s=m&repeat&(history==head)
                if tail is not None:s=s&(y==tail)
                c={k:int(((p[s]>=.5)==y[s]).sum()) for k,p in pred.items()}
                conditional[f'{head:02b}'+suffix]=dict(n=int(s.sum()),sequences=len(np.unique(ids[s])),positive=int(y[s].sum()),correct=c)
        strata={'any':m,'fired':fired&m,'exposed_unfired':exposed&~fired&m,'unexposed':m&~exposed}
        for l,r in itertools.product([True,False],repeat=2):
            key='zero_'+'Y' if l else 'zero_N'
            key+='Y' if r else 'N'
            strata[key]=m&(zero['reuse']==l)&(zero['adapter']==r)
        rows={}
        for key,s in strata.items():
            rows[key]=dict(n=int(s.sum()),exposed=int((s&exposed).sum()),fired=int((s&fired).sum()),comparisons={},metrics={})
            for name,p in pred.items():
                sc=scores(q,qa,p,s)
                rows[key]['metrics'][name]=sc
                if key=='any':assert sc==results[name]['views'][view]
            pairs=[('reuse_reuse','adapter_adapter')]
            for name in FITS:pairs.extend([(name+'_historical',name+'_adapter'),(name+'_reuse',name+'_adapter'),(name+'_reuse',name+'_historical')])
            for u,v in pairs:
                rows[key]['comparisons'][u+'-'+v]=probability_delta(pred[u],pred[v],s)
        multiple[view]=dict(conditional=conditional,strata=rows)
        emit(dest/'paired.json',multiple)
    gaps={}
    for name,m in subsets(qa).items():
        pred=routes["_main" if name=="main" else ""]
        gaps[name]=interval(y[m],pred['reuse_reuse'][m],pred['adapter_adapter'][m],ids[m])
        emit(dest/'intervals.json',gaps)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    run(p.parse_args().work)
