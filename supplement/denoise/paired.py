"""Post hoc paired rank statistics on already mapped, authorized observations."""
import argparse
import ctypes
from pathlib import Path
import json
import zlib
import numpy as np
from scipy.stats import beta

DOMAINS = ('nips_task34','assist2009','ednet')
ARMS = ('primary','transfer','restricted')
CONTROLS = ('qikt','akt','simplekt')
METRICS = ('plain','window')
FITS = tuple((f,s) for f in range(5) for s in range(3))
NBOOT = 2000

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def strict_int(x):
    a=np.asarray(x)
    require(a.ndim==1 and a.dtype.kind in 'iuf' and np.isfinite(a).all() and
            (a>=0).all() and (a<2**53).all() and (a==np.floor(a)).all(),'invalid index')
    return a.astype(np.int64)

def universe(offsets,question,label):
    off,q,y=map(strict_int,(offsets,question,label))
    require(len(off)>=3 and off[0]==0 and off[-1]==len(q)==len(y) and
            (np.diff(off)>=0).all() and (y<=1).all(),'invalid canonical roster')
    return off,q,y

def weight_matrix(n,domain,draws=NBOOT):
    rng=np.random.default_rng(np.random.SeedSequence([2027,zlib.crc32(('tabD|'+domain).encode())]))
    return np.asarray([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(draws)],dtype=np.int32)

def sorted_scores(y,p):
    order=np.argsort(p,kind='mergesort')
    end=np.r_[p[order[:-1]]!=p[order[1:]],True]
    return order,end

def rank_score(y,p):
    order,end=sorted_scores(y,p)
    y=y[order]
    pos=np.diff(np.r_[0,np.cumsum(y)[end]])
    neg=np.diff(np.r_[0,np.cumsum(1-y)[end]])
    require(pos.sum()>0 and neg.sum()>0,'single class')
    return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))

def verify(pop,learner,position,question,label,score,reference):
    off,q,y=pop
    u,i,j,b=map(strict_int,(learner,position,question,label))
    p=np.asarray(score,dtype=np.float64)
    require(p.ndim==1 and len(u)==len(i)==len(j)==len(b)==len(p)>0,'length')
    require((u<len(off)-1).all() and (i<np.diff(off)[u]).all(),'out of range')
    k=off[u]+i
    require(len(np.unique(k))==len(k),'duplicate event')
    require(np.array_equal(q[k],j) and np.array_equal(y[k],b),'question or label conflict')
    require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),'invalid probability')
    require(0<=reference<=1 and abs(rank_score(b,p)-reference)<=.0002,'score mismatch')
    o=np.argsort(k)
    return k[o],p[o]

def shared(fits):
    require(len(fits)>0,'missing arm')
    k=fits[0][0]
    for x,_ in fits[1:]:
        if not np.array_equal(k,x):
            k=np.intersect1d(k,x,assume_unique=True)
    require(len(k)>0,'empty intersection')
    return k

def probability_interval(hits,total):
    require(total>0 and 0<=hits<=total,'tail counts')
    return [0. if hits==0 else float(beta.ppf(.025,hits,total-hits+1)),
            1. if hits==total else float(beta.ppf(.975,hits+1,total-hits))]

def bound(a,positive,negative,common_positive,common_negative):
    """Bounds in AUC units, given a certified subset and full pair mass."""
    require(0<=a<=1 and 0<common_positive<=positive and 0<common_negative<=negative,'pair mass')
    frac=(common_positive/positive)*(common_negative/negative)
    return max(0.,1.+(a-1.)/frac),min(1.,a/frac)

def accelerated(lib):
    fn=ctypes.CDLL(str(Path(lib).resolve())).ranked
    fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*5
    fn.restype=None
    return fn

def weighted(u,y,p,w,fast=None):
    order,end=sorted_scores(y,p)
    u=np.ascontiguousarray(u[order],dtype=np.int32)
    y=np.ascontiguousarray(y[order],dtype=np.uint8)
    require(w.ndim==2 and len(y)==len(u)==len(p)>0 and u.min()>=0 and u.max()<w.shape[1]
            and all(x<2**31 for x in (*w.shape,len(u))),'rank input')
    if fast is not None:
        out=np.empty(len(w))
        end=np.ascontiguousarray(end,dtype=np.uint8)
        w=np.ascontiguousarray(w,dtype=np.int32)
        fast(len(y),w.shape[1],len(w),*(v.ctypes.data for v in (u,y,end,w,out)))
        return out
    def single(sample):
        ww=sample[u]
        pos=np.diff(np.r_[0,np.cumsum(y*ww)[end]])
        neg=np.diff(np.r_[0,np.cumsum((1-y)*ww)[end]])
        if not pos.sum() or not neg.sum():return np.nan
        return np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum())
    return np.array(list(map(single,w)))

def sensitivity(a,b):
    a,b=map(lambda x:np.asarray(x).reshape(5,3),(a,b))
    fold=a.mean(1)-b.mean(1)
    slots=(a.mean(0)[:,None]-b.mean(0)[None,:]).flatten()
    omit=[float(np.delete(fold,i).mean()*100) for i in range(5)]
    return dict(d=float(fold.mean()*100),first=float(slots[0]*100),
                extra=float(100*(a[:,1:].mean()-b[:,1:].mean())),
                slot_min=float(slots.min()*100),slot_max=float(slots.max()*100),
                spans_zero=bool(slots.min()<0<slots.max()),leave_min=min(omit),leave_max=max(omit),
                **{'slot_'+str(i//3)+str(i%3):float(v*100) for i,v in enumerate(slots)},
                **{'omit_'+str(i):v for i,v in enumerate(omit)})

def evaluate(pop,fits,k,w,fast=None):
    off,q,y=pop
    require(len(fits)==len(FITS),'incomplete fits')
    u=np.searchsorted(off,k,side='right')-1
    y=y[k]
    pts=[]; boots=[]
    for keys,score in fits:
        ii=np.searchsorted(keys,k)
        require((ii<len(keys)).all() and np.array_equal(keys[ii],k),'not a subset')
        p=score[ii]
        pts.append(rank_score(y,p))
        boots.append(weighted(u,y,p,w,fast))
    return np.array(pts),np.array(boots).reshape(5,3,-1).mean(1)

def interval(a,b):
    d=(a[1]-b[1]).mean(0)
    good=d[np.isfinite(d)]
    require(len(good)>0,'no valid draws')
    le=int((good<=0).sum());ge=int((good>=0).sum());n=len(good)
    low,high=np.percentile(good,[2.5,97.5])
    l0,l1=probability_interval(le,n)
    g0,g1=probability_interval(ge,n)
    return dict(**sensitivity(a[0],b[0]),lo=float(low*100),hi=float(high*100),
                valid=n,undefined=len(d)-n,le=le,ge=ge,le_low=l0,le_high=l1,
                ge_low=g0,ge_high=g1,tail=min(1.,2*min(le,ge)/n))

def counts(pop,k,fa,fb):
    u=np.searchsorted(pop[0],k,side='right')-1
    return dict(learners=len(pop[0])-1,contributing=len(np.unique(u)),common=len(k),
                positive=int(pop[2][k].sum()),negative=int((1-pop[2][k]).sum()),
                **{s+'_'+tag:int(fn([len(x[0]) for x in f])) for f,s in ((fa,'model'),(fb,'control'))
                   for fn,tag in ((min,'min'),(max,'max'))})

def holder(root,domain,control,fast):
    """Read a private normalized roster and complete groups. Never infer alignment from order."""
    import hashlib
    index=json.loads((root/'index.json').read_text())
    def read(path):
        p=root/path
        require(not p.is_symlink() and p.resolve().parent==root.resolve(),'file scope')
        require(hashlib.sha256(p.read_bytes()).hexdigest()==index[path]['sha256'],'digest')
        return np.load(p,allow_pickle=False)
    with read('roster.npz') as z:
        pop=universe(z['offsets'],z['question'],z['label'])
    w=weight_matrix(len(pop[0])-1,domain)
    groups={}; response=[]
    controls=CONTROLS if control=='all' else (control,)
    for arm in (*ARMS,*controls):
        for metric in METRICS:
            names=[f'{domain}_{arm}_{metric}_{f}_{s}.npz' for f,s in FITS]
            if any(n not in index for n in names):continue
            fits=[]
            for n in names:
                with read(n) as z:
                    fits.append(verify(pop,z['learner'],z['position'],z['question'],z['label'],z['score'],index[n]['reference']))
            groups[arm,metric]=fits
    pairs=[(a,m) for a in ARMS for m in METRICS]
    if control=='all':
        for a,m in pairs:
            parts=[(x,m) for x in (a,*controls)]
            ready=all(z in groups for z in parts)
            if ready:
                k=shared([v for z in parts for v in groups[z]])
                scores={z:evaluate(pop,groups[z],k,w,fast) for z in parts}
            for b in controls:
                item=dict(scope='all_controls',arm=a,metric=m,control=b,status='unavailable')
                if ready:
                    item.update(status='paired',**counts(pop,k,groups[a,m],groups[b,m]),
                                **interval(scores[a,m],scores[b,m]))
                response.append(item)
        return response
    for scope,slots in [('pair',[z]) for z in pairs]+[('three_'+m,[(a,m) for a in ARMS]) for m in METRICS]+[('six',pairs)]:
        parts=[(x,m) for a,m in slots for x in (a,control)]
        if not all(z in groups for z in parts):
            response.extend(dict(scope=scope,arm=a,metric=m,status='unavailable') for a,m in slots)
            continue
        k=shared([v for z in parts for v in groups[z]])
        scores={z:evaluate(pop,groups[z],k,w,fast) for z in set(parts)}
        for a,m in slots:
            response.append(dict(scope=scope,arm=a,metric=m,status='paired',
                                 **counts(pop,k,groups[a,m],groups[control,m]),
                                 **interval(scores[a,m],scores[control,m])))
    return response

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    ap.add_argument('dataset',choices=DOMAINS)
    ap.add_argument('opponent',choices=(*CONTROLS,'all'))
    ap.add_argument('--library',type=Path)
    args=ap.parse_args()
    print(json.dumps(holder(args.directory,args.dataset,args.opponent,accelerated(args.library) if args.library else None),
                     allow_nan=False,indent=2))
