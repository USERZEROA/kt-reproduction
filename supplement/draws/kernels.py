"""Two implementations of the fixed-fit learner bootstrap. Keep all working arrays private."""
import ctypes as c
from pathlib import Path
import numpy as np
from inputs import need

def load_library(path):
    lib=c.CDLL(str(Path(path).resolve(strict=True)))
    i=c.c_int
    ptr=np.ctypeslib.ndpointer
    i32=ptr(dtype=np.int32,flags='C_CONTIGUOUS')
    i64=ptr(dtype=np.int64,flags='C_CONTIGUOUS')
    f64=ptr(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.count_pairs.argtypes=[i,i32,i32,f64,i,i32,i64]
    lib.pair_matrix.argtypes=[i,i32,i32,f64,i,i64]
    lib.count_pairs.restype=lib.pair_matrix.restype=None
    return lib

def weights(seed,stream,size,count):
    gen=np.random.default_rng(np.random.SeedSequence([seed,stream]))
    buf=np.empty((count,size),dtype=np.int32)
    for j in range(count):
        buf[j]=np.bincount(gen.integers(0,size,size),minlength=size)
    return buf

def twice_den(y,owner,w):
    size=w.shape[1]
    pn=np.bincount(owner[y==1],minlength=size)
    nn=np.bincount(owner[y==0],minlength=size)
    p=w@pn
    n=w@nn
    need(int(p.max())+int(n.max())<2**30 and 2*int(p.max())*int(n.max())*15<2**53,
         'integer exactness bound')
    return 2*p*n

def reference(y,p,w=None):
    # Group negatives at each distinct score, independent of the compiled traversal.
    _,labels=np.unique(p,return_inverse=True)
    w=np.ones(len(p),dtype=float) if w is None else w.astype(float)
    neg=np.bincount(labels,w*(1-y))
    pos=np.bincount(labels,w*y)
    den=neg.sum()*pos.sum()
    return (pos*(np.cumsum(neg)-neg*.5)).sum()/den if den else np.nan

def direct(lib,y,owner,probs,w,make_matrix):
    n,size=len(y),w.shape[1]
    need(0<n<2**30 and size>0 and size*w.shape[0]<2**31 and
         owner.min()>=0 and owner.max()<size and owner.shape==y.shape,'kernel shape')
    need(np.all(w>=0) and np.all(w.sum(axis=1)==size),'learner counts')
    den=twice_den(y,owner,w)
    trans=np.ascontiguousarray(w.T,dtype=np.int32)
    matrix=np.zeros((size,size),dtype=np.int64) if make_matrix else None
    scored=[]
    worst=0.
    for j,p in enumerate(probs):
        need(p.shape==y.shape and np.all(np.isfinite(p)),'score length')
        idx=np.argsort(p,kind='stable')
        args=(n,owner[idx].astype(np.int32),y[idx].astype(np.int32),p[idx].astype(float))
        hits=np.empty(len(w),dtype=np.int64)
        lib.count_pairs(*args,len(w),trans,hits)
        need(np.all((hits>=0)&(hits<=den)),'weighted pair bounds')
        val=np.divide(hits,den,where=den>0,out=np.full(len(w),np.nan))
        for d in sorted({0,1,len(w)-1}):
            v=reference(y,p,w[d,owner])
            if not (np.isnan(v) and np.isnan(val[d])):
                need(abs(v-val[d])<=1e-12,'reference weighted score')
                worst=max(worst,abs(v-val[d]))
        scored.append(val)
        if make_matrix:
            tmp=np.zeros_like(matrix)
            lib.pair_matrix(*args,size,tmp)
            matrix+=tmp if j<15 else -tmp
    return np.stack(scored),matrix,float(worst)

def combine(values,coeff):
    # fit order is arm, fold, seed. Reduce seeds before folds.
    means=values.reshape(len(coeff),5,3,-1).mean(axis=2)
    folds=sum(c*x for c,x in zip(coeff,means))
    return folds.mean(axis=0),means,folds

def quadratic(mat,y,owner,w):
    den=twice_den(y,owner,w)
    x=mat.astype(float)
    totals=np.empty(len(w))
    for i in range(0,len(w),512):
        block=w[i:i+512].astype(float)
        totals[i:i+len(block)]=((block@x)*block).sum(axis=1)
    need(np.all(totals==np.round(totals)) and np.all(np.abs(totals)<=15*den),'pair contraction')
    return np.divide(totals,15*den,where=den>0,out=np.full(len(w),np.nan))

def compare_paths(a,b):
    need(np.array_equal(np.isfinite(a),np.isfinite(b)),'different valid draws')
    ok=np.isfinite(a)
    err=np.max(np.abs(a[ok]-b[ok]),initial=0.)
    need(err<=1e-12 and np.array_equal(np.sign(a[ok]),np.sign(b[ok])),'kernel disagreement')
    return float(err)
