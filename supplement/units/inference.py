"""Paired learner resampling and identification envelopes for event AUC."""
import ctypes
import subprocess
from pathlib import Path
import numpy as np

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def compile_scan(destination):
    lib = Path(destination).resolve()
    check(not lib.exists(), "use a new build directory")
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off",
                    "-shared", "-fPIC", str(Path(__file__).with_name("rank.cpp")),
                    "-o", str(lib)], check=True)
    return lib

def weights(n, seed, b=2000):
    check(n > 0, "no learners")
    rng = np.random.Generator(np.random.PCG64(seed))
    w = np.empty((b+1, n), float)
    w[0] = 1.
    for i in range(1, b+1):
        w[i] = np.bincount(rng.integers(n, size=n), minlength=n)
    return w.T.copy()

def auc(y, score, mass):
    order = np.argsort(score, kind="stable")
    z, s, w = y[order], score[order], mass[order]
    if not len(z):
        return np.nan
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1])+1]
    pos = np.add.reduceat(w*z, starts)
    neg = np.add.reduceat(w*(1-z), starts)
    den = pos.sum()*neg.sum()
    return pos.dot(np.cumsum(neg)-.5*neg)/den if den else np.nan

def scan(y, score, w, learner, draws, lib=None):
    y, score, w, learner = map(np.asarray, (y, score, w, learner))
    check(y.ndim == 1 and len(y) and y.shape == score.shape == w.shape == learner.shape,
          "unequal scoring arrays")
    check(np.isin(y,[0,1]).all() and np.all((0 <= score) & (score <= 1))
          and np.isfinite(w).all() and (w > 0).all(), "bad score, weight or truth")
    check(learner.dtype.kind in "iu" and learner.min() >= 0 and learner.max() < len(draws)
          and draws.ndim == 2 and len(y) < 2**31 and max(draws.shape) < 2**31, "bad cluster index")
    if lib is None:
        return np.array([auc(y, score, w*v[learner]) for v in draws.T])
    rank = ctypes.CDLL(str(lib)).ranks
    rank.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*6
    rank.restype = None
    ix = np.argsort(score, kind="stable")
    answer = np.empty(draws.shape[1], float)
    buffers = [np.ascontiguousarray(a[ix],dtype=t) for a,t in
               [(learner,np.int32),(y,np.int8),(score,float),(w,float)]]
    buffers.extend([np.ascontiguousarray(draws,dtype=float),answer])
    rank(len(y),len(answer),*(a.ctypes.data for a in buffers))
    check(np.isclose(answer[0],auc(y,score,w),rtol=0,atol=1e-10,equal_nan=True), "unit weights")
    return answer

def envelope(y, score, mass, uncertainty, total_pos, total_neg):
    """Outer bounds. All pair costs involving unobserved targets lie in [0,1]."""
    delta = np.where(y==1,1.,-1.)*uncertainty
    lower = auc(y, np.maximum(0,np.minimum(1,score-delta)), mass)
    upper = auc(y, np.maximum(0,np.minimum(1,score+delta)), mass)
    r = float(mass[y==1].sum()*mass[y==0].sum()/(total_pos*total_neg))
    check(-1e-10 <= r <= 1+1e-10, "invalid pair mass")
    return np.array([lower,upper,lower*r,upper*r+(1-r),r])

def estimate(draw):
    valid = draw[1:][np.isfinite(draw[1:])]
    limits = np.percentile(valid,[2.5,97.5],method="linear") if len(valid) else [np.nan]*2
    return dict(points=100*draw[0],lo=100*limits[0],hi=100*limits[1],valid=len(valid),
                invalid=len(draw)-1-len(valid),below=int((valid<0).sum()),
                equal=int((valid==0).sum()),above=int((valid>0).sum()))
