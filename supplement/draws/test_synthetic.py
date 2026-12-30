"""Optional synthetic checks. No study files or table values are required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import itertools
import numpy as np
from inputs import align,need
from kernels import load_library,direct,quadratic,combine,weights
from check import bracket,direction
from precision import holm,interval,GRID

def brute(y,p,owner,w):
    pos=np.flatnonzero(y==1)
    neg=np.flatnonzero(y==0)
    total=hits=0
    for a,b in itertools.product(pos,neg):
        v=int(w[owner[a]])*int(w[owner[b]])
        total+=v
        hits+=v*(float(p[a]>p[b])+.5*float(p[a]==p[b]))
    return hits/total if total else np.nan

def example(lib):
    # Unequal event multiplicities, a silent learner, ties and one-class draws.
    y=np.array([1,0,1,1,0,0,1,1,0])
    ids=np.array([0,0,0,1,2,2,3,3,2])
    p=np.array([.5,.5,.1,.8,.5,.1,.2,.5,.8])
    q=p[::-1].copy()
    w=np.vstack([np.ones(5,dtype=np.int32),np.eye(5,dtype=np.int32)*5,weights(43,55,5,269)])
    fits=[p]*15+[q]*15
    values,mat,_=direct(lib,y,ids,fits,w,True)
    full=combine(values,[1.,-1.])[0]
    explicit=np.array([brute(y,p,ids,a)-brute(y,q,ids,a) for a in w])
    for x in (full,quadratic(mat,y,ids,w)):
        need(np.allclose(x,explicit,rtol=0,atol=1e-12,equal_nan=True),'explicit pairs')
    need(np.any(~np.isfinite(full)) and np.any(np.isfinite(full)),'invalid handling')
    d=np.array([np.nan,-3.,0.,0.,8.])
    finite=d[np.isfinite(d)]
    need((finite<=0).sum()==3 and (finite>=0).sum()==3 and
         min(1.,2*min((finite<=0).mean(),(finite>=0).mean()))==1.,'zero ties')
    need(bracket(2000,1)==(50,51,.975) and bracket(2000,39)==(1950,1951,.025),'linear quantiles')
    need(direction(0.,1.)==direction(-1.,0.)=='includes_zero','touching intervals')
    need(holm([.032,.011,.011,1])[0]==[.064,.044,.044,1.],'stable ties and missing slot')
    need(interval(0,2000)[0]==0 and interval(0,2000)[1]>0 and
         interval(2000,2000)[1]==GRID,'finite tail bound')
    # One discordant question at the boundary, one out-of-support record.
    k=np.column_stack([np.arange(1001),np.zeros(1001)]).astype('>i8').view('V16').ravel()
    def fit(n):
        return dict(key=k[:n],owner=np.arange(n)%5,y=np.arange(n)%2,p=np.ones(n),q=np.zeros(n))
    a,b=fit(1001),fit(1000)
    b['q'][0]=1
    common,_,_,_,meta=align({'a':[a],'b':[b]},['a','b'])
    need(len(common)==999 and meta['excluded_union']==1,'conflict union')
    b['q'][1]=1
    try:align({'a':[a],'b':[b]},['a','b'])
    except ValueError:pass
    else:raise ValueError('question conflict accepted')
    print('Synthetic tie, support, sign, finite-draw, quantile and adjustment checks passed.')

if __name__=='__main__':example(load_library(sys.argv[1]))
