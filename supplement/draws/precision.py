"""Simultaneous Monte Carlo envelopes for both inclusive signs of each distribution."""
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from functools import lru_cache
from math import log1p, exp

DISTRIBUTIONS=18+2+3*9
TAILS=2*DISTRIBUTIONS
DENOM=20*2*TAILS   # one side of each two-sided interval
GRID=10**8

def holm(ps):
    if not all(0<=x<=1 for x in ps):
        raise ValueError('invalid marginal probability')
    out=[0]*len(ps)
    order=sorted(range(len(ps)),key=lambda i:ps[i])
    highest=0.
    rank=[0]*len(ps)
    for j,i in enumerate(order):
        rank[i]=j+1
        highest=max(highest,min(1.,(len(ps)-j)*ps[i]))
        out[i]=highest
    return out,rank

def cdf(k,n,x):
    if x==0:return 1.
    if x==1:return 0.
    # Root proposal only. The final inequalities use directed arithmetic.
    import math
    a=math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    t=exp(a+k*math.log(x)+(n-k)*log1p(-x))
    if not t:return float(k>n*x)
    total=t
    for j in range(k,0,-1):
        t*=j*(1-x)/((n-j+1)*x)
        total+=t
        if t<1e-18*total and (j-1)<(n+1)*x:
            break
    return total

def certify(k,n,tick,lower):
    # Lower endpoint for observed k: CDF(k-1) >= 1-alpha/2.
    # Upper endpoint for observed k: CDF(k) <= alpha/2.
    if lower and tick==0 or not lower and tick==GRID:
        return True
    with localcontext() as ctx:
        ctx.prec=50
        ctx.rounding=ROUND_FLOOR if lower else ROUND_CEILING
        a=Decimal(tick)
        b=Decimal(GRID-tick)
        x=b/GRID
        r=Decimal(1)
        power=n
        while power:
            if power&1:r*=x
            x*=x
            power//=2
        total=r
        for i in range(1,(k if lower else k+1)):
            r=r*(n-i+1)*a/(i*b)
            total+=r
        # Compare to integers to avoid rounding the target quantile.
        return total*DENOM>=DENOM-1 if lower else total*DENOM<=1

def endpoint(k,n,lower):
    if lower and k==0:return 0
    if not lower and k==n:return GRID
    lo,hi=0,GRID
    threshold=1.-1./DENOM if lower else 1./DENOM
    while hi-lo>1:
        mid=(hi+lo)//2
        if cdf(k-int(lower),n,mid/GRID)>threshold:lo=mid
        else:hi=mid
    tick=lo if lower else hi
    while not certify(k,n,tick,lower):
        tick+=-1 if lower else 1
    return tick

@lru_cache(None)
def interval(k,n):
    if n<1 or not 0<=k<=n:
        raise ValueError('empty or inconsistent sign count')
    if 2*k>n:
        l,h=interval(n-k,n)
        return GRID-h,GRID-l
    return endpoint(k,n,True),endpoint(k,n,False)

def signs(left,right,n):
    a,b=interval(left,n)
    x,y=interval(right,n)
    return dict(le_lower=a/GRID,le_upper=b/GRID,ge_lower=x/GRID,ge_upper=y/GRID,
                raw_lower=min(GRID,2*min(a,x))/GRID,raw_upper=min(GRID,2*min(b,y))/GRID)
