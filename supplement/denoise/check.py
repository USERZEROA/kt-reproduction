"""Offline structural, aggregate and synthetic checks. No private inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import csv
import hashlib
from itertools import product
import math
import numpy as np
import derive as D
import paired as P

def reject(fn):
    try:fn()
    except ValueError:return
    raise RuntimeError('invalid input accepted')

def synthetic():
    pop=P.universe([0,3,5,7,7],[4,4,7,3,5,6,8],[0,1,0,1,0,1,0])
    k=np.arange(7);u=np.array([0,0,0,1,1,2,2]);i=np.array([0,1,2,0,1,0,1])
    q,y=pop[1:];p=np.array([.2,.2,.1,.9,.4,.7,.3])
    def brute(y,p,w):
        ps=[(a,b) for a in range(len(y)) for b in range(len(y)) if y[a] and not y[b]]
        den=sum(w[a]*w[b] for a,b in ps)
        return sum(w[a]*w[b]*((1. if p[a]>p[b] else .5) if p[a]>=p[b] else 0.) for a,b in ps)/den if den else np.nan
    ref=brute(y,p,np.ones(len(p)))
    obs=P.verify(pop,u[::-1],i[::-1],q[::-1],y[::-1],p[::-1],ref)
    P.require(np.array_equal(obs[0],k) and np.array_equal(obs[1],p),'reorder')
    # Identical score and label sequences alone cannot establish event identity.
    bad=i.copy();bad[1]=0
    reject(lambda:P.verify(pop,u,bad,q,y,p,ref))
    reject(lambda:P.verify(pop,u,i,q+1,y,p,ref))
    reject(lambda:P.verify(pop,u,i,q,1-y,p,ref))
    reject(lambda:P.verify(pop,u,i+7,q,y,p,ref))
    reject(lambda:P.verify(pop,u,i,q,y,np.full(7,np.nan),ref))
    reject(lambda:P.verify(pop,u,i,q,y,p,ref-.001))
    reject(lambda:P.shared([(k[:2],p[:2]),(k[2:],p[2:])]))
    reject(lambda:P.rank_score(np.ones(3,dtype=int),p[:3]))
    reject(lambda:P.bound(.4,4,8,5,1))
    reject(lambda:P.evaluate(pop,[obs],k,np.ones((1,4))))
    w=P.weight_matrix(4,'toy',96)
    w[0]=[0,0,0,4]  # One defined negative control for the empty-support draw.
    z=P.weighted(u,y,p,w)
    alt=np.array([brute(y,p,v[u]) for v in w])
    P.require(np.allclose(z,alt,equal_nan=True,atol=1e-14,rtol=0),'ties')
    P.require(np.isnan(z).any(),'missing class')
    short=P.verify(pop,u[:-1],i[:-1],q[:-1],y[:-1],p[:-1],P.rank_score(y[:-1],p[:-1]))
    kk=P.shared([obs,short])
    P.require(np.array_equal(kk,k[:-1]),'unequal support')
    ax=P.evaluate(pop,[obs]*15,kk,w)
    bx=P.evaluate(pop,[short]*15,kk,w)
    probe=P.interval(ax,bx)
    P.require(probe['d']==0 and probe['le']==probe['ge']==probe['valid'] and probe['tail']==1,'ties at zero')
    r=P.bound(.75,4,4,2,4)
    P.require(r==(.5,1.) and P.bound(.7,4,4,4,4)==(.7,.7),'bounds')
    P.require(P.probability_interval(0,2000)[1]>0,'zero tail uncertainty')
    return len(z)

def main():
    root=D.ROOT
    pins={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ')
        P.require(Path(name).name==name and name not in pins and not (root/name).is_symlink(),'manifest path')
        pins[name]=h
    P.require(set(pins)=={v.name for v in root.iterdir() if v.is_file() and v.name!='SHA256SUMS'},'inventory')
    for name,h in pins.items():
        P.require(hashlib.sha256((root/name).read_bytes()).hexdigest()==h,'digest')
    D.compare()
    primary=D.indexed(D.read('paired.csv'),'dataset','control')
    all_controls=D.indexed(D.read('common.csv'),'dataset','control','arm','metric')
    support=D.indexed(D.read('support.csv'),'dataset','control','metric')
    reference=D.indexed(D.read('reference.csv'),'dataset','control','arm','metric')
    coverage=D.indexed(D.read('coverage.csv'),'dataset','arm')
    P.require((len(primary),len(all_controls),len(reference),len(coverage))==(9,54,54,18),'scope')
    def close(x,y):P.require(abs(float(x)-float(y))<1e-10,'value')
    for x in D.read('contrasts.csv'):
        d,b,a,m=(x[k] for k in ('dataset','control','arm','metric'))
        hist=reference[d,b,a,m]
        close(x['historical_marginal'],hist['previous_gap'])
        close(x['marginal'],hist['verified_full_record_gap'])
        close(x['source_shift'],hist['source_shift'])
        close(float(x['model_mean'])-float(x['control_mean']),x['marginal'])
        alt=all_controls[d,b,a,m]
        P.require(alt['status']==x['paired_status'],'availability')
        if alt['status']=='unavailable':
            P.require(alt['d']==alt['lo']==alt['hi']==x['paired_d']=='NA','missing data')
        else:
            P.require(int(alt['common'])<=int(x['paired_common']),'common denominator')
            P.require(int(alt['common'])==int(alt['positive'])+int(alt['negative']),'support')
            if int(alt['common'])==int(x['paired_common']):
                for k in ('d','lo','hi'):close(alt[k],x['paired_'+k])
    for d in P.DOMAINS:
        P.require(len({all_controls[d,b,'primary','plain']['common'] for b in P.CONTROLS})==1,'all controls')
        for b in P.CONTROLS:
            x=primary[d,b]
            P.require(x['common']==support[d,b,'plain']['joint_n'],'plain denominator')
            P.require(x['learners']==support[d,b,'plain']['joint_learners'],'roster')
            P.require(x['matches']=='True' and x['registered_direction'] in ['same','opposite'],'historical check')
            for row in [x,all_controls[d,b,'primary','plain']]:
                n=int(row['valid'])
                P.require(n+int(row['undefined'])==P.NBOOT,'replicates')
                close(row['tail'],min(1,2*min(int(row['le']),int(row['ge']))/n))
                for k in ('le','ge'):
                    lo,hi=P.probability_interval(int(row[k]),n)
                    close(lo,row[k+'_low']);close(hi,row[k+'_high'])
    adj=0
    for i,x in enumerate(sorted(primary.values(),key=lambda row:float(row['tail']))):
        adj=max(adj,min(1,(len(primary)-i)*float(x['tail'])))
        close(adj,x['holm']);close(adj,x['original_holm'])
    draws=synthetic()
    print('PASS. Verified file digests, nine historical checks, 54 contrasts, common support, selection, tail precision, bounds and synthetic rank checks (%d draws).'%draws)

if __name__=='__main__':main()
