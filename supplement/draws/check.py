"""Data-free recount from fold scores, unordered sign histograms and adjacent ranks."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from collections import Counter, defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from precision import signs,holm,DISTRIBUTIONS,GRID
from archive import historical,load_published

K=['keen-'+ds+'-'+a for a in ('original','repair') for ds in ('assist2009','assist2015')]
D=['denoise-'+ds+'-'+a for ds in ('assist2009','nips_task34','ednet') for a in ('qikt','akt','simplekt')]
I=[a+'-'+ds+'-'+a for a,ds in [('sparsekt','assist2015'),('sparsekt','nips_task34'),
    ('atdkt','algebra2005'),('atdkt','bridge2algebra2006'),('atdkt','nips_task34')]]
PRIMARY=K+D+I
ALT=[s for s in I if 'nips_task34' in s]
SIZES={'original':2000,'shared':2000,'streamA':25000,'streamB':25000,'pooled':50000}
KEYS=[('original',s) for s in PRIMARY]+[('shared',s) for s in ALT]+[(k,s) for k in ('streamA','streamB','pooled') for s in D]
FAMILIES={'keen':K,'denoise':D,'ir_initial':I,'ir_corrected':I,
          'ir_initial_shared':I,'ir_corrected_shared':I,'streamA':D,'streamB':D,'pooled':D}
TOL=1e-12

def require(ok,msg):
    if not ok:raise ValueError(msg)
def close(x,y):
    require(abs(float(x)-float(y))<=TOL,'numeric disagreement')
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def unique(rows,fields):
    keyed={tuple(r[k] for k in fields):r for r in rows}
    require(len(keyed)==len(rows),'duplicate record')
    return keyed
def write(p,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,tuple(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def compare(actual,expected,keys):
    a,b=unique(actual,keys),unique(expected,keys)
    require(a.keys()==b.keys(),'unexpected row inventory')
    for k,row in a.items():
        for f in set(row)|set(b[k]):
            x,y=row.get(f,''),b[k].get(f,'')
            if isinstance(x,(float,int)):close(x,y)
            else:require(str(x)==str(y),'mismatch in '+f)
def coeffs(cell):
    if cell in K:return {'original':float(cell.endswith('-original')),'repair':float(cell.endswith('-repair')),'akt_kc':-1.}
    if cell in D:return {'denoisekt':1.,cell.split('-')[-1]:-1.}
    if cell.startswith('sparsekt'):return {'sparsekt_soft':.5,'sparsekt_topk':.5,'sakt':-1.}
    return {'atdkt':1.,'dkt':-1.}

def audit_inventory(root,folds):
    rows=read(root/'fit_index.csv')
    indexed=unique(rows,['dataset','arm','fold','seed'])
    sources=unique(rows,['snapshot','file_index'])
    require(len(sources)==450 and all(int(t[1])>=0 for t in sources),'file index')
    used=set()
    streams=set()
    for (cell,a,f),row in folds.items():
        panel,ds,_=cell.split('-')
        streams.add(panel+'-'+ds)
        order=('base','1','2') if cell in D else (
            ('1','2','42') if a in ('original','repair') else
            ('3407' if a in ('akt_kc','atdkt') else '42','1','2'))
        for part,seed in zip(('first','second','third'),order):
            key=(ds,a,f,seed)
            used.add(key)
            src=indexed[key]
            role=panel if cell in K+D else ('corrected' if ds=='assist2015' else 'initial')
            require(src['snapshot']==role and 0<=float(src['score'])<=1,'source key or score')
            if int(row['max_lost'])==0:
                require(abs(float(src['score'])-float(row[part+'_score']))<=float(row['max_record_gap'])+TOL,
                        'full support record')
    require(used==set(indexed),'fit index mismatch')
    stream_ids=json.loads((root/'streams.json').read_bytes())
    require(set(stream_ids)==streams|{'shared-nips_task34'} and len(set(stream_ids.values()))==11
            and all(type(x)==int and 0<=x<2**32 for x in stream_ids.values()),'stream inventory')

def audit_folds(root):
    support=unique(read(root/'support.csv'),['cell'])
    folds=unique(read(root/'folds.csv'),['cell','arm','fold'])
    require(set(support)=={(s,) for s in PRIMARY},'support inventory')
    require(set(folds)=={(s,a,str(f)) for s in PRIMARY for a in coeffs(s) for f in range(5)},'fold inventory')
    audit_inventory(HERE,folds)
    obs={}
    for cell in PRIMARY:
        s=support[cell,]
        n,active,total,start,drop=[int(s[k]) for k in ('roster','contributing','events','intersection','excluded_union')]
        require(n>=active>0 and total==start-drop and total==int(s['positives'])+int(s['negatives']),'support totals')
        iq,iy=int(s['question_conflicts']),int(s['label_conflicts'])
        require(max(iq,iy)<=drop<=iq+iy and 0<=int(s['max_question_conflicts'])<=start*.001 and
                0<=int(s['max_label_conflicts'])<=start*.005,'alignment exclusions')
        require(float(s['max_direct_gap'])<=TOL and (cell in D)==bool(s['max_quadratic_gap']),'direct verification')
        if cell in D:require(float(s['max_quadratic_gap'])<=TOL,'matrix verification')
        per=[]
        for j in range(5):
            parts=[];reported=[]
            for a,c in coeffs(cell).items():
                r=folds[cell,a,str(j)]
                close(c,r['coefficient'])
                scores=[float(r[k+'_score']) for k in ('first','second','third')]
                before=[int(r['before_'+k]) for k in ('first','second','third')]
                require(all(0<=x<=1 for x in scores) and min(before)>=start and
                        min(before)-total==int(r['min_lost']) and max(before)-total==int(r['max_lost']) and
                        0<=float(r['max_record_gap'])<=.0002,'fit audit')
                m=sum(scores)/3
                close(m,r['score_mean'])
                parts.append(m*c)
                reported.append(float(r['fold_difference']))
            per.append(sum(parts))
            for x in reported:close(per[-1],x)
        obs[cell]=dict(roster=n,contributing=active,events=total,lost_conflicts=drop,point=sum(per)/5,
                       **{'fold'+str(i):x for i,x in enumerate(per)})
    pairs=unique(read(root/'overlap.csv'),['left','right'])
    expected={(K[i],K[i+2]) for i in (0,1)}
    for k in (0,3,6):expected.update(itertools.combinations(D[k:k+3],2))
    require(set(pairs)==expected,'overlap inventory')
    for (a,b),r in pairs.items():
        n=int(r['shared_events'])
        require(n+int(r['left_only'])==obs[a]['events'] and n+int(r['right_only'])==obs[b]['events']
                and int(r['label_disagreements'])==0 and obs[a]['roster']==obs[b]['roster'],'overlap')
        if a in K:require(n==obs[a]['events']==obs[b]['events'],'joint KeenKT alignment')
    return obs

def bracket(n,numerator):
    j,r=divmod((n-1)*numerator,40)
    return j+1,j+1+int(r>0),r/40

def direction(lo,hi):
    return 'positive' if lo>0 else ('negative' if hi<0 else 'includes_zero')

def from_bins(hist,edges):
    h=defaultdict(Counter)
    for r in hist:
        key=r['stream'],r['cell']
        b,sg,c=(int(r[k]) for k in ('bin','sign','frequency'))
        require(sg in (-1,0,1) and c>0 and ((b<0 and sg==-1) or (b==0 and sg==0) or
               (b>=0 and sg==1)) and (b,sg) not in h[key],'invalid histogram')
        h[key][b,sg]=c
    ranks=unique(edges,('stream','cell'))
    require(set(h)==set(ranks)==set(KEYS) and len(h)==DISTRIBUTIONS,'draw inventory')
    for s in D:require(h['pooled',s]==h['streamA',s]+h['streamB',s],'pooled histogram')
    out=[]
    for stream,cell in KEYS:
        row=ranks[stream,cell]
        bins=h[stream,cell]
        negative=sum(c for (_,sg),c in bins.items() if sg<0)
        positive=sum(c for (_,sg),c in bins.items() if sg>0)
        zero=bins.get((0,0),0)
        n=negative+positive+zero
        invalid=int(row['invalid'])
        require(0<n<=SIZES[stream] and SIZES[stream]-invalid==n,'finite draw denominator')
        endpoints=[]
        for side,num in [('lo',1),('hi',39)]:
            l,r,t=bracket(n,num)
            neighbors=[]
            for tag,rank in [('a',l),('b',r)]:
                name=side+'_'+tag
                require(int(row[name+'_rank'])==rank,'incorrect order index')
                val=float(row[name])
                require(math.isfinite(val),'non-finite quantile')
                index=(math.floor(val*10000),int(val>0)-int(val<0))
                prior=sum(c for i,c in bins.items() if i<index)
                require(prior<rank<=prior+bins.get(index,0),'order statistic outside its bin')
                neighbors.append(val)
            a,b=neighbors
            require(a<=b and (l!=r or a==b),'rank order')
            endpoints.append(a+t*(b-a))
        low,high=endpoints
        require(low<=high,'interval ordering')
        left,right=negative+zero,positive+zero
        raw=min(1.,2*min(left,right)/n)
        out.append(dict(stream=stream,cell=cell,draws=SIZES[stream],finite=n,invalid=invalid,
                        negative=negative,zero=zero,positive=positive,le=left,ge=right,
                        smaller=min(left,right),raw=raw,lower=low,upper=high,label=direction(low,high),
                        **signs(left,right,n)))
    return out

def assemble(obs,stats):
    lookup=unique(stats,['stream','cell'])
    result=[]
    for family,cells in FAMILIES.items():
        rows=[]
        for cell in cells:
            stream=family if family in ('streamA','streamB','pooled') else 'original'
            if family.endswith('shared') and cell in ALT:stream='shared'
            if family.startswith('ir_initial') and cell==I[0]:
                rows.append(dict(version=family,cell=cell,stream='missing',label='incomplete',
                                 holm_input=1.,bound_low=1.,bound_high=1.))
            else:
                z=lookup[stream,cell]
                rows.append(dict(version=family,cell=cell,stream=stream,label=z['label'],
                    holm_input=z['raw'],bound_low=z['raw_lower'],bound_high=z['raw_upper'],
                    point=obs[cell]['point'],lower=z['lower'],upper=z['upper'],smaller=z['smaller']))
        point,rank=holm([x['holm_input'] for x in rows])
        lo,lr=holm([x['bound_low'] for x in rows])
        hi,hr=holm([x['bound_high'] for x in rows])
        for i,r in enumerate(rows):
            # All envelope endpoints are exact multiples of 1/GRID.
            lower=round(lo[i]*GRID)/GRID
            upper=round(hi[i]*GRID)/GRID
            require(lower<=point[i]+TOL and point[i]<=upper+TOL,'envelope ordering')
            status='missing' if r['stream']=='missing' else ('below' if upper<.05 else ('above' if lower>.05 else 'unresolved'))
            r.update(order=rank[i],adjusted=point[i],low_order=lr[i],high_order=hr[i],
                     adjusted_lower=lower,adjusted_upper=upper,relative_to_005=status)
            result.append(r)
    return result

def reconcile(obs,stats,decisions,reference):
    actual=[]
    lookup=unique(stats,['stream','cell'])
    for r in decisions:
        if r['version'] in ('streamA','streamB','pooled'):continue
        x={k:r[k] for k in ('version','cell','label','adjusted')}
        if r['stream']!='missing':
            t=lookup[r['stream'],r['cell']]
            x.update({k:v for k,v in obs[r['cell']].items() if k!='contributing'})
            x.update({k:t[k] for k in ('draws','invalid','lower','upper','raw')})
        actual.append(x)
    rows=[{k:v for k,v in row.items() if k!='snapshot'} for row in reference]
    compare(actual,rows,('version','cell'))

def calculate(root):
    obs=audit_folds(root)
    stats=from_bins(read(root/'histogram.csv'),read(root/'ranks.csv'))
    decisions=assemble(obs,stats)
    return obs,stats,decisions

def verify(root,archive=None):
    reference=read(root/'history.csv')
    if archive is not None:
        compare(historical(load_published(archive)),reference,('version','cell'))
    obs,stats,decisions=calculate(root)
    reconcile(obs,stats,decisions,reference)
    compare(stats,read(root/'distributions.csv'),('stream','cell'))
    compare(decisions,read(root/'decisions.csv'),('version','cell'))
    print('Verified 18 primary contrasts, both anchor versions and shared streams,')
    print('47 distributions and 9 Holm families including both extensions and their pool.')
    print('The public check starts at fold scores and unordered replicate summaries.')
    return decisions

def main():
    if not __debug__:raise RuntimeError('use normal Python')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='optional companion frozen_outputs directory')
    parser.add_argument('--tables',type=Path,default=HERE)
    cfg=parser.parse_args()
    if cfg.tables.resolve()==HERE:
        for row in (HERE/'SHA256SUMS').read_text(encoding='ascii').splitlines():
            digest,file=row.split('  ')
            require(Path(file).name==file and hashlib.sha256((HERE/file).read_bytes()).hexdigest()==digest,'digest '+file)
    decisions=verify(cfg.tables,cfg.archive)
    for r in decisions:
        if r['version'] in ('denoise','streamA','streamB','pooled'):
            print(r['version'],r['cell'],r['order'],r['smaller'],format(r['adjusted'],'.7g'),
                  r['adjusted_lower'],r['adjusted_upper'],r['relative_to_005'])

if __name__=='__main__':main()
