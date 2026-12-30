"""Rebuild the descriptive tables from aggregate scores. Only explicit arms enter."""
from pathlib import Path
from itertools import product
import csv,io,math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from paired import DOMAINS, ARMS, CONTROLS, METRICS, FITS, sensitivity, bound, require

ROOT=Path(__file__).resolve().parent
def read(name,root=ROOT):
    with (root/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def indexed(rows,*columns):
    index={tuple(row[k] for k in columns):row for row in rows}
    require(len(index)==len(rows),'duplicate key')
    return index

def render(rows):
    out=io.StringIO()
    writer=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return out.getvalue()

def gap_bounds(a,b,source,target):
    # Under the stated support assumptions, the AUC identity is a convex
    # combination of comparisons inside the target and all remaining pairs.
    def mass(name):
        return tuple(int(source[name+'_'+label]) for label in ('pos','neg'))
    def ends(values,side):
        z=[bound(x,*mass(side),*mass(target)) for x in values]
        return np.mean(z,axis=0)
    x=ends(a,'left')
    y=ends(b,'right')
    return float((x[0]-y[1])*100),float((x[1]-y[0])*100)

def derive(root=ROOT):
    fits=indexed(read('fit_scores.csv',root),'dataset','arm','fold','slot')
    pairs=indexed(read('paired.csv',root),'dataset','control')
    support=indexed(read('support.csv',root),'dataset','control','metric')
    repeats=indexed(read('repeats.csv',root),'dataset','arm','metric')
    require((len(fits),len(pairs),len(support),len(repeats))==(270,9,18,12),'grid')
    rows=[];detail=[];bounds=[]
    for d,b,a,m in product(DOMAINS,CONTROLS,ARMS,METRICS):
        key=dict(dataset=d,control=b,arm=a,metric=m)
        def values(arm):
            return np.array([float(fits[d,arm,str(f),str(s)][m]) for f,s in FITS])
        x,y=values(a),values(b)
        historical=np.array([float(fits[d,a,str(f),str(s)]['historical_'+m]) for f,s in FITS])
        require(all(0<=v<=1 for v in [*x,*y]),'invalid aggregate')
        aliases=sum(int(fits[d,a,str(f),str(s)]['same_as_primary']) for f,s in FITS)
        paired=m=='plain' and aliases==len(FITS)
        pair=pairs[d,b]
        status=('direct' if a=='primary' else 'same_fits') if paired else 'unavailable'
        v=sensitivity(x,y)
        detail.append(dict(**key,**v))
        rep=repeats.get((d,a,m))
        avail=int(rep['replaced']) if rep else 0
        row=dict(**key,n_model=len(x),n_control=len(y),shared_fits_with_primary=aliases,
                 model_mean=float(x.mean()*100),control_mean=float(y.mean()*100),marginal=v['d'],
                 historical_marginal=float((historical.mean()-y.mean())*100),
                 source_shift=float((x-historical).mean()*100),
                 change_from_primary=float((x-values('primary')).mean()*100),
                 first=v['first'],extra=v['extra'],slot_min=v['slot_min'],slot_max=v['slot_max'],
                 leave_min=v['leave_min'],leave_max=v['leave_max'],
                 replaced=avail,replacement_minus_fixed_control=float((float(rep['replacement_mean'])-y.mean())*100) if avail else 'NA',
                 paired_status=status,**{'paired_'+k:pair[k] if paired else 'NA' for k in ('common','d','lo','hi')})
        rows.append(row)
        z=support[d,b,m]
        lo,hi=gap_bounds(x,y,z,'joint')
        lo2,hi2=gap_bounds(x,y,z,'across')
        basis='assume_window_mask' if m=='window' else ('observed_primary_keys' if paired else 'assume_primary_keys')
        bounds.append(dict(**key,reference=basis,conditional_same_low=lo,conditional_same_high=hi,
                           conditional_cross_low=lo2,conditional_cross_high=hi2))
    return {'contrasts.csv':rows,'sensitivity.csv':detail,'conditional_bounds.csv':bounds}

def compare(root=ROOT):
    for name,rows in derive(root).items():
        received=read(name,root)
        require(len(rows)==len(received)==54,'row count')
        for expected,actual in zip(rows,received):
            require(set(expected)==set(actual),'schema')
            for col,v in expected.items():
                if isinstance(v,float):
                    require(math.isclose(v,float(actual[col]),rel_tol=0,abs_tol=1e-10),'numerical discrepancy')
                else:require(str(v)==actual[col],'label discrepancy')

if __name__=='__main__':
    compare()
    print('Aggregate reconstruction passed.')
