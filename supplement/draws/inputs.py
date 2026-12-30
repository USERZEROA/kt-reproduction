"""Validate a holder's private score manifest and reconstruct common supports."""
import ast
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

KEEN=('assist2009','assist2015')
DENOISE=('assist2009','nips_task34','ednet')
ANCHORS=(('sparsekt','assist2015'),('sparsekt','nips_task34'),
         ('atdkt','algebra2005'),('atdkt','bridge2algebra2006'),('atdkt','nips_task34'))
SETS={'keen':('original','repair','akt_kc'),
      'denoise':('denoisekt','qikt','akt','simplekt'),
      'sparsekt':('sparsekt_soft','sparsekt_topk','sakt'),
      'atdkt':('atdkt','dkt')}
PANELS=[('keen',d) for d in KEEN]+[('denoise',d) for d in DENOISE]+list(ANCHORS)
QUESTION_MAPS=('test_sequences_quelevel.csv','test.csv','test_quelevel.csv')
KC_MAP='test_sequences.csv'

def need(flag,message):
    if not flag:
        raise ValueError(message)

def seeds(arm):
    if arm in SETS['denoise']:
        return ('base','1','2')
    if arm in ('original','repair'):
        return ('1','2','42')
    return ('3407' if arm in ('akt_kc','atdkt') else '42','1','2')

def kc(panel,ds):
    return panel=='keen' or ds=='assist2015'

def read_manifest(root,folder):
    root=Path(root).resolve(strict=True)
    def read(name):
        with (Path(folder)/name).open(newline='',encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        for r in rows:
            p=root/r['path']
            need(not Path(r['path']).is_absolute() and p.resolve(strict=True)==p and
                 p.is_relative_to(root) and p.is_file(),'untrusted source path')
            need(hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],'input digest mismatch')
            r['path']=p
        return rows
    f=read('fits.csv')
    u=read('maps.csv')
    fits={(r['dataset'],r['arm'],int(r['fold']),r['seed']):r for r in f}
    maps={(r['dataset'],r['kind']):r['path'] for r in u}
    expected={(d,a,i,s) for panel,d in PANELS for a in SETS[panel] for i in range(5) for s in seeds(a)}
    required={(d,k) for panel,d in PANELS for k in ((KC_MAP,) if kc(panel,d) else QUESTION_MAPS)}
    need(set(fits)==expected and len(f)==len(fits)==len({x['path'] for x in f}),'fit inventory')
    need(set(maps)==required and len(maps)==len(u)==len(set(maps.values())),'mapping inventory')
    for x in f:
        need(0<=float(x['score'])<=1,'invalid recorded score')
    return fits,maps

def vector(s):
    return np.asarray(str(s).split(','),dtype=np.int64)

def roster(panel,ds,maps):
    if kc(panel,ds):
        columns=['uid','fold']+(['responses','selectmasks'] if panel=='sparsekt' else [])
        frame=pd.read_csv(maps[ds,KC_MAP],usecols=columns)
        frame=frame[frame.fold==-1]
        uid=frame.uid.to_numpy()
        need(not pd.isna(uid).any(),'missing learner')
        units=None
        if panel=='sparsekt':
            units=[]
            for r,s in zip(frame.responses,frame.selectmasks):
                y,m=vector(r),vector(s)
                need(len(y)==len(m),'mask length')
                take=np.flatnonzero((np.arange(len(y))>=1)&(m==1)&(y>=0))
                units.append((take,y[take]))
        all_ids,idx=np.unique(uid,return_inverse=True)
        return dict(size=len(all_ids),row=idx,units=units,universe=all_ids)
    chunk=pd.read_csv(maps[ds,QUESTION_MAPS[0]],usecols=['uid','questions'])
    base=pd.read_csv(maps[ds,QUESTION_MAPS[1]],usecols=['uid'])
    whole=pd.read_csv(maps[ds,QUESTION_MAPS[2]],usecols=['uid','questions'])
    need(np.array_equal(base.uid.to_numpy(),whole.uid.to_numpy()),'learner order')
    uu=np.concatenate((chunk.uid.to_numpy(),base.uid.to_numpy()))
    need(not pd.isna(uu).any(),'missing learner')
    ids,idx=np.unique(uu,return_inverse=True)
    lengths=np.array([len(str(s).split(',')) for s in whole.questions],dtype=np.int64)
    return dict(size=len(ids),row=idx[:len(chunk)],whole=idx[len(chunk):],
                questions=[vector(s) for s in chunk.questions],
                offset=200*chunk.groupby('uid',sort=False).cumcount().to_numpy(),
                start=np.cumsum(lengths)-lengths,universe=ids)

def integer(x):
    a=np.asarray(x)
    b=np.asarray(x,dtype=np.int64)
    need(b.ndim==1 and np.array_equal(a,b),'nonintegral or malformed vector')
    return b

def load_kc_text(p,roster):
    row=[]; pos=[]; lab=[]; val=[]; count=bad=exc=0
    with gzip.open(p,'rt',encoding='utf8') as f:
        for line in f:
            if not line.strip():
                continue
            i=count
            count+=1
            v=ast.literal_eval(line.replace('nan','None'))
            loc,y=roster['units'][i]
            if not np.array_equal(y,np.asarray(v[3],dtype=np.int64)):
                bad+=1
                exc+=len(loc)
                continue
            need(len(v[4])==len(y),'score count')
            row.extend([i]*len(loc))
            pos.extend(loc)
            lab.extend(v[3])
            val.extend(v[4])
    need(count==len(roster['row']) and bad<=.001*count,'KC row mismatch')
    return row,pos,lab,val,bad,exc

def one_fit(rec,roster):
    p,a=rec['path'],rec['arm']
    bad=exc=0
    q=None
    if p.suffix=='.gz' and 'units' not in roster:
        cols=['orirow','qidx','questions','late_trues','late_mean']
        z=pd.read_csv(p,sep='\t',usecols=cols,compression='gzip')
        r=integer(z.orirow)
        need(np.all((r>=0)&(r<len(roster['whole']))),'whole row bound')
        owner=roster['whole'][r]
        pos=integer(z.qidx)-roster['start'][r]
        q=integer(z.questions.astype(str).str.split(',').str[0].astype(np.int64))
        y,pred=z.late_trues,z.late_mean
        first=owner
    else:
        if p.suffix=='.gz':
            r,pos,y,pred,bad,exc=load_kc_text(p,roster)
        elif p.suffix=='.npz':
            prefix={'original':'A_original__','repair':'A_causal__'}.get(a,'')
            with np.load(p,allow_pickle=False) as z:
                r,pos,y,pred=(z[prefix+k] for k in ('row','pos','y','p'))
        else:
            need(p.suffix=='.npy','unsupported archive')
            data=np.load(p,allow_pickle=False)
            r,pos,pred,y=data[:4]
        r,pos=integer(r),integer(pos)
        need(np.all((r>=0)&(r<len(roster['row']))) and np.all(pos>=0),'row or position')
        owner=roster['row'][r]
        if 'units' in roster:
            first=r
        else:
            first=owner
            q=np.array([roster['questions'][i][t] for i,t in zip(r,pos)])
            pos=pos+roster['offset'][r]
    y=integer(y)
    pred=np.asarray(pred,dtype=float)
    need(len(y)>0 and pred.shape==pos.shape==first.shape==y.shape and
         np.isfinite(pred).all() and np.isin(y,(0,1)).all(),'invalid scores or labels')
    # Use exact pairs, independently of the original mixed-radix key.
    order=np.lexsort((pos,first))
    key=np.column_stack((first[order],pos[order])).astype('>i8')
    need(not np.any(np.all(key[1:]==key[:-1],axis=1)),'duplicate event')
    # Match the historical key only where radix separation is guaranteed.
    radix=100000 if q is None else 10000000
    need(pos.min()>=0 and pos.max()<radix,'out-of-range ordinal')
    return dict(key=key.view('V16').reshape(-1),owner=owner[order],y=y[order],p=pred[order],
                q=None if q is None else q[order],bad=bad,skipped=exc,score=float(rec['score']))

def align(groups,arms):
    fits=[v for a in arms for v in groups[a]]
    keys=fits[0]['key']
    for v in fits[1:]:
        if not np.array_equal(keys,v['key']):
            keys=np.intersect1d(keys,v['key'],assume_unique=True)
    need(len(keys)>0,'no common events')
    iq=np.zeros(len(keys),bool)
    iy=iq.copy()
    qmax=ymax=0
    ordered=[]
    for i,v in enumerate(fits):
        k=v['key']
        j=slice(None) if np.array_equal(keys,k) else np.searchsorted(k,keys)
        need(np.array_equal(k[j],keys),'event lookup')
        if not i:
            owner=v['owner'][j]
            y=v['y'][j]
            q=None if v['q'] is None else v['q'][j]
        need(np.array_equal(v['owner'][j],owner),'learner discrepancy')
        dy=v['y'][j]!=y
        dq=np.zeros_like(dy) if q is None else v['q'][j]!=q
        qmax=max(qmax,int(dq.sum()))
        ymax=max(ymax,int(dy.sum()))
        iq|=dq
        iy|=dy
        ordered.append(v['p'][j])
    need(qmax<=.001*len(keys) and ymax<=(0 if q is None else .005*len(keys)),'alignment gate')
    keep=~(iq|iy)
    need(keep.any(),'all events excluded')
    meta=dict(intersection=len(keys),question_conflicts=int(iq.sum()),label_conflicts=int(iy.sum()),
              excluded_union=int((~keep).sum()),max_question_conflicts=qmax,max_label_conflicts=ymax)
    return keys[keep],owner[keep],y[keep],[p[keep] for p in ordered],meta
