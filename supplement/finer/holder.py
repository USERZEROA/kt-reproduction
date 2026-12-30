"""Paired CPU check on a separately authorized bundle. No data supplied."""
from pathlib import Path
import argparse, hashlib, json, os, time, sys, random, csv
import numpy as np, torch
from sklearn.metrics import roc_auc_score,accuracy_score
from engine import Bridge, digest, seed, weights, safe
SPLITS=('train','valid','test')
ARMS=('reuse','historical','adapter')
FITS=('reuse','adapter')
DATA='37ed3f88429c029c0d8f55773c569dd114fe4f5e4c1937dd4d3de20448d5388b'
def emit(p,x):
    p.write_text(json.dumps(x,sort_keys=True,allow_nan=False,indent=1)+'\n')
def scores(q,qa,p,mask):
    y=(qa>110).astype(int)
    return dict(n=int(mask.sum()),positive=int(y[mask].sum()),auc=float(roc_auc_score(y[mask],p[mask])) if len(np.unique(y[mask]))==2 else None,correct=int(((p[mask]>=.5)==y[mask]).sum()))
def subsets(qa):
    m=qa>0
    return {'main':m & (np.arange(len(m))[:,None]<(len(m)//32)*32),'all':m,'later':m & (np.arange(200)[None,:]>0)}
def different(x,y):
    assert x.shape==y.shape
    return (x!=y).reshape(x.shape[:2]+(-1,)).any(-1)
def compare(x,y,mask):
    return [int((different(a,b)&mask).sum()) for a,b in zip(x,y,strict=True)]
def init_data(a,root,listing,private):
    matches={line.split('  ./')[1]:line.split('  ./')[0] for line in safe(listing,DATA).decode().splitlines()}
    store={}
    for key in SPLITS:
        filename='assist2009_'+key+('1' if key!='test' else '')+'.csv'
        path=root/filename
        raw=safe(path,matches['Data/assist2009/'+filename])
        q,qa,sid=a.load(path)
        m=qa>0
        assert np.array_equal(q>0,m) and np.all((qa[m]-1)%110+1==q[m])
        assert not np.any(np.diff(m.astype(int),axis=1)>0)
        assert np.all((qa>=0)&(qa<=220))
        # Check the original three-line records and 200-event chunk offsets.
        lines=raw.decode('utf-8-sig').splitlines()
        assert len(lines)%3==0
        offset=0
        for i in range(0,len(lines),3):
            items=np.fromstring(lines[i+1].strip().rstrip(','),sep=',',dtype=int)
            responses=np.fromstring(lines[i+2].strip().rstrip(','),sep=',',dtype=int)
            assert len(items)==len(responses)
            for start in range(0,len(items),200):
                u=items[start:start+200]
                v=responses[start:start+200]
                assert sid[offset]==i//3 and np.array_equal(q[offset,:len(u)],u)
                assert np.array_equal(qa[offset,:len(u)],u+110*v) and not m[offset,len(u):].any()
                offset+=1
        assert offset==len(q)
        np.savez(private/(key+'.npz'),q=q,qa=qa,sid=sid)
        store[key]=(q,qa,sid)
    return store
def prepare(a,store,private,out):
    seed()
    tree=a.build(store['train'][1])
    arrays={}
    stats={}
    for key in SPLITS:
        q,qa,sid=store[key]
        fired,exposed,mask=a.s['shortcut_counts'](q,qa)
        stats[key]={'chunks':len(q),'sequences':len(np.unique(sid)),'arrays':{},'views':{}}
        for arm in ARMS:
            print('CHECK lookup',key,arm,flush=True)
            f,z=a.lookup(arm,qa,tree)
            for v in f:assert np.isfinite(v).all()
            arrays[key,arm]=f+[z]
            stats[key]['arrays'][arm]=[digest(v) for v in f+[z]]
            np.savez(private/(key+'_'+arm+'.npz'),*arrays[key,arm])
        for view,m in subsets(qa).items():
            s={'n':int(m.sum()),'exposed':int((exposed&m).sum()),'fired':int((fired&m).sum()),'positive':int(((qa>110)&m).sum()),'slots':int(m.sum())*4}
            for arm in ARMS:
                f=arrays[key,arm]
                z=f[-1]
                s[arm]=dict(zero=int(z[m].sum()),affected=int((z.any((-1,-2))&m).sum()),zero_fired=int(z[m&fired].sum()),zero_exposed=int(z[m&exposed].sum()))
            for x,y in [('reuse','adapter'),('historical','adapter'),('reuse','historical')]:
                l,r=arrays[key,x],arrays[key,y]
                change=np.logical_or.reduce([different(i,j) for i,j in zip(l,r)])
                zl,zr=[v[-1].any((-1,-2)) for v in [l,r]]
                s[x+'_'+y]=dict(changed=compare(l,r,m),any=int((change&m).sum()),fired=int((change&fired&m).sum()),exposed_not_fired=int((change&exposed&~fired&m).sum()),unexposed=int((change&~exposed&m).sum()),both=int((zl&zr&m).sum()),left=int((zl&~zr&m).sum()),right=int((~zl&zr&m).sum()),neither=int((~zl&~zr&m).sum()))
            stats[key]['views'][view]=s
        emit(out/'lookups.json',stats)
    return arrays
def fit(a,store,arrays,private,out):
    trace={}
    for arm in FITS:
        seed()
        m,opt=a.model()
        initial=weights(m)
        torch.save(m.state_dict(),private/(arm+'_init.pt'))
        if trace:assert initial==trace['reuse']['init']
        cfg=a.params
        assert cfg.max_iter==25 and cfg.batch_size==32
        best=0.
        selected=None
        seq=[]
        for epoch in range(cfg.max_iter):
            begin=time.perf_counter()
            history=hashlib.sha256()
            fn=m.forward
            def observe(*args,**kwargs):
                for t in args[:2]:
                    if isinstance(t,torch.Tensor):history.update(t.detach().cpu().numpy().tobytes())
                return fn(*args,**kwargs)
            m.forward=observe
            for split in ['train','valid']:
                q,qa,_=store[split]
                extra={'optimizer':opt} if split=='train' else {}
                res=a.rr.run_one_epoch(split,m,cfg,[q,qa],arrays[split,arm][:4],**extra)
                if split=='train':train_loss=float(res[0])
            m.forward=fn
            val=float(res[2])
            assert np.isfinite(val) and np.isfinite(train_loss)
            if val>best:
                best=val
                selected=epoch+1
                best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
            seq.append(dict(epoch=epoch+1,train_loss=train_loss,valid=val,order=history.hexdigest()))
            print('CHECK epoch',arm,epoch+1,round(time.perf_counter()-begin,2),flush=True)
            (private/'progress.txt').write_text(arm+' '+str(epoch+1)+'\n')
        m.load_state_dict(best_state)
        torch.save(best_state,private/(arm+'.pt'))
        trace[arm]=dict(best_epoch=selected,valid=best,init=initial,selected=weights(m),epochs=seq)
        emit(out/'training.json',trace)
    assert [k['order'] for k in trace['reuse']['epochs']]==[k['order'] for k in trace['adapter']['epochs']]
    return trace
# The fit function describes the completed pair. This entry only scores
# existing validation-selected checkpoints in a fresh private directory.
def run(checkout,legacy,root,package,saved,work):
    from scoring import measure
    import shutil
    private=work/'private'
    out=work/'out'
    private.mkdir(mode=0o700)
    out.mkdir(mode=0o700)
    a=Bridge(checkout,package/'frozen/finer_tree.sha256',legacy,package/'study/finer_own.py',root)
    store=init_data(a,root,package/'frozen/finer_data.sha256',private)
    prepare(a,store,private,out)
    previous=json.loads((saved/'out/lookups.json').read_text())
    assert previous==json.loads((out/'lookups.json').read_text())
    shutil.copyfile(saved/'out/training.json',out/'training.json')
    for arm in FITS:
        for tag in ['_init','']:
            name=arm+tag+'.pt'
            shutil.copyfile(saved/'private'/name,private/name)
    measure(a,private,out)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    parser=argparse.ArgumentParser()
    for p in ('checkout','legacy','data','package','saved','work'):parser.add_argument('--'+p,type=Path,required=True)
    args=parser.parse_args()
    os.umask(0o077)
    args.work.mkdir(mode=0o700)
    run(*[p.resolve() for p in (args.checkout,args.legacy,args.data,args.package,args.saved,args.work)])
