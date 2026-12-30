"""Post hoc masked controls on artificial sequences. Use the pinned study drivers."""
import argparse, collections, contextlib, io, sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import *

def rows(seed,has_questions):
    g=np.random.default_rng(seed)
    for b in range(2):
        group=[]
        for i,n in enumerate((200,153,92,53,27,12,6,5)):
            def padded(arr):
                return list(map(int,arr))+[-1]*(200-n)
            r=dict(concepts=padded(g.integers(1,31,n)),responses=padded(g.integers(0,2,n)),
                   selectmasks=padded([-1 if (j+i+b)%4==0 else (0 if j==1 else 1) for j in range(n)]))
            if has_questions:
                r['questions']=padded(g.integers(1,97,n))
            group.append(r)
        yield group

def suite():
    for ds,seed,questions,models in [
        ('assist2009',2009,True,['akt','akt_shift1','simplekt','simplekt_shift1','dkt','dkt_bidir',
                                'keenkt_original','keenkt_gatefix','keenkt_zpfix','keenkt_causal']),
        ('nips_task34',34,True,['akt','akt_shift1','simplekt','simplekt_shift1','dkt','dkt_bidir']),
        ('assist2015',2015,False,['keenkt_original','keenkt_gatefix','keenkt_zpfix','keenkt_causal'])]:
        for k in models:
            for init in range(3):
                for rr in range(2):
                    yield ds,seed,questions,k,init,rr

def expected(key,check):
    if key not in NAMES:
        return 'history' if check=='c' else 'reference'
    if check in NAMES[key]:
        return 'primary'
    if check=='e':
        return 'separate' if key!='simplekt_shift1' else 'no_e_expected'
    return 'history' if check=='c' else 'additional'

def summarize(delta,mask,edits,groups):
    out={}
    must(np.isfinite(delta).all(),'nonfinite measurement')
    for k,q in [('tensor',np.ones(len(mask),dtype=bool)),('scored',mask),('excluded',~mask)]:
        z=delta[q]
        out[k+'_n']=len(z)
        out[k+'_cross']=int((z>=TAU).sum())
        out[k+'_max']=float(z.max()) if len(z) else ''
    hit=delta>=TAU
    out['edited_pairs']=len({g for g,v in zip(groups,edits) if v})
    out['scored_pairs']=len({g for g,v in zip(groups,edits & mask) if v})
    out['witness_pairs']=len({g for g,v in zip(groups,edits & mask & hit) if v})
    out['max_selected']=int(bool(len(delta) and mask[delta.argmax()]))
    out['effective_n']=int((mask & edits).sum())
    out['effective_cross']=int((mask & edits & hit).sum())
    out['effective_max']=float(delta[mask & edits].max()) if out['effective_n'] else ''
    return out

@torch.no_grad()
def one(rt,ds,seed,questions,k,init,rr):
    rt.ctx.dataset=ds
    data=dict(dpath=str(rt.scratch),input_type=['questions','concepts'] if questions else ['concepts'],
              num_c=31,num_q=97 if questions else 0,maxlen=200,emb_path='',dataset_name=ds)
    np.random.seed(init)
    torch.manual_seed(init)
    model,_=rt.x.build_any(k,data)
    names=rt.x.rerandomize(model,init) if rr else []
    model.eval()
    kt=released(rt,data)
    must(set(NAMES.get(k,'pass'))==set(rt.x.EXPECT[k]),'unexpected expectation')
    g=np.random.default_rng(1000+init)
    independent=np.random.default_rng(1000+init)
    with rt.x.variant_patch(k):
        for bi,raw in enumerate(rows(seed,questions)):
            d=native_batch(rt,raw,data['input_type'])
            cuts=rt.d.draw_cuts(rt.d.lens_of(d),independent,3)
            record=rt.d.RecordingRNG(g)
            calls=[]
            def P(dd):
                y=audit_score(rt,model,k,dd)
                calls.append((dd,y.detach().clone()))
                return y
            arr,rep,bm,n=rt.x.audit_batch(P,d,record,3)
            must(record.log==[int(u) for us in cuts for u in us if u>=0] and n==7,'cut mismatch')
            must(len(calls)==21 and 'f_error' not in bm,'call layout')
            fact,y0=calls[0]
            yn0,m=native_score(rt,model,k,fact,kt)
            discrepancy=float((y0[m]-yn0[m]).abs().max())
            changes={}
            for j,(dd,y) in enumerate(calls[-15:]):
                check='abcde'[j%5]
                yn,ms=native_score(rt,model,k,dd,kt)
                discrepancy=max(discrepancy,float((yn[ms]-y[ms]).abs().max()))
                fields={'a':['rseqs'],'b':['rseqs'],'c':['rseqs'],'d':['cseqs','qseqs'],'e':['rseqs','cseqs','qseqs']}[check]
                if k.startswith('dkt'):
                    fields=[f for f in fields if f!='qseqs']
                changed=torch.zeros(len(raw),dtype=torch.bool)
                for f in fields:
                    if not dd[f].numel():
                        continue
                    for field in [f,'shft_'+f]:
                        if k.startswith('dkt') and field=='shft_rseqs':
                            continue
                        changed |= (dd[field]!=fact[field]).any(1)
                changes[j//5,check]=(changed,ms,y,yn)
            for check in 'abcde':
                pos=rt.d.g4_record_positions(d,cuts,check)
                delta=arr[check]
                must(len(delta)==len(pos) and len(pos)>0,'position count mismatch')
                index=np.array(pos,dtype=int)
                ii,bb,tt=index.T
                q=torch.stack([changes[j,check][2] for j in range(3)])
                qn=torch.stack([changes[j,check][3] for j in range(3)])
                m2=torch.stack([changes[j,check][1] for j in range(3)])
                ed=torch.stack([changes[j,check][0] for j in range(3)])
                bt=(bb,tt-1)
                ibt=(ii,bb,tt-1)
                truth=(q[ibt]-y0[bt]).abs().double().numpy()
                must(np.array_equal(truth,delta),'audit alignment')
                sm=(m[bt] & m2[ibt]).numpy()
                native=(qn[ibt]-yn0[bt]).abs().double().numpy()
                must(np.isfinite(native).all(),'nonfinite native result')
                edited=ed[ii,bb].numpy()
                # Both masks refer to shifted columns. Never publish the maximizing coordinates.
                stats=summarize(delta,sm,edited,list(zip(ii,bb)))
                stats['native_cross']=int((sm & edited & (native>=TAU)).sum())
                stats['native_max']=float(native[sm & edited].max()) if stats['effective_n'] else ''
                stats['cross_disagreements']=int((sm & edited & ((native>=TAU)!=(delta>=TAU))).sum())
                yield dict(profile=ds,model=k,seed=init,rerand=rr,batch=bi+1,check=check,
                           expectation=expected(k,check),redrawn=len(names),repeat=rep,
                           loader_rebuilt=bm['_canon'],readout_gap=discrepancy,**stats)

def feature(rt):
    raw=next(rows(2009,True))
    d=native_batch(rt,raw,['questions','concepts'])
    kt=released(rt,dict(num_c=31,num_q=97))
    net=kt.new_model().eval()
    tails=d['masks'].long().sum(1)-1
    new={k:v.clone() for k,v in d.items()}
    ii=torch.arange(len(tails))
    new['shft_rseqs'][ii,tails]=1-new['shft_rseqs'][ii,tails]
    kt.add_uncertainty_aug(d)
    kt.add_uncertainty_aug(new)
    change=torch.stack([d[k][:,0]!=new[k][:,0] for k in ['r_aug','shft_r_aug']],1)
    before=dict(d)
    for name in ['r_aug','shft_r_aug']:
        before[name]=new[name]
    with torch.no_grad():
        reset()
        y0=kt.predict(net,d)
        reset()
        y1=kt.predict(net,before)
    v=(y1-y0).abs()[select(d,True)]
    return dict(rows=len(raw),first_two_entries=change.numel(),changed=int(change.sum()),
                eval_n=v.numel(),eval_cross=int((v>=TAU).sum()),eval_max=float(v.max()))
def run(rt,out):
    rows_out=[]
    errors=[]
    for args in suite():
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                measured=list(one(rt,*args))
            rows_out.extend(measured)
        except Exception as ex:
            errors.append((args[0],args[3],args[4],args[5],type(ex).__name__))
            if len(errors)==1:
                traceback.print_exc()
    if errors:
        print('incomplete',errors)
        raise RuntimeError('control calls failed')
    f=feature(rt)
    emit(out/'controls.csv',rows_out)
    emit(out/'augmentation.csv',[f])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pykt',type=Path,required=True)
    p.add_argument('--keen',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--original-study',type=Path)
    a=p.parse_args()
    a.out.mkdir(mode=0o700)
    root=Path.cwd()
    with tempfile.TemporaryDirectory() as d:
        r=setup(root,a.original_study or root/'study',a.pykt.resolve(),a.keen.resolve(),Path(d),bool(a.original_study))
        run(r,a.out)
