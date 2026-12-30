"""Bound fold-zero CPU inference. Only aggregate evidence leaves memory."""
import argparse, bisect, collections, contextlib, copy, csv, hashlib, io, json, multiprocessing, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import *

INPUT='4b3b6ab7c97aaab6554cbbc869b70b63f1017f5b59bc0ac0c3ab4cbd7152c232'
FITS={
    'akt':('9cf35dcbce943b9b06b8bce1f33ce9a0f90a4cf701d338d59767b2984bb144b1',
           '3573de86a0957e58f54f45ef6098760c290f12155c43bfea0356f7e6abddcca3',
           '1eccb75f222d6d161c9814962686e6418fd9794f24f528ea66f54ae53668b130'),
    'keen':('f8f65a15946a7fb83ef1802d60cf7f643065223db89e13833d28c1807eb11d8a',
            'e33dfcc82c87500dd3ce2c93223838906f9a69030abdfa73073ca65133d3cfff',
            'befa5b9a849276bc043511c21be8060ba7845b7c81dad22826e87744ac5737c4')}
VARIANTS=['akt','akt_shift1','keenkt_original','keenkt_gatefix','keenkt_zpfix','keenkt_causal']
FEATURES=['questions','concepts','responses','selectmasks','is_repeat']
INPUTS=['questions','concepts']
TESTS=['a','b','c','d','e','b_first','b_later','b_alone','b_end_full','b_end_padded']
def validated_rows(path):
    must(not path.is_symlink(),'linked input')
    with path.open('rb') as f:
        must(hashlib.file_digest(f,'sha256').hexdigest()==INPUT,'validation source')
    rows=[]
    total=selected=0
    with path.open(encoding='utf-8') as f:
        for raw in csv.DictReader(f):
            if raw['fold']!='0':
                continue
            total+=1
            sm=list(map(int,raw['selectmasks'].split(',')))
            selected+=sum(x!=-1 for x in sm[1:])
            if len(rows)<320:
                r={k:list(map(int,raw[k].split(','))) for k in FEATURES}
                n=sum(t!=-1 for t in r['concepts'])
                must(all(len(r[k])==200 for k in r) and n>=2,'row width or length')
                must(all(x in [0,1] for x in r['responses'][:n]) and
                     all(x>=0 for x in r['concepts'][:n]) and all(x>=0 for x in r['questions'][:n]) and
                     all(x in (0,1) for x in r['is_repeat'][:n]),'invalid response or membership')
                must(all(all(t==-1 for t in r[k][n:]) for k in FEATURES),'pad contract')
                r['n']=n
                rows.append(r)
    counts=dict(fold_rows=total,fold_selected=selected,rows=len(rows),batches=(len(rows)+15)//16,
                selected=sum(sum(x!=-1 for x in r['selectmasks'][1:]) for r in rows),
                full=sum(r['n']==200 for r in rows),padded=sum(r['n']<200 for r in rows),
                eligible=sum(r['n']>=6 for r in rows),zero_code=sum(r['selectmasks'][1:].count(0) for r in rows))
    must(counts['batches']>1 and counts['selected']>0,'insufficient validation support')
    return rows,counts
def spans(r):
    heads=[0]+[t for t in range(1,r['n']) if r['is_repeat'][t]!=1]+[r['n']]
    for a,b in zip(heads,heads[1:]):
        must(len(set(r['responses'][a:b]))==1 and len(set(r['questions'][a:b]))==1,'sibling disagreement')
        yield a,b-1,(a==0 and r['is_repeat'][0]==1) or b==r['n']==200
def replacements(rows):
    found=collections.defaultdict(set)
    for r in rows:
        for lo,hi,partial in spans(r):
            if not partial:
                found[r['questions'][lo]].add(tuple(r['concepts'][lo:hi+1]))
    keep={q:next(iter(v)) for q,v in found.items() if len(v)==1}
    bysize=collections.defaultdict(list)
    for q,ks in sorted(keep.items()):
        bysize[len(ks)].append(q)
    return keep,bysize,len(found)-len(keep)
def edit(r,u,check,lookup):
    # Every interval in this function uses inclusive, unshifted coordinates.
    if u<0:
        return r,[],False,False,0
    n=r['n']
    occ=list(spans(r))
    a,b,partial=next(z for z in occ if z[0]<=u<=z[1])
    s=copy.deepcopy(r)
    missed=0
    if check in 'abc':
        left,right={'a':(b+1,n),'b':(a,b+1),'c':(0,a)}[check]
        s['responses'][left:right]=[1-y for y in r['responses'][left:right]]
    elif check=='e':
        for name in FEATURES:
            s[name][b+1:]=[-1]*(199-b)
        s['n']=b+1
    elif check=='d':
        mapping,pool,_=lookup
        for lo,hi,edge in occ:
            if lo<=b:
                continue
            q=r['questions'][lo]
            choices=pool[hi-lo+1]
            if edge or not choices or (len(choices)==1 and choices[0]==q):
                missed+=1
                continue
            q2=choices[bisect.bisect_right(choices,q)%len(choices)]
            must(q!=q2,'identity substitution')
            s['questions'][lo:hi+1]=[q2]*(hi-lo+1)
            s['concepts'][lo:hi+1]=mapping[q2]
    changed=any(r[k]!=s[k] for k in ('questions','concepts','responses'))
    if check=='b':
        targets=list(range(max(1,a),b+1))
    elif check=='c':
        targets=[u]
    else:
        targets=list(range(1,b+1))
    return s,targets,changed,partial,missed

def blank():
    return dict(cuts=0,changed=0,missing_replacements=0,partial=0,paired=0,cross_pairs=0,
                valid_n=0,valid_cross=0,scored_n=0,scored_cross=0,interior_n=0,interior_cross=0,
                excluded_n=0,excluded_cross=0,valid_max=0.,scored_max=0.,interior_max=0.,
                excluded_max=0.,batches=0,batches_cross=0,adapter_cross=0,classification_differences=0)
def count(stats,values,masks,interior,adapter):
    stats['adapter_cross']+=int(((adapter>=TAU)&masks).sum())
    stats['classification_differences']+=int((((adapter>=TAU)!=(values>=TAU))&masks).sum())
    stats['paired']+=int(masks.any())
    stats['cross_pairs']+=int(bool(((values>=TAU)&masks).any()))
    for name,ix in [('valid',np.ones(len(values),dtype=bool)),('scored',masks),('excluded',~masks),
                    ('interior',masks & interior)]:
        v=values[ix]
        stats[name+'_n']+=len(v)
        stats[name+'_cross']+=int(np.sum(v>=TAU))
        if len(v):
            stats[name+'_max']=max(stats[name+'_max'],float(v.max()))
def prospective(rows):
    rng=np.random.default_rng(1000)
    work=[]
    for i in range(0,len(rows),16):
        batch=rows[i:i+16]
        cuts=[[int(rng.integers(2,r['n']-2)) if r['n']>=6 else -1 for r in batch] for j in range(3)]
        work.append((batch,cuts))
    return work
def design(batch,cuts):
    for j,targets in enumerate(cuts):
        for code in 'abcde':
            yield code,code,targets
        if j==0:
            first=next((i for i,u in enumerate(targets) if u>=0),-1)
            yield 'b_alone','b',[u if i==first else -1 for i,u in enumerate(targets)]
    yield 'end','b',[r['n']-1 for r in batch]
@torch.no_grad()
def measure(rt,model,key,kt,batch,cuts,lookup):
    base=native_batch(rt,batch,INPUTS)
    out={z:blank() for z in TESTS}
    def both(d):
        snapshot={k:v.clone() for k,v in d.items()}
        y,m=native_score(rt,model,key,d,kt)
        must(all(torch.equal(t,d[k]) for k,t in snapshot.items()),'native mutation')
        z=audit_score(rt,model,key,snapshot)
        must(all(torch.equal(t,d[k]) for k,t in snapshot.items()),'adapter mutation')
        must(y.shape==m.shape==z.shape and bool(m.any()) and all(bool(torch.isfinite(t).all()) and
             bool(((t>=0)&(t<=1)).all()) for t in (y,z)),'invalid or empty output')
        return y,m,float((z[m].double()-y[m].double()).abs().max()),z
    state=state_hash(model.state_dict())
    with rt.x.variant_patch(key):
        y,m,gap,z0=both(base)
        y2,m2,gap2,z2=both(base)
        must(torch.equal(m,m2),'repeat mask')
        rep=max(float((y-y2).abs().max()),float((z0-z2).abs().max()))
        gap=max(gap,gap2)
        for tag,check,targets in design(batch,cuts):
            edited=[edit(r,u,check,lookup) for r,u in zip(batch,targets)]
            d=native_batch(rt,[a[0] for a in edited],INPUTS)
            v,sel,g,adapter=both(d)
            gap=max(gap,g)
            dif=(v-y).abs().double().numpy()
            other=(adapter-z0).abs().double().numpy()
            masks=(m & sel).numpy()
            valid=(base['masks'] & d['masks']).numpy()
            for i,(r,(_,ts,changed,partial,missed)) in enumerate(zip(batch,edited)):
                if targets[i]<0:
                    continue
                name=('b_end_full' if r['n']==200 else 'b_end_padded') if tag=='end' else tag
                pieces=[(name,ts)]
                if name=='b':
                    pieces+=[('b_first',[t for t in ts if r['is_repeat'][t]==0]),
                             ('b_later',[t for t in ts if r['is_repeat'][t]==1])]
                for part,positions in pieces:
                    if not positions:
                        continue
                    q=out[part]
                    q['cuts']+=1
                    q['changed']+=int(changed)
                    q['partial']+=int(partial)
                    q['missing_replacements']+=missed
                    if not changed:
                        continue
                    z=np.array(positions,dtype=int)-1
                    must(z.min()>=0 and valid[i,z].all(),'bad shift or removed target')
                    count(q,dif[i,z],masks[i,z],not partial,other[i,z])
        end,me,ge,ze=both(base)
        must(torch.equal(me,m) and state==state_hash(model.state_dict()),'state transfer changed')
        rep=max(rep,float((end-y).abs().max()),float((ze-z0).abs().max()))
        gap=max(gap,ge)
    for stats in out.values():
        stats['batches']=int(stats['paired']>0)
        stats['batches_cross']=int(stats['cross_pairs']>0)
        stats['repeat_max']=rep
        stats['readout_max']=gap
        stats['invalid_batches']=int(rep>=TAU or gap>TAU or stats['classification_differences']>0)
    return out
def combine(key,results):
    for check in TESTS:
        q=dict(model=key,check=check)
        for k in results[0][check]:
            vals=[x[check][k] for x in results]
            q[k]=max(vals) if k.endswith('_max') else sum(vals)
        for k in ('valid','scored','excluded','interior'):
            if q[k+'_n']==0:
                q[k+'_max']=''
        q['status']='invalid' if q['invalid_batches'] else ('unmeasured' if not q['paired'] else ('cross' if q['scored_cross'] else 'below'))
        yield q
def prepare(rt,paths):
    models={}
    dc=dict(num_q=17737,num_c=123,maxlen=200,input_type=INPUTS,dataset_name='assist2009',dpath=str(rt.scratch),emb_path='')
    kt=released(rt,dc)
    for k,(p,conf) in paths.items():
        h,s,c=FITS[k]
        cfg=json.loads(read_checked(conf,c))
        params=cfg['params']
        must(params['dataset_name']=='assist2009' and int(params['seed'])==3407 and int(params['fold'])==0,'wrong design')
        if k=='keen':
            must(params['emb_type']=='stoc_qid' and int(params['n_blocks'])==4 and params['use_uncertainty_aug'],'wrong preset')
            model=kt.new_model()
        else:
            mc={a:b for a,b in cfg['model_config'].items() if a not in ['use_wandb','add_uuid','learning_rate','l2']}
            must(mc==dict(n_blocks=4,d_model=256,d_ff=512,dropout=0.2,num_attn_heads=8),'unexpected settings')
            model=rt.init_model('akt',mc,dc,'qid','assist2009')
        load_bound(model,k,p,h,s,'6d62f39e79abba99e07017b82d849751' if k=='akt' else None)
        must(state_hash(model.state_dict())==s,'model differs after transfer')
        models[k]=model
    return kt,models
def worker(job):
    key,idx=job
    b,c=WORK[idx]
    return measure(RT,MODELS['akt' if key.startswith('akt') else 'keen'],key,KT,b,c,LOOKUP)
def run(rt,paths,val,out,workers=1):
    global WORK,RT,KT,MODELS,LOOKUP
    RT=rt
    KT,MODELS=prepare(rt,paths)
    rows,counts=validated_rows(val)
    WORK=prospective(rows)
    LOOKUP=replacements(rows)
    counts.update(unambiguous_ids=len(LOOKUP[0]),ambiguous_ids=LOOKUP[2],
                  draws=counts['eligible']*3,first_64_positions=sum(sum(x!=-1 for x in r['selectmasks'][1:]) for r in rows[:64]))
    must(counts['first_64_positions']==3709,'validation support differs from the scored handoff')
    jobs=[(k,j) for k in VARIANTS for j in range(len(WORK))]
    if workers>1:
        with multiprocessing.get_context('fork').Pool(workers) as pool:
            results=list(pool.imap(worker,jobs))
    else:
        results=[worker(z) for z in jobs]
    items=[x for k in VARIANTS for x in combine(k,[r for (n,j),r in zip(jobs,results) if n==k])]
    emit(out/'validation.csv',items)
    emit(out/'support.csv',[counts])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('pykt','keen','validation','akt-fit','keen-fit','akt-config','keen-config','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--original-study',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=1)
    a=parser.parse_args()
    a.out.mkdir(mode=0o700)
    fits={'akt':(a.akt_fit,a.akt_config),'keen':(a.keen_fit,a.keen_config)}
    with tempfile.TemporaryDirectory() as tmp:
        rt=setup(Path.cwd(),a.original_study or Path('study'),a.pykt.resolve(),a.keen.resolve(),Path(tmp),bool(a.original_study))
        run(rt,fits,a.validation,a.out,a.workers)
