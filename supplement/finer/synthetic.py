"""Constructed-sequence differential harness. No study records are used."""
from pathlib import Path
import ast, argparse, hashlib, sys, os, json, itertools, collections, warnings
import numpy as np
from engine import Bridge, OLD, NEW, safe, seed, digest
from holder import ARMS, emit, different
TRAIN=[
    [1,1,111,2,112,3,110,220],[111,111,1,112,2,3,220,110],
    [1,1,1,2,2,2,112,3,111],[111,111,111,112,112,112,2,3,1],
    [1,2,1,2,3,111,112,111,112],[110,110,110,1,220,220,220,2],
    [1,1,2,3,111,111,112,113],[1,111,1,111,2,112,2,112]*25+[110,110,110,2]]
CASES={
    'first':[1],'second':[1,1],'first_different':[111,1],
    'long_wrong':[1]*7+[2,112,3],'long_right':[111]*7+[112,2,3],
    'change_skill':[1,1,2,2,2,1],'change_answer':[1,1,111,111,111,1],
    'upper_bound':[110,110,110,220,220,220,1],
    'missing':[109,109,109,219,219,219,1],
    'after_repeat':[1,1,1,2,1,111,1,2,1],
    'tail':[1,1,1,0,0],'hole':[1,1,0,1,2],'leading':[0,1,1,1],
    'blank':[0]*4,'last':[2,112]*98+[1,1,1,111]}
for bits in itertools.product((0,1),repeat=3):
    CASES['prefix'+''.join(map(str,bits))]=[1+110*b for b in bits]+[2,3,1]
FRAGILE={'negative':[-1,1,1],'too_large':[221,1,1],'fraction':[1.5,1.5,1.5,2]}
def triples(row,t):
    on=t>=2 and min(row[t-2:t+1])>0
    at=lambda x:(x-1)%110+1
    exposed=on and row[t-2]==row[t-1] and at(row[t-1])==at(row[t])
    return bool(exposed),bool(exposed and row[t-1]==row[t])
def lines_of(src,method):
    tree=ast.parse(src)
    fn,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==method]
    return {n.lineno:n.body[0].lineno for n in ast.walk(fn) if isinstance(n,(ast.If,ast.While)) and n.body}
def observer(a,old):
    spec={'historical':lines_of(old,'search_causal'),'reuse':lines_of(Path(a.LPT.__file__).read_bytes(),'search_in_4')}
    spec['adapter']=spec['reuse']
    collector=collections.Counter()
    def tracer(frame,event,arg):
        if event!='call' or frame.f_code.co_name not in ('search_causal','search_in_4'):return None
        if frame.f_code.co_name=='search_causal' and arm[0]!='historical':return None
        def count(frame,event,arg):
            if event=='line':collector[(arm[0],frame.f_lineno)]+=1
            return count
        return count
    def counts():
        return {k:{str(i):[collector[k,i],collector[k,j]] for i,j in sorted(v.items())} for k,v in spec.items()}
    arm=[None]
    return tracer,counts,arm
def training_file(f):
    with f.open('x') as w:
        for codes in TRAIN:
            w.write(str(len(codes))+'\n')
            w.write(','.join(str((v-1)%110+1) for v in codes)+'\n')
            w.write(','.join(str(int(v>110)) for v in codes)+'\n')
def run(checkout,legacy,package,work):
    work.mkdir(mode=0o700)
    adapter=package/'study/finer_own.py'
    a=Bridge(checkout,package/'frozen/finer_tree.sha256',legacy,adapter,work)
    seed()
    training_file(work/'inputs.csv')
    train_q,train_qa,sid=a.load(work/'inputs.csv')
    assert len(sid)==9 and sid[-1]==sid[-2]
    seed()
    m,_=a.model()
    old=safe(legacy,OLD)
    public=safe(adapter,NEW)
    tracer,counts,track=observer(a,old)
    expected={'records':[],'values':[],'fragile':[]}
    unique={}
    flags={}
    def key(f,i,t):
        out=[np.asarray(v[i,t]).tolist() for v in f]
        text=json.dumps(out,sort_keys=True,allow_nan=False)
        if text not in unique:
            unique[text]=len(unique)
            expected['values'].append(out)
        return unique[text]
    def lookup(arm,qa,tree):
        track[0]=arm
        try:
            sys.settrace(tracer)
            f,z=a.lookup(arm,qa,tree)
        finally:sys.settrace(None)
        return f+[z]
    def compare(section,names,q,qa,vals):
        pred={k:a.predict(m,q,qa,v[:4]) for k,v in vals.items()}
        for i,(name,length) in enumerate(names):
            for t in range(min(length+1,200)):
                e,b=triples(qa[i],t)
                ids=[key(vals[k],i,t) for k in ARMS]
                p=[float(pred[k][i,t]) for k in ARMS]
                dp=None if qa[i,t]==0 else [p[0]-p[1],p[0]-p[2],p[1]-p[2]]
                expected['records'].append([section,name,t,int(qa[i,t]),e,b,*ids,dp])
    seed()
    trie=a.build(train_qa)
    for kind,dtype in [('native',train_qa.dtype),('float',np.float64),('integer',np.int64)]:
        qa=np.zeros((len(CASES),200),dtype=dtype)
        for i,v in enumerate(CASES.values()):qa[i,:len(v)]=v
        q=np.where(qa>0,(qa-1)%110+1,0)
        vals={arm:lookup(arm,qa,trie) for arm in ARMS}
        compare(kind,[(k,len(v)) for k,v in CASES.items()],q,qa,vals)
    # Execute the original student-level inner split and independently reassemble it.
    perm=np.random.default_rng(0).permutation(np.unique(sid))
    fold=np.array([np.flatnonzero(perm==v)[0]%4 for v in sid])
    assert fold[-1]==fold[-2]
    flags['inner_folds']=fold.tolist()
    rebuilt={}
    for k in range(4):
        take=fold==k
        assert not (set(sid[take])&set(sid[~take]))
        partial=a.build(train_qa[~take])
        for arm in ARMS:
            fields=lookup(arm,train_qa[take],partial)
            if arm not in rebuilt:rebuilt[arm]=[np.zeros((len(sid),)+v.shape[1:],v.dtype) for v in fields]
            for dst,src in zip(rebuilt[arm],fields):dst[take]=src
    for arm in ARMS:
        b=old if arm=='historical' else public
        scope=a.scopes[0 if arm=='historical' else 1].copy()
        scope.update(S_tr=sid,QAtr=train_qa,A=argparse.Namespace(oof=True,oof_k=4),log=lambda *x:None)
        node,=[v for v in ast.parse(b).body if isinstance(v,ast.If) and isinstance(v.test,ast.Attribute) and v.test.attr=='oof']
        a.LPT.LearningPatternTrie.search_in_4=a.methods[arm]
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<inner>','exec'),scope)
        np.testing.assert_array_equal(scope['inner'],fold)
        flags['split_'+arm]=[np.array_equal(x,y) for x,y in zip(scope['F_tr'],rebuilt[arm][:4],strict=True)]
        assert all(flags['split_'+arm])
    compare('held',[(f'block{i}',int((row>0).sum())) for i,row in enumerate(train_qa)],train_q,train_qa,rebuilt)
    for name,v in FRAGILE.items():
        qa=np.zeros((1,200),np.float64)
        qa[0,:len(v)]=v
        q=np.where(qa!=0,(qa-1)%110+1,0)
        for arm in ARMS:
            step='lookup'
            status='returned'
            code=[]
            try:
                f=lookup(arm,qa,trie)
                code=[key(f,0,t) for t in range(len(v))]
                step='forward'
                y=a.predict(m,q,qa,f[:4])
                if not np.isfinite(y).all():status='nonfinite'
            except Exception as err:status=type(err).__name__
            expected['fragile'].append([name,arm,step,status,code])
    flags['branches']=counts()
    # A fresh adapter must refuse a mismatched external module before parsing.
    from engine import select
    from types import SimpleNamespace
    fake_file=work/'absent_module.txt'
    fake_file.write_text('unrelated fixture')
    scope=select(public,dict(np=np,argparse=argparse,A=argparse.Namespace(
        config='readme',dataset='assist2009',model_type='FINER-DKT',data_fold=1),
        NQ=110,L=200,B=32,DATA=work,LPT=SimpleNamespace(__file__=str(fake_file)),
        torch=a.s['torch']))
    try:scope['search_causal'](None,[],2,2,110)
    except ValueError as err:
        assert 'differs' in str(err)
        flags['digest_refused']=True
    else:raise AssertionError('digest mismatch allowed')
    flags['dtype']=str(train_qa.dtype)
    expected['checks']=flags
    emit(work/'constructed.json',dict(training=TRAIN,queries=CASES,fragile=FRAGILE))
    emit(work/'expected.json',expected)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['checkout','legacy','package','work']:p.add_argument('--'+arg,type=Path,required=True)
    os.umask(0o077)
    run(*[v.resolve() for v in vars(p.parse_args()).values()])
