"""CPU readout and code bindings for authorized control checks. Does not train."""
import ast, contextlib, copy, csv, hashlib, inspect, io, json, math, os, random, re, sys, textwrap, time, zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch.nn.functional import one_hot

TAU = 1e-6
DIGEST = {
    'kt19c_audit.py': ('e9e050e99d1fb5181ed7617ff65755d91f2e4d61cb32bda6f589c545282120c0',
                       'e6740e6f003cb53704ef63a4770a447553924493ce52c1dacdb5bad2dad34d18'),
    'kt16d_keenkt.py': ('c7e9f63b50ce09047f52bd35df7829e50a575a6754b8387bbef05f6d9a69f4e1',
                        '329e7c90290b4986ed2f40707749b7647d9e3f82392481842cddaa5596e0d3eb'),
    'kt19d_validate.py': ('699b05415dcc47cfae24185f646cbfd7a64e26c881b6bf69c211c0d68392bd50',
                          '5d0db02646c624b4310667180b4001556f38c5315b7ec711d981903d1e827c03')}
KEEN = {'KeenKT.py':'5e7d417bcb432a0d17d41af5892ed3b14c78e2b910ff1bb77f60ffaf84ab03a9',
        'utils.py':'b7967a4897742af0a581b0cfb0206776c40ce4605c5c69656e1f1b342ace731e'}
NAMES = {'akt_shift1':'abd','simplekt_shift1':'b','dkt_bidir':'abd',
         'keenkt_original':'ab','keenkt_gatefix':'ab','keenkt_zpfix':'ab'}
def digest(data):
    return hashlib.sha256(data).hexdigest()
def must(ok, text):
    if not ok:
        raise ValueError(text)
def read_checked(p, expected):
    must(p.is_file() and not p.is_symlink(),'missing or linked file')
    b=p.read_bytes()
    must(digest(b)==expected,'unrecognized bytes')
    return b
def emit(path, rows):
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def state_hash(sd):
    h=hashlib.sha256()
    for key,t in sorted(sd.items()):
        h.update(key.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def tensor_zip(b, model, state_sha):
    """Map only numbered tensor storages. Reject ambiguous or changed layouts."""
    sd=model.state_dict()
    out={}
    seen={}
    must(sys.byteorder=='little','byte order')
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        roots={m.filename.split('/')[0] for m in z.infolist()}
        must(len(roots)==1 and len(z.namelist())==len(set(z.namelist())),'archive structure')
        root=roots.pop()+'/'
        must(z.read(root+'byteorder')==b'little','archive byte order')
        numbers=[n for n in z.namelist() if n.startswith(root+'data/')]
        for name,t in sd.items():
            address=t.untyped_storage().data_ptr()
            if address in seen:
                v=seen[address]
                must(v.shape==t.shape and v.dtype==t.dtype,'ambiguous alias')
            else:
                member=z.getinfo(root+'data/'+str(len(seen)))
                must(t.is_contiguous() and t.storage_offset()==0 and member.compress_type==zipfile.ZIP_STORED and
                     member.file_size==t.numel()*t.element_size() and member.file_size>0,'storage geometry')
                v=torch.frombuffer(bytearray(z.read(member)),dtype=t.dtype).reshape(t.shape).clone()
                seen[address]=v
            out[name]=v
        must(len(seen)==len(numbers) and state_hash(out)==state_sha,'selected state differs')
    return out
def load_bound(model, kind, p, file_sha, state_sha=None, file_md5=None):
    must(p.stat().st_size<512*2**20,'size bound')
    b=read_checked(p,file_sha)
    if kind=='keen':
        must(bool(state_sha),'selected state digest required')
        sd=tensor_zip(b,model,state_sha)
    elif kind=='akt':
        must(file_md5 and hashlib.md5(b).hexdigest()==file_md5,'score receipt mismatch')
        sd=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
    else:
        raise ValueError('unsupported fit')
    expected=model.state_dict()
    must(isinstance(sd,dict) and set(sd)==set(expected),'state keys')
    for key,t in sd.items():
        must(type(t) is torch.Tensor and t.device.type=='cpu' and t.layout==torch.strided and
             t.shape==expected[key].shape and t.dtype==expected[key].dtype and bool(torch.isfinite(t).all()),'state mismatch')
    model.load_state_dict(sd,strict=True)
    must(state_hash(model.state_dict())==state_hash(sd),'state transfer')
    return model.eval()
def definitions(file,version,require,extra):
    """Use only the named definitions of the pinned drivers. Never run their CLI."""
    code=read_checked(file,DIGEST[file.name][version])
    nodes=[]
    found=set()
    for node in ast.parse(code).body:
        name=getattr(node,'name',None)
        if isinstance(node,ast.Assign) and len(node.targets)==1:
            name=getattr(node.targets[0],'id',None)
        if name in require and isinstance(node,(ast.FunctionDef,ast.ClassDef,ast.Assign)):
            nodes.append(node)
            found.add(name)
    must(found==set(require),'definition list changed '+str(set(require)-found))
    env=dict(globals(),**extra)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),env)
    return NS(**{n:env[n] for n in require})
def setup(root,study,repo,keen,scratch,original=False):
    """Only import authorized upstream code after checking and isolating its files."""
    must(sys.flags.isolated and not sys.flags.optimize and not torch.cuda.is_available(),'use isolated CPU Python')
    torch.set_num_threads(1)
    tree=read_checked(root/'frozen/pykt_tree.sha256','5a508f27237a270546aaef7d57f036dcd7db220e456dbc662461e10d958b2b41')
    names=['configs/kt_config.json']+['examples/wandb_'+m+'_train.py' for m in ('akt','dkt','simplekt')]
    private=scratch/'code'
    if not private.exists():
        private.mkdir(mode=0o700)
    def install(p,d,h):
        b=read_checked(p,h)
        if d.exists():
            must(read_checked(d,h)==b,'scratch source changed')
        else:
            d.parent.mkdir(parents=True,exist_ok=True)
            d.write_bytes(b)
    count=0
    for ln in tree.decode().splitlines():
        h,n=ln.split(maxsplit=1)
        n=n.removeprefix('./')
        if (n.startswith('pykt/') and n.endswith('.py')) or n in names:
            install(repo/n,private/n,h)
            count+=1
    must(count==105,'source inventory changed')
    for n,h in KEEN.items():
        install(keen/n,private/'keenkt'/n,h)
    sys.path.insert(0,str(private))
    from pykt.models.init_model import init_model
    from pykt.config import que_type_models
    from pykt.datasets.data_loader import KTDataset
    from pykt.models.evaluate_model import evaluate
    from keenkt import KeenKT
    for mod in [sys.modules[f.__module__] for f in (init_model,evaluate,KTDataset)]+[KeenKT]:
        must(Path(mod.__file__).resolve().is_relative_to(private),'wrong module origin')
    v=int(original)
    ctx=NS(float64=False,batch=16,dataset='assist2009',keenkt_dir=str(private),allow_placeholders=False,cut_len=0)
    base=dict(A=ctx,dev='cpu',repo=private,init_model=init_model,que_type_models=que_type_models,KK=KeenKT,
              KT_CONFIG=json.loads((private/names[0]).read_bytes()),ASSETS={},CONFIGS={})
    req='flip _tensor_keys future_items truncate batch_mates audit_batch defaults build predict keenkt_module build_keenkt predict_keenkt keenkt_patches shift_mask_patch variant_patch data_lock build_any rerandomize EXPECT BASE'.split()
    x=definitions(study/'kt19c_audit.py',v,req,base)
    d=definitions(study/'kt19d_validate.py',v,'encode_rows lens_of draw_cuts g4_record_positions RecordingRNG'.split(),{})
    return NS(x=x,d=d,KTDataset=KTDataset,evaluate=evaluate,init_model=init_model,KK=KeenKT,
              study=study,version=v,ctx=ctx,scratch=scratch)
def released(rt,dc):
    y=definitions(rt.study/'kt16d_keenkt.py',rt.version,['PRESETS'],{})
    ns=dict(dev='cpu',dc=dc,N_PID=dc['num_q'],NOQ=False,P=y.PRESETS['released'],KK=rt.KK,a=NS(seed=3407))
    return definitions(rt.study/'kt16d_keenkt.py',rt.version,
                       'predict to_dev add_uncertainty_aug new_model set_seed'.split(),ns)
def reset():
    torch.manual_seed(1234)
    np.random.seed(1234)
def native_batch(rt,rows,inputs):
    """Use KTDataset's CSV parser and item access in memory, without a pickle cache."""
    stream=io.StringIO()
    w=csv.writer(stream)
    cols=[k for k in ('questions','concepts','responses','selectmasks','is_repeat') if k in rows[0]]
    w.writerow(['fold','uid']+cols)
    for i,r in enumerate(rows):
        w.writerow([0,i]+[','.join(map(str,r[k])) for k in cols])
    stream.seek(0)
    obj=rt.KTDataset.__new__(rt.KTDataset)
    obj.qtest=False
    obj.input_type=inputs
    with contextlib.redirect_stdout(io.StringIO()):
        obj.dori=obj.__load_data__(stream,[0])
        dd=torch.utils.data.default_collate([obj[i] for i in range(len(rows))])
    direct=rt.d.encode_rows(rows,inputs,False)
    for k in direct:
        must(torch.equal(dd[k].cpu(),direct[k].cpu()),'native encoding disagreement '+k)
    must(not bool((dd['smasks'] & ~dd['masks']).any()),'selected padding')
    return dd
def select(d,keen):
    return d['smasks'].bool() & d['masks'].bool() if keen else d['smasks'].bool()
def audit_score(rt,model,key,d):
    reset()
    if key.startswith('keenkt_'):
        return rt.x.predict_keenkt(model,d,d['qseqs'].numel()==0)
    return rt.x.predict(model,rt.x.BASE.get(key,key),d)
def native_score(rt,model,key,d,kt=None):
    """Capture pyKT's actual final masked selections in memory. No prediction file."""
    reset()
    if key.startswith('keenkt_'):
        m=select(d,True)
        b=dict(d)
        if not b['qseqs'].numel():
            b.update(qseqs=b['cseqs'],shft_qseqs=b['shft_cseqs'])
        y=kt.predict(model,b)
        return y,m
    captures=[]
    class Observer:
        def __getattr__(self,k):
            return getattr(torch,k)
        def masked_select(self,a,m):
            y=torch.masked_select(a,m)
            captures.append((a.detach(),m.detach(),y))
            return y
    g=rt.evaluate.__globals__
    before=g['torch']
    try:
        g['torch']=Observer()
        with contextlib.redirect_stdout(io.StringIO()):
            rt.evaluate(model,[d],rt.x.BASE.get(key,key))
    finally:
        g['torch']=before
    must(len(captures)==2,'unexpected selections')
    (y,m,p),(t,m2,labels)=captures
    must(torch.equal(m,select(d,False)) and torch.equal(m,m2) and torch.equal(p,y[m]) and
         torch.equal(t,d['shft_rseqs']) and torch.equal(labels,t[m]),'native mask/label mismatch')
    return y,m
def dual_score(rt,model,key,d,kt):
    y,m=native_score(rt,model,key,d,kt)
    z=audit_score(rt,model,key,d)
    must(y.shape==m.shape==z.shape and bool(m.any()) and bool(torch.isfinite(y).all()) and
         bool(torch.isfinite(z).all()) and bool(((y>=0)&(y<=1)).all()),'invalid or empty output')
    return y,m,float((z[m].double()-y[m].double()).abs().max())
