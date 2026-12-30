"""Local CPU bridge for the digest-matched, separately authorized implementations."""
from pathlib import Path
import ast, argparse, hashlib, random, sys, os, json, math
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score
OLD='d654905a75d32d6290e1382b0a5a3be3fff36fd827157f4c19f05c897db26dd1'
NEW='0717efede7b3d65619ded5b73f55e1bfb7b34425b233f6ec63fdd11a43446c74'
TREE='26bd5a4de8e8ec77d3c947db6d333912a3add8f655446637f08f7bcfb81bcf3b'
def safe(p,digest):
    p=Path(p).absolute()
    if not p.is_file() or p.resolve()!=p: raise ValueError('Missing or redirected input')
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=digest: raise ValueError('Input digest mismatch')
    return b
def digest(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
def weights(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()+digest(v.detach().cpu().numpy()).encode())
    return h.hexdigest()
def seed():
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
def select(source,scope):
    nodes=ast.parse(source).body
    take=[]
    for n in nodes:
        if isinstance(n,ast.FunctionDef) and n.name in ('student_of_rows','shortcut_counts','predict','label','fpt'):take.append(n)
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('CFG','params','ZERO'):take.append(n)
        if isinstance(n,ast.If) and any(isinstance(m,ast.FunctionDef) and m.name=='search_causal' for m in n.body):take.append(n.body[0])
    exec(compile(ast.Module(body=take,type_ignores=[]),'<study-bridge>','exec'),scope)
    return scope
class Bridge:
    def __init__(self,checkout,tree,legacy,adapter,data):
        assert sys.flags.dont_write_bytecode and not os.getenv('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
        checkout=Path(checkout).resolve()
        for line in safe(tree,TREE).decode().splitlines():
            sh,p=line.split('  ./')
            if p.startswith(('Model/','Utils/')): safe(checkout/p,sh)
        for sub in ['Utils','Model']:
            if (checkout/sub/'__init__.py').exists():raise ValueError('Unlisted initializer')
            if (checkout/(sub+'.py')).exists():raise ValueError('Shadow module')
        src=[safe(legacy,OLD),safe(adapter,NEW)]
        torch.set_num_interop_threads(1)
        torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','1')))
        torch.use_deterministic_algorithms(True)
        torch.Tensor.cuda=lambda obj,*a,**kw:obj.cpu()
        torch.nn.Module.cuda=lambda obj,*a,**kw:obj.cpu()
        sys.path.insert(0,str(checkout))
        import Utils.LearningPatternTrie as LPT
        import Utils.run as rr
        from Utils.data_loader import KTDATA
        from Utils.utils import model_select,optim_select
        self.LPT,self.rr,self.make,self.optimize=LPT,rr,model_select,optim_select
        self.loader=KTDATA(n_question=110,seqlen=200,separate_char=',')
        self.scopes=[select(b,dict(np=np,torch=torch,math=math,LPT=LPT,argparse=argparse,A=argparse.Namespace(
            config='readme',model_type='FINER-DKT',data_fold=1,dataset='assist2009'),NQ=110,L=200,B=32,DATA=data)) for b in src]
        self.s=self.scopes[1]
        self.params=self.s['params']
        self.methods={'reuse':LPT.LearningPatternTrie.search_in_4,'historical':self.scopes[0]['search_causal'],'adapter':self.s['search_causal']}
        for name,m in list(sys.modules.items()):
            if name.startswith(('Model.','Utils.')) and getattr(m,'__file__',None):
                assert Path(m.__file__).resolve().is_relative_to(checkout)
    def build(self,qa):
        return self.LPT.get_LearningPatternTrie(qa,self.params)
    def lookup(self,arm,qa,trie):
        self.LPT.LearningPatternTrie.search_in_4=self.methods[arm]
        scope=self.scopes[0 if arm=='historical' else 1]
        original=self.LPT.load_followup_trend
        captured={}
        def inspect(*args,**kw):
            x=original(*args,**kw)
            captured['zero']=x[0].sum(-1)==0
            return x
        self.LPT.load_followup_trend=inspect
        try: f=scope['fpt'](qa,trie)
        finally:self.LPT.load_followup_trend=original
        z=captured['zero']
        assert np.all(f[0][z,0]==1) and np.all(f[0][z,1]==0) and np.all(f[1][z]==0)
        return f,z
    def model(self):
        m=self.make(self.params)
        m.init_embeddings()
        assert all(p.device.type=='cpu' for p in m.parameters())
        return m,self.optimize(self.params,m)
    def predict(self,m,q,qa,f):
        self.s['model']=m
        return self.s['predict'](q,qa,f)
    def load(self,path):
        q,qa=self.loader.load_data(str(path))
        sid=self.s['student_of_rows'](path)
        assert len(q)==len(qa)==len(sid) and q.shape[1]==200
        return q,qa,sid
