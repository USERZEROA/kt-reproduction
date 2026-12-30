"""CPU-only comparison with a separately supplied, digest-checked KeenKT source."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, ast, csv, hashlib, importlib.util, random, sys, types
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL = "5e7d417bcb432a0d17d41af5892ed3b14c78e2b910ff1bb77f60ffaf84ab03a9"
DRIVER = "c7e9f63b50ce09047f52bd35df7829e50a575a6754b8387bbef05f6d9a69f4e1"
DIMS = {"AS2009": (123,17737), "AS2015": (100,0)}
LENGTHS = (6,33,129,200)
FUNCTIONS = {"causal_se", "_zero_first_row", "uattention_zp", "attention_zp",
             "set_zero_pad", "new_model", "add_uncertainty_aug", "loss_terms",
             "full", "predict", "eff_weights"}

def checked(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Source digest mismatch")
    return raw

def components(model_bytes, driver_bytes, dataset):
    """Use the model unchanged except for omitting one statically unused import."""
    if hashlib.sha256(model_bytes).hexdigest()!=MODEL or hashlib.sha256(driver_bytes).hexdigest()!=DRIVER:
        raise ValueError("Unrecognised source")
    if torch.cuda.is_available() or torch.get_default_dtype()!=torch.float32:
        raise RuntimeError("Requires CPU and float32 initialisation")
    tree = ast.parse(model_bytes)
    unused, = [n for n in tree.body if isinstance(n,ast.ImportFrom) and n.level]
    names = {z.name for z in unused.names}
    assert names == {"transformer_FFN","ut_mask","pos_encode","get_clones"}
    assert not any(isinstance(x,ast.Name) and x.id in names for x in ast.walk(tree))
    tree.body.remove(unused)
    model = types.ModuleType("checked_model")
    exec(compile(tree,"checked_model","exec"),vars(model))
    driver = ast.parse(driver_bytes)
    defs = [f for f in driver.body if isinstance(f,ast.FunctionDef) and f.name in FUNCTIONS]
    assert {n.name for n in defs} == FUNCTIONS
    presets, = [n for n in driver.body if isinstance(n,ast.Assign)
                and getattr(n.targets[0],"id",None)=="PRESETS"]
    concepts, questions = DIMS[dataset]
    def init(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    g = dict(KK=model, torch=torch, np=np, dev="cpu", set_seed=init,
             a=types.SimpleNamespace(seed=42),dc={"num_c":concepts},N_PID=questions,
             _orig_att=model.attention,_orig_uatt=model.uattention)
    exec(compile(ast.Module(body=[presets]+defs,type_ignores=[]),"checked_driver","exec"),g)
    g["P"] = g["PRESETS"]["released"]
    g["set_zero_pad"](True)
    model.SEBlock.forward = g["causal_se"]
    net = g["new_model"]()
    assert len(net.model.blocks_2)==4 and net.atten_type=="w2"
    return net,g

def inputs(dataset, count=128):
    nc,nq = DIMS[dataset]
    rng = torch.Generator().manual_seed(42)
    c = torch.randint(nc,(count,200),generator=rng)
    q = torch.randint(nq,(count,200),generator=rng) if nq else c.clone()
    r = torch.randint(2,(count,200),generator=rng).float()
    lens = torch.full((count,),200)
    lens[:4] = torch.tensor(LENGTHS)
    valid = torch.arange(200)[None,:] < lens[:,None]
    return q*valid,c*valid,r*valid,valid[:,1:].contiguous()

def pack(q,c,r,m):
    d = {"masks":m}
    for k,x in zip(("qseqs","cseqs","rseqs"),(q,c,r)):
        d[k], d["shft_"+k] = x[:,:-1], x[:,1:]
    return d

def historical_paths(g, driver, base, dataset):
    from sklearn.metrics import roc_auc_score
    wanted = {"auc_standard","no_future_and_flip","to_dev"}
    defs = [f for f in ast.parse(driver).body if isinstance(f,ast.FunctionDef) and f.name in wanted]
    assert {d.name for d in defs} == wanted
    q,c,r,m = base
    d = pack(q,c,r,m)
    d["smasks"] = m.clone()
    # Reproduce the unshifted and shifted slices of the masked KC loader.
    for k in ("qseqs","cseqs","rseqs"):
        d[k] = (d[k]*m).contiguous()
        d["shft_"+k] = (d["shft_"+k]*m).contiguous()
    rows = [{k:v[i] for k,v in d.items()} for i in range(len(m))]
    g.update(roc_auc_score=roc_auc_score,DS={"test":rows},CAP={},NOQ=dataset=="AS2015")
    exec(compile(ast.Module(body=defs,type_ignores=[]),"score_paths","exec"),g)
    return d

def run_precision(net, g, driver, ds):
    base = inputs(ds)
    mixed = historical_paths(g,driver,base,ds)
    net.eval()
    # No intervention. Establish identical-input comparisons before any edit.
    g["auc_standard"](net, "test", "mixed")
    net.eval()
    saved = g["CAP"]["mixed"]
    n = sum(x-1 for x in LENGTHS)
    ref = saved["p"][:n]
    y = saved["y"][:n]
    q,c,r,m = base
    rec = [g["full"](mixed,k) for k in ("qseqs","cseqs","rseqs")]
    assert all(torch.equal(x,z) for x,z in zip(rec,base[:3]))
    restored = net(pack(*rec,m.clone()),train=False)[:,1:][m].numpy()[:n]
    blocks, same, repeat = [], [], []
    for i,length in enumerate(LENGTHS):
        t = torch.nonzero(m[i]).flatten()+1
        size = len(t)
        assert size==length-1
        j = torch.arange(size)
        assert np.array_equal(t.numpy(),saved["pos"][saved["row"]==i])
        batch = [x[i:i+1].repeat(size,1) for x in base]
        blocks.append((j,t,batch))
        same.append(net(pack(*batch),train=False)[j,t].numpy())
        repeat.append(net(pack(*[x.clone() for x in batch]),train=False)[j,t].numpy())
    same = np.concatenate(same)
    data = {"mixed":ref,"rebuilt":restored,"expanded":same,"repeat":np.concatenate(repeat)}
    for name in ("current_zero","current_flip","later_answers","later_ids",
                 "mask_only","joint_fixed_mask","joint"):
        scores = []
        for j,t,batch in blocks:
            q,c,r,m = [x.clone() for x in batch]
            suffix = torch.arange(200)[None,:] > t[:,None]
            if name in ("current_zero","joint_fixed_mask","joint"):
                r[j,t] = 0
            if name=="current_flip":
                r[j,t] = 1-r[j,t]
            if name in ("later_answers","joint_fixed_mask","joint"):
                r[suffix] = 0
            if name in ("later_ids","joint_fixed_mask","joint"):
                q[suffix],c[suffix] = 0,0
            if name in ("mask_only","joint"):
                m = ~suffix[:,1:]
            scores.append(net(pack(q,c,r,m),train=False)[j,t].numpy())
        data[name] = np.concatenate(scores)
    # The two original capture routines independently check the implementation.
    g["no_future_and_flip"](net,"test",4,"edited")
    edited = g["CAP"]["edited"]
    for k in ("row","pos","y"):
        assert np.array_equal(saved[k][:n],edited[k])
    assert np.array_equal(data["joint"],edited["p"])
    assert np.array_equal(np.abs(data["current_flip"]-same),edited["dflip"])
    assert all(x.dtype == ref.dtype and np.isfinite(x).all() for x in data.values())
    assert np.array_equal(y,np.concatenate([base[2][i,1:length].numpy()
                                            for i,length in enumerate(LENGTHS)]))
    return data,y

CONTRASTS = [
    ("mixed","rebuilt"), ("mixed","expanded"), ("expanded","repeat"),
    ("expanded","current_zero"), ("expanded","current_flip"),
    ("expanded","later_answers"), ("expanded","later_ids"),
    ("expanded","mask_only"), ("expanded","joint_fixed_mask"),
    ("expanded","joint"), ("mixed","joint")
]

def evaluate(model,driver):
    sys.path.insert(0,str(HERE))
    from measure import compare
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for ds in DIMS:
        net,g = components(model,driver,ds)
        with torch.no_grad():
            single,y = run_precision(net,g,driver,ds)
            net.double()
            assert all(w.dtype==torch.float64 for w in net.parameters())
            double,y64 = run_precision(net,g,driver,ds)
        assert np.array_equal(y,y64)
        witnesses = [int(np.argmax(abs(x["mixed"]-x["joint"]))) for x in (single,double)]
        for bits,data in [(32,single),(64,double)]:
            for first,second in CONTRASTS:
                u,v=data[first],data[second]
                assert u.dtype == np.dtype("float"+str(bits))
                w = np.abs(u.astype(float)-v.astype(float))
                yield dict(dataset=ds,bits=bits,reference=first,alternative=second,
                           at_max32=float(w[witnesses[0]]),at_max64=float(w[witnesses[1]]),
                           **compare(u,v,y))

def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--driver",type=Path,default=Path("study/kt16d_keenkt.py"))
    a=p.parse_args()
    for n,row in enumerate(evaluate(checked(a.model,MODEL),checked(a.driver,DRIVER))):
        if not n:
            w=csv.DictWriter(sys.stdout,list(row),lineterminator="\n")
            w.writeheader()
        w.writerow(row)
        sys.stdout.flush()

if __name__=="__main__":
    main()

