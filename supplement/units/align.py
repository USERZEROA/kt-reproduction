"""Read only locally authorized scoring files. Never export the working arrays."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from inference import check, auc

csv.field_size_limit(100000000)
MODELS = ["akt","sparsekt","simplekt","dtransformer"]
DATA = ["algebra2005","ednet"]
SEEDS = dict(akt=3407,sparsekt=42,simplekt=42,dtransformer=3407)
COLUMNS = ["questions","concepts","responses","is_repeat","timestamps"]

def digest(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()

def source(item):
    p = Path(item["file"])
    check(p.is_file() and not p.is_symlink() and digest(p)==item["sha256"], "source mismatch")
    return p

def records(path):
    with path.open(encoding="utf-8",newline="") as h:
        for r in csv.DictReader(h):
            check(r["fold"]=="-1", "unexpected split")
            yield r

def ints(v):
    return np.fromiter(map(int,v.split(",")),dtype=np.int64)

def equal(x,y):
    return np.array_equal(x,y)

def samples(full,questions):
    # cidxs are unique slot IDs, qidx counts first slots over the full test file.
    users = {}
    seen = set()
    blocks = []
    for i,row in enumerate(records(full)):
        u = row["uid"]
        check(u not in users, "repeated learner source")
        users[u] = i
        fields = COLUMNS + ["cidxs"] + (["usetimes"] if "usetimes" in row else [])
        x = {s:ints(row[s]) for s in fields}
        n = len(x["responses"])
        check(n and all(len(v)==n for v in x.values()) and x["is_repeat"][0]==0, "source dimensions")
        x["user"] = np.full(n,i)
        x["offset"] = np.arange(n)
        blocks.append(x)
    a = {s:np.concatenate([x[s] for x in blocks]) for s in blocks[0]}
    check(equal(a["cidxs"],np.arange(len(a["cidxs"]))),"source slot identities")
    repeat = a["is_repeat"]
    check(np.isin(repeat,[0,1]).all() and np.isin(a["responses"],[0,1]).all(),"source values")
    first = np.flatnonzero(repeat==0)
    group = np.cumsum(1-repeat)-1
    count = np.diff(np.r_[first,len(group)])
    for s in ["user","questions","responses","timestamps"]:
        check(equal(a[s],a[s][first][group]),"inconsistent sibling attributes")
    # A second source verifies the original learner and occurrence convention.
    for i,r in enumerate(records(questions)):
        u = users[r["uid"]]
        check(u==i and u not in seen,"learner key disagreement")
        seen.add(u)
        x = blocks[u]
        keep = x["is_repeat"]==0
        for s in ["questions","responses","timestamps"]:
            check(equal(x[s][keep],ints(r[s])),"question source disagreement: "+s)
    check(len(seen)==len(users),"learner coverage")
    a.update(group=group,first=first,count=count,users=users,rest=first[group]+count[group]-1-a["cidxs"])
    return a

def segments(src,blocks,shortened=None):
    # Bind each explicit (row, slot) to the source via cidxs, then check content.
    by_index = {}
    expected = []
    for row in records(blocks):
        c = ints(row["cidxs"])
        ids = c[c>=0]
        u = src["users"][row["uid"]]
        check(len(c)==200 and len(ids)>=3 and equal(ids,c[:len(ids)]) and (np.diff(ids)==1).all()
              and (src["user"][ids]==u).all() and src["offset"][ids[0]]%200==0,"chunk key")
        key = (u,row["cidxs"])
        check(key not in by_index,"duplicate chunk")
        by_index[key] = ids
        for s in COLUMNS+(["usetimes"] if "usetimes" in src else []):
            v = ints(row[s])
            check(len(v)==200 and equal(v[:len(ids)],src[s][ids]) and (v[len(ids):]==-1).all(),"chunk content")
        check(equal(ints(row["selectmasks"]),np.where(c>=0,1,-1)), "chunk mask")
        expected.append(ids)
    z = np.concatenate(expected)
    n = np.bincount(src["user"])
    remain = n[src["user"]] - src["offset"]//200*200
    check(equal(np.sort(z),src["cidxs"][remain>=3]),"chunk completeness")
    if shortened is not None:
        expected = []
        for r in records(shortened):
            # The legacy converter left the *whole chunk's* index column intact.
            original = by_index.pop((src["users"][r["uid"]],r["cidxs"]))
            kept = original[src["is_repeat"][original]==0]
            for s in COLUMNS+(["usetimes"] if "usetimes" in src else []):
                v = ints(r[s])
                check(len(v)==200 and equal(v[:len(kept)],src[s][kept]) and (v[len(kept):]==-1).all(),
                      "compacted chunk content")
            check(equal(ints(r["selectmasks"]),np.where(np.arange(200)<len(kept),1,-1)),"compacted mask")
            expected.append(kept)
        check(not by_index,"missing compacted chunk")
    index = np.full((len(expected),200),-1,dtype=np.int64)
    for row,v in enumerate(expected):
        index[row,1:len(v)] = v[1:]
    return index

def question_slots(src,path):
    # For every selected target, its prefix must end immediately before the
    # original attempt. Compare all model inputs and occurrence keys.
    group = src["group"]
    first = src["first"]
    count = src["count"]
    rest = src["rest"]
    users = src["users"]
    seen = np.zeros(len(group),dtype=bool)
    history = np.full(len(first),-1,dtype=np.int64)
    ordered = {}
    fields = COLUMNS+["orirow","qidxs","rest"]+(["usetimes"] if "usetimes" in src else [])
    raw = {s:src[{"orirow":"user","qidxs":"group"}.get(s,s)].astype(str).tolist() for s in fields}
    for row in records(path):
        u = users[row["uid"]]
        sm = row["selectmasks"].split(",")
        check(len(sm)==200 and set(sm)<={"1","-1"},"question mask")
        values = {s:row[s].split(",") for s in fields}
        check(all(len(v)==200 for v in values.values()),"question dimensions")
        within_row = set()
        for j,flag in enumerate(sm):
            if j==0 or flag!="1":
                continue
            q = int(values["qidxs"][j])
            check(q not in within_row, "siblings share a target sequence")
            within_row.add(q)
            r = int(values["rest"][j])
            check(0<=q<len(count) and 0<=r<count[q],"question ordinal")
            start = int(first[q])
            c = start+int(count[q])-1-r
            check(not seen[c] and src["user"][c]==u and src["offset"][start]%200==j,
                  "duplicate or wrong chunk offset")
            for s,v in values.items():
                check(v[j]==raw[s][c] and v[:j]==raw[s][start-j:start],"target or prefix mismatch: "+s)
            check(history[q] in (-1,j),"sibling histories differ")
            history[q] = j
            seen[c] = True
            ordered.setdefault(q,[]).append(c)
    return ordered,history

def array_scores(path,source_map,index):
    a = np.load(path,allow_pickle=False)
    check(a.shape==(5,int((index>=0).sum())) and np.isfinite(a).all(),"array shape")
    row,t = a[:2].astype(np.int64)
    check(equal(row,a[0]) and equal(t,a[1]) and row.min()>=0 and row.max()<len(index)
          and t.min()>=1 and t.max()<index.shape[1],"slot key bounds")
    c = index[row,t]
    check(np.min(c)>=0 and len(np.unique(c))==len(c),"duplicate or masked source slot")
    check(equal(source_map["responses"][c],a[3]) and equal(source_map["is_repeat"][c],a[4]),
          "slot truth or repeat flag")
    check(((0<=a[2]) & (a[2]<=1)).all(),"KC probability")
    result = np.full(len(source_map["group"]),np.nan)
    result[c] = a[2]
    return result

def bind_components(expected,exported,predictions):
    # The upstream grouping loop appends eligible physical sequences in
    # reverse order. Each occurrence has at most one target per sequence.
    check(exported==expected[::-1] and len(exported)==len(predictions),
          "export concept identity")
    return predictions[::-1]

def question_scores(path,src,order):
    n = len(src["first"])
    out = np.full((3,n),np.nan)
    comp = np.full(len(src["group"]),-1,dtype=np.int64)
    first, count = src["first"],src["count"]
    seen = np.zeros(n,dtype=bool)
    mismatch = reordered = duplicated = 0
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            q = int(r["qidx"])
            check(q in order and not seen[q],"question export key")
            seen[q] = True
            idx = order[q]
            c = idx[0]
            check(int(r["orirow"])==src["user"][c] and
                  all(int(x)==src["questions"][c] for x in r["questions"].split(",")) and
                  int(r["late_trues"])==src["responses"][c],"question export identity")
            expected = [src["concepts"][x] for x in idx]
            got = list(map(int,r["concepts"].split(",")))
            ps = bind_components(expected,got,list(map(float,r["concept_preds"].split(","))))
            reordered += int(expected!=got)
            duplicated += int(len(set(expected))!=len(expected))
            check(len(ps)==len(idx) and len(r["questions"].split(","))==len(idx)
                  and all(0<=p<=1 and abs(p*10000-round(p*10000))<1e-7 for p in ps),
                  "export multiplicity or precision")
            units = [round(p*10000) for p in ps]
            comp[idx] = units
            vals = [float(r[s]) for s in ["late_mean","late_vote","late_all"]]
            check(not r.get("early_trues") and not r.get("early_preds") and all(0<=v<=1 for v in vals),
                  "other exported fields")
            out[:,q] = vals
            check(abs(sum(units)/(10000*len(idx))-vals[0])<=.000100000001,"fusion precision")
            mismatch += int(sum(units)!=round(10000*vals[0])*len(idx))
    ok = np.zeros(n,bool)
    for q,idx in order.items():
        if seen[q] and len(idx)==count[q]:
            check(idx==list(range(first[q],first[q]+count[q])),"incomplete target order")
            ok[q]=True
    return comp,out,ok,mismatch,reordered,duplicated

def scalar(y,z):
    return auc(y,z,np.ones(len(y)))

def ingest(name,spec,work):
    check(name in DATA,"unknown study population")
    inputs = spec["inputs"]
    src = samples(source(inputs["expanded"]),source(inputs["questions"]))
    full = source(inputs["chunks"])
    k = segments(src,full)
    d = segments(src,full,source(inputs["shortened"])) if name=="ednet" else None
    qorder,hist = question_slots(src,source(inputs["targets"]))
    fst,ct,g = src["first"],src["count"],src["group"]
    y = src["responses"]
    u = src["user"][fst]
    t = y[fst]
    common = np.ones(len(fst),bool)
    short = np.ones(len(fst),bool)
    audits = []
    rows = []
    def support(mask):
        return np.add.reduceat(mask.astype(np.int64),fst)
    def report(label,counts):
        return {label+"_full":int((counts==ct).sum()),label+"_none":int((counts==0).sum()),
                label+"_partial":int(((counts>0)&(counts<ct)).sum()),label+"_slots":int(counts.sum())}
    nc = np.zeros(len(ct),np.int64)
    for q,x in qorder.items():
        nc[q]=len(x)
    ks = support(np.isin(src["cidxs"],k[k>=0]))
    check(len(spec["fits"])==20,"incomplete design")
    for m in MODELS:
        for fold in range(5):
            key = m+"."+str(fold)
            fit = spec["fits"][key]
            cfg = json.loads(source(fit["config"]).read_bytes())["params"]
            check((cfg["model_name"],cfg["dataset_name"],int(cfg["fold"]),int(cfg["seed"]))==
                  (m,name,fold,SEEDS[m]),"fit identity")
            ref = fit["native"]
            p = array_scores(source(fit["scores"]),src,k)
            comp,out,ok,mismatch,reordered,duplicated = question_scores(source(fit["fusion"]),src,qorder)
            have = np.isfinite(p)
            first = have & (src["is_repeat"]==0)
            repeat = have & ~first
            mask = np.isfinite(out[0])
            qct = support(comp>=0)
            kc = support(have)
            check(equal(kc,ks) and equal(qct==ct,ok),"target shape")
            check((hist[ok]==src["offset"][fst[ok]]%200).all(),"first prefix agreement")
            common &= (kc==ct) & ok
            values = dict(kc_rescore=scalar(y[have],p[have]),kc_no_sibling=scalar(y[first],p[first]),
                          sibling_only=scalar(y[repeat],p[repeat]),sibling_share=repeat.sum()/have.sum(),
                          question_level=scalar(t[mask],out[0,mask]))
            dp = np.full(len(t),np.nan)
            if d is not None:
                dp = array_scores(source(fit["compact"]),src,d)[fst]
                short &= np.isfinite(dp)
                has = np.isfinite(dp)
                values["kc_dedup_input"] = scalar(t[has],dp[has])
            for field,v in values.items():
                check(abs(v-ref[field])<=1e-10,"native score disagreement: "+field)
            check(abs(values["kc_rescore"]-ref["kc_all"])<=2e-4, "baseline score")
            audits.append(dict(dataset=name,model=m,fold=fold,seed=SEEDS[m],
                               native_K=ref["kc_all"],**values))
            rows.append(dict(dataset=name,model=m,fold=fold,seed=SEEDS[m],
                             **report("expanded",kc),**report("question",qct),
                             exported_attempts=int(mask.sum()),export_difference=mismatch,
                             reversed_nonpalindromes=reordered,repeated_KC=duplicated,early_available=0,
                             compact_attempts=int(np.isfinite(dp).sum()) if d is not None else "",
                             complete_both=int(((kc==ct)&ok).sum())))
            np.savez(work/(key+".npz"),p=p,comp=comp,out=out,dp=dp)
    check(common.any(),"empty common set")
    sources = dict(u=u,t=t,count=ct,first=fst,group=g,common=common,
                   short=short if d is not None else np.zeros(len(t),bool),
                   k_count=ks,q_count=nc,history=hist,offset=src["offset"][fst])
    np.savez(work/"events.npz",**sources)
    return rows,audits
