"""Offline checks on synthetic inputs and the supplied aggregate tables."""
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import csv
import hashlib
import tempfile
from itertools import combinations
import numpy as np
from inference import check, weights, scan, envelope, estimate
from align import array_scores, samples, bind_components, question_slots, segments, DATA, MODELS, SEEDS
from compare import score_vectors, read

def must_fail(fn):
    try:
        fn()
    except (ValueError,KeyError):
        return
    raise AssertionError("negative control was accepted")

def brute(y,z,w):
    wins = total = 0.
    for i in np.where(y==1)[0]:
        for j in np.where(y==0)[0]:
            mass = w[i]*w[j]
            wins += mass*(float(z[i]>z[j])+.5*float(z[i]==z[j]))
            total += mass
    return wins/total if total else np.nan

def synthetic(lib=None):
    # Same question, same answer, two distinct adjacent attempts.
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        full,plain = folder/"slots.csv",folder/"single.csv"
        full.write_text('fold,uid,questions,concepts,responses,is_repeat,timestamps,cidxs\n'
                        '-1,5,"8,8,8,8,6","2,3,2,3,9","1,1,1,1,0","0,1,0,1,0","0,0,0,0,1","0,1,2,3,4"\n')
        plain.write_text('fold,uid,questions,responses,timestamps\n-1,5,"8,8,6","1,1,0","0,0,1"\n')
        src = samples(full,plain)
        check(src["group"].tolist()==[0,0,1,1,2],"occurrence identity")
        def block(path,ids,compact=False):
            def field(v):return ",".join(map(str,list(v)+[-1]*(200-len(v))))
            rec = {"fold":-1,"uid":5,"selectmasks":field([1]*len(ids)),"cidxs":field(range(5))}
            for k in ("questions","concepts","responses","is_repeat","timestamps"):
                rec[k] = field(src[k][ids])
            with path.open("w",newline="") as f:
                wr=csv.DictWriter(f,fieldnames=rec)
                wr.writeheader()
                wr.writerow(rec)
        original,short = folder/"chunks.csv",folder/"compressed.csv"
        block(original,list(range(5)))
        block(short,[0,2,4])
        index=segments(src,original,short)
        check(index[0,1:3].tolist()==[2,4],"stale index used as slot")
        saved=folder/"mock.npy"
        data=np.array([[0,0],[2,1],[.1,.8],[0,1],[0,0]],float)
        np.save(saved,data)
        pred=array_scores(saved,src,index)
        check(pred[4]==.1 and pred[2]==.8,"keyed reorder")
        for a,b,v in [(1,0,1),(3,0,1),(4,0,1),(2,0,1.1)]:
            bad=data.copy()
            bad[a,b]=v
            np.save(saved,bad)
            must_fail(lambda:array_scores(saved,src,index))
        block(short,[0,3,4])
        must_fail(lambda:segments(src,original,short))
    k=np.array([1,2,3,1])
    event=dict(count=k,first=np.array([0,1,3,6]),group=np.repeat(np.arange(4),k))
    check(bind_components([2,3],[3,2],[.7,.2])==[.2,.7],"component order")
    must_fail(lambda:bind_components([2,3],[2,3],[.7,.2]))
    z=np.array([.4,.7,.8,.6,.4,.05,.3])
    fit=dict(p=z,comp=np.rint(z*10000).astype(int),out=np.tile([.4,.75,.35,.3],(3,1)))
    users=np.array([0,0,1,2])
    truth=np.array([0,1,0,1])
    draws=weights(3,2027,71)
    check(np.all(draws.sum(axis=0)==3) and np.all(draws[:,0]==1),"learner mass")
    seen={}
    for label,s,w,eps,kind in score_vectors(event,fit,np.ones(4,bool),"matched"):
        mult=k if kind in ("row","attempt_slots") else k-1 if kind=="siblings" else np.ones(4,int)
        y,u=np.repeat(truth,mult),np.repeat(users,mult)
        if kind=="attempt_slots":
            check(np.allclose(np.bincount(np.repeat(np.arange(4),k),w),1),"equal mass")
        actual=scan(y,s,w,u,draws,lib)
        expect=np.array([brute(y,s,w*r[u]) for r in draws.T])
        check(np.allclose(actual,expect,atol=1e-12,rtol=0,equal_nan=True),"pair count")
        seen[label]=actual
    check(not np.isclose(seen["question_rows"][0],seen["question_equal"][0]),"unequal target counts")
    check(np.allclose(seen["expanded_mean"],seen["late_mean"],equal_nan=True),"mean")
    r=estimate(seen["expanded_rows"]-seen["expanded_equal"])
    check(0<r["invalid"]<71 and r["below"]+r["above"]+r["equal"]==r["valid"],"invalid draws")
    b=envelope(np.array([1,0]),np.array([.5,.5]),np.ones(2),.00005,2,2)
    check(np.allclose(b,[0,1,0,1,.25]),"bounds")

def aggregates():
    def table(name):
        return read(BASE/(name+".csv"))
    def keyed(row):
        return row["dataset"],row["panel"],row["score"]
    def fit(row):
        return row["dataset"],row["model"],int(row["fold"])
    def close(x,y):
        check(abs(float(x)-float(y))<=1e-8,"aggregate arithmetic")
    def indexed(rows,key):
        out={key(r):r for r in rows}
        check(len(out)==len(rows),"duplicate aggregate key")
        return out
    natural=indexed(table("native"),fit)
    alignment=indexed(table("alignment"),fit)
    expected={(d,m,f) for d in DATA for m in MODELS for f in range(5)}
    check(set(natural)==set(alignment)==expected,"incomplete fit roster")
    support=indexed(table("support"),lambda r:(r["dataset"],r["population"]))
    for d,m,f in expected:
        nat=natural[d,m,f]
        a=alignment[d,m,f]
        check(int(nat["seed"])==SEEDS[m]==int(a["seed"]),"seed")
        check(abs(float(nat["kc_rescore"])-float(nat["native_K"]))<=.0002,"native rescore")
        for prefix in ("expanded","question"):
            close(sum(int(a[prefix+"_"+x]) for x in ("none","partial","full")),support[d,"source"]["attempts"])
    for d in DATA:
        total=int(support[d,"source"]["attempts"])
        for part in [["both_complete","only_question_complete","only_expanded_complete","neither_complete"],
                     ["matched","excluded_first_attempt","excluded_later_chunk_start","excluded_other"]]:
            close(sum(int(support[d,p]["attempts"]) for p in part),total)
    design=table("design")
    check(len(design)==3,"panels")
    for x in design:
        d,p=x["dataset"],x["panel"]
        items=[r for r in table("peers") if (r["dataset"],r["panel"])==(d,p)]
        close(sum(int(r["source"]) for r in items),support[d,"source"]["attempts"])
        for name,col in [("retained","attempts"),("KCs","source_KCs"),("with_prior_sibling","siblings"),
                         ("positives","positive"),("negatives","negative")]:
            close(sum(int(r[name]) for r in items),support[d,p][col])
        check(int(x["draws"])==2000 and float(x["level_percent"])==95,"interval design")
    for name in ["estimates","contrasts","changes"]:
        for r in table(name):
            valid=int(r["valid"])
            check(valid+int(r["invalid"])==2000 and
                  sum(int(r[k]) for k in ("below","equal","above"))==valid and
                  float(r["lo"])<=float(r["hi"]),"draw accounting")
    f=indexed(table("folds"),lambda r:keyed(r)+(r["model"],int(r["fold"])))
    av=indexed(table("estimates"),lambda r:keyed(r)+(r["model"],))
    check(len(av)==(17*2+3)*4 and len(f)==5*len(av),"definition census")
    for key,r in av.items():
        close(sum(float(f[key+(i,)]["points"]) for i in range(5))/5,r["points"])
    gaps=indexed(table("contrasts"),lambda r:keyed(r)+(r["left"],r["right"]))
    limits=indexed(table("bounds"),lambda r:keyed(r)+(r["left"],r["right"]))
    check(len(gaps)==(17*2+3)*6 and gaps.keys()==limits.keys(),"contrast census")
    for key,r in gaps.items():
        a,b=key[-2:]
        close(float(av[keyed(r)+(a,)]["points"])-float(av[keyed(r)+(b,)]["points"]),r["points"])
        bound=limits[key]
        lo,hi=float(bound["matched_low"]),float(bound["matched_high"])
        check(lo-1e-8<=float(r["points"])<=hi+1e-8 and float(bound["full_low"])<=lo+1e-8
              and float(bound["full_high"])>=hi-1e-8,"score envelope")
    for r in table("changes"):
        def get(which):
            key=r["dataset"],r["panel"],r[which]
            if r["arm"] in MODELS:
                return float(av[key+(r["arm"],)]["points"])
            return float(gaps[key+("akt","sparsekt")]["points"])
        close(get("after")-get("before"),r["points"])
    last={}
    for r in table("decomposition"):
        key=r["dataset"],r["path"],r["arm"]
        close(float(r["after_points"])-float(r["before_points"]),r["change"])
        if key in last:
            close(last[key],r["before_points"])
        last[key]=r["after_points"]

def sums():
    listed={}
    for line in (BASE/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h,n=line.split("  ")
        check(n not in listed and Path(n).name==n,"duplicate or unsafe file name")
        listed[n]=h
    actual={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in BASE.iterdir()
            if f.is_file() and f.name!="SHA256SUMS" and not f.is_symlink()}
    check(listed==actual,"file digest mismatch")
    check(not any(f.is_symlink() for f in BASE.iterdir()),"unexpected link")

if __name__=="__main__":
    sums()
    synthetic()
    aggregates()
    print("PASS: digests, aggregate identities, synthetic alignment, weighting, resampling and bounds")
