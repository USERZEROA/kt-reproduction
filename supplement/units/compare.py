"""Post hoc contrasts. All fits are kept on the same set within a panel."""
from itertools import combinations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from align import DATA, MODELS, SEEDS, digest
from inference import weights, envelope, estimate, scan, check

def save(path,rows):
    check(rows and not path.exists(),"missing rows or output exists")
    with path.open("x",encoding="utf-8",newline="") as f:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def unpack(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def sets(ev,ds):
    e = ev["common"]
    yield "matched",e,2027+DATA.index(ds)
    if ds=="ednet":
        yield "history",e & ev["short"],2029

def describe(ds,ev):
    k,t,u,common = (ev[x] for x in ("count","t","u","common"))
    x,z = ev["k_count"],ev["q_count"]
    rows,peers = [],[]
    def add(key,m):
        rows.append(dict(dataset=ds,population=key,attempts=int(m.sum()),excluded=int((~m).sum()),
                         learners=len(np.unique(u[m])),positive=int(t[m].sum()),negative=int((1-t[m]).sum()),
                         source_KCs=int(k[m].sum()),siblings=int((k[m]-1).sum()),
                         expanded_scored=int(x[m].sum()),question_scored=int(z[m].sum()),
                         multi=int((k[m]>1).sum()),compact_scored=int((m&ev["short"]).sum()) if ds=="ednet" else ""))
    add("source",np.ones(len(t),bool))
    for label,counts in [("expanded",x),("question",z)]:
        for state,mask in [("none",counts==0),("partial",(counts>0)&(counts<k)),("complete",counts==k)]:
            add(label+"_"+state,mask)
    add("both_complete",(x==k)&(z==k))
    add("only_expanded_complete",(x==k)&(z<k))
    add("only_question_complete",(x<k)&(z==k))
    add("neither_complete",(x<k)&(z<k))
    add("complete_missing_export",(x==k)&(z==k)&~common)
    add("excluded_first_attempt",~common & (ev["offset"]==0))
    add("excluded_later_chunk_start",~common & (ev["offset"]>0)&(ev["offset"]%200==0))
    add("excluded_other",~common & (ev["offset"]%200!=0))
    if ds=="ednet":
        add("compact",ev["short"])
        add("compact_outside_matched",ev["short"]&~common)
        add("matched_not_compact",common&~ev["short"])
    for s,m,_ in sets(ev,ds):
        add(s,m)
        check(((ev["history"][m]==ev["offset"][m]%200)&(ev["history"][m]>=1)).all(),"prefix")
        for n in np.unique(k):
            target = k==n
            b = m&target
            peers.append(dict(dataset=ds,panel=s,peers=int(n-1),source=int(target.sum()),
                              retained=int(b.sum()),excluded=int((~m&target).sum()),KCs=int(n*b.sum()),
                              with_prior_sibling=int((n-1)*b.sum()),learners=len(np.unique(u[b])),
                              positives=int(t[b].sum()),negatives=int((1-t[b]).sum())))
    return rows,peers

def score_vectors(ev,fit,mask,panel):
    fst,ct,g = ev["first"],ev["count"],ev["group"]
    take = mask[g]
    k = ct[mask]
    start = np.cumsum(k)-k
    every = np.ones(len(k))
    eps = .000050000001
    # key, attempt or slot scores, weight, bound on export noise, full target mass
    if panel=="matched":
        for label,p,unit,err in [("expanded",fit["p"][take],1.,0.),
                                 ("question",fit["comp"][take],10000.,eps)]:
            v = p/unit
            check(np.isfinite(v).all() and (v>=0).all(),"incomplete target")
            count = ct[g[take]]
            avg = np.add.reduceat(p,start)/(unit*k)
            yield label+"_rows",v,np.ones(len(v)),err,"row"
            yield label+"_equal",v,1./count,err,"attempt_slots"
            yield label+"_first",v[start],every,err,"attempt"
            yield label+"_first_k",v[start],k,err,"multiplicity"
            yield label+"_mean",avg,every,err,"attempt"
            yield label+"_mean_k",avg,k,err,"multiplicity"
            later = np.ones(len(v),bool)
            later[start]=False
            yield label+"_siblings",v[later],np.ones(later.sum()),err,"siblings"
        for i,label in enumerate(["late_mean","late_vote","late_all"]):
            yield label,fit["out"][i,mask],every,eps if i==0 else 0.,"attempt"
    else:
        yield "expanded_first",fit["p"][fst[mask]],every,0.,"attempt"
        yield "question_first",fit["comp"][fst[mask]]/10000.,every,eps,"attempt"
        yield "compact_first",fit["dp"][mask],every,0.,"attempt"

def score_fit(args):
    work,ev,ds,panels,m,f,lib = args
    fit = unpack(work/(m+"."+str(f)+".npz"))
    result = {}
    for panel,mask,draws,who in panels:
        y = ev["t"][mask]
        k = ev["count"][mask]
        for label,z,w,err,kind in score_vectors(ev,fit,mask,panel):
            if kind in ("row","attempt_slots","siblings"):
                mult = k-(kind=="siblings")
                user = np.repeat(who,mult)
                truth = np.repeat(y,mult)
            else:
                user,truth = who,y
            if kind in ("row","multiplicity","siblings"):
                full = ev["count"]-(kind=="siblings")
            else:
                full = np.ones(len(ev["count"]))
            tp = full[ev["t"]==1].sum()
            tn = full[ev["t"]==0].sum()
            v = scan(truth,z,w,user,draws,lib)
            bounds = envelope(truth,z,w,err,tp,tn)
            check(bounds[0]-1e-10<=v[0]<=bounds[1]+1e-10,"retained envelope")
            result[(panel,label)] = v,bounds
    return m,f,result

def summarize(ds,work,native,lib,jobs):
    ev = unpack(work/"events.npz")
    support,peers = describe(ds,ev)
    panels = []
    for name,mask,seed in sets(ev,ds):
        learners,who = np.unique(ev["u"][mask],return_inverse=True)
        draws = weights(len(learners),seed)
        panels.append((name,mask,draws,who))
    fits = {}
    args = [(work,ev,ds,panels,m,f,lib) for m in MODELS for f in range(5)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for m,f,r in pool.map(score_fit,args):
            fits[m,f]=r
    points,folds,pairs,changes,limits,bridge = [],[],[],[],[],[]
    G = {}
    diffs = {}
    for panel,label in fits[MODELS[0],0]:
        group = dict(dataset=ds,panel=panel,score=label)
        bounds = {}
        for m in MODELS:
            blocks = [fits[m,f][panel,label] for f in range(5)]
            g = G[panel,label,m] = np.mean([v for v,b in blocks],axis=0)
            bounds[m] = np.mean([b for v,b in blocks],axis=0)
            for f,(v,b) in enumerate(blocks):
                folds.append(dict(**group,model=m,seed=SEEDS[m],fold=f,points=100*v[0]))
            points.append(dict(**group,model=m,seed=SEEDS[m],**estimate(g)))
        for a,b in combinations(MODELS,2):
            arm = dict(**group,left=a,right=b,left_seed=SEEDS[a],right_seed=SEEDS[b])
            gap = G[panel,label,a]-G[panel,label,b]
            pairs.append(dict(**arm,**estimate(gap)))
            if (a,b)==("akt","sparsekt"):
                diffs[panel,label]=gap
            u,v = bounds[a],bounds[b]
            limits.append(dict(**arm,matched_low=100*(u[0]-v[1]),matched_high=100*(u[1]-v[0]),
                               pair_mass=u[4],full_low=100*(u[2]-v[3]),full_high=100*(u[3]-v[2])))
    for panel,mask,_,_ in panels:
        if panel=="history":
            arcs = [("expanded_first","compact_first"),("question_first","compact_first"),
                    ("expanded_first","question_first")]
        else:
            arcs = [(r+"_"+a,r+"_"+b) for r in ("expanded","question") for a,b in [
                ("rows","equal"),("equal","mean"),("equal","first"),("rows","first"),
                ("first_k","first"),("mean_k","mean"),("first","mean"),("rows","mean")]]
            arcs += [("expanded_first","question_first"),("expanded_rows","question_rows"),
                     ("expanded_equal","question_equal"),("expanded_mean","question_mean"),
                     ("question_mean","late_mean"),("question_rows","late_mean"),
                     ("expanded_rows","late_mean"),("question_first","late_mean")]
        for before,after in arcs:
            for m in MODELS+["akt_minus_sparsekt"]:
                if m in MODELS:
                    delta = G[panel,after,m]-G[panel,before,m]
                else:
                    delta = diffs[panel,after]-diffs[panel,before]
                changes.append(dict(dataset=ds,panel=panel,arm=m,before=before,after=after,**estimate(delta)))
    # Additive accounting on native and common domains, in the stated order.
    for m in MODELS+["akt_minus_sparsekt"]:
        def old(key):
            if m in MODELS:
                return np.mean([float(x[key]) for x in native if x["dataset"]==ds and x["model"]==m])
            return np.mean([float(x[key]) for x in native if x["dataset"]==ds and x["model"]=="akt"])-np.mean(
                [float(x[key]) for x in native if x["dataset"]==ds and x["model"]=="sparsekt"])
        def point(panel,key):
            return (G[panel,key,m] if m in MODELS else diffs[panel,key])[0]
        paths = [("unit",[("native_all",old("native_K")),("rescored_all",old("kc_rescore"))]+
                  [(s,point("matched",s)) for s in ["expanded_rows","expanded_equal","expanded_first",
                     "question_first","question_rows","question_equal","question_mean","late_mean"]]+
                  [("native_question",old("question_level"))]),
                 ("first",[("native_first",old("kc_no_sibling")),("expanded_first",point("matched","expanded_first")),
                     ("question_first",point("matched","question_first")),("late_mean",point("matched","late_mean")),
                     ("native_question",old("question_level"))])]
        if ds=="ednet":
            paths.append(("history",[("native_first",old("kc_no_sibling")),("expanded_first",point("history","expanded_first")),
                                     ("compact_first",point("history","compact_first")),("native_compact",old("kc_dedup_input"))]))
        for name,steps in paths:
            total = 0.
            for i,((a,x),(b,y)) in enumerate(zip(steps,steps[1:])):
                total += 100*(y-x)
                bridge.append(dict(dataset=ds,path=name,arm=m,step=i+1,before=a,after=b,
                                   before_points=100*x,after_points=100*y,change=100*(y-x)))
            check(abs(total-100*(steps[-1][1]-steps[0][1]))<=1e-8,"decomposition")
    return dict(support=support,peers=peers,estimates=points,folds=folds,contrasts=pairs,changes=changes,
                bounds=limits,decomposition=bridge)
