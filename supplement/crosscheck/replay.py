"""Post hoc checks on archived aggregates. Python standard library only."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, variance
import argparse, csv, hashlib, io, json, math, re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
def require(ok, why):
    if not ok:
        raise ValueError(why)
def equal(a, b):
    require(math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10), (a, b))
def digest(b):
    return hashlib.sha256(b).hexdigest()
def table(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf-8")

def case(k, same, available, m, mp):
    if not k or not available:
        return 4
    if not same:
        return 1
    if m is None or mp is None:
        return 3
    return 2 if abs(m) <= 2*abs(mp-m) else 3

def rebuild():
    manifest = (HERE / "inputs.sha256").read_bytes()
    require(digest(manifest) == "0a569340cc5a47e16f9ee861e9d1b7540934dd896e8034fc3e16d119c8557cd7", "input list")
    data = {}
    for line in manifest.decode().splitlines():
        h, name = line.split("  ", 1)
        raw = (ROOT / name).read_bytes()
        require(digest(raw) == h and name not in data, name)
        data[name] = raw.decode("utf-8-sig")
    def records(n):
        return list(csv.DictReader(io.StringIO(data[n])))
    def doc(n):
        return json.loads(data[n])
    def frozen(n):
        return doc("frozen_outputs/"+n+"/result.json")["tables"]
    def derived(n):
        return records("supplement/posthoc/derived/"+n+".csv")
    out = {}
    for model in ("pyKT", "FINER"):
        e = doc("FROZEN.json")["source_trees"][model]
        require(digest((ROOT/e["file_list"]).read_bytes()) == e["tree_sha256"], model)
    ab = doc("frozen_outputs/p2_abstract_counts/abstract_counts.json")
    mapped = doc("frozen_outputs/p2_abstract_counts/rows.json")
    r = [v for v in mapped["rows"] if v["kind"] == "registered"]
    labels = Counter(x["label"] for x in r)
    require(labels == {k: v["k"] for k,v in ab["tier1"]["labels"].items()}, "labels")
    require(len(r) == len({x["id"] for x in r}) == ab["tier1"]["n"] == 24, "registration")
    require(mapped["inputs"]["comparability"] is None and all(x["dagger"] for x in r), "default")
    metadata = records("supplement/comparability_posthoc.csv")
    require(len(metadata)==24 and all(x["verified_original_protocol"]=="unresolved" for x in metadata), "protocol")
    def norm(s):
        return s.lower().replace("assist","as").replace("nips_task34","nips34")
    index = {norm(x["cell"]):x for x in metadata}
    ledger=[]
    for x in r:
        m = index[norm(x["id"])]
        ledger.append(dict(id=x["id"], target=m["target_id"], type=m["target_type"], label=x["label"],
            band=x["band"], gain_auc=x["d"], ci_auc=x["ci"], historical_dagger=x["dagger"],
            original_protocol=m["verified_original_protocol"], residual=m["residual"]))
    out["ledger.csv"]=table(ledger)
    absolutes = [x for x in derived("absolute") if x["registered_absolute"]=="1"]
    require(len(absolutes)==8, "absolute")
    keys=[("g1r","assist2009"),("g1r","assist2015"),("g1p","assist2009"),("g1p","assist2015"),
          ("V4","assist2009"),("registered","assist2009"),("registered","nips_task34"),("registered","ednet")]
    targets=[]
    for code,(cell,ds) in zip(("V1","V2","P1","P2","V4","V5","V6","V7"),keys):
        x,=[u for u in absolutes if (u["cell"],u["dataset"])==(cell,ds)]
        y,=[u for u in r if u["id"]==code]
        v,s,ref = [float(x[k]) for k in ("mean","sd","reference")]
        d=v-ref
        equal(d,x["local_minus_source"])
        equal(v-2*s,x["lower"])
        equal(v+2*s,x["upper"])
        hit=abs(d)<=2*s
        require((y["band"]=="in")==hit==bool(int(x["in_band"])),code)
        targets.append(dict(id=code, target=index[norm(code)]["target_id"], model=x["model"], dataset=ds, setting=cell,
            unit_metric=x["metric"], reference=ref, local=v, seed_sd=s, lower=v-2*s, upper=v+2*s, half_width=2*s,
            full_width=4*s, local_minus_published=d, absolute_gap=abs(d), band_margin=2*s-abs(d), band=y["band"], label=y["label"],
            tolerance_01=int(abs(d)<=.1),tolerance_05=int(abs(d)<=.5),tolerance_10=int(abs(d)<=1),
            tuning=index[norm(code)]["tuning_and_selection"], unresolved=index[norm(code)]["residual"]))
    require(len({t["target"] for t in targets})==6,"six targets")
    out["targets.csv"]=table(targets)
    band=Counter(t["band"] for t in targets)
    macro={x["macro"]:int(x["value"]) for x in records("results/abstract_counts/macros.csv")}
    require(macro==dict(TierOneN=len(r),TierOneIn=band["in"],TierOneOut=band["out"],
        TierOneComparable=ab["tier1"]["comparable"],TierTwoM=ab["tier2"]["m"],
        TierTwoPos=ab["tier2"]["definite_positive"],TierTwoNeg=ab["tier2"]["definite_negative"]), "count map")
    for k,v in macro.items():
        require(data["results/abstract_counts/abstract_counts.tex"].count("\\newcommand{\\"+k+"}{"+str(v)+"}")==1,k)
    counts={**macro,"same":labels["gain_dir"],"opposite":labels["gain_opp"],
            "direction_n":labels["gain_dir"]+labels["gain_opp"],"targets":len({x["target"] for x in targets}),
            **{k:sum(x[k] for x in targets) for k in ("tolerance_01","tolerance_05","tolerance_10")}}
    out["counts.csv"]=table([counts])
    groups=defaultdict(list)
    for x in derived("single_seed"):
        equal(mean(float(x[f"fold{i}"]) for i in range(5)),x["points"])
        groups[x["group"],x["dataset"],x["arm"]].append(x)
    omitted=derived("leave_seed")
    require(len(groups)==13 and len(omitted)==78,"seed grids")
    seedout=[]
    for (g,ds,arm),rows in groups.items():
        require(len(rows)==len({(x["seed_a"],x["seed_b"]) for x in rows})==9,"complete grid")
        obs=[float(x["points"]) for x in rows]
        if g=="ac6":
            row,=[x for x in records("results/keenkt/keenkt_minus_akt.csv") if x["dataset"]==ds and x["keenkt_version"]==arm.replace("causal_zp","causal")]
            equal(mean(obs),100*float(row["gain"]))
        else:
            row,=[x for x in records("results/denoisekt/gains.csv") if x["dataset"]==ds and x["baseline"]==arm]
            equal(mean(obs),100*float(row["gain_plain"]))
        for field,omit in zip(("seed_a","seed_b"),("keenkt_seed","akt_seed") if g=="ac6" else ("seed_a","seed_b")):
            levels=list(dict.fromkeys(x[field] for x in rows))
            require(len(levels)==3,field)
            for level in levels:
                keep=[x for x in rows if x[field]==level]
                others=[x for x in rows if x[field]!=level]
                require(len(keep)==3 and len(others)==6,"partners")
                z,=[x for x in omitted if (x["group"],x["dataset"],x["arm"],x["omit_from"],x["seed"])==(g,ds,arm,omit,level)]
                sub=[float(x["points"]) for x in keep]
                left=mean(float(x["points"]) for x in others)
                equal(left,z["remaining_mean"])
                seedout.append(dict(group=g,dataset=ds,arm=arm,fixed=field,seed=level,all_mean=mean(obs),minimum=min(obs),
                    maximum=max(obs),conditional_mean=mean(sub),positive=sum(v>0 for v in sub),partners=len(sub),omit_mean=left,
                    **{f"fold{i}":mean(float(x[f"fold{i}"]) for x in keep) for i in range(5)}))
    out["seeds.csv"]=table(seedout)
    fitrows=records("supplement/posthoc/finer_runs.csv")
    finer=frozen("p2_stats3/g2")["finer_own"]
    s12=frozen("p2_stats3/g2d")["S12_official_oof"]
    tbl=[]
    by={}
    for version in ("official","fixed","official_oof","fixed_oof"):
        vals={(int(x["fold"]),int(x["seed"])):float(x["main"]) for x in fitrows if x["version"]==version}
        require(len(vals)==15 and len(fitrows)==60,version)
        folds=sorted({k[0] for k in vals})
        require(len(folds)==5 and len({k[1] for k in vals})==3,"balance")
        v=mean(vals.values())
        s=math.sqrt(mean(variance(val for (fi,seed),val in vals.items() if fi==f) for f in folds))
        frozen_v=s12["official_oof"] if version=="official_oof" else finer["versions"][version]["test_auc_finer"]
        equal(v,frozen_v["mean"])
        equal(s,frozen_v["seed_sd"])
        by[version]=vals
        tbl.append(dict(arm=version,n=len(vals),mean_auc=v,seed_sd=s,mean_points=v*100,sd_points=s*100))
    out["bundle.csv"]=table(tbl)
    fdelta=[]
    for p,q in (("official","fixed"),("official_oof","fixed_oof"),("official_oof","official"),("fixed_oof","fixed")):
        require(by[p].keys()==by[q].keys(),"fit pairing")
        dif=[100*(by[p][k]-by[q][k]) for k in by[p]]
        fdelta.append(dict(left=p,right=q,n=len(dif),points=mean(dif),minimum=min(dif),maximum=max(dif)))
    equal(fdelta[1]["points"],100*s12["cost_official_oof_minus_fixed_oof"])
    out["bundle_differences.csv"]=table(fdelta)
    ir={}
    for x in records("results/ir_anchors/absolute.csv"):
        arm=x["arm"].split()[0]
        for kind in ("record","arxiv"):
            if "(" in x["arm"] and "("+kind+")" not in x["arm"]:
                continue
            source="record" if "(" in x["arm"] else kind
            key=x["dataset"],arm,kind
            require(key not in ir,key)
            m,s,ref=[100*float(x[k]) for k in ("mean_auc","seed_sd","published_"+source)]
            equal(m-ref,100*float(x["env_shift_"+source]))
            ir[key]=dict(dataset=x["dataset"],model=arm,edition=kind,reading=x["reading"],local=m,reference=ref,delta=m-ref,
                         half_width=2*s,absolute_gap=abs(m-ref),in_band=int(abs(m-ref)<=2*s))
    require(len(ir)==24,"arm-by-edition count")
    out["ir_scores.csv"]=table(list(ir.values()))
    paired=[]
    r1=next(v for k,v in frozen("p2_stats3ir/ira").items() if k.startswith("gains"))
    re_err=next(v for k,v in frozen("p2_stats3ir/ira_err1").items() if k.startswith("cell"))
    require(r1[0]["boot"] is None and r1[0]["verdict"]=="未完成","first reading")
    for x in [re_err]+r1[1:]:
        ds=x["dataset"]
        sparse=x["family"]=="sparsekt"
        base="sakt" if sparse else "dkt"
        variants=["sparsekt_soft","sparsekt_topk","mean"] if sparse else ["atdkt"]
        for variant in variants:
            z=x["boot" if variant in ("mean","atdkt") else "described_"+variant+"_minus_sakt"]
            for ver in ("record","arxiv"):
                def gain(k):
                    main=variants[:2] if variant=="mean" else [variant]
                    return mean(ir[ds,v,ver][k] for v in main)-ir[ds,base,ver][k]
                pub=gain("reference")
                if variant in ("mean","atdkt"):
                    equal(pub,100*x["published_gain" if ver=="record" else "published_gain_arxiv"])
                paired.append(dict(dataset=ds,model=variant,comparator=base,edition=ver,published=pub,
                    arm_difference=gain("local"),paired=100*z["d"],lower=100*z["ci"][0],upper=100*z["ci"][1],
                    learners=z["n_learners"],positions=x["positions"]["common"],paired_minus_published=100*z["d"]-pub))
    out["ir_pairs.csv"]=table(paired)
    rt=[]
    for row in frozen("p2_stats3rt/keen_akt_rt")["keen_akt_rt"]:
        ds=row["dataset"]
        z,=[x for x in records("results/keenkt/retune_rt.csv") if x["dataset"]==ds]
        equal(z["gain"],row["RT"]["d"])
        for pair,arm in (("RK-RA","RT"),("RK-DA","RT_KD (described)"),("GK-RA","RT_GA (described)")):
            p,q=pair.split("-")
            equal(row[arm]["d"],row["mean_auc"][p]-row["mean_auc"][q])
            rt.append(dict(dataset=ds,pair=pair,keen_setting=" ".join(row["selection"]["keen"]),akt_rate=row["selection"]["akt"][1],
                akt_reused=row["akt_cells_reused_from_registered"],akt_fits=row["n_models"]["RA"],positions=row["positions_common"],
                delta=100*row[arm]["d"],lower=100*row[arm]["ci"][0],upper=100*row[arm]["ci"][1],
                seed_min=100*float(z["seed_combinations_min"]) if arm=="RT" else "",
                seed_max=100*float(z["seed_combinations_max"]) if arm=="RT" else "",
                **{k+"_mean":100*v for k,v in row["mean_auc"].items()},**{k+"_sd":100*v for k,v in row["seed_sd"].items()}))
    out["retune.csv"]=table(rt)
    require([case(*v) for v in ((0,True,True,3,4),(1,False,False,0,0),(1,False,True,0,0),
              (1,True,True,2,3),(1,True,True,3,4),(1,True,True,None,0))]==[4,4,1,2,3,3],"case boundaries")
    checks=[]
    for z in records("results/rerun/labels.csv"):
        k,n=map(int,z["k_of_n"].split("/"))
        m,mp=[float(z[j]) if z[j] else None for j in ("margin_m","margin_m_prime")]
        c=case(k,z["L"]==z["L_prime"],bool(z["L_prime"]),m,mp)
        require(c==int(z["case"]),z["judgement"])
        checks.append(dict(group=z["group"],judgement=z["judgement"],archived_coverage=z["k_of_n"],case=c,
                status_only=int(c==3 and (m is None or mp is None)),margin_points=100*m if m is not None else "",
                shift_points=100*abs(mp-m) if m is not None and mp is not None else ""))
    out["replacements.csv"]=table(checks)
    rows=derived("rerun_coverage")
    counts=[]
    for key in sorted({(x["dataset"],x["comparison"],x["model"]) for x in rows}):
        g=[x for x in rows if (x["dataset"],x["comparison"],x["model"])==key]
        require(len(g)==len({(x["fold"],x["seed"]) for x in g})==15,key)
        counts.append(dict(dataset=key[0],comparison=key[1],model=key[2],n=len(g),replaced=sum(x["kind"]=="replaced" for x in g),
                 retained_seeds=" ".join(sorted({x["seed"] for x in g if x["kind"]!="replaced"}))))
    out["coverage.csv"]=table(counts)
    negative=[]
    for group in ("p2_stats3/g1r","p2_stats_rerun/g1r"):
        for row in frozen(group)["negative_control_causal_A_vs_B"]:
            negative.append(dict(source=group,**row))
    out["negative.csv"]=table(negative)
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,help="write to a new directory after verification")
    a=ap.parse_args()
    results=rebuild()
    dst=HERE/"derived"
    require({p.name for p in dst.iterdir()}==set(results),"output set")
    for name,buf in results.items():
        require((dst/name).read_bytes()==buf,name)
    if a.out is not None:
        a.out.mkdir(exist_ok=False)
        for name,buf in results.items():
            (a.out/name).write_bytes(buf)
    print("Post hoc aggregate checks passed for",len(results),"tables. No model training or event data.")
if __name__=="__main__":
    main()
