"""Standard-library integrity and numerical checks with no external data."""
from pathlib import Path
from collections import Counter
import csv, hashlib, itertools, json, math, statistics, sys

HERE=Path(__file__).resolve().parent
def rows(name):
    with (HERE/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def subset(rs,**keys):
    return [r for r in rs if all(r[k]==str(v) for k,v in keys.items())]

def one(rs,**keys):
    r,=subset(rs,**keys)
    return r

def same(a,b):
    if abs(float(a)-float(b))>1e-10 or not all(map(math.isfinite,(float(a),float(b)))):
        raise ValueError("Inconsistent numbers")

def check_pairs(r):
    n,pairs=int(r["n"]),int(r["pairs"])
    assert 0<pairs<=n*n//4
    assert 0<=int(r["ge4"])<=int(r["ge6"])<=int(r["nonzero"])<=n
    u,v=[int(r[k]) for k in ("wins2_a","wins2_b")]
    assert 0<=min(u,v)<=max(u,v)<=2*pairs
    same(50*u/pairs,r["auc_a"])
    same(50*v/pairs,r["auc_b"])
    same(50*(u-v)/pairs,r["gap"])
    rev,broke,new,near=[int(r[k]) for k in ("reversals","ties_broken","ties_created","near")]
    assert 0<=min(rev,broke,new) and rev+broke+new<=near<=pairs
    same(50*(2*rev+broke+new)/pairs,r["movement_bound"])
    same(100*near/pairs,r["distance_bound"])
    assert abs(u-v)<=2*rev+broke+new and (u-v-broke-new)%2==0
    q=[float(r[k]) for k in ("p50","p95","p99","p999","maximum")]
    assert q==sorted(q) and 0<=q[0]<=q[-1]<=1
    assert 0<=float(r["mean"])<=q[-1]
    assert (q[-1]>=1e-6)==(int(r["ge6"])>0)

def main():
    if not __debug__:
        raise RuntimeError("Use standard Python without optimisation")
    manifest=(HERE/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    entries={line.split("  ")[1]:line.split("  ")[0] for line in manifest}
    assert len(entries)==len(manifest)
    assert set(entries)=={p.name for p in HERE.iterdir() if p.is_file() and p.name!="SHA256SUMS"}
    for name,digest in entries.items():
        p=HERE/name
        if p.is_symlink() or p.parent!=HERE or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError("Digest mismatch in "+name)
    counts={"fits":60,"positions":4,"overview":4,"partitions":240,"bounds":16,"seeds":12,
            "probes":120,"selection":24,"ranking":6,"combinations":36,"validation_loop":2,
            "synthetic":44,"timing":2}
    t={name:rows(name) for name in counts}
    assert all(len(t[name])==v for name,v in counts.items())
    assert len(bytes.fromhex(json.loads((HERE/"fingerprint.json").read_text())["collection_sha256"]))==32
    datasets=("AS2009","AS2015")
    for recipe,ds in itertools.product(("release","informed"),datasets):
        key={"recipe":recipe,"dataset":ds}
        F=subset(t["fits"],**key)
        V=subset(t["probes"],**key)
        P=one(t["positions"],**key)
        A=one(t["overview"],**key)
        W=subset(t["seeds"],**key)
        assert len(F)==int(A["runs"])==15
        assert len(V)==30
        for model in ("joint","original"):
            grid=subset(t["selection"],model=model,**key)
            assert sorted(float(r["rate"]) for r in grid)==[.0001,.001,.01]
            winner=one(grid,selected=1)
            same(winner["validation"],max(float(r["validation"]) for r in grid))
            for r in subset(V,model=model):
                same(r["rate"],winner["rate"])
                assert (float(r["nce"]),float(r["mse"]))==(
                    (.0004,.0016) if recipe=="release" else (.04,.15))
        for f,s in itertools.product(range(5),(42,1,2)):
            r=one(F,fold=f,seed=s)
            check_pairs(r)
            q=one(V,fold=f,seed=s,model="joint")
            for a,b in [("test_full","auc_a"),("test_joint","auc_b"),("test_flip_max","flip_max")]:
                same(q[a],r[b])
            g=subset(t["partitions"],fold=f,seed=s,**key)
            assert len(g)==4
            for k in ("n","nonzero","ge6","ge4"):
                assert sum(int(x[k]) for x in g)==int(r[k])
            for k in ("maximum","flip_max"):
                same(max(float(x[k]) for x in g if int(x["n"])),r[k])
        for k in ("n","nonzero","ge6","ge4"):
            assert sum(int(x[k]) for x in F)==int(P[k])
        for k in ("reversals","ties_broken","ties_created"):
            assert sum(int(x[k]) for x in F)==int(A[k])
        for slot,current in itertools.product(("earlier","last"),("zero","one")):
            h=dict(**key,slot=slot,current=current)
            u=one(t["bounds"],**h)
            g=subset(t["partitions"],**h)
            assert len(g)==15
            for k in ("n","nonzero","ge6","ge4"):
                assert sum(int(x[k]) for x in g)==int(u[k])
            for k in ("maximum","flip_max"):
                if int(u["n"]):
                    same(max(float(x[k]) for x in g if int(x["n"])),u[k])
                else:
                    assert u[k]=="NA"
        assert int(A["below6"])==sum(float(r["maximum"])<1e-6 for r in F)
        assert int(A["flip_pass"])==sum(float(r["flip_max"])<1e-6 for r in F)
        assert int(A["validation_pass"])==sum(
            max(float(r[k]) for k in ("current","later_ids","later_answers","removed"))<1e-6
            and float(r["history_share"])>0 for r in subset(V,model="joint"))
        same(P["maximum"],A["largest"])
        same(max(float(x["maximum"]) for x in F),A["largest"])
        same(one(F,fold=A["peak_fold"],seed=A["peak_seed"])["maximum"],A["largest"])
        same(max(abs(float(x["gap"])) for x in F),A["max_abs_gap"])
        same(statistics.mean(float(x["gap"]) for x in F),A["signed_mean"])
        for seed in (42,1,2):
            u=one(W,seed=seed)
            for model,tag in [("original","original"),("joint","repaired")]:
                for col in ("full","joint"):
                    g=subset(V,seed=seed,model=model)
                    assert len(g)==5
                    same(statistics.mean(float(x["test_"+col]) for x in g),
                         u[tag+("_full" if col=="full" else "_edit")])
            same(float(u["original_full"])-float(u["repaired_full"]),u["retraining_gap"])
            same(float(u["repaired_full"])-float(u["repaired_edit"]),u["repaired_edit_gap"])
        gaps=[float(u["retraining_gap"]) for u in W]
        for field,fn in [("original_minus_repaired",statistics.mean),("seed_min",min),("seed_max",max)]:
            same(A[field],fn(gaps))
    for ds in datasets:
        r=one(t["timing"],dataset=ds)
        same(r["hours_200"],min(float(r[k]) for k in ("second_s","third_s"))*int(r["steps"])*200/3600)
        for version in ("original","joint","retuned"):
            v=one(t["ranking"],dataset=ds,model=version)
            assert int(v["combinations"])==9
            assert float(v["minimum"])<=float(v["gap"])<=float(v["maximum"])
            if version=="retuned":
                continue
            c=subset(t["combinations"],dataset=ds,model=version)
            vals=[float(one(c,seed=s,baseline_seed=b)["gap"]) for s,b in itertools.product((42,1,2),(3407,1,2))]
            same(min(vals),v["minimum"])
            same(max(vals),v["maximum"])
            same(statistics.mean(vals),v["gap"])
        for bits in (32,64):
            p=subset(t["synthetic"],dataset=ds,bits=bits)
            for first,alts in [("mixed",("rebuilt","expanded","joint")),
                                ("expanded",("repeat","current_zero","current_flip","later_answers",
                                             "later_ids","mask_only","joint_fixed_mask","joint"))]:
                for name in alts:
                    r=one(p,reference=first,alternative=name)
                    assert int(r["n"])==364
                    check_pairs(r)
                    assert all(0<=float(r[k])<=float(r["maximum"]) for k in ("at_max32","at_max64"))
            original=one(p,reference="mixed",alternative="joint")
            same(original["maximum"],original["at_max"+str(bits)])
    print("Post hoc checks passed for both recipes, all fitted comparisons and both CPU precisions.")

if __name__=="__main__":
    main()

