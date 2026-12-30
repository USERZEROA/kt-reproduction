"""Recompute repaired-fit statistics from already scored, authorised arrays."""
import argparse, csv, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measure import compare, distribution

def arrays(raw, version="causal"):
    if version not in ("causal","original"):
        raise ValueError("Unknown model")
    fields = {p+"_"+version+"__"+k for p in "AB" for k in ("row","pos","p","y")}
    fields.add("B_"+version+"__dflip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert sorted(z.namelist())==sorted(f+".npy" for f in fields)
        assert sum(t.file_size for t in z.infolist()) < 64*1024**2
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        a,b = [{k:z[p+"_"+version+"__"+k] for k in ("row","pos","p","y")} for p in "AB"]
        flip = z["B_"+version+"__dflip"]
    assert all(x.ndim==1 and x.shape==flip.shape for x in (*a.values(), *b.values()))
    assert all(np.array_equal(a[k],b[k]) for k in ("row","pos","y"))
    assert a["row"].dtype.kind in "iu" and a["pos"].dtype.kind in "iu"
    assert (a["row"]>=0).all() and ((a["pos"]>=1)&(a["pos"]<=199)).all()
    key = a["row"].astype(np.int64)*200+a["pos"]
    assert (np.diff(key)>0).all() and set(np.unique(a["y"]).tolist())=={0,1}
    for x in (a["p"],b["p"],flip):
        assert x.dtype==np.float32 and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    return a,b,flip

def scan(source):
    """source supplies each NPZ as bytes in a fixed, deterministic order."""
    for recipe in ("release","informed"):
        for dataset in ("AS2009","AS2015"):
            combined = []
            anchor = None
            for fold in range(5):
                for seed in (42,1,2):
                    a,b,flip = arrays(source(recipe,dataset,fold,seed))
                    keys = tuple(a[k] for k in ("row","pos","y"))
                    if anchor is None:
                        anchor = keys
                    assert all(np.array_equal(u,v) for u,v in zip(keys,anchor))
                    delta=a["p"].astype(float)-b["p"].astype(float)
                    combined.append(delta)
                    stats=compare(a["p"],b["p"],a["y"])
                    yield dict(recipe=recipe,dataset=dataset,fold=fold,seed=seed,
                               flip_max=float(flip.max()),**stats)
            yield dict(recipe=recipe,dataset=dataset,fold="pooled",seed="all",
                       **distribution(np.concatenate(combined)))

def split_rows(rows):
    return ([r for r in rows if r["fold"]!="pooled"],[r for r in rows if r["fold"]=="pooled"])

def partitions(source):
    """Exhaust the two edit predicates, without assuming a padding pattern."""
    for recipe in ("release","informed"):
        for dataset in ("AS2009","AS2015"):
            for fold in range(5):
                for seed in (42,1,2):
                    a,b,flip = arrays(source(recipe,dataset,fold,seed))
                    residual = abs(a["p"].astype(float)-b["p"].astype(float))
                    total=0
                    for last in (False, True):
                        for answer in (0,1):
                            keep = ((a["pos"]==199)==last) & (a["y"]==answer)
                            d = residual[keep]
                            total += len(d)
                            yield dict(recipe=recipe,dataset=dataset,fold=fold,seed=seed,
                                       slot="last" if last else "earlier",
                                       current="one" if answer else "zero",n=len(d),
                                       nonzero=int((d>0).sum()),ge6=int((d>=1e-6).sum()),
                                       ge4=int((d>=1e-4).sum()),
                                       maximum=float(d.max()) if len(d) else "NA",
                                       flip_max=float(flip[keep].max()) if len(d) else "NA")
                    assert total==len(residual)

def as_csv(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()

def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",required=True,type=Path)
    p.add_argument("--mapping",type=Path,help="Optional JSON from aliases to authorised relative paths")
    args=p.parse_args()
    here=Path(__file__).resolve().parent
    expected=json.loads((here/"fingerprint.json").read_text())
    root=args.directory.resolve(strict=True)
    mapping=json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else None
    hashes=hashlib.sha256()
    paths={}
    for recipe in ("release","informed"):
        for dataset in ("AS2009","AS2015"):
            for fold in range(5):
                for seed in (42,1,2):
                    alias=f"{recipe}_{dataset}_{fold}_{seed}.npz"
                    name=Path(mapping.pop(alias) if mapping is not None else alias)
                    assert not name.anchor and ".." not in name.parts and name.suffix==".npz"
                    f=root
                    for component in name.parts:
                        f=f/component
                        assert not f.is_symlink()
                    assert f.is_file() and f.resolve().is_relative_to(root)
                    assert f.stat().st_size<64*1024**2
                    digest=hashlib.sha256(f.read_bytes()).digest()
                    hashes.update(digest)
                    paths[recipe,dataset,fold,seed]=(f,digest)
    if mapping or hashes.hexdigest()!=expected["collection_sha256"]:
        raise ValueError("The archive does not match the scored collection")
    def source(*key):
        path,digest=paths[key]
        raw=path.read_bytes()
        assert hashlib.sha256(raw).digest()==digest
        return raw
    fits,pooled=split_rows(list(scan(source)))
    for name,rows in (("fits.csv",fits),("positions.csv",pooled),
                      ("partitions.csv",list(partitions(source)))):
        if (here/name).read_bytes()!=as_csv(rows):
            raise ValueError("Summary differs for "+name)
    print("The supplied scores reproduce all three comparison tables.")

if __name__=="__main__":
    main()

