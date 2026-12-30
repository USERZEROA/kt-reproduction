"""Compare two aligned scores. All deltas are first minus second."""
import numpy as np

def distribution(delta):
    d = np.abs(np.array(delta, dtype=np.float64).ravel())
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("No finite comparison")
    q = np.quantile(d, [.5, .95, .99, .999], method="linear")
    return dict(n=len(d), nonzero=int((d > 0).sum()),
                ge6=int((d >= 1e-6).sum()), ge4=int((d >= 1e-4).sum()),
                mean=float(d.mean()), p50=float(q[0]), p95=float(q[1]),
                p99=float(q[2]), p999=float(q[3]), maximum=float(d.max()))

def twice_wins(p, y):
    """Mann-Whitney numerator, doubled to represent ties exactly."""
    n = np.sort(p[~y])
    return int(sum(np.searchsorted(n, p[y], side).sum(dtype=np.int64)
                   for side in ("left", "right")))

def compare(a, b, labels):
    """Count order changes among opposite labels, including broken/new ties."""
    a, b = [np.asarray(x, dtype=np.float64) for x in (a,b)]
    y = np.asarray(labels)
    if not (a.ndim == 1 and a.shape == b.shape == y.shape
            and set(np.unique(y).tolist()) == {0,1}
            and all(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (a,b))):
        raise ValueError("Mismatched or invalid probabilities or labels")
    y = y.astype(bool)
    s = distribution(a-b)
    ap, bp = a[y], b[y]
    neg = np.argsort(a[~y], kind="stable")
    an, bn = a[~y][neg], b[~y][neg]
    pairs = len(ap)*len(an)
    # Round outwards for search only. Apply the distance criterion explicitly.
    radius = 2*s["maximum"]
    lo = np.searchsorted(an, np.nextafter(ap-radius, -np.inf), "left")
    hi = np.searchsorted(an, np.nextafter(ap+radius, np.inf), "right")
    counts = np.zeros(9, np.int64)
    stops = np.cumsum(hi-lo)
    start = stops - (hi-lo)
    for offset in range(0, int(stops[-1]), 500000):
        z = np.arange(offset, min(offset+500000, int(stops[-1])))
        i = np.searchsorted(stops, z, "right")
        j = lo[i]+z-start[i]
        keep = np.abs(ap[i]-an[j]) <= radius
        u = np.sign(ap[i]-an[j]).astype(np.int64)+1
        v = np.sign(bp[i]-bn[j]).astype(np.int64)+1
        counts += np.bincount((3*u+v)[keep], minlength=9)
    n = [int(t) for t in counts]
    wins_a, wins_b = twice_wins(a,y), twice_wins(b,y)
    signed = 2*(n[6]-n[2]) + n[3]+n[7]-n[1]-n[5]
    if signed != wins_a-wins_b:
        raise ArithmeticError("Order counts disagree with both rank sums")
    switches, broken, created = n[6]+n[2], n[3]+n[5], n[1]+n[7]
    s.update(pairs=pairs, wins2_a=wins_a, wins2_b=wins_b,
             auc_a=100*wins_a/(2*pairs), auc_b=100*wins_b/(2*pairs),
             gap=100*signed/(2*pairs), reversals=switches,
             ties_broken=broken, ties_created=created, near=sum(n),
             movement_bound=100*(2*switches+broken+created)/(2*pairs),
             distance_bound=100*sum(n)/pairs)
    return s

def check_small():
    """Exhaustive opposite-label order transitions plus independent random checks."""
    from itertools import product
    for a0, a1, b0, b1 in product([.1,.4,.9],repeat=4):
        u, v = np.sign(a0-a1), np.sign(b0-b1)
        s = compare([a0,a1],[b0,b1],[1,0])
        assert s["gap"] == 50*(u-v)
        assert s["reversals"] == (u*v < 0)
        assert s["ties_broken"] == (u == 0 and v != 0)
        assert s["ties_created"] == (u != 0 and v == 0)
    r = np.random.default_rng(42)
    for k in range(100):
        y = np.array([0,1]*20, dtype=bool)
        a = r.integers(0,17,size=40)/16
        b = np.clip(a + r.integers(-1,2,size=40)/16, 0, 1)
        d = compare(a,b,y)
        u,v = [np.sign(x[y,None]-x[~y]) for x in (a,b)]
        assert d["reversals"] == np.sum(u*v < 0)
        assert d["ties_broken"] == np.sum((u==0)&(v!=0))
        assert d["ties_created"] == np.sum((u!=0)&(v==0))
        assert d["movement_bound"] == 50*int(np.abs(u-v).sum())/u.size
        assert d["near"] == np.sum(np.abs(a[y,None]-a[~y]) <= 2*np.max(np.abs(a-b)))
    return True

if __name__ == "__main__":
    assert check_small()
    print("Order-count checks passed.")

