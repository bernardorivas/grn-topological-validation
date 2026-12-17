"""Compare matched estimates with the generating switching and Hill systems."""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from statistics import median

from companion import equilibria as cy
from companion.equilibria import Interval, S

from . import DATA, OUTPUT, RESULTS
from .emt import verify as iv

METHODS = ("fast-ls", "wendy-wnll-d", "pinn")
PARAMS = {
    "toggle": [1, 1, 4, 4, 3, 3],
    "repressilator": [.32]*3 + [2.88]*3 + [1]*3,
    "mixed-2": [1]*4 + [3, 1, 1, 3, 4, 1.5, 2.5, 3],
}
SINKS = {"toggle": 2, "repressilator": 0, "mixed-2": 4}
NOISE = ("0.01", "0.05", "0.1", "0.2")


def rows():
    """Select the 720 main fits and 640 additional AR fits without changing row order."""
    fields = ("key", "epsilon", "seed", "front", "observations_sha256", "q",
              "estimate_region", "region_match", "signature_match", "pilot_reuse",
              "rss", "truth_rss", "invariant_log_error")
    with gzip.open(DATA / "synthetic.csv.gz", "rt") as src:
        return [{k: r[k] for k in fields} for r in csv.DictReader(src)
                 if r["section"] == "core" and r["design"] == "box"
                 and (int(r["seed"]) < 20 or r["key"] == "mixed-2")]


def logbox(value):
    """Enclose both interpretations of each saved decimal log parameter."""
    a, b = sorted([Fraction(value), Fraction(float(value))])
    assert S == iv.SCALE
    return Interval(iv.exponential(a).lo, iv.exponential(b).hi)


class AR:
    def __init__(self, p):
        self.params = [iv.Interval(x.lo, x.hi) for x in p]

    def evaluate(self, x, y, derivative=False):
        a, b, c, e, A, B, C, E, u, v, w, z = self.params
        one = iv.ONE
        def edge(q, t, gain, negative=False):
            h = iv.fraction(t, q, 17) if negative else iv.fraction(q, t, 17)
            value = gain*h
            if not derivative:
                return value, iv.ZERO
            slope = iv.Interval(17*S)*value*(one-h)/q
            return value, -slope if negative else slope

        h1, d1 = edge(x, u, A)
        h2, d2 = edge(y, v, B)
        h3, d3 = edge(x, w, C, True)
        h4, d4 = edge(y, z, E)
        j = ((d1-one, d2), (d3*(e+h4), (c+h3)*d4-one))
        return a+b+h1+h2, (c+h3)*(e+h4), j, None


def ar_roots(p):
    """Exhaust the production rectangle with the two-dimensional Krawczyk test."""
    model = AR(p)
    a, b, c, e, A, B, C, E = model.params[:8]
    todo = [(iv.Interval((a+b).lo, (a+b+A+B).hi),
             iv.Interval((c*e).lo, ((c+C)*(e+E)).hi))]
    boxes = []
    visits = 0
    while todo:
        visits += 1
        assert visits < 50000
        x, y = todo.pop()
        if iv.inside(x, y, boxes):
            continue
        r, s, _, _ = model.evaluate(x, y)
        if x.disjoint(r) or y.disjoint(s):
            continue
        u, v = x.intersect(r), y.intersect(s)
        if 2*(u.width()+v.width()) < x.width()+y.width():
            todo.append((u, v))
            continue
        x, y = u, v
        result = iv.krawczyk(model, x, y)
        if result:
            k, l, *_ = result
            if x.disjoint(k) or y.disjoint(l):
                continue
            x, y = x.intersect(k), y.intersect(l)
            if iv.inside(x, y, boxes):
                continue
            # Pad both axes so that rounding alone cannot fill the new box.
            pad = iv.Interval(-10**10, 10**10)
            X, Y = iv.enlarge(x)+pad, iv.enlarge(y)+pad
            assert X.lo > 0 and Y.lo > 0
            proof = iv.krawczyk(model, X, Y)
            if proof:
                i, j, contracts, ((a, b), (c, d)) = proof
                det, tr = a*d-b*c, a+d
                if det.hi < 0 or (det.lo > 0 and (tr.hi < 0 or tr.lo > 0)):
                    if (contracts and X.contains(i) and Y.contains(j)
                            and all(X.disjoint(t) or Y.disjoint(q) for t, q, _ in boxes)):
                        label = "saddle" if det.hi < 0 else "sink" if tr.hi < 0 else "source"
                        boxes.append((X, Y, label))
                        continue
        assert max(x.width(), y.width()) > 1
        if x.width() >= y.width():
            todo.extend([(iv.Interval(x.lo, x.mid()), y), (iv.Interval(x.mid(), x.hi), y)])
        else:
            todo.extend([(x, iv.Interval(y.lo, y.mid())), (x, iv.Interval(y.mid(), y.hi))])
    return [label for x, y, label in boxes]


def hill_counts(key, p):
    if key == "mixed-2":
        roots = ar_roots(p)
        return len(roots), roots.count("sink")
    if key == "toggle":
        ks = cy.cycle_roots(p, 6)
        assert all((k-cy.ONE).sign() for k in ks)
        return len(ks), sum(k.hi < S for k in ks)
    [k] = cy.cycle_roots(p, 5)
    assert k.hi < 8*S or k.lo > 8*S
    return 1, int(k.hi < 8*S)


def operands(key, p):
    """All production levels and outgoing thresholds, in node order."""
    n = len(p)//3
    L, G, T = p[:n], p[n:2*n], p[2*n:]
    if key == "mixed-2":
        x, y = [], []
        for i, j in product(range(2), repeat=2):
            x.append((L[0]+G[0] if i else L[0]) + (L[1]+G[1] if j else L[1]))
            y.append((L[2]+G[2] if i else L[2]) * (L[3]+G[3] if j else L[3]))
        nodes = [(x, list(T[::2])), (y, list(T[1::2]))]
    else:
        nodes = [([L[i], L[i]+G[i]], [T[(i+1) % n]]) for i in range(n)]
    return nodes


def signature(key, p):
    """Log productions and thresholds, followed by every comparison in node order."""
    values, signs = [], []
    for rates, thresholds in operands(key, p):
        values.extend(map(math.log, rates+thresholds))
        signs.extend(math.log(a/b) for a,b in product(rates, thresholds))
        signs.extend(math.log(a/b) for a,b in combinations(thresholds, 2))
    return values, signs


def compare(key, p):
    """Decide the signs and the strict radius test without taking numerical logarithms."""
    ref = cy.exact(list(map(str, PARAMS[key])))
    same = True
    stretch = []
    gaps = []
    def ratios(x,y):
        return (x/y,y/x)
    def comparisons(rates,t):
        return [*product(rates,t), *combinations(t,2)]
    for (a,t),(b,u) in zip(operands(key,ref),operands(key,p),strict=True):
        for x,y in zip(a+t,b+u,strict=True):
            stretch.extend(ratios(x,y))
        for (x,y),(z,v) in zip(comparisons(a,t),comparisons(b,u),strict=True):
            assert (x-y).sign() and (z-v).sign()
            same &= (x-y).sign() == (z-v).sign()
            gaps.append(x/y if x.lo > y.hi else y/x)
    # exp(2 E) is the square of the largest stretch factor.
    inside = max(x.hi for x in stretch)**2 < S * min(x.lo for x in gaps)
    outside = max(x.lo for x in stretch)**2 > S * min(x.hi for x in gaps)
    assert inside != outside
    return same, inside


def score(row):
    key = row["key"]
    logs = json.loads(row["q"], parse_float=str, parse_int=str)
    p = list(map(logbox, logs))
    roots, sinks = hill_counts(key, p)
    ref, gaps = signature(key, PARAMS[key])
    fit, estimates = signature(key, [math.exp(float(q)) for q in logs])
    err = max(abs(x-y) for x,y in zip(ref, fit, strict=True))
    region = all(x*y > 0 for x,y in zip(gaps, estimates, strict=True))
    assert region == (row["region_match"] == "True")
    graph = row["signature_match"] == "True"
    assert not region or graph
    radius = min(map(abs, gaps))/2
    assert compare(key, p) == (region, err < radius)
    assert region or err >= radius
    return dict(key=key, method=row["front"], sigma=row["epsilon"], seed=int(row["seed"]),
                error=err, region=int(region), graph=int(graph), roots=roots, sinks=sinks,
                correct=int(sinks == SINKS[key]), inside=int(err < radius))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the calculations.")
    fits = rows()
    expected = {(key, noise, seed, method) for key in PARAMS for noise in NOISE
                for method in METHODS for seed in range(100 if key == "mixed-2" and method != "pinn" else 20)}
    seen = defaultdict(set)
    results = []
    for row in fits:
        identity = (row["key"], row["epsilon"], int(row["seed"]), row["front"])
        expected.remove(identity)
        seen[identity[:3]].add(row["observations_sha256"])
        try:
            results.append(score(row))
        except Exception:
            print(identity)
            raise
    assert not expected and len(seen) == 560
    assert all(len(group) == 1 and len(next(iter(group))) == 64 for group in seen.values())
    assert len({next(iter(g)) for g in seen.values()}) == len(seen)
    for key, params in PARAMS.items():
        print(key, "region radius", min(map(abs, signature(key, params)[1]))/2)
        assert hill_counts(key, cy.exact(list(map(str, params))))[1] == SINKS[key]
        for method in METHODS:
            group = [r for r in results if r["key"] == key and r["method"] == method and r["seed"] < 20]
            print(method, median(r["error"] for r in group),
                  *(sum(r[field] for r in group) for field in ("inside","region","graph","correct")),
                  Counter((r["graph"],r["sinks"]) for r in group))
    with (RESULTS / "scores.csv").open() as f:
        for a, b in zip(results, csv.DictReader(f), strict=True):
            assert all(abs(v - float(b[k])) < 1e-12 if k == "error" else str(v) == b[k]
                       for k, v in a.items()), (a, b)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {len(results)} fits on {len(seen)} matched data sets.")


if __name__ == "__main__":
    main()
