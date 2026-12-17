"""Join fits, interval checks and simulated errors by data set and method."""

import csv
import json
import math
from collections import Counter
from statistics import median

from . import RESULTS
from .matched import METHODS, PARAMS, NOISE, S, ar_roots, compare, cy, logbox, signature
from .matched import rows as fit_rows


def load():
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the calculations.")
    data = {}
    for r in fit_rows():
        key = r["key"], r["front"], r["epsilon"], int(r["seed"])
        assert key not in data
        data[key] = r
    assert len(data) == 1360
    for file in ("scores.csv", "trajectory.csv"):
        missing = set(data)
        with (RESULTS / file).open() as f:
            for r in csv.DictReader(f):
                key = r["key"], r["method"], r["sigma"], int(r["seed"])
                missing.remove(key)
                for k in ("error", "rms", "region", "graph", "roots", "sinks", "correct", "inside"):
                    if k in r:
                        data[key][k] = float(r[k]) if k in ("error", "rms") else int(r[k])
        assert not missing
    for r in data.values():
        assert r["region"] == (r["region_match"] == "True")
        assert r["graph"] == (r["signature_match"] == "True")
    return data


def group(data, key, method, n=20):
    return [data[key, method, sigma, seed] for sigma in NOISE for seed in range(n)]


def high_expression(data):
    """Locate the AR sinks relative to the two generating self-activation thresholds."""
    key = "mixed-2"
    ref = cy.exact(list(map(str, PARAMS[key])))
    def check(p, expected):
        roots = cy.mixed_roots(p, refine=True)
        assert sorted(r[2] for r in roots) == sorted(ar_roots(p))
        high = []
        for x, y, kind in roots:
            if kind == "sink":
                assert (x-ref[8]).sign() and (y-ref[11]).sign()
                if x.lo > ref[8].hi and y.lo > ref[11].hi:
                    high.append((x.midpoint(), y.midpoint()))
        assert len(high) == expected
        return high
    print("AR sinks with x > 4 and y > 3 for generator", check(ref, 1))
    for sigma in ("0.2", "0.1"):
        for method, expected in zip(METHODS[:2], (0, 1)):
            fit = data[key, method, sigma, 0]
            logs = json.loads(fit["q"], parse_float=str, parse_int=str)
            print("Seed 0", sigma, method, "high sinks", check(list(map(logbox, logs)), expected))


def substitute_threshold(pairs):
    """Replace only T_yy by its generating value in each specified estimate."""
    threshold = cy.exact([str(PARAMS["mixed-2"][11])])[0]
    def recompute(row):
        logs = json.loads(row["q"], parse_float=str, parse_int=str)
        fitted = list(map(logbox, logs))
        assert ar_roots(fitted).count("sink") == row["sinks"]
        fitted[11] = threshold
        return ar_roots(fitted).count("sink")
    all_weak, paired_weak, paired_ls = Counter(), Counter(), Counter()
    for a, b in pairs:
        assert a["observations_sha256"] == b["observations_sha256"] and b["sinks"] == 4
        n = recompute(b)
        all_weak[n] += 1
        if a["sinks"] != b["sinks"]:
            paired_weak[n] += 1
            paired_ls[recompute(a)] += 1
    print("Sinks at T_yy = 3 for all weak fits, discordant weak fits, discordant LS fits",
          all_weak, paired_weak, paired_ls)
    assert all_weak == {4: 398, 3: 2} and paired_weak == {4: 31} and paired_ls == {4: 9, 3: 22}


def ar_rectangle(data):
    """Keep all but the two self-activation thresholds at the seed 3 LS estimate."""
    ar = "mixed-2"
    logs = json.loads(data[ar,METHODS[0],"0.2",3]["q"],parse_float=str,parse_int=str)
    fit = list(map(logbox,logs))
    ref = cy.exact(list(map(str,PARAMS[ar])))
    corners = {}
    for x,y in [(fit,fit),(ref,fit),(fit,ref),(ref,ref)]:
        p = [*fit[:8],x[8],fit[9],fit[10],y[11]]
        a,b,c,d,h,i,j,k,tx,ty,u,v = p
        assert u.hi < (a+b+i).lo and (a+b+i).hi < tx.lo and tx.hi < (a+h+b).lo
        assert ty.hi < ((c+j)*d).lo and ((c+j)*d).hi < v.lo and v.hi < (c*(d+k)).lo
        assert compare(ar,p)[0]
        counts = Counter(ar_roots(p))
        corners[tx.midpoint(),v.midpoint()] = tuple(counts[t] for t in ("sink","saddle","source"))
    assert list(corners.values()) == [(2,1,0), (3,2,0), (3,2,0), (4,4,1)]
    return ref, fit, corners


def main():
    data = load()
    for key in PARAMS:
        print(key, "radius", min(map(abs, signature(key, PARAMS[key])[1]))/2)
        for method in METHODS:
            rows = group(data, key, method)
            print(method, *(round(median(r[k] for r in rows), 6) for k in ("error","rms")),
                  *(sum(r[k] for r in rows) for k in ("inside", "region", "graph", "correct")),
                  sum(r["graph"]*r["correct"] for r in rows),
                  "changed count inside", sum(r["inside"]*(1-r["correct"]) for r in rows))
            print("By noise, graph and count", [(s, sum(r["graph"] for r in rows if r["epsilon"] == s),
                   sum(r["correct"] for r in rows if r["epsilon"] == s)) for s in NOISE])
    main_sample = [r for key in PARAMS for m in METHODS for r in group(data,key,m)]
    for title,subset in [("Inside",[r for r in main_sample if r["inside"]]),
                         ("Factor of two",[r for r in main_sample if r["error"]>=math.log(2)])]:
        print(title,len(subset),Counter((r["graph"],r["correct"]) for r in subset))
    ar = "mixed-2"
    print("Large errors by circuit and method", Counter(
        (r["key"], r["front"], r["graph"], r["correct"])
        for r in main_sample if r["error"] >= math.log(2)))
    high_expression(data)
    print("Matched AR graph and count",
          Counter((r["graph"],r["correct"]) for m in METHODS for r in group(data,ar,m)))
    pairs = list(zip(*(group(data, ar, m, 100) for m in METHODS[:2]), strict=True))
    substitute_threshold(pairs)
    for sigma in NOISE:
        for m in METHODS[:2]:
            subset = [data[ar,m,sigma,i] for i in range(100)]
            print("AR", sigma, m, "graph, count, median T_yy and trajectory error",
                  sum(r["graph"] for r in subset), sum(r["correct"] for r in subset),
                  median(math.exp(json.loads(r["q"])[11]) for r in subset),
                  median(r["rms"] for r in subset))
    print("LS sink losses with smaller RSS than generator",
          sum(a["sinks"] < 4 and float(a["rss"]) < float(a["truth_rss"]) for a, b in pairs))
    for a,b in pairs:
        assert a["observations_sha256"] == b["observations_sha256"]
    for k in ("error","rms"):
        small = [(a,b) for a,b in pairs if a[k] < b[k]]
        print(k, "LS smaller, LS wrong count and weak correct, LS wrong graph and weak correct",
              len(small), sum(a["correct"] < b["correct"] for a,b in small),
              sum(a["graph"] < b["graph"] for a,b in small))
        for test in ("graph","correct"):
            ranked = [(a,b) for a,b in pairs if a[test] != b[test]]
            print(k, test, "discordant pairs, smaller error wrong",
                  len(ranked), sum((a[k] < b[k]) != (a[test] > b[test]) for a,b in ranked))
    for m in METHODS[:2]:
        print("Extended AR", m, Counter((r["graph"], r["sinks"]) for r in group(data, ar, m, 100)))
    r = data[ar,METHODS[0],"0.1",0]
    print("AR smaller trajectory error",r["rms"],r["region"],r["sinks"])
    assert r["region"] and r["sinks"]==3 and round(r["rms"],5)==.00962
    for key, seed in [(ar,0),(ar,1),(ar,3),(ar,43),(ar,66),("toggle",18)]:
        for m in METHODS:
            r = data.get((key,m,"0.2",seed))
            if not r:
                continue
            print(key, seed, m, *(r[k] for k in ("error","rms","estimate_region","sinks","rss","truth_rss")),
                  [round(math.exp(x),6) for x in json.loads(r["q"])])
    response = []
    for r in group(data, "repressilator", METHODS[2]):
        if r["graph"]:
            [k] = cy.cycle_roots(list(map(logbox, json.loads(r["q"],parse_float=str,parse_int=str))),5)
            response.append(k)
    [k] = cy.cycle_roots(cy.exact(list(map(str, PARAMS["repressilator"]))),5)
    print("Slope products",k.lo/S,k.hi/S,min(t.lo for t in response)/S,max(t.hi for t in response)/S)
    ref, _, corners = ar_rectangle(data)
    for (tx, ty), counts in corners.items():
        print("AR corner", tx, ty, "sinks, saddles, sources", counts)
    print("Generator",Counter(ar_roots(ref)))


if __name__ == "__main__":
    main()
