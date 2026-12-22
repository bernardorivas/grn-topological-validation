"""Reproduce the four-method comparison from the fitted log parameters."""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import groupby

from v3 import matched
from v3.matched import S, cy, iv

from . import DATA
from .cycles import toggle_boxes

ARCHIVE = DATA / "comparison.csv.gz"
METHODS = ("LS", "WENDy", "PINN", "Regularized PINN")
SECONDARY = ("PINN (3)", "Regularized PINN (3)")
OUTCOMES = ("region", "graph", "sinks")
CIRCUITS = {"toggle": "Toggle", "repressilator": "Repressilator", "mixed-2": "AR"}
GENERATORS = {p: (tuple(map(int, triple.split("/"))), u[29]) for p, triple, u in iv.generators()}


def load():
    """Read the fitted parameters and validate the experiment against the frozen plan."""
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == "ad32434c52a9f652a40dd721acfff14f56136c1c09184e8d6797c2d4e174f981"
    assert sha256((DATA / "protocol.json").read_bytes()).hexdigest() == "440c4c5613ea5c34a650c4aa67acfb825e5af82ab3066edaa64b3196789a7061"
    with gzip.open(ARCHIVE, "rt") as f:
        rows = list(csv.DictReader(f))
    plan = json.loads((DATA / "protocol.json").read_text())
    assert not plan["development"] and len(plan["cases"]) == 168
    assert plan["dsgrn"] == "0dd438c5aa97c2a5dd7767bac271c5c086a54c0f"
    seen = set()
    groups = defaultdict(list)
    for r in rows:
        for k in OUTCOMES:
            assert r[k] in ("True", "False")
            r[k] = r[k] == "True"
        for k in ("count", "truth_count", "roots", "start", "region_id", "truth_region", "terminal", "seed"):
            r[k] = int(r[k])
        for k in ("E", "trajectory"):
            r[k] = float(r[k])
            assert math.isfinite(r[k])
        assert r["status"] == ("converged" if r["method"] in METHODS[:2] else "fixed schedule")
        assert r["issues"] == "[]" and r["sinks"] == (r["count"] == r["truth_count"])
        assert r["region"] == (r["region_id"] == r["truth_region"]) and (not r["region"] or r["graph"])
        assert r["terminal"] == {"toggle": 4, "repressilator": 0, "mixed-2": 9, "emt": 29}[r["key"]]
        assert 0 <= r["start"] < 8
        assert len(r["sha256"]) == 64 and len(bytes.fromhex(r["sha256"])) == 32
        q = json.loads(r["q"])
        assert len(q) == {"emt": 39, "mixed-2": 12, "toggle": 6, "repressilator": 9}[r["key"]]
        assert all(math.isfinite(v) for v in q)
        groups[r["case"]].append(r)
    for group in groups.values():
        assert tuple(r["method"] for r in group) == METHODS + SECONDARY
        assert len({(r["sha256"], r["key"], r["point"], r["grid"], r["sigma"], r["seed"]) for r in group}) == 1
        assert group[2]["start"] == group[3]["start"]
        assert float(group[0]["scaled_discrepancy"]) < 1.75e-9
        r = group[0]
        seen.add((r["key"], r["point"], r["grid"], r["sigma"], r["seed"]))
    expected = {(key, "reference", "box", s, 86000000 + 1000*i + 100*j + k)
                for i, key in enumerate(("mixed-2", "toggle", "repressilator"))
                for j, s in enumerate(matched.NOISE) for k in range(10)}
    expected.update(("emt", p, grid, "0.1", 87000000 + 1000*i + 100*j + k)
                    for i, p in enumerate(GENERATORS)
                    for j, grid in enumerate(("3h", "dense-early")) for k in range(8))
    assert seen == expected and len(groups) == 168
    assert len({r["sha256"] for r in rows}) == 168
    assert set(groups) == {"{key}_{point}_{grid}_{sigma:g}_{seed}".format(**c) for c in plan["cases"]}
    assert all(r["case"] == "{key}_{point}_{grid}_{sigma}_{seed}".format(**r) for r in rows)
    return rows


def rebuild(rows):
    """Recompute graph labels, margins, counts and trajectory errors using the companion."""
    from fair import score
    from fair.design import panel
    score.check_fork()
    cases = {case.name: case for case in panel()}
    cache = {}
    for r in rows:
        case = cases[r["case"]]
        key = case.key, case.point, case.grid, r["q"]
        if key not in cache:
            cache[key] = score.evaluate(case, json.loads(r["q"]))
        calc = cache[key]
        for k in (*OUTCOMES, "count", "truth_count", "roots", "region_id", "truth_region"):
            assert calc[k] == r[k], (case, r["method"], k)
        for k in ("E", "trajectory"):
            assert math.isclose(calc[k], r[k], abs_tol=1e-9), (case, r["method"], k)
    print("Recomputed the outcomes and errors for", len(rows), "rows")


def radius(key):
    return min(map(abs, matched.signature(key, matched.PARAMS[key])[1])) / 2


def circuits(rows):
    for r in rows:
        key = r["key"]
        if key == "emt" or r["method"] not in METHODS:
            continue
        check = matched.score(dict(r, region_match=str(r["region"]), signature_match=str(r["graph"]),
                                   front=r["method"], epsilon=r["sigma"]))
        assert (check["roots"], check["sinks"]) == (r["roots"], r["count"])
        assert math.isclose(check["error"], r["E"], abs_tol=1e-12)
        assert check["inside"] == (r["E"] < radius(key))
        p = [matched.logbox(str(x)) for x in json.loads(r["q"])]
        if key == "toggle":
            assert (r["roots"], r["count"]) == (3, 2) and toggle_boxes(p) == 1
        elif key == "repressilator":
            [k] = cy.cycle_roots(p, 5)
            assert k.lo * 100 > 1618 * S
    print("Verified the circuit counts, radii, toggle boxes and repressilator slope bounds")


def markers(rows, *, all_methods=False, details=None):
    """Reclassify the LS sinks at two Snail1 cutoffs without changing the equations."""
    groups = defaultdict(list)
    disagreements = Counter()
    graph_matches = 0
    for r in rows:
        if r["key"] != "emt" or r["method"] not in (METHODS if all_methods else ("LS",)):
            continue
        p = r["point"]
        target, cutoff = GENERATORS[p]
        model = iv.EMT(iv.from_q([Fraction(x) for x in json.loads(r["q"])]), Fraction(0), 15)
        boxes, _ = iv.verify(model)
        states = list(iv.sinks(model, boxes))
        assert (len(boxes), len(states)) == (r["roots"], r["count"])
        observed = tuple(sum(label == k for _, label in states) for k in "EIM")
        if details is not None:
            details.append(dict(case=r["case"], point=p, method=r["method"], graph=r["graph"],
                                sinks=r["sinks"], target=target, fitted=observed))
        if r["graph"]:
            graph_matches += 1
            assert r["sinks"]
            if observed != target:
                assert p == "contrast-1" and observed[0] > 0
                disagreements[observed] += 1
        if r["method"] != "LS":
            continue
        candidates = []
        fixed = Counter()
        for state, _ in states:
            signs = [(state[iv.SOURCE[e]] - model.threshold[e]) for e in (8, 9, 3)]
            snail = state[iv.SOURCE[10]]
            signs.append(snail - cutoff)
            assert all(x.lo > 0 or x.hi < 0 for x in signs)
            pattern = "".join("+" if x.lo > 0 else "-" for x in signs)
            fixed[{"++--": "E", "--++": "M"}.get(pattern, "I")] += 1
            if pattern[:3] == "++-":
                candidates.append(snail)
        assert tuple(fixed[k] for k in "EIM") == target
        low, high = sorted(candidates, key=lambda x: x.lo)
        assert low.hi < high.lo and 8 * iv.SCALE < 100 * low.lo and 100 * low.hi < 13 * iv.SCALE
        ratios = model.threshold[10] / low, cutoff / low
        for ratio, triple in zip(ratios, (observed, target)):
            assert ratio.disjoint(iv.ONE) and (ratio.lo > iv.SCALE) == (triple[0] > 0)
        differs = observed != target
        assert differs == ((observed[0] > 0) != (target[0] > 0))
        groups[p].append((ratios[0].mid()/iv.SCALE, ratios[1].mid()/iv.SCALE, differs))
    if all_methods:
        assert graph_matches == 91 and disagreements == {(1, 3, 2): 22, (2, 3, 1): 1}
    assert [sum(x[2] for x in groups[p]) for p in GENERATORS] == [1, 6, 0]
    print("Verified the Snail1 cutoff comparison for 48 LS fits")
    return groups


def totals(group):
    group = list(group)
    return tuple(sum(r[k] for r in group) for k in OUTCOMES)


def check_recovery(rows):
    """Check the paired results cited in Sections 5, 6 and Appendix C."""
    expected = [(119,119,117), (106,106,120), (119,119,114), (120,120,120),
                (119,119,115), (120,120,120)]
    emt = [(5,31,48), (0,17,47), (0,22,40), (0,21,40), (0,20,40), (0,17,40)]
    for m, small, large in zip(METHODS + SECONDARY, expected, emt, strict=True):
        assert totals(r for r in rows if r["key"] != "emt" and r["method"] == m) == small
        assert totals(r for r in rows if r["key"] == "emt" and r["method"] == m) == large
    primary = [r for r in rows if r["method"] in METHODS and r["key"] in CIRCUITS]
    inside = [r for r in primary if r["E"] < radius(r["key"])]
    assert len(inside) == 389 and all(r["region"] and r["sinks"] for r in inside)
    ar = [r for r in primary if r["key"] == "mixed-2"]
    assert Counter((r["graph"], r["count"]) for r in ar) == {
        (True, 4): 136, (True, 3): 8, (False, 4): 15, (False, 3): 1}
    for _, group in groupby(rows, key=lambda r: r["case"]):
        _, _, plain, regular, *_ = group
        if plain["key"] == "emt":
            assert plain["sinks"] == regular["sinks"] and plain["graph"] >= regular["graph"]
        elif plain["key"] == "repressilator":
            assert plain["q"] == regular["q"]
