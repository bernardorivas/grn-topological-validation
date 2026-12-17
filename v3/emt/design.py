"""Verify the EMT fit tables and the four-preparation experiment with eleven Zeb1 readings."""

import csv
from collections import Counter
from fractions import Fraction as F

from . import verify as iv
from .bands import Mixed, extended, system, tail
from .equilibria import DATA, RADIUS, fit_name, read_fits, sign, switching, vectors
from .lower import hull, observe, trace, vector
from .robust import check, counts, regularity, walls
from .verify import SCALE

CENTERS = [center for _, _, center in iv.generators()]
THIRD = "1 10 .1 3.5 .18 1.1"
# Reference cell (0,2,3,0,1,0). Coordinates are nominal decay times concentration.
FOURTH = ".928 9.92 .28756 4 .312 .242"


def count_rule(r, q, v):
    if r >= F(".797"):
        return 6
    if q < F(".0232"):
        return 6 if v < F(".54") else 5
    if q < F(".1"):
        return 5
    return 7 if v < F(".54") else 6


def verify_estimates():
    """Check open cells, region membership and the alternative Snail1 marker directly."""
    reference_threshold = CENTERS[0][19+10]
    def classify(model, cutoff):
        boxes, _ = iv.verify(model)
        labels = Counter()
        for state, _ in iv.sinks(model, boxes):
            signs = tuple(sign(state[iv.SOURCE[e]], cutoff if e==10 else model.threshold[e])
                          for e in iv.MARKERS)
            check(0 not in signs)
            labels[{(1,1,-1,-1):"E",(-1,-1,1,1):"M"}.get(signs,"I")] += 1
        return tuple(labels[c] for c in "EIM")

    anchors = {}
    with (DATA / "audit/open.csv").open() as f:
        cells = {r["case"]: r for r in csv.DictReader(f)}
    fits = {fit_name(row): row for row in read_fits() if row["front"] in {"fast-ls", "wendy-wnll-d"}}
    check(len(fits) == 170 and fits.keys() == cells.keys())
    fixed = 0
    external = Counter()
    for row, center, d in vectors():
        key = row["name"]
        if d != 15 or not (key.startswith("generator/") or key in fits):
            continue
        signs, states = switching(iv.EMT(center, F(0), d))
        if key.startswith("generator/"):
            cutoff = center[19+10]
            m = iv.EMT(center, RADIUS, d)
            anchors[row["point"]] = signs, classify(m, reference_threshold), cutoff, classify(m, cutoff)
            continue
        fit = fits.pop(key)
        truth, target, cutoff, generating = anchors[fit["point"]]
        check(int(fit["region_match"]) == (signs == truth))
        labels = Counter(x["label"] for x in states)
        check("/".join(str(labels[k]) for k in "EIM") == cells[key]["open"])
        if fit["front"]=="fast-ls" and fit["arm"]=="observed":
            m = iv.EMT(center, RADIUS, d)
            check(classify(m, reference_threshold) == target)
            external[fit["point"], classify(m, cutoff) == generating] += 1
            fixed += 1
    check(fixed == 71 and not fits)
    check(external == {("grounded", True):30, ("contrast-1", True):21, ("contrast-2", True):20})
    print("Regions and open cells checked for 170 fits, fixed Snail1 matches",fixed)
    print("Using the generating Snail1 cutoff for both models", external)


def marker_comparison():
    """Compare both Snail1 cutoffs at the same fitted sinks, one pair of ratios per fit."""
    with (DATA / "counts.csv").open() as f:
        triples = {r["name"]: tuple(map(int, r["hill"].split("/"))) for r in csv.DictReader(f)}
    fits = {fit_name(row) for row in read_fits() if row["front"] == "fast-ls" and row["arm"] == "observed"}
    cutoffs = {point: center[19+10] for point, _, center in iv.generators()}
    results = {point: [] for point in cutoffs}
    for row, center, d in vectors():
        key = row["name"]
        if key not in fits:
            continue
        fits.remove(key)
        check(d == 15)
        point = row["point"]
        target = triples[f"generator/{point}/15"]
        model = iv.EMT(center, F(0), d)
        fitted, original = model.threshold[10], cutoffs[point]
        labels = [Counter(), Counter()]
        candidates = []
        for state, _ in iv.sinks(model, iv.verify(model)[0]):
            first = tuple(sign(state[iv.SOURCE[e]], model.threshold[e]) for e in (8, 9, 3))
            snail = state[iv.SOURCE[10]]
            if first == (1, 1, -1):
                candidates.append(snail)
            for counts_by_class, cutoff in zip(labels, (fitted, original)):
                pattern = (*first, sign(snail, cutoff))
                check(0 not in pattern)
                counts_by_class[{(1,1,-1,-1): "E", (-1,-1,1,1): "M"}.get(pattern, "I")] += 1
        observed, fixed = [tuple(c[k] for k in "EIM") for c in labels]
        check(observed == triples[key] and fixed == target)
        check(len(candidates) == 2)
        low, high = sorted(candidates, key=lambda s: s.lo)
        check(low.hi < high.lo and F(".08")*SCALE < low.lo and low.hi < F(".13")*SCALE)
        ratios = (fitted / low, original / low)
        for ratio, triple in zip(ratios, (observed, fixed)):
            check(ratio.disjoint(iv.ONE) and (ratio.lo > SCALE) == (triple[0] > 0))
        differs = (observed[0] > 0) != (target[0] > 0)
        check(differs == (observed != target))
        results[point].append((ratios[0].mid()/SCALE, ratios[1].mid()/SCALE, differs))
    check(not fits)
    totals = {p: (len(rows), sum(item[2] for item in rows)) for p, rows in results.items()}
    check(totals == {"grounded": (30, 2), "contrast-1": (21, 13), "contrast-2": (20, 1)})
    print("Observed LS fits and disagreements on the existence of an epithelial sink", totals)
    return results


def fourth_preparation():
    p = [iv.enclose(x) for x in vector(FOURTH)]
    thresholds = CENTERS[0][19:]
    check([sum(p[i].lo > t.hi for j,t in enumerate(thresholds) if iv.SOURCE[j]==i)
           for i in range(6)] == [0,2,3,0,1,0])
    for k in [0,2]:
        m = iv.EMT(CENTERS[k], F(0), 15)
        expected = p.copy()
        if k==2:
            expected[1] = iv.enclose(F("1.024"))
        for i, edges in enumerate(iv.INCOMING):
            rate = m.base[i]
            for e in edges:
                x, t = p[iv.SOURCE[e]], m.threshold[e]
                check(x.disjoint(t))
                if (x.lo > t.hi) == (e in iv.ACTIVATE):
                    rate = rate*(iv.ONE+m.gain[e])
            check(rate.contains(expected[i]) and rate.width()<10000)
    signs = [walls(iv.EMT(c,F(0))) for c in CENTERS]
    check(all(sum(x!=y for x,y in zip(signs[0],v))==1 for v in signs[1:]))


def fit_scores():
    """Join the 170 EMT fits to their switching cells and verified Hill triples."""
    with (DATA / "counts.csv").open() as f:
        table = {r["name"]: r for r in csv.DictReader(f)}
    with (DATA / "audit/open.csv").open() as f:
        cells = {r["case"]: r for r in csv.DictReader(f)}
    fits = [row for row in read_fits() if row["front"] in {"fast-ls", "wendy-wnll-d"}]
    check(len(fits) == 170)
    pairs = {}
    results = []
    changed = []
    for r in fits:
        key = fit_name(r)
        row = table[key]
        check(row["gate"] == r["gate"] and row["switch"] == r["EIM"])
        truth = table["generator/" + r["point"] + "/15"]["hill"]
        marker = cells[key]
        check(marker["graph_markers"] == row["switch"] and marker["hill"] == row["hill"])
        check(truth == r["truth_EIM"] == marker["truth"])
        right = int(row["roots"]) - int(row["unstable"]) == sum(map(int, truth.split("/")))
        if int(r["signature_match"]):
            has_e = int(row["hill"].split("/")[0]) > 0
            if has_e != (int(truth.split("/")[0]) > 0):
                check(right and truth == "0/4/2")
                changed.append(row["hill"])
        if r["arm"] == "observed" and r["design"] != "gse":
            pairs.setdefault(key.rsplit("/",1)[0],set()).add(r["front"])
        results.append((r, (int(r["region_match"]), int(r["signature_match"]),
                            right, row["hill"] == truth, marker["open"] == truth)))
    check(len(pairs) == 48 and all(len(m) == 2 for m in pairs.values()))
    same = sum(int(r["signature_match"]) for r in fits)
    check(same == 60 and Counter(changed) == {"1/3/2":12, "2/4/0":1})
    return results, same, Counter(changed)


def historical():
    results, same, changed = fit_scores()

    def report(label, keep):
        data = [a for r, a in results if keep(r)]
        print(label, "size, region, graph, total, Hill markers, switching markers",
              len(data), *(sum(values) for values in zip(*data)))
    ls = lambda r: r["front"] == "fast-ls"
    report("Paired LS", lambda r: ls(r) and r["arm"] == "observed" and r["design"] != "gse")
    report("Paired weak", lambda r: not ls(r))
    report("Sparse LS", lambda r: ls(r) and r["arm"] == "observed" and r["design"] == "gse")
    report("Measured LS", lambda r: ls(r) and r["arm"] == "observed")
    report("Hidden LS", lambda r: r["arm"] == "hidden")
    report("Hidden LS excluding seed zero", lambda r: r["arm"] == "hidden" and r["seed"] != "0")
    report("All LS", ls)
    print("Full graph matches and disagreements on the presence of E", same, Counter(changed))


def obstruction():
    """Original 5,4,2 allocation. Bound separation for every fixed choice of times in the windows."""
    models = [iv.EMT(CENTERS[j], F(0), 15) for j in (0, 2)]
    d2 = F(0)
    for number, start, left, right in [
        (5, "1 1 .25 .2 .75 .2", 12, 14),
        (4, "1 1 .25 .2 .75 2", 12, 14),
        (2, THIRD, 88, 96),
    ]:
        gap = F(0)
        steps = 0
        for u, v in zip(*(trace(m, start, left, right, 64) for m in models), strict=True):
            a, b = u[4], v[4]
            lo = min(a.lo, b.lo)
            check(lo > 0)
            gap = max(gap, F(max(a.hi - b.lo, b.hi - a.lo), lo))
            steps += 1
        check(steps == 64 * (right - left))
        d2 += 100 * number * gap**2
    check(d2 < F(".00003820") < F(".0062") ** 2)
    # At log noise 0.1 the two-point worst error for forced reports is at least
    # Phi(-D/2) >= 1/2 - 0.4 D/2 > 0.4987, by the two-point bound.
    print("Reference vs contrast 2 at d=15, original design, upper bound on D squared", float(d2))


def families():
    """Check equilibrium counts and decision thresholds for the eight families."""
    for family, targets in [
        ("moderate", [(13, 5), (15, 6)]),
        ("steep", [(17, 7), (15, 6), (13, 6)]),
        ("mixed", [(15, 6), (15, 6), (11, 5)]),
    ]:
        for index, target in enumerate(targets):
            center = CENTERS[index]
            cls = Mixed if family == "mixed" else iv.EMT
            roots, labels = counts(cls(center, F(0), 6 if family == "moderate" else 15))
            check((roots, sum(labels)) == target)
            m = extended(center, family)
            visits = regularity(m)
            a, b = (observe(m, high) for high in (False, True))
            r = b / a
            print(family, index, "roots and sinks", target, "rectangles", visits, "R", r)
            if index == 1:
                check(r.lo > F(".894") * SCALE)
                continue
            q = observe(m, False, base=THIRD, start=88, stop=96) / a
            if family == "moderate":
                check(r.hi < F(".705") * SCALE and F(".030") * SCALE < q.lo <= q.hi < F(".05") * SCALE)
                print("Q", q)
                continue
            check(r.hi < F(".622") * SCALE)
            if family == "steep":
                check(q.lo > F(".16") * SCALE)
            else:
                check(q.hi < F(".0192") * SCALE)
            v = observe(m, False, base=FOURTH, start=88, stop=96) / a
            check(v.hi < F(".308") * SCALE if index == 0 else v.lo > F(".924") * SCALE)
            print("Q", q, "V", v)


def mills(hi, lo, k, z):
    """Upper bound on the Gaussian error using log(x) >= 2(x-1)/(x+1) for x >= 1."""
    a, b, z = F(hi), F(lo), F(z)
    variance = F(".01") * (F(1, 5) + F(1, k))
    check(a > b > 0 and (2 * (a - b) / (a + b)) ** 2 > z**2 * variance)
    return F(".4") * F(iv.exponential(-z * z / 2).hi, SCALE) / z


def errors():
    # Each sum is a union bound, so shared controls cause no independence issue.
    c1 = tail(".894", ".797", 5, 4, "1.712", ".044")
    low = (tail(".797", ".705", 5, 4, "1.828", ".034")
           + tail(".030", ".0232", 5, 1, "2.345", ".0097")
           + mills(".1", ".05", 1, 4))
    high_r = mills(".797", ".622", 4, "3.65")
    high_q = mills(".16", ".1", 1, 4)
    mixed_q = tail(".0232", ".0192", 5, 1, "1.727", ".0423")
    fourth = max(mills(".54", ".308", 1, 4), mills(".924", ".54", 1, 4))
    bounds = (c1, low, high_r + high_q + fourth, high_r + mixed_q + fourth)
    print("Error by branch", list(map(float, bounds)))
    worst = max(bounds)
    for r, q, v, answer in [(".894", "0", "0", 6), (".705",".03","0",5),
                            (".622",".16",".308",7), (".622",".16",".924",6),
                            (".622",".0192",".308",6), (".622",".0192",".924",5)]:
        check(count_rule(F(r), F(q), F(v)) == answer)
    check(worst < F(".044"))
    print("Modified rule, eight families, error upper bound", float(worst))
    # The three-preparation rule uses two late reads and reports seven if R < .797 and Q >= .1.
    wrong = 1 - high_r - mills(".16", ".1", 2, 5)
    check(wrong > F(".9998"))
    print("Original rule, steep contrast 2, lower bound on probability of seven", float(wrong))


def fixed_physical_thresholds():
    """Check all four preparations after changing only the physical Ovol2 decay rate."""
    rate = F(47, 50)
    m = iv.EMT(CENTERS[0], F(0), 15)
    check([e for e, i in enumerate(iv.SOURCE) if i == 3] == [1, 9])
    for e in (1, 9):
        m.threshold[e] = m.threshold[e] * iv.enclose(rate)
    check(walls(m) == walls(iv.EMT(CENTERS[0], F(0), 15)))
    check(counts(m) == (15, (1, 3, 2)))
    windows = [("1 1 .25 .2 .75 .2", 12, 14), ("1 1 .25 .2 .75 2", 12, 14),
               (THIRD, 88, 96), (FOURTH, 88, 96)]
    control, high, third, fourth = [
        hull(*(tube[4] for tube in trace(m, start, a, b, 16, rate)))
        for start, a, b in windows]
    r, q, v = high / control, third / control, fourth / control
    check(r.hi < F(".595")*SCALE and q.lo > F(".153")*SCALE and v.hi < F(".290")*SCALE)
    check(count_rule(F(".595"), F(".153"), F(".290")) == 7)
    error = mills(".797", ".595", 4, 4) + mills(".153", ".1", 1, "3.8") + mills(".54", ".29", 1, 5)
    check(error < F(".001"))
    print("Physical Ovol2 decay multiplier 0.94, six sinks, R, Q, V", r, q, v,
          "probability of reporting seven exceeds", float(1 - error))


def ninth_family():
    """Two points in the low-exponent contrast 2 box with different counts."""
    center = CENTERS[2]
    check(len(walls(iv.EMT(center, F(".003")))) == 87)
    up = {5, 17, 18, 29, 30, 31}
    down = {2, 4, 14, 15, 16, 27, 28}
    for r, answer in [("0", (9, (1, 1, 2))), (".003", (11, (1, 2, 2)))]:
        point = [x * iv.exponential(F(r) * (int(j in up) - int(j in down)))
                 for j, x in enumerate(center)]
        m = system(point, "0", "6.25", "6.25")
        check(counts(m) == answer)
        print("Contrast 2 at d=6.25, log displacement", r, "roots and marker counts", answer)
    # The segment is connected. Continuity of finite-schedule means gives arbitrarily
    # close laws with different counts for any fixed positive noise.


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the calculations.")
    historical()
    fourth_preparation()
    verify_estimates()
    marker_comparison()
    errors()
    fixed_physical_thresholds()
    ninth_family()
    obstruction()
    families()
