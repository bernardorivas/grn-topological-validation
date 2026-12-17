"""Recompute all EMT interval counts and bounds using the saved decimal inputs."""

import csv
import gzip
import io
import json
import re
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

from .. import DATA as PUBLIC_DATA, OUTPUT, RESULTS
from .verify import (
    ACTIVATE,
    EMT,
    INCOMING,
    MARKERS,
    ONE,
    SCALE,
    SOURCE,
    exponential,
    from_q,
    generators,
    sinks,
    verify,
)

DATA = RESULTS / "emt"
RADIUS = Fraction("1e-5")
TRUTH = {name: labels for name, labels, _ in generators()}


def fit_name(row):
    return "fit/" + "/".join(row[key] for key in ("point", "design", "arm", "seed", "front"))


def read_fits():
    with (PUBLIC_DATA / "emt-fits.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fit_vectors():
    with gzip.open(PUBLIC_DATA / "emt-parameters.csv.gz", "rt", encoding="utf-8", newline="") as f:
        parameters = {fit_name(row): row["q"] for row in csv.DictReader(f)}
    assert len(parameters) == 224
    for fit in read_fits():
        name = fit_name(fit)
        q = json.loads(parameters.pop(name), parse_float=Fraction, parse_int=Fraction)
        row = {
            "name": name,
            "point": fit["point"],
            "switch": fit["EIM"],
            "gate": fit["gate"],
            "outcome": fit["outcome"],
        }
        yield row, from_q(q), 15
    assert not parameters


def vectors():
    for i in range(1, 16):
        for name, eim, center in generators():
            yield (
                {"name": f"generator/{name}/{i}", "point": name, "switch": eim},
                center,
                i,
            )
    for i in range(1, 16):
        for name, _, center in generators(paired=True):
            yield {"name": f"paired/{name}/{i}", "point": name}, center, i
    yield from fit_vectors()
    with gzip.open(DATA / "coordinates.json.gz", "rt", encoding="utf-8") as f:
        extra = json.load(f)
    for row in extra:
        if "q" in row:
            center = from_q(list(map(Fraction, row.pop("q"))))
        else:
            center = [exponential(Fraction(v)) for v in row.pop("u")]
        yield row, center, 15


def sign(a, b):
    return (a.lo > b.hi) - (a.hi < b.lo)


def sides(state, thresholds):
    return [sign(state[i], t) for i, t in zip(SOURCE, thresholds)]


def switching(model):
    """Check all 87 comparisons and enumerate the open cells containing a focal point."""
    orders = []
    comparisons = []
    level_signs = {}
    for i, edges in enumerate(INCOMING):
        out = [k for k, j in enumerate(SOURCE) if j == i]
        comparisons.extend(
            sign(model.threshold[a], model.threshold[b])
            for a, b in combinations(out, 2)
        )
        orders.append(sorted(out, key=lambda e: model.threshold[e].lo))
        for mask in product((-1, 1), repeat=len(edges)):
            p = model.base[i]
            for e, b in zip(edges, mask):
                if (b > 0) == (e in ACTIVATE):
                    p = p * (ONE + model.gain[e])
            for e in out:
                level_signs[mask, e] = sign(p, model.threshold[e])
                comparisons.append(level_signs[mask, e])
    assert len(comparisons) == 87 and 0 not in comparisons
    cells = []
    for loc in product(*(range(len(order) + 1) for order in orders)):
        signs = [None] * 13
        for rank, order in zip(loc, orders):
            for j, e in enumerate(order):
                signs[e] = 1 if j < rank else -1
        if all(
            level_signs[tuple(signs[k] for k in INCOMING[j]), e] == signs[e]
            for e, j in enumerate(SOURCE)
        ):
            markers = "".join("+" if signs[k] > 0 else "-" for k in MARKERS)
            cells.append(
                {
                    "cell": " ".join(map(str, loc)),
                    "markers": markers,
                    "label": {"++--": "E", "--++": "M"}.get(markers, "I"),
                }
            )
    return comparisons, cells


def check_crossing(row, center, signs_at_fit):
    label = row["name"].split("/")[-1]
    edge = int(re.search(r"T__(\d+)", label).group(1))
    direction = 1 if label.startswith("T__") else -1
    for side in (-1, 1):
        params = center.copy()
        params[19 + edge] = params[19 + edge] * exponential(
            Fraction(direction * side, 10**6)
        )
        signs, cells = switching(EMT(params, Fraction(0)))
        assert sum(a != b for a, b in zip(signs, signs_at_fit)) == int(side == 1)
        if row["switch"] != row["neighbor"]:
            assert any(
                c["cell"] == "0 2 0 0 1 1" and c["label"] == "I" for c in cells
            ) == (side == -1)
        count = Counter(c["label"] for c in cells)
        expected = row["switch"] if side == -1 else row["neighbor"]
        assert "/".join(str(count[t]) for t in "EIM") == expected


def cell_details(model, state, label):
    """Verify that the sink is in an open switching cell containing its focal point."""
    signs = sides(state, model.threshold)
    assert 0 not in signs
    focal = []
    for i, edges in enumerate(INCOMING):
        p = model.base[i]
        for e in edges:
            if (signs[e] > 0) == (e in ACTIVATE):
                p = p * (ONE + model.gain[e])
        focal.append(p)
    assert sides(focal, model.threshold) == signs
    cell = tuple(sum(s > 0 for j, s in zip(SOURCE, signs) if j == i) for i in range(6))
    markers = "".join("+" if signs[k] > 0 else "-" for k in MARKERS)
    return {"cell": " ".join(map(str, cell)), "markers": markers, "label": label}


def check_pair(src, dst, ratio):
    """Check a bijection of sink boxes, comparing coordinates in both directions."""
    assert len(src) == len(dst) == 6
    changes = 0
    used = set()
    for x, source_label in src:
        [j] = [
            j
            for j, (y, _) in enumerate(dst)
            if all(
                max(a.hi * ratio.denominator, b.hi * ratio.denominator)
                < min(a.lo * ratio.numerator, b.lo * ratio.numerator)
                for a, b in zip(x, y)
            )
        ]
        used.add(j)
        y, m = dst[j]
        if source_label != m:
            changes += 1
            assert (source_label, m) == ("I", "E")
            for state in (x, y):
                s, z = state[2], state[4]
                assert 10387 * SCALE < 100000 * s.lo and 100000 * s.hi < 10388 * SCALE
                assert 3122 * SCALE < 100000 * z.lo and 100000 * z.hi < 3123 * SCALE
    assert len(used) == 6 and changes == 1


def labels_for_center(center, radius):
    model = EMT(center, radius)
    boxes, _ = verify(model)
    return list(sinks(model, boxes))


def check_centers(pa, pb):
    """Two sets of reduced coefficients differ by less than 10^-10 in each log coordinate."""
    lower = exponential(Fraction("1e-10")).lo
    for a, b in zip(pa, pb):
        assert max(a.hi, b.hi) * SCALE < min(a.lo, b.lo) * lower


def run():
    results, cells, matches = [], [], {}
    paircenters = {}
    switches = {}
    for row, center, d in vectors():
        name = row["name"]
        model = EMT(center, RADIUS, d)
        boxes, visits = verify(model)
        frequency = Counter(k for _, _, k in boxes)
        counts = "/".join(str(frequency[t]) for t in "EIM")
        results.append(
            {
                "name": name,
                "point": row["point"],
                "d": d,
                "log_radius": "1e-5",
                "boxes": visits,
                "roots": len(boxes),
                "unstable": frequency["unstable"],
                "hill": counts,
                "switch": row.get("switch", ""),
                "neighbor": row.get("neighbor", ""),
                "gate": row.get("gate", ""),
                "outcome": row.get("outcome", ""),
            }
        )
        is_anchor = name.startswith("generator/") and d == 15
        is_accepted = row.get("outcome", "").startswith("certified")
        if is_anchor or is_accepted:
            assert counts == TRUTH[row["point"]]
            labels = list(sinks(model, boxes))
            loc = [cell_details(model, state, label) for state, label in labels]
            assert len({r["cell"] for r in loc}) == len(loc)
            signs, open_cells = switching(model)
            assert sorted(loc, key=lambda x: x["cell"]) == open_cells
            if is_anchor:
                switches[row["point"]] = signs
            else:
                assert signs == switches[row["point"]]
            cells.extend(dict(name=name, **r) for r in open_cells)
            if is_anchor and row["point"] == "contrast-1":
                matches[name] = labels
        if name.startswith("paired/") and d == 15:
            paircenters[row["point"]] = center
            switching(model)
        if name.startswith("fixed/"):
            check_centers(center, paircenters[row["point"]])
            switching(model)
        if name in ("paired/contrast-1/15", "fixed/paired_contrast-1"):
            matches[name] = list(sinks(model, boxes))
        if name.startswith("wall/"):
            check_crossing(row, center, switches[row["point"]])
            assert counts == TRUTH[row["point"]]
            if row["switch"] != row["neighbor"]:
                assert "T__7 < L__10*L__8*U__9" in name
                [affected] = [
                    state
                    for state, label in sinks(model, boxes)
                    if label == "I"
                    and "".join(
                        "+" if sides(state, model.threshold)[k] > 0 else "-"
                        for k in MARKERS
                    )
                    == "+---"
                ]
                signs = sides(affected, model.threshold)
                assert 0 not in signs
                assert tuple(
                    sum(b > 0 for j, b in zip(SOURCE, signs) if j == i)
                    for i in range(6)
                ) == (0, 2, 0, 0, 1, 1)
                ratio = affected[4] / model.threshold[7]
                assert 129 * SCALE < 100 * ratio.lo and 100 * ratio.hi < 131 * SCALE
    for tag in ("paired/contrast-1/15", "fixed/paired_contrast-1"):
        check_pair(matches["generator/contrast-1/15"], matches[tag], Fraction("1.0002"))
    anchor = {key: center for key, _, center in generators()}["contrast-1"]
    check_pair(
        labels_for_center(anchor, Fraction(0)),
        labels_for_center(paircenters["contrast-1"], Fraction(0)),
        Fraction("1.000003"),
    )
    return results, cells


def total(triple):
    return sum(map(int, triple.split("/")))


def summarize(results):
    print(
        "group, fits, same count vector, switching recovered, Hill recovered, both recovered"
    )
    for suffix in (
        "/fast-ls",
        "/fast-ls-oracle",
        "/wendy-wnll-d",
        "corrected/",
        "restart/",
        "late/",
    ):
        selected = [
            r
            for r in results
            if (r["name"].startswith("fit/") and r["name"].endswith(suffix))
            or r["name"].startswith(suffix)
        ]
        for group in ("all", "gated") if suffix == "/fast-ls" else ("all",):
            rows = [r for r in selected if group == "all" or r["gate"] == "1"]
            print(
                suffix,
                group,
                len(rows),
                sum(r["hill"] == r["switch"] for r in rows),
                sum(r["switch"] == TRUTH[r["point"]] for r in rows),
                sum(r["hill"] == TRUTH[r["point"]] for r in rows),
                sum(r["switch"] == r["hill"] == TRUTH[r["point"]] for r in rows),
            )
            print(
                "Difference in total sink counts (Hill minus switching)",
                dict(
                    sorted(
                        Counter(
                            total(r["hill"]) - total(r["switch"]) for r in rows
                        ).items()
                    )
                ),
            )
    print(
        "Equilibrium counts",
        len(results),
        "cases,",
        sum(r["roots"] for r in results),
        "root boxes,",
        sum(r["boxes"] for r in results),
        "search boxes visited",
    )


def check_table(filename, rows):
    path = DATA / filename
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.read_text(encoding="utf-8") != out.getvalue():
        raise AssertionError(f"Recomputed results differ from {path.name}")
    target = OUTPUT / "emt"
    target.mkdir(parents=True, exist_ok=True)
    (target / filename).write_text(out.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the calculations.")
    results, cells = run()
    summarize(results)
    check_table("counts.csv", results)
    check_table("cells.csv", cells)
