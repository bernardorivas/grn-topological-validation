"""Check EMT equilibria, adjacent regions and changes in graph."""

from collections import Counter
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "data"
EXTRA = {"L__0*U__1 < T__6", "L__12*U__11 < T__5"}
FITS = HERE / "emt-fits.csv"
PROFILES = HERE / "emt-profiles.csv"
ORDER = "T__10 < T__11"
KEYS = ("point", "design", "arm", "seed")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def case(row):
    return {key: row[key] for key in KEYS}


def counts(info):
    return "/".join(str(info["phenotypes"][s]) for s in "EIM")


def either_side(labels):
    return set(labels) | {" < ".join(reversed(x.split(" < "))) for x in labels}


def check_model():
    """Check the three generating points and their local Hill equilibria."""
    from itertools import product
    import numpy as np
    from . import emt as c
    from scipy.optimize import root
    from scipy.special import expit
    from topological_validation.dsgrn_backend import DSGRNTopologyBackend

    backend = c.backend()
    model, _, _ = c.network()
    source = np.array([e.source for e in model.edges])
    target = np.array([e.target for e in model.edges])
    signs = np.array([1 if e.activating else -1 for e in model.edges])
    assert len(set(zip(source, target))) == len(source)
    assert all(all(len(f) == 1 for f in terms) for terms in model.logic)
    # The single-cell switching sinks can be recovered directly from the focal points.
    for name, expected in (("grounded", "1/4/2"), ("contrast-1", "0/4/2"), ("contrast-2", "1/3/2")):
        p = c.truth_point(name)
        assert np.all(np.asarray(p.hill_exponent) == 15)
        region = int(backend.region_index(p))
        thresholds = [sorted(p.theta[source == i]) for i in range(len(p.gamma))]

        def residual(y):
            response = expit(15 * signs * (y[source] - np.log(p.theta)))
            jump = p.high - p.low
            h = p.low + jump * response
            value = np.bincount(target, weights=np.log(h)) - np.log(p.gamma) - y
            jac = -np.eye(len(y))
            jac[target, source] += 15 * signs * jump * response * (1 - response) / h
            return value, jac

        cells, errors, eigenvalues = set(), [], []
        phenotypes = Counter()
        for loc in product(*(range(len(ts) + 1) for ts in thresholds)):
            # Pick an interior state to evaluate the constant switching production.
            x = np.array(
                [np.sqrt(([ts[0] / 4] + ts)[j] * (ts + [4 * ts[-1]])[j]) for ts, j in zip(thresholds, loc)]
            )
            start = model.production(x, p, "switching") / p.gamma
            if tuple(int(sum(v > ts)) for v, ts in zip(start, map(np.asarray, thresholds))) != loc:
                continue
            sides = np.sign(start[source] - p.theta)
            epithelial = sides[[8, 9, 3, 10]] * np.array([1, 1, -1, -1])
            phenotypes["E" if min(epithelial) > 0 else "M" if max(epithelial) < 0 else "I"] += 1
            solution = root(residual, np.log(start), jac=True, tol=1e-11)
            value, jac = residual(solution.x)
            cell = tuple(int(sum(y > np.log(ts))) for y, ts in zip(solution.x, thresholds))
            assert cell == loc and cell not in cells
            cells.add(cell)
            errors.append(np.max(abs(value)))
            eigenvalues.append(np.max(np.linalg.eigvals(np.diag(p.gamma) @ jac).real))
        assert "/".join(str(phenotypes[k]) for k in "EIM") == expected
        print(
            name,
            region,
            expected,
            len(cells),
            "roots, largest residual and real part",
            max(errors),
            max(eigenvalues),
            flush=True,
        )
        assert max(errors) < 1e-12 and max(eigenvalues) < -0.028

    base = int(backend.region_index(c.truth_point("grounded")))
    neighbors = c.across(base)
    # The earlier survey mixed full and essential indices. Match regions by inequalities.
    full = backend.parameter_graph
    essential = DSGRNTopologyBackend(model, c.truth_point("grounded")).parameter_graph
    survey = json.loads((HERE / "signature-walls.json").read_text())["emt"]["walls"]
    changing, recorded = set(), set()
    for entry in survey:
        if "graph" not in entry:
            continue
        label = entry["inequality"]
        graph = essential if entry["graph"] == "graph" else full
        assert (
            graph.parameter(entry["region"]).inequalities() == full.parameter(neighbors[label]).inequalities()
        )
        recorded.add(label)
        if not entry["same_signature"]:
            changing.add(label)
    assert set(neighbors) - recorded == EXTRA
    for extra in json.loads((HERE / "emt-extra-neighbors.json").read_text()):
        label = extra["label"]
        assert label in EXTRA and extra["region"] == neighbors[label]
        mode, vertices, _ = extra["signature"]
        count = len(vertices) if mode == "exact" else sum(k for _, k in vertices)
        assert count != 27
        changing.add(label)
        print(label, neighbors[label], count, "vertices")
    assert (len(c.walls(base)), len(neighbors), len(changing)) == (44, 31, 22)
    assert changing == set(c.signature_wall_labels()[1])
    print(
        "Grounded comparisons / mapped flips / graph changes",
        len(c.walls(base)),
        len(neighbors),
        len(changing),
    )
    for i, j, k in ((0, 1, 6), (12, 11, 5)):
        label = f"L__{i}*U__{j} < T__{k}"
        p = c.truth_point("grounded").copy()
        for scale in [1 - 1e-6, 1 + 1e-6]:
            p.low[i] = model.threshold_products(p)[k] * scale / p.high[j]
            assert 0 < p.low[i] < p.high[i]
            assert backend.region_index(p) == (base if scale < 1 else neighbors[label])
