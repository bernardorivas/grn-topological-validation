"""Post-fit validation. No selection step uses recovery labels or clean states."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from importlib.metadata import distribution
from itertools import combinations, product
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from topological_validation.distinguishability import coordinates_region
from topological_validation.dsgrn_backend import DSGRNTopologyBackend, nonessential_backend
from topological_validation.identifiability import invariant_log_error
from topological_validation.parameterization import LUTParameterization
from v3 import matched

from .design import FORK, GRIDS, clean, digest, generator, read_inputs, save_json

METHODS = ("LS", "WENDy", "PINN", "Regularized PINN", "PINN (3)", "Regularized PINN (3)")
METRICS = ("region", "graph", "sinks")


def check_fork():
    import DSGRN
    package = distribution("DSGRN")
    metadata = json.loads(package.read_text("direct_url.json") or "{}")
    if (metadata.get("vcs_info", {}).get("commit_id") != FORK or
            "bernardorivas/DSGRN" not in metadata.get("url", "") or
            Path(DSGRN.__file__).resolve() != Path(package.locate_file("DSGRN/__init__.py")).resolve() or
            not hasattr(DSGRN.Blowup, "ConleyMorseGraphFromSTG")):
        raise RuntimeError("Install the pinned faster-dsgrn fork from requirements-fit.txt")
    if not __debug__:
        raise RuntimeError("Interval verification requires Python assertions")


@lru_cache(maxsize=None)
def backend(key):
    model, p, _ = generator(key, "grounded" if key == "emt" else "reference")
    return (nonessential_backend if key == "emt" else DSGRNTopologyBackend)(model, p)


@lru_cache(maxsize=None)
def graph(key, index):
    g = backend(key).morse_graph(index)
    out = nx.DiGraph()
    out.add_nodes_from((v, {"rank": tuple(map(int, g.vertex_label(v)[-1]))}) for v in g.vertices())
    out.add_edges_from(g.edges())
    if not nx.is_directed_acyclic_graph(out):
        raise ValueError("Expected a directed acyclic Morse graph")
    return out


def hill(key, q):
    if key != "emt":
        return matched.hill_counts(key, [matched.logbox(str(float(x))) for x in q])
    iv = matched.iv
    center = iv.from_q([Fraction(float(x)) for x in q])
    boxes, _ = iv.verify(iv.EMT(center, Fraction(0)), label_sinks=False)
    return len(boxes), sum(label == "sink" for _, _, label in boxes)


def margins(model, q):
    """All log production versus threshold and within-source threshold comparisons."""
    low, gap, threshold = np.split(np.asarray(q), 3)
    high = np.logaddexp(low, gap)
    result = {}
    for node, factors in enumerate(model.logic):
        edges = [e for f in factors for e in f]
        outgoing = [e for e, edge in enumerate(model.edges) if edge.source == node]
        for bits in product((0, 1), repeat=len(edges)):
            chosen = dict(zip(edges, bits))
            level = sum(np.logaddexp.reduce([high[e] if chosen[e] else low[e] for e in f])
                        for f in factors)
            for e in outgoing:
                result[f"{node}/p{''.join(map(str,bits))}/T{e}"] = float(level - threshold[e])
        for a, b in combinations(outgoing, 2):
            result[f"{node}/T{a}/T{b}"] = float(threshold[a] - threshold[b])
    return result


def forward(model, p, q, initial, t):
    """Independent integration in log states from the supplied initial states."""
    low, gap, threshold = np.split(np.exp(q), 3)
    sources = model.sources
    slope = p.hill_exponent * np.array([1 if e.activating else -1 for e in model.edges])
    offset = np.log(p.gamma[sources] / threshold)
    def rhs(_, flat):
        z = flat.reshape(initial.shape)
        signals = low + gap * expit(slope * (z[:, sources] + offset))
        production = np.ones_like(z)
        for i, factors in enumerate(model.logic):
            for factor in factors:
                production[:, i] *= signals[:, factor].sum(1)
        # A trial stage can exceed the exponential range. DOP853 rejects a
        # nonfinite step and retries with a shorter one. Check every returned state.
        with np.errstate(over="ignore"):
            return (production * np.exp(-z) - p.gamma).ravel()
    out = solve_ivp(rhs, (t[0], t[-1]), np.log(initial).ravel(), method="DOP853", t_eval=t,
                    rtol=1e-10, atol=1e-12)
    if not out.success or not np.isfinite(out.y).all():
        raise ArithmeticError(out.message)
    return out.y.reshape(*initial.shape, len(t)).transpose(0, 2, 1)


@lru_cache(maxsize=None)
def target(key, point):
    model, truth, _ = generator(key, point)
    q = LUTParameterization(model, truth).encode(truth)
    region = coordinates_region(backend(key), q)
    if region is None:
        raise ValueError("Generating region missing")
    return q, region, hill(key, q)[1], margins(model, q)


def evaluate(case, q):
    key, point = case.key, case.point
    model, truth, initial = generator(key, point)
    ref, region, count, reference = target(key, point)
    values = margins(model, q)
    signed = {k: float(np.sign(reference[k]) * v) for k, v in values.items()}
    row = dict(E=invariant_log_error(model, q, ref, floor_fraction=0.),
               truth_region=region, truth_count=count, margins=signed,
               region=all(v > 0 for v in signed.values()), graph=None, sinks=None, issues=[])
    index = row["region_id"] = coordinates_region(backend(key), q)
    if index is None:
        row["issues"].append("Region identification failed")
    elif (index == region) != row["region"]:
        raise ValueError("The signed comparisons disagree with the DSGRN index")
    else:
        row["graph"] = nx.is_isomorphic(graph(key, index), graph(key, region),
                                        node_match=lambda a, b: a["rank"] == b["rank"])
    try:
        row["roots"], row["count"] = hill(key, q)
        row["sinks"] = row["count"] == count
    except (ArithmeticError, AssertionError, ValueError) as exc:
        row["issues"].append(f"Hill count unresolved ({exc!r})")
    try:
        z = forward(model, truth, q, initial, GRIDS[case.grid])
        row["trajectory"] = float(np.mean((z - np.log(clean(key, point, case.grid)))**2)**.5)
    except (ArithmeticError, ValueError) as exc:
        row["issues"].append(f"Trajectory unavailable ({exc!r})")
    return row


def selected(results):
    for method in METHODS[:2]:
        record = results[method]
        index = record["selected"]
        rows = record["attempts"]
        if [r["start"] for r in rows[:8]] != list(range(8)):
            raise ValueError("Incomplete proposal log")
        valid = [i for i, r in enumerate(rows) if r["finite"]]
        best = min(valid, key=lambda i: (not rows[i]["converged"], rows[i]["objective"]), default=None)
        if index != best:
            raise ValueError("Incorrect endpoint selection")
        if index is None:
            yield method, None, "failed", None
        else:
            row = rows[index]
            yield method, row, "converged" if row["converged"] else "fallback", row["start"]
    pinn = results["PINN"]
    if len(pinn["screen"]) != 8:
        raise ValueError("Incomplete PINN screen")
    order = sorted((i for i, r in enumerate(pinn["screen"]) if r["score"] is not None),
                   key=lambda i: pinn["screen"][i]["score"])[:3]
    if order != pinn["order"]:
        raise ValueError("Incorrect PINN screening order")
    for method, k, key in zip(METHODS[2:], (1, 1, 3, 3), ("plain", "restore") * 2, strict=True):
        if len(pinn[key]) != len(order):
            raise ValueError("Missing refinement record")
        pool = [(r["score"], i) for i, r in enumerate(pinn[key][:k]) if r["q"] is not None]
        if not pool:
            yield method, None, "failed", None
        else:
            _, i = min(pool)
            yield method, pinn[key][i], "fixed schedule", order[i]


def score_case(directory, case):
    sha = digest(directory / "input/manifest.json")
    m, t, x, _ = read_inputs(directory / "input")
    record = json.loads((directory / "case.json").read_text())
    if record["case"] != asdict(case) or sha != record["sha256"]:
        raise ValueError("Input checksum mismatch")
    files = {name: directory / f"{name}.json" for name in ("PINN", "LS", "WENDy")}
    hashes = {k: digest(path) for k, path in files.items()}
    results = {k: json.loads(path.read_text()) for k, path in files.items()}
    if case.seed >= 86_000_000 and any("dev_optimizer" in record for record in results.values()):
        raise ValueError("A development solver cannot enter the evaluation panel")
    if any(record["sha256"] != sha for record in results.values()) or m["case"] != case.key:
        raise ValueError("Unpaired fits")
    path = directory / "scores.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["inputs"] == hashes:
            return saved["rows"]
    measurements, rows = {}, []
    for method, result, status, start in selected(results):
        row = dict(case=case.name, key=case.key, point=case.point, grid=case.grid, sigma=case.sigma,
                   seed=case.seed, method=method, status=status, start=start, sha256=sha,
                   region=None, graph=None, sinks=None, issues=[])
        if result:
            q = tuple(result["q"])
            if q not in measurements:
                measurements[q] = evaluate(case, q)
            row.update(measurements[q])
            row["issues"] = list(row["issues"])
            if method == "LS":
                model, truth, _ = generator(case.key, case.point)
                initial = np.exp(result["log_initial_conditions"])
                try:
                    z = forward(model, truth, q, initial, t)
                    value = .5 * np.sum((z - np.log(x))**2)
                    row["independent_loss"] = float(value)
                    row["scaled_discrepancy"] = float(abs(value - result["objective"]) / max(1, value))
                    if row["scaled_discrepancy"] > 1.e-6:
                        row["issues"].append("Independent LS score discrepancy")
                except (ArithmeticError, ValueError) as exc:
                    row["issues"].append(f"Independent LS check failed ({exc!r})")
        rows.append(row)
    save_json(path, dict(inputs=hashes, rows=rows))
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row if k != "margins"))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report(root, cases, suffix=""):
    check_fork()
    rows = []
    timings = []
    for case in cases:
        directory = root / case.name
        rows.extend(score_case(directory, case))
        for method in ("LS", "WENDy", "PINN"):
            result = json.loads((directory / f"{method}.json").read_text())
            timings.append(dict(case=case.name, method=method, seconds=result["seconds"],
                                **result.get("times_by_stage", {})))
        print("Scored", case.name, flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["key"], row["grid"], row["sigma"], row["method"]].append(row)
    summary = []
    for (key, grid, sigma, method), data in groups.items():
        r = dict(key=key, grid=grid, sigma=sigma, method=method, N=len(data))
        for metric in METRICS:
            r[metric] = sum(row[metric] is True for row in data)
        r["failed"] = sum(row["status"] == "failed" for row in data)
        r["fallback"] = sum(row["status"] == "fallback" for row in data)
        r["with_issues"] = sum(bool(row["issues"]) for row in data)
        for col in ("E", "trajectory"):
            values = [row[col] for row in data if col in row]
            r[f"n_{col}"] = len(values)
            if values:
                r[f"median_{col}"] = float(np.median(values))
                r[f"p90_{col}"] = float(np.quantile(values, .9))
        summary.append(r)
    write_csv(root / f"cases{suffix}.csv", rows)
    write_csv(root / f"cost{suffix}.csv", timings)
    write_csv(root / f"summary{suffix}.csv", summary)
    pairs = []
    for key, grid, sigma in dict.fromkeys(k[:3] for k in groups):
        for first, second in combinations(METHODS, 2):
            a, b = ({r["case"]: r for r in groups[key, grid, sigma, m]} for m in (first, second))
            if a.keys() != b.keys() or any(a[k]["sha256"] != b[k]["sha256"] for k in a):
                raise ValueError("Unpaired outcomes")
            for metric in METRICS:
                outcomes = [(a[k][metric] is True, b[k][metric] is True) for k in a]
                pairs.append(dict(key=key, grid=grid, sigma=sigma, first=first, second=second,
                                  outcome=metric, N=len(outcomes), first_only=outcomes.count((True, False)),
                                  second_only=outcomes.count((False, True))))
    write_csv(root / f"paired{suffix}.csv", pairs)
