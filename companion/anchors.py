"""Repeat the finite trajectory checks in the supplement."""

from itertools import product
import json

import numpy as np
from scipy.integrate import solve_ivp

from . import emt, synthetic
from .results import DATA, NETWORK_LABEL
from topological_validation.distinguishability import region_inequalities
from topological_validation.parameterization import LUTParameterization


def synthetic_hits(key):
    """Try successive exponents until the sampled traces cover the predicted attracting cells."""
    from topological_validation.dsgrn_backend import conley_morse_graph

    backend = synthetic.backend_of(key)
    model, point = backend.model, backend.template
    region = backend.region_index(point)
    q = LUTParameterization(model, point).encode(point)
    ratios = [np.exp(w.value(q)) for w in region_inequalities(backend, region)]
    d_rule = np.log(19.0) / np.log(min(ratios))
    parameter = backend.parameter_graph.parameter(region)
    # attracting Morse nodes and their cells
    morse_graph, stg, graded = conley_morse_graph(parameter)
    cc = stg.cubical_complex
    cells_of = {}
    for cell in stg.digraph.vertices():
        cells_of.setdefault(graded.value(cell), []).append(stg.blowup2cubical(cell))
    sinks = [v for v in morse_graph.vertices() if not list(morse_graph.adjacencies(v))]
    levels = {
        i: sorted(point.theta[e] for e, edge in enumerate(model.edges) if edge.source == i)
        for i in range(model.node_count)
    }
    bmax = [
        1.1 * np.prod([sum(point.high[e] for e in f) for f in factors]) / point.gamma[i]
        for i, factors in enumerate(model.logic)
    ]

    def interval(i, coord, extent):
        grid = [0.0] + list(levels[i]) + [bmax[i]]
        return (grid[coord], grid[coord + 1]) if extent else (grid[coord], grid[coord])

    def inside(x, v):
        for c in cells_of[v]:
            coords, shape = cc.coordinates(c), cc.cell_shape(c)
            ok = True
            for i in range(model.node_count):
                lo, hi = interval(i, coords[i], shape & (1 << i))
                if not (lo / 1.03 <= x[i] <= hi * 1.03):  # 3% relative tolerance at each face
                    ok = False
                    break
            if ok:
                return True
        return False

    E = model.edge_count
    steep = float(np.ceil(d_rule))
    while True:
        simulated = point.copy()
        simulated.hill_exponent = np.full(E, steep)
        rhs = lambda t, x: model.rhs(t, np.maximum(x, 1e-12), simulated, "hill")
        rng = np.random.default_rng(1)
        if model.node_count == 2:
            grid = [np.linspace(0.02 * b, b, 12) for b in bmax]
            starts = np.array(list(product(*grid)))
        else:
            starts = np.exp(
                rng.uniform(
                    np.log(1e-3 * np.array(bmax)), np.log(np.array(bmax)), size=(120, model.node_count)
                )
            )
        for v in sinks:
            for c in cells_of[v]:
                coords, shape = cc.coordinates(c), cc.cell_shape(c)
                if shape == 2**model.node_count - 1:
                    mid = np.array(
                        [
                            np.sqrt(
                                max(interval(i, coords[i], 1)[0], 1e-3 * bmax[i])
                                * interval(i, coords[i], 1)[1]
                            )
                            for i in range(model.node_count)
                        ]
                    )
                    starts = np.vstack([starts, model.rhs(0.0, mid, point, "switching") + point.gamma * mid])
        horizon = 80.0
        trajectories = [
            solve_ivp(rhs, (0, horizon), x0, max_step=0.05, rtol=1e-8, atol=1e-10).y for x0 in starts
        ]
        outcome = []
        for y in trajectories:
            tail = y[:, y.shape[1] * 3 // 4 :]
            oscillates = np.max(np.ptp(np.log(np.maximum(tail, 1e-12)), axis=1)) > 0.05
            hits = [
                v
                for v in sinks
                if (
                    all(inside(tail[:, k], v) for k in range(0, tail.shape[1], max(1, tail.shape[1] // 20)))
                    if oscillates
                    else inside(y[:, -1], v)
                )
            ]
            outcome.append((oscillates, hits[0] if hits else None, y[:, -1]))
        realized = {v: sum(1 for _, h, _ in outcome if h == v) for v in sinks}
        unexplained = sum(1 for _, h, _ in outcome if h is None)

        if (all(realized[v] > 0 for v in sinks) and unexplained == 0) or steep >= 60:
            break
        steep = float(np.ceil(steep * 1.5))
    return int(steep), sorted(realized.values()), unexplained


def grounded_hits():
    """Count the endpoint boxes of 400 random starts and seven switching focal points."""
    model, point, _ = emt.network()
    upper = np.array(
        [
            1.1
            * np.prod([point.high[j] for j, edge in enumerate(model.edges) if edge.target == i])
            / point.gamma[i]
            for i in range(model.node_count)
        ]
    )
    levels = [np.sort(point.theta[model.sources == i]) for i in range(model.node_count)]
    random = np.random.default_rng(2).uniform(
        np.log(1e-3 * upper), np.log(upper), size=(400, model.node_count)
    )
    focal = emt.initial_conditions()[:28:4]

    def rhs(t, x):
        x = np.maximum(x, 1e-12)
        powers = (x[model.sources] / point.theta) ** 15
        rates = np.ones(model.node_count)
        for j, edge in enumerate(model.edges):
            fraction = (powers[j] if edge.activating else 1) / (1 + powers[j])
            rates[edge.target] *= point.low[j] + (point.high[j] - point.low[j]) * fraction
        return rates - point.gamma * x

    counts = {}
    for start in np.vstack([np.exp(random), focal]):
        sol = solve_ivp(rhs, (0, 1000), start, method="LSODA", rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise ArithmeticError(sol.message)
        cell = tuple(int(np.sum(ts < x)) for ts, x in zip(levels, sol.y[:, -1]))
        counts[str(cell)] = counts.get(str(cell), 0) + 1
    return counts


def check():
    for item in json.loads((DATA / "trajectory-checks.json").read_text()):
        name = item["network"]
        if name == "emt":
            assert grounded_hits() == item["hits"]
        else:
            d, counts, outside = synthetic_hits(name)
            assert (d, counts, outside) == (item["d"], sorted(item["hits"]), item["outside"])
        print(NETWORK_LABEL[name], "trajectory counts match", flush=True)


if __name__ == "__main__":
    check()
