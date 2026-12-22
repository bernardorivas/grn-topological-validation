"""Variable-projection starts for joint WENDy.

With the thresholds fixed, the production of node ``i`` is a polynomial in
the edge responses ``r_e`` whose coefficients are the identifiable quantities
of ``identifiability``:

``prod_f (A_f + sum_{e in f} G_e r_e) = sum_S c_S prod_{e in S} r_e``,

where ``S`` picks at most one edge from each factor.  Treating the ``c_S`` as
free coefficients (a relaxation for nodes with several factors), the weak form

``V Lambda_i(x) = gamma_i V x_i - V' x_i``

is linear least squares in ``c``.  The cost of node ``i`` depends only on the
thresholds of its input edges, so the thresholds are searched node by node on
a grid of dimension ``|in(i)|``, the best grid points are refined, and each
candidate is mapped back to ``(log L, log(U-L), log T)`` with the gauge fixed
(equal factor scales, equal split of ``A_f`` inside a sum factor).  The
procedure reads only the observed data, the network, ``gamma``, and the Hill
exponents.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, nnls

from .model import RegulatoryModel
from .weak_form import build_bump_test_functions


def _monomials(factors):
    """Subsets choosing at most one edge per factor, as tuples of edges."""

    return [tuple(edge for edge in choice if edge is not None) for choice in product(*[(None, *f) for f in factors])]


class NodeProfile:
    """Weak linear least squares for one node as a function of its thresholds."""

    def __init__(self, model, node, observed, times, gamma, hill_exponent, test_functions):
        self.model = model
        self.node = node
        self.factors = model.logic[node]
        self.edges = [edge for factor in self.factors for edge in factor]
        self.monomials = _monomials(self.factors)
        self.gamma = gamma
        self.exponent = {edge: hill_exponent[edge] for edge in self.edges}
        self.states = observed  # (trajectories, time, nodes)
        self.V = test_functions.V
        self.Vp = test_functions.Vp
        x_i = observed[:, :, node]
        self.target = (gamma[node] * x_i @ self.V.T - x_i @ self.Vp.T).reshape(-1)
        self.sources = {edge: model.edges[edge].source for edge in self.edges}

    def responses(self, edge, threshold_product):
        source = self.sources[edge]
        theta = threshold_product / self.gamma[source]
        values = np.clip(self.states[:, :, source], 1e-12, None)
        active = 1.0 / (1.0 + (theta / values) ** self.exponent[edge])
        return active if self.model.edges[edge].activating else 1.0 - active

    def design(self, thresholds):
        response = {edge: self.responses(edge, thresholds[position]) for position, edge in enumerate(self.edges)}
        columns = np.empty((len(self.monomials),) + self.states.shape[:2])
        for index, monomial in enumerate(self.monomials):
            column = np.ones(self.states.shape[:2])
            for edge in monomial:
                column = column * response[edge]
            columns[index] = column
        # (monomial, trajectory, time) -> (trajectory * test function, monomial)
        projected = np.einsum("km,atm->tka", self.V, columns)
        return projected.reshape(-1, len(self.monomials))

    def solve(self, thresholds):
        Phi = self.design(thresholds)
        coefficients, *_ = np.linalg.lstsq(Phi, self.target, rcond=None)
        residual = Phi @ coefficients - self.target
        return float(residual @ residual), coefficients

    def structured_fit(self, thresholds, sweeps: int = 60, tolerance: float = 1e-10):
        """Alternating nonnegative least squares for ``prod_f (A_f + sum G_e r_e)``.

        With the other factors fixed, the weak form is linear in one factor's
        ``(A_f, G_e)``, so each step is a small NNLS problem.  Returns per-edge
        ``(L, G, T)`` with the gauge fixed (equal factor maxima, equal split of
        ``A_f`` inside a sum factor) and the weak residual cost.
        """

        response = {edge: self.responses(edge, thresholds[position]) for position, edge in enumerate(self.edges)}
        shape = self.states.shape[:2]
        values = [np.concatenate([[1.0], np.ones(len(factor))]) for factor in self.factors]

        def factor_value(index):
            factor = self.factors[index]
            total = np.full(shape, values[index][0])
            for position, edge in enumerate(factor):
                total = total + values[index][1 + position] * response[edge]
            return total

        def project(field):
            return (field @ self.V.T).reshape(-1)

        previous = np.inf
        for _ in range(sweeps):
            for index, factor in enumerate(self.factors):
                others = np.ones(shape)
                for other in range(len(self.factors)):
                    if other != index:
                        others = others * factor_value(other)
                columns = [project(others)] + [project(others * response[edge]) for edge in factor]
                values[index], _ = nnls(np.column_stack(columns), self.target)
            fitted = np.ones(shape)
            for index in range(len(self.factors)):
                fitted = fitted * factor_value(index)
            residual = project(fitted) - self.target
            cost = float(residual @ residual)
            if np.isfinite(previous) and previous - cost <= tolerance * max(previous, 1e-300):
                break
            previous = cost
        maxima = np.array([value.sum() for value in values])
        maxima = np.maximum(maxima, 1e-12)
        common = float(np.exp(np.mean(np.log(maxima))))
        result = {}
        for index, factor in enumerate(self.factors):
            scaled = values[index] * common / maxima[index]
            floor = 1e-6 * common
            for position, edge in enumerate(factor):
                result[edge] = (
                    max(scaled[0] / len(factor), floor),
                    max(scaled[1 + position], floor),
                    thresholds[self.edges.index(edge)],
                )
        return cost, result

    def coordinates(self, thresholds, coefficients):
        """Map coefficients to per-edge ``(L, G)`` with the gauge fixed."""

        index = {monomial: position for position, monomial in enumerate(self.monomials)}
        base = max(coefficients[index[()]], 1e-6 * max(abs(coefficients).max(), 1e-12))
        k = len(self.factors)
        scale = base ** (1.0 / k)
        values = {}
        for factor in self.factors:
            for edge in factor:
                gap = coefficients[index[(edge,)]] / base * scale
                gap = max(gap, 1e-3 * scale)
                values[edge] = (scale / len(factor), gap, thresholds[self.edges.index(edge)])
        return values


def profile_starts(
    model: RegulatoryModel,
    observed: NDArray[np.float64],
    times: NDArray[np.float64],
    gamma: NDArray[np.float64],
    hill_exponent: NDArray[np.float64],
    *,
    grid_points: int = 20,
    grid_budget: int = 20_000,
    candidates_per_node: int = 3,
    max_starts: int = 8,
    structured_sweeps: int = 1,
    radii: tuple[int, ...] | None = None,
) -> NDArray[np.float64]:
    """Starts in ``(log L, log(U-L), log T)`` from per-node threshold profiles.

    Earlier studies stopped after one sweep because the first cost was compared with infinity. Preserve that result for historical refits. The matched comparison explicitly allows up to 60 sweeps with a finite previous cost.
    """
    if structured_sweeps < 1:
        raise ValueError("At least one structured sweep is required")

    observed = np.asarray(observed, dtype=np.float64)
    dt = float(times[1] - times[0])
    if radii is None:
        radii = tuple(sorted({max(2, int(round(r / dt))) for r in (0.3, 0.6, 1.2)}))
        radii = tuple(r for r in radii if 2 * r + 1 <= times.size)
    tests = build_bump_test_functions(times, radii, max_per_radius=30, max_test_functions=60)
    samples = observed.reshape(-1, model.node_count)
    per_node = []
    for node in range(model.node_count):
        profile = NodeProfile(model, node, observed, times, gamma, hill_exponent, tests)
        points = max(5, min(grid_points, int(grid_budget ** (1.0 / len(profile.edges)))))
        axes = []
        for edge in profile.edges:
            source = model.edges[edge].source
            values = gamma[source] * samples[:, source]
            low, high = np.quantile(values, [0.02, 0.98])
            axes.append(np.geomspace(max(low, 1e-6), high, points))
        grid = list(product(*axes))
        costs = np.array([profile.solve(np.array(point))[0] for point in grid])
        shape = tuple(len(axis) for axis in axes)
        cube = costs.reshape(shape)
        # Local minima of the grid (no smaller neighbor along any axis).
        minima = []
        for flat in np.argsort(costs):
            index = np.unravel_index(flat, shape)
            neighbors = []
            for axis in range(len(shape)):
                for step in (-1, 1):
                    other = list(index)
                    other[axis] += step
                    if 0 <= other[axis] < shape[axis]:
                        neighbors.append(cube[tuple(other)])
            if all(cube[index] <= value for value in neighbors):
                minima.append(np.array(grid[flat]))
            if len(minima) >= candidates_per_node:
                break
        refined = []
        for point in minima:
            result = minimize(
                lambda z: profile.solve(np.exp(z))[0],
                np.log(point),
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 400},
            )
            thresholds = np.exp(result.x)
            relaxed_cost, _ = profile.solve(thresholds)
            _, structured = profile.structured_fit(thresholds, sweeps=structured_sweeps)
            refined.append((relaxed_cost, structured))
        refined.sort(key=lambda item: item[0])
        per_node.append(refined)

    E = model.edge_count
    combinations = sorted(
        product(*[range(len(options)) for options in per_node]),
        key=lambda choice: sum(per_node[node][option][0] for node, option in enumerate(choice)),
    )[:max_starts]
    starts = []
    for choice in combinations:
        q = np.empty(3 * E)
        for node, option in enumerate(choice):
            for edge, (low, gap, threshold) in per_node[node][option][1].items():
                q[edge], q[E + edge], q[2 * E + edge] = np.log(low), np.log(gap), np.log(threshold)
        starts.append(q)
    return np.array(starts)


__all__ = ["NodeProfile", "profile_starts"]
