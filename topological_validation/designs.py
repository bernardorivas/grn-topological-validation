"""Observation designs and truth-independent optimizer starts."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .datasets import TrajectoryDataset
from .model import RegulatoryModel, RegulatoryParameters


def maximal_production(model: RegulatoryModel, parameters: RegulatoryParameters) -> NDArray[np.float64]:
    """Largest production value of each node: the product over factors of summed ``U``."""

    model.validate_parameters(parameters)
    values = np.ones(model.node_count, dtype=np.float64)
    for node, factors in enumerate(model.logic):
        for factor in factors:
            values[node] *= float(np.sum(parameters.high[list(factor)]))
    return values


def state_box(model: RegulatoryModel, parameters: RegulatoryParameters, *, margin: float = 1.1) -> NDArray[np.float64]:
    """Upper corner of a forward-invariant box ``[0, b]`` enlarged by ``margin``.

    Production never exceeds its maximum, so ``x_i' < 0`` whenever
    ``x_i > max production_i / gamma_i``.  The box sets the range of initial
    conditions; it is the scale of expression levels, not a threshold.
    """

    if margin < 1:
        raise ValueError("margin must be at least one")
    return margin * maximal_production(model, parameters) / parameters.gamma


def latin_hypercube(
    count: int,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    *,
    seed: int,
) -> NDArray[np.float64]:
    """Seeded Latin hypercube sample of ``count`` points in a box."""

    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if count < 1 or lower.shape != upper.shape or np.any(lower >= upper):
        raise ValueError("need count >= 1 and lower < upper")
    rng = np.random.default_rng(seed)
    unit = np.empty((count, lower.size), dtype=np.float64)
    for axis in range(lower.size):
        unit[:, axis] = (rng.permutation(count) + rng.random(count)) / count
    return lower + unit * (upper - lower)


def space_filling_initial_conditions(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    count: int,
    *,
    seed: int,
    lower_fraction: float = 0.05,
    log_scale: bool = False,
    upper_factor: float = 1.0,
) -> NDArray[np.float64]:
    """Latin hypercube initial conditions in ``[lower_fraction b, upper_factor b]``.

    With ``log_scale`` the hypercube is taken in ``log x``, which places
    trajectories near low thresholds without reading them.  ``upper_factor > 1``
    starts trajectories above the forward-invariant box, as after a transient
    overexpression; only such trajectories cross a threshold that lies above
    the maximal production of its source.  The design never reads thresholds,
    so it does not place trajectories on the boundaries that DSGRN uses to
    separate regions.
    """

    box = state_box(model, parameters)
    lower, upper = lower_fraction * box, upper_factor * box
    if log_scale:
        return np.exp(latin_hypercube(count, np.log(lower), np.log(upper), seed=seed))
    return latin_hypercube(count, lower, upper, seed=seed)


def data_informed_starts(
    model: RegulatoryModel,
    gamma: NDArray[np.float64],
    dataset: TrajectoryDataset,
    count: int,
    *,
    seed: int,
) -> NDArray[np.float64]:
    """Seeded multistart in ``(log L, log(U-L), log T)`` from observed data only.

    For an edge ``e`` from ``s`` to ``t``, ``log T_e`` is drawn between the
    10% and 90% quantiles of ``gamma_s x_s``.  The production scale of ``t`` is
    ``P_t = gamma_t`` times the 95% quantile of ``x_t``; with ``k`` factors and
    ``m`` summands in the factor containing ``e``, the edge scale is
    ``s_e = P_t^(1/k) / m``.  Then ``U_e`` is drawn log-uniformly in
    ``[0.5 s_e, 1.5 s_e]`` and ``L_e / U_e`` log-uniformly in ``[0.02, 0.5]``.
    The first start uses the midpoint of every interval.
    """

    if count < 1:
        raise ValueError("count must be positive")
    observed = np.asarray(dataset.observed_states, dtype=np.float64)
    samples = observed.reshape(-1, observed.shape[-1])
    positive = np.where(samples > 0, samples, np.nan)
    edge_count = model.edge_count
    threshold_low = np.empty(edge_count)
    threshold_high = np.empty(edge_count)
    scale = np.empty(edge_count)
    for index, edge in enumerate(model.edges):
        source_values = gamma[edge.source] * positive[:, edge.source]
        threshold_low[index] = np.nanquantile(source_values, 0.10)
        threshold_high[index] = np.nanquantile(source_values, 0.90)
        production = gamma[edge.target] * np.nanquantile(positive[:, edge.target], 0.95)
        factors = model.logic[edge.target]
        factor = next(factor for factor in factors if index in factor)
        scale[index] = production ** (1.0 / len(factors)) / len(factor)
    if not (
        np.all(np.isfinite(threshold_low))
        and np.all(threshold_high > threshold_low)
        and np.all(scale > 0)
    ):
        raise ValueError("observed data do not define positive start ranges")

    lower = np.concatenate([np.full(edge_count, np.log(0.5)), np.full(edge_count, np.log(0.02)), np.log(threshold_low)])
    upper = np.concatenate([np.full(edge_count, np.log(1.5)), np.full(edge_count, np.log(0.5)), np.log(threshold_high)])
    unit = latin_hypercube(max(count - 1, 1), np.zeros(lower.size), np.ones(lower.size), seed=seed)
    unit = np.vstack([np.full(lower.size, 0.5), unit])[:count]
    draws = lower + unit * (upper - lower)
    high = scale * np.exp(draws[:, :edge_count])
    low = high * np.exp(draws[:, edge_count : 2 * edge_count])
    return np.hstack([np.log(low), np.log(high - low), draws[:, 2 * edge_count :]])


__all__ = [
    "data_informed_starts",
    "latin_hypercube",
    "maximal_production",
    "space_filling_initial_conditions",
    "state_box",
]
