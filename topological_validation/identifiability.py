"""Structural non-identifiability of ``(L, U)`` at multi-input nodes.

Write the production of node ``i`` as ``prod_f (A_f + sum_{e in f} G_e s_e)``
with ``A_f = sum_{e in f} L_e`` and ``G_e = U_e - L_e``.  Two changes leave
every production function, and hence every trajectory, unchanged:

- inside one sum factor, ``L_e -> L_e + c`` and ``L_e' -> L_e' - c`` with the
  gaps fixed;
- across two factors of one node, all ``L, G`` of one factor times ``c`` and
  of the other divided by ``c``.

The orbit has dimension ``inputs_i - 1`` at node ``i``.  DSGRN regions depend
only on the production values ``Lambda_i(sigma)`` and on ``T``, so they are
constant on orbits.  Parameter errors and covariances are therefore reported
modulo these directions.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import RegulatoryModel


def gauge_basis(model: RegulatoryModel, coordinates: ArrayLike) -> NDArray[np.float64]:
    """Orthonormal basis of the orbit tangent space at ``q``, shape ``(3E, k)``."""

    q = np.asarray(coordinates, dtype=np.float64)
    E = model.edge_count
    low = np.exp(q[:E])
    vectors = []
    for factors in model.logic:
        for factor in factors:
            for first, second in zip(factor, factor[1:]):
                vector = np.zeros(3 * E)
                vector[first] = 1.0 / low[first]
                vector[second] = -1.0 / low[second]
                vectors.append(vector)
        for left, right in zip(factors, factors[1:]):
            vector = np.zeros(3 * E)
            for edge in left:
                vector[edge] = vector[E + edge] = 1.0
            for edge in right:
                vector[edge] = vector[E + edge] = -1.0
            vectors.append(vector)
    if not vectors:
        return np.zeros((3 * E, 0))
    basis, _ = np.linalg.qr(np.column_stack(vectors))
    return basis


def _complement(basis: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """Orthonormal basis of the orthogonal complement of ``basis``."""

    projector = np.eye(size) - basis @ basis.T
    values, vectors = np.linalg.eigh(projector)
    return vectors[:, values > 0.5]


def _floored_inverse(M: NDArray[np.float64], floor: float) -> NDArray[np.float64]:
    """Inverse with eigenvalues raised to ``floor * max``.

    Directions the data do not inform get a huge, not a zero, variance, so a
    z-score that depends on them is driven to zero rather than inflated.
    """

    values, vectors = np.linalg.eigh(0.5 * (M + M.T))
    top = max(float(np.max(np.abs(values))), np.finfo(float).tiny)
    values = np.maximum(values, floor * top)
    return (vectors / values) @ vectors.T


def gauge_aware_covariances(
    fisher_information: ArrayLike,
    gram: ArrayLike,
    sandwich_middle: ArrayLike,
    basis: NDArray[np.float64],
    *,
    floor: float = 1e-12,
) -> dict[str, NDArray[np.float64]]:
    """Fisher and Eq. 8 covariances on the complement of the gauge directions.

    Gauge directions carry zero variance by construction (DSGRN quantities are
    constant along them); every other direction is inverted with an eigenvalue
    floor.
    """

    F = np.asarray(fisher_information, dtype=np.float64)
    A = np.asarray(gram, dtype=np.float64)
    B = np.asarray(sandwich_middle, dtype=np.float64)
    Q = _complement(basis, F.shape[0])
    fisher = Q @ _floored_inverse(Q.T @ F @ Q, floor) @ Q.T
    A_inverse = _floored_inverse(Q.T @ A @ Q, floor)
    eq8 = Q @ (A_inverse @ (Q.T @ B @ Q) @ A_inverse) @ Q.T
    return {"fisher": 0.5 * (fisher + fisher.T), "eq8": 0.5 * (eq8 + eq8.T)}


def production_signature(
    model: RegulatoryModel, coordinates: ArrayLike, *, floor_fraction: float = 0.0
) -> NDArray[np.float64]:
    """``log Lambda_i(sigma)`` for every node and input pattern, then ``log T``.

    These quantities are constant on gauge orbits and determine the DSGRN
    region.  With ``floor_fraction > 0`` each value is floored at that fraction
    of its node's largest production, so a basal level that the data cannot
    resolve does not dominate a log error.
    """

    q = np.asarray(coordinates, dtype=np.float64)
    E = model.edge_count
    low = np.exp(q[:E])
    levels = np.stack([low, low + np.exp(q[E : 2 * E])])
    values = []
    for factors in model.logic:
        edges = [edge for factor in factors for edge in factor]
        node_values = []
        for pattern in product((0, 1), repeat=len(edges)):
            choice = dict(zip(edges, pattern))
            production = 1.0
            for factor in factors:
                production *= sum(levels[choice[edge], edge] for edge in factor)
            node_values.append(production)
        node_values = np.asarray(node_values)
        values.extend(np.log(np.maximum(node_values, floor_fraction * node_values.max())))
    return np.concatenate([np.asarray(values), q[2 * E :]])


def invariant_log_error(
    model: RegulatoryModel, estimate: ArrayLike, truth: ArrayLike, *, floor_fraction: float = 0.05
) -> float:
    """Largest absolute log-error over floored production values and thresholds."""

    return float(
        np.max(
            np.abs(
                production_signature(model, estimate, floor_fraction=floor_fraction)
                - production_signature(model, truth, floor_fraction=floor_fraction)
            )
        )
    )


__all__ = [
    "gauge_aware_covariances",
    "gauge_basis",
    "invariant_log_error",
    "production_signature",
]
