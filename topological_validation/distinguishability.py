"""Region-level distinguishability of DSGRN parameter estimates.

A DSGRN region is an open set cut out by strict polynomial inequalities
``a_j(L, U, T) < b_j(L, U, T)``.  In the inference coordinates
``q = (log L, log(U-L), log T)`` write ``g_j(q) = log b_j - log a_j``, so the
region is ``{g_j > 0 for all j}``.  For an estimate ``q_hat`` with covariance
``C`` the first-order z-score of inequality ``j`` is

``z_j = g_j(q_hat) / sqrt(grad g_j(q_hat)^T C grad g_j(q_hat))``,

and ``sum_j Phi(-z_j)`` bounds the first-order probability of leaving the
region.  Positivity and ``L < U`` hold identically in these coordinates and
are not counted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import re
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm
import sympy as sp

from .dsgrn_backend import DSGRNTopologyBackend, _import_dsgrn
from .model import RegulatoryModel, RegulatoryParameters


_VARIABLE = re.compile(r"([LUT])\[\s*([^\]]+?)\s*->\s*([^\]]+?)\s*\]")
_JUXTAPOSITION = re.compile(r"(?<=[\w)])\s+(?=[\w(])")


@dataclass(frozen=True, slots=True)
class RegionInequality:
    """One strict inequality ``lower < upper`` of a DSGRN region."""

    lower: str
    upper: str
    value: Callable[[NDArray[np.float64]], float]
    gradient: Callable[[NDArray[np.float64]], NDArray[np.float64]]

    @property
    def label(self) -> str:
        return f"{self.lower} < {self.upper}"


@dataclass(frozen=True, slots=True)
class RegionZScores:
    region_index: int
    labels: tuple[str, ...]
    margins: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    z: NDArray[np.float64]

    @property
    def minimum(self) -> float:
        return float(np.min(self.z))

    @property
    def binding(self) -> str:
        return self.labels[int(np.argmin(self.z))]

    @property
    def union_bound(self) -> float:
        """First-order bound on the probability of leaving the region."""

        return float(min(1.0, np.sum(norm.cdf(-self.z))))


def _edge_lookup(model: RegulatoryModel) -> dict[tuple[str, str], int]:
    return {
        (model.node_names[edge.source], model.node_names[edge.target]): index
        for index, edge in enumerate(model.edges)
    }


def _coordinate_symbols(edge_count: int) -> tuple[sp.Symbol, ...]:
    return sp.symbols(f"q0:{3 * edge_count}", real=True)


@lru_cache(maxsize=None)
def _inequality(edge_count: int, lower_text: str, upper_text: str) -> RegionInequality | None:
    """``lower < upper`` as functions of ``q``; ``None`` for positivity and ``L < U``.  Cached: the
    regions of one network share their inequalities."""

    E = edge_count
    q = _coordinate_symbols(E)
    physical = {}
    for index in range(E):
        physical[f"L__{index}"] = sp.exp(q[index])
        physical[f"U__{index}"] = sp.exp(q[index]) + sp.exp(q[E + index])
        physical[f"T__{index}"] = sp.exp(q[2 * E + index])
    names = {key: sp.Symbol(key, positive=True) for key in physical}
    substitution = {names[key]: expression for key, expression in physical.items()}
    lower = sp.sympify(lower_text, locals=names)
    upper = sp.sympify(upper_text, locals=names)
    if lower == 0:
        return None
    if (
        isinstance(lower, sp.Symbol)
        and isinstance(upper, sp.Symbol)
        and lower.name.startswith("L__")
        and upper.name == "U__" + lower.name[3:]
    ):
        return None
    g = sp.log(upper.subs(substitution)) - sp.log(lower.subs(substitution))
    value_function = sp.lambdify([q], g, "numpy")
    gradient_function = sp.lambdify([q], [sp.diff(g, symbol) for symbol in q], "numpy")
    return RegionInequality(
        lower=str(lower),
        upper=str(upper),
        value=lambda point: float(value_function(np.asarray(point))),
        gradient=lambda point: np.asarray(gradient_function(np.asarray(point)), dtype=np.float64),
    )


def region_inequalities(
    backend: DSGRNTopologyBackend, region_index: int
) -> tuple[RegionInequality, ...]:
    """Parse DSGRN's inequalities for one region into functions of ``q``."""

    model = backend.model
    edges = _edge_lookup(model)

    document = json.loads(backend.parameter_graph.parameter(region_index).inequalities())
    text = document["inequalities"]

    def rename(match: re.Match[str]) -> str:
        kind, source, target = match.groups()
        try:
            return f"{kind}__{edges[(source, target)]}"
        except KeyError as error:
            raise ValueError(f"DSGRN edge {source}->{target} is not in the model") from error

    text = _JUXTAPOSITION.sub("*", _VARIABLE.sub(rename, text))
    inequalities: list[RegionInequality] = []
    seen: set[tuple[str, str]] = set()
    for clause in text.split("&&"):
        chain = [piece.strip() for piece in clause.split("<")]
        for lower_text, upper_text in zip(chain, chain[1:]):
            inequality = _inequality(model.edge_count, lower_text, upper_text)
            if inequality is None or (inequality.lower, inequality.upper) in seen:
                continue
            seen.add((inequality.lower, inequality.upper))
            inequalities.append(inequality)
    if not inequalities:
        raise ValueError("region has no inequalities beyond positivity and L < U")
    return tuple(inequalities)


def _edge_of(symbol: sp.Symbol) -> tuple[str, int]:
    kind, index = symbol.name.split("__")
    return kind, int(index)


def wall_specification(inequality: RegionInequality, coordinates: ArrayLike) -> dict | None:
    """Describe the wall ``g = 0`` by eliminating one threshold coordinate.

    Returns ``None`` for an inequality without a single threshold on one side.
    ``sign`` is +1 when ``coordinates`` satisfy the inequality.
    """

    symbols = {}
    lower = sp.sympify(inequality.lower, locals=symbols)
    upper = sp.sympify(inequality.upper, locals=symbols)

    def is_threshold(expression):
        return isinstance(expression, sp.Symbol) and expression.name.startswith("T__")

    def factors(expression):
        pieces = expression.args if isinstance(expression, sp.Mul) else (expression,)
        result = []
        for piece in pieces:
            terms = piece.args if isinstance(piece, sp.Add) else (piece,)
            if not all(isinstance(term, sp.Symbol) for term in terms):
                raise ValueError(f"unexpected term in {expression}")
            result.append([[_edge_of(term)[1], _edge_of(term)[0]] for term in terms])
        return result

    sign = 1.0 if inequality.value(np.asarray(coordinates, dtype=np.float64)) > 0 else -1.0
    base = {"label": inequality.label, "sign": sign}
    if is_threshold(lower) and is_threshold(upper):
        return base | {"kind": "threshold", "threshold_edge": _edge_of(lower)[1], "other_edge": _edge_of(upper)[1]}
    if is_threshold(upper):
        return base | {"kind": "combination", "threshold_edge": _edge_of(upper)[1], "factors": factors(lower)}
    if is_threshold(lower):
        return base | {"kind": "combination", "threshold_edge": _edge_of(lower)[1], "factors": factors(upper)}
    return None


def region_zscores(
    region_index: int,
    inequalities: tuple[RegionInequality, ...],
    coordinates: ArrayLike,
    covariance: ArrayLike,
) -> RegionZScores:
    point = np.asarray(coordinates, dtype=np.float64)
    C = np.asarray(covariance, dtype=np.float64)
    margins = np.array([item.value(point) for item in inequalities])
    variances = np.array(
        [item.gradient(point) @ C @ item.gradient(point) for item in inequalities]
    )
    errors = np.sqrt(np.maximum(variances, 0.0))
    with np.errstate(divide="ignore"):
        z = np.where(errors > 0, margins / errors, np.sign(margins) * np.inf)
    return RegionZScores(
        region_index=region_index,
        labels=tuple(item.label for item in inequalities),
        margins=margins,
        standard_errors=errors,
        z=z,
    )


def coordinates_region(backend: DSGRNTopologyBackend, coordinates: ArrayLike) -> int | None:
    """DSGRN region of ``q`` without the ramp-width checks of the parameter object."""

    DSGRN = _import_dsgrn()
    model = backend.model
    E = model.edge_count
    q = np.asarray(coordinates, dtype=np.float64)
    if q.shape != (3 * E,) or not np.all(np.isfinite(q)):
        return None
    with np.errstate(over="ignore"):
        low = np.exp(q[:E])
        high = low + np.exp(q[E : 2 * E])
        products = np.exp(q[2 * E :])
    if not (np.all(np.isfinite(high)) and np.all(np.isfinite(products))):
        return None
    shape = (model.node_count, model.node_count)
    L = np.zeros(shape)
    U = np.zeros(shape)
    T = np.zeros(shape)
    for index, edge in enumerate(model.edges):
        L[edge.source, edge.target] = low[index]
        U[edge.source, edge.target] = high[index]
        T[edge.source, edge.target] = products[index]
    try:
        region = int(DSGRN.par_index_from_sample(backend.parameter_graph, L, U, T))
    except (RuntimeError, ValueError):
        return None
    return region if region >= 0 else None


def gaussian_region_pushforward(
    backend: DSGRNTopologyBackend,
    coordinates: ArrayLike,
    covariance: ArrayLike,
    *,
    count: int = 2000,
    seed: int = 0,
) -> Counter:
    """Regions hit by ``count`` draws from ``N(coordinates, covariance)``.

    ``None`` counts draws that DSGRN cannot place in a region.
    """

    mean = np.asarray(coordinates, dtype=np.float64)
    C = np.asarray(covariance, dtype=np.float64)
    values, vectors = np.linalg.eigh(0.5 * (C + C.T))
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    rng = np.random.default_rng(seed)
    draws = mean + rng.standard_normal((count, mean.size)) @ root.T
    return Counter(coordinates_region(backend, draw) for draw in draws)


def threshold_coverage(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    states: ArrayLike,
) -> NDArray[np.float64]:
    """For each edge, the fraction of samples with the source above its threshold."""

    values = np.asarray(states, dtype=np.float64).reshape(-1, model.node_count)
    return np.array(
        [
            float(np.mean(values[:, edge.source] > parameters.theta[index]))
            for index, edge in enumerate(model.edges)
        ]
    )


__all__ = [
    "RegionInequality",
    "RegionZScores",
    "coordinates_region",
    "gaussian_region_pushforward",
    "region_inequalities",
    "region_zscores",
    "threshold_coverage",
    "wall_specification",
]
