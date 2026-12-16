"""DSGRN adapter and canonical labeled Morse-graph signatures."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations, product
from math import factorial
import re
from typing import Any, Hashable, Mapping

import numpy as np
from numpy.typing import NDArray

from .model import RegulatoryModel, RegulatoryParameters


def _import_dsgrn() -> Any:
    try:
        import DSGRN  # type: ignore[import-untyped]
    except ImportError as error:  # pragma: no cover - environment-specific path
        raise RuntimeError(
            "Install requirements-fit.txt to use the DSGRN topology backend"
        ) from error
    if not hasattr(getattr(DSGRN, "Blowup", None), "ConleyMorseGraphFromSTG"):
        raise RuntimeError("Install the faster-dsgrn revision in requirements-fit.txt for the level-3 rules.")
    return DSGRN


def conley_morse_graph(parameter: Any) -> tuple[Any, Any, Any]:
    """Use the level-3 cubical blowup and its standard transition rules."""
    return _import_dsgrn().Blowup.ConleyMorseGraph(parameter=parameter, level=3)


def canonical_morse_signature(
    morse_graph: Any,
    *,
    exact_permutation_limit: int = 100_000,
) -> Hashable:
    """Canonicalize a DAG using only Conley-index vertex labels.

    DSGRN's internal vertex identifiers and cell counts are deliberately
    ignored.  For modest graphs, all permutations within equal-label groups are
    checked exactly.  A deterministic color-refinement summary is used when the
    exact search would be excessive; that fallback is suitable as a cache key,
    while publication-critical equality should additionally use DSGRN's graph
    isomorphism check.
    """

    vertices = tuple(morse_graph.vertices())
    labels = {
        vertex: tuple(int(value) for value in morse_graph.vertex_label(vertex)[-1])
        for vertex in vertices
    }
    edge_set = {(source, target) for source, target in morse_graph.edges()}
    groups: dict[tuple[int, ...], list[Any]] = defaultdict(list)
    for vertex in vertices:
        groups[labels[vertex]].append(vertex)
    ordered_labels = sorted(groups)
    search_size = 1
    for label in ordered_labels:
        search_size *= factorial(len(groups[label]))

    canonical_labels: list[tuple[int, ...]] = []
    slots: dict[tuple[int, ...], range] = {}
    cursor = 0
    for label in ordered_labels:
        count = len(groups[label])
        slots[label] = range(cursor, cursor + count)
        canonical_labels.extend([label] * count)
        cursor += count

    if search_size <= exact_permutation_limit:
        best_edges: tuple[tuple[int, int], ...] | None = None
        permutation_families = [permutations(groups[label]) for label in ordered_labels]
        for selected in product(*permutation_families):
            mapping: dict[Any, int] = {}
            for label, vertex_order in zip(ordered_labels, selected, strict=True):
                for slot, vertex in zip(slots[label], vertex_order, strict=True):
                    mapping[vertex] = slot
            encoded = tuple(sorted((mapping[a], mapping[b]) for a, b in edge_set))
            if best_edges is None or encoded < best_edges:
                best_edges = encoded
        return ("exact", tuple(canonical_labels), best_edges or ())

    incoming: dict[Any, list[Any]] = {vertex: [] for vertex in vertices}
    outgoing: dict[Any, list[Any]] = {vertex: [] for vertex in vertices}
    for source, target in edge_set:
        outgoing[source].append(target)
        incoming[target].append(source)
    colors: dict[Any, Hashable] = dict(labels)
    for _ in range(len(vertices) + 1):
        descriptors = {
            vertex: (
                labels[vertex],
                tuple(sorted(colors[child] for child in outgoing[vertex])),
                tuple(sorted(colors[parent] for parent in incoming[vertex])),
            )
            for vertex in vertices
        }
        palette = {value: index for index, value in enumerate(sorted(set(descriptors.values())))}
        refined = {vertex: palette[descriptors[vertex]] for vertex in vertices}
        if refined == colors:
            break
        colors = refined
    color_labels = Counter((colors[v], labels[v]) for v in vertices)
    colored_edges = Counter((colors[a], colors[b]) for a, b in edge_set)
    return (
        "color-refinement",
        tuple(sorted(color_labels.items())),
        tuple(sorted(colored_edges.items())),
    )


class DSGRNTopologyBackend:
    """Map continuous network parameters to DSGRN regions and Morse signatures."""

    def __init__(
        self,
        model: RegulatoryModel,
        template: RegulatoryParameters,
        *,
        phenotype_by_region: Mapping[int, Hashable] | None = None,
        connection_by_region: Mapping[int, Hashable] | None = None,
    ) -> None:
        DSGRN = _import_dsgrn()
        self.model = model
        self.template = template.copy()
        self.network = (
            DSGRN.Network(model.network_spec)
            if model.edge_blowup is None
            else DSGRN.Network(model.network_spec, edge_blowup=model.edge_blowup)
        )
        self.parameter_graph = DSGRN.ParameterGraph(self.network)
        self._phenotypes = dict(phenotype_by_region or {})
        self._connections = dict(connection_by_region or {})

    def _coerce(
        self, parameters: RegulatoryParameters | Mapping[str, Any]
    ) -> RegulatoryParameters:
        if isinstance(parameters, RegulatoryParameters):
            self.model.validate_parameters(parameters)
            return parameters
        result = self.template.copy()
        if "low" in parameters:
            result.low = np.asarray(parameters["low"], dtype=np.float64)
        if "high" in parameters:
            result.high = np.asarray(parameters["high"], dtype=np.float64)
        if "gamma" in parameters:
            result.gamma = np.asarray(parameters["gamma"], dtype=np.float64)
        supplied_theta = parameters.get("theta")
        supplied_products = parameters.get("threshold_products")
        if supplied_theta is not None:
            result.theta = np.asarray(supplied_theta, dtype=np.float64)
        if supplied_products is not None:
            products = np.asarray(supplied_products, dtype=np.float64)
            implied_theta = products / result.gamma[self.model.sources]
            if supplied_theta is not None and not np.allclose(
                result.theta, implied_theta, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(
                    "theta and threshold_products encode inconsistent thresholds"
                )
            result.theta = implied_theta
        self.model.validate_parameters(result)
        return result

    def matrices(
        self, parameters: RegulatoryParameters | Mapping[str, Any]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        values = self._coerce(parameters)
        shape = (self.model.node_count, self.model.node_count)
        low = np.zeros(shape, dtype=np.float64)
        high = np.zeros(shape, dtype=np.float64)
        threshold_products = np.zeros(shape, dtype=np.float64)
        products = self.model.threshold_products(values)
        for edge_index, edge in enumerate(self.model.edges):
            low[edge.source, edge.target] = values.low[edge_index]
            high[edge.source, edge.target] = values.high[edge_index]
            threshold_products[edge.source, edge.target] = products[edge_index]
        return low, high, threshold_products

    def region_index(
        self, parameters: RegulatoryParameters | Mapping[str, Any]
    ) -> int | None:
        DSGRN = _import_dsgrn()
        try:
            index = int(
                DSGRN.par_index_from_sample(self.parameter_graph, *self.matrices(parameters))
            )
        except (RuntimeError, ValueError):
            return None
        return index if index >= 0 else None

    @lru_cache(maxsize=None)
    def morse_graph(self, region_index: int) -> Any:
        if not 0 <= region_index < self.parameter_graph.size():
            raise ValueError("region index is outside this parameter graph")
        graph, _, _ = conley_morse_graph(self.parameter_graph.parameter(region_index))
        return graph

    @lru_cache(maxsize=None)
    def morse_signature(self, region_index: int) -> Hashable:
        return canonical_morse_signature(self.morse_graph(region_index))

    def continuation_class(self, region_index: int) -> Hashable | None:
        # Graph isomorphism alone is not a continuation certificate.
        return None

    def connection_signature(self, region_index: int) -> Hashable | None:
        return self._connections.get(region_index)

    def phenotype(self, region_index: int) -> Hashable | None:
        return self._phenotypes.get(region_index)


def nonessential_spec(spec: str) -> str:
    """The network specification with the essential flag dropped from every node (``: M E`` to ``: M``)."""

    lines = [re.sub(r":\s*M\s+E\s*$", ": M", line) for line in spec.splitlines()]
    if any(re.search(r":.*:.*\bE\b\s*$", line) for line in lines):
        raise ValueError("some node keeps an essential flag; only 'M E' is handled")
    return "\n".join(lines) + ("\n" if spec.endswith("\n") else "")


def nonessential_backend(model: RegulatoryModel, template: RegulatoryParameters) -> DSGRNTopologyBackend:
    """Backend on the parameter graph of the same network without essential edges.

    An estimate at which some edge changes no comparison has no index in the graph of a network
    that declares every edge essential (:meth:`DSGRNTopologyBackend.region_index` returns ``None``).
    The parameter of a sample, and so its Morse graph, is the same in both graphs as long as the
    blowup option of the network is the same; indices and adjacency differ.
    """

    DSGRN = _import_dsgrn()
    backend = DSGRNTopologyBackend(model, template)
    spec = nonessential_spec(model.network_spec)
    backend.network = (
        DSGRN.Network(spec) if model.edge_blowup is None else DSGRN.Network(spec, edge_blowup=model.edge_blowup)
    )
    backend.parameter_graph = DSGRN.ParameterGraph(backend.network)
    return backend
