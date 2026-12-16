"""E, I, M labels of the attractors of the EMT network, by named marker thresholds.

Each marker of the epithelial and mesenchymal states is compared with one named threshold, the
one through which it acts on the other side of the miR200--Zeb1 switch:

===========  ==========================  ==========  ===========
marker       threshold                   epithelial  mesenchymal
===========  ==========================  ==========  ===========
``miR200``   ``T[miR200 -> Zeb1]``       above       below
``Ovol2``    ``T[Ovol2 -> Zeb1]``        above       below
``Zeb1``     ``T[Zeb1 -> miR200]``       below       above
``Snail1``   ``T[Snail1 -> Zeb1]``       below       above
===========  ==========================  ==========  ===========

An attractor is E when all four markers are on the epithelial side, M when all four are on the
mesenchymal side, and I (intermediate) otherwise.  The ranks of the named thresholds are evaluated separately in each region.

Cells are the cubical cells of ``DSGRN.Blowup.ConleyMorseGraph`` in the network built with
``edge_blowup="none"``: the thresholds of a species, in increasing order, cut its axis into
intervals ``0, 1, ..., m``.  Coordinate ``c`` with the shape bit of that axis set is the open
interval ``c`` (above exactly ``c`` thresholds); with the bit unset it is the ``c``-th threshold itself
(the ``c``-th in increasing order, 1-based; 0 is the lower end of the axis).  A cell on a marker
threshold is on neither side and is never E or M.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, NamedTuple, Sequence


class Marker(NamedTuple):
    """``source`` against the threshold of its edge into ``target``; ``epithelial`` is +1 for above."""

    source: str
    target: str
    epithelial: int


EMT_MARKERS = (
    Marker("miR200", "Zeb1", +1),
    Marker("Ovol2", "Zeb1", +1),
    Marker("Zeb1", "miR200", -1),
    Marker("Snail1", "Zeb1", -1),
)


def threshold_ranks(parameter: Any, network: Any, markers: Sequence[Marker] = EMT_MARKERS) -> dict[int, int]:
    """Axis (node index) of each marker -> 1-based rank of its threshold among those of the node.

    ``parameter`` and ``network`` are the ``DSGRN`` objects of the region; ``order()[i].permutation()``
    lists the outputs of node ``i`` by increasing threshold.
    """

    orders = parameter.order()
    ranks = {}
    for marker in markers:
        axis = network.index(marker.source)
        outputs = list(network.outputs(axis))
        ranks[axis] = list(orders[axis].permutation()).index(outputs.index(network.index(marker.target))) + 1
    return ranks


def side(coordinate: int, on_interval: bool, rank: int) -> int:
    """+1 above, -1 below, 0 on the threshold of the given 1-based rank."""

    if on_interval:
        return 1 if coordinate >= rank else -1
    return 0 if coordinate == rank else (1 if coordinate > rank else -1)


def cell_phenotype(coordinates: Sequence[int], shape: int, ranks: Mapping[int, int],
                   epithelial: Mapping[int, int]) -> str:
    """``"E"``, ``"I"`` or ``"M"`` for one cubical cell (``epithelial`` maps an axis to its E side)."""

    sides = [epithelial[axis] * side(int(coordinates[axis]), bool(shape >> axis & 1), rank)
             for axis, rank in ranks.items()]
    if all(value == 1 for value in sides):
        return "E"
    if all(value == -1 for value in sides):
        return "M"
    return "I"


def epithelial_sides(network: Any, markers: Sequence[Marker] = EMT_MARKERS) -> dict[int, int]:
    return {network.index(marker.source): marker.epithelial for marker in markers}


def attractor_phenotypes(parameter: Any, network: Any, morse_graph: Any, stg: Any, graded: Any) -> list[dict[str, Any]]:
    """One record per stable Morse node (sink): phenotype, cubical cells, and whether some cell lies on a
    marker threshold.  A sink whose cells carry different labels is I."""

    ranks, epithelial = threshold_ranks(parameter, network), epithelial_sides(network)
    complex_ = stg.cubical_complex
    cells_of: dict[Any, list[Any]] = {}
    for cell in stg.digraph.vertices():
        cells_of.setdefault(graded.value(cell), []).append(cell)
    records = []
    for vertex in morse_graph.vertices():
        if list(morse_graph.adjacencies(vertex)):
            continue
        cells = []
        for cell in cells_of.get(vertex, []):
            cubical = stg.blowup2cubical(cell)
            cells.append((list(map(int, complex_.coordinates(cubical))), int(complex_.cell_shape(cubical))))
        labels = {cell_phenotype(coordinates, shape, ranks, epithelial) for coordinates, shape in cells}
        on_marker = any(side(coordinates[axis], bool(shape >> axis & 1), rank) == 0
                        for coordinates, shape in cells for axis, rank in ranks.items())
        records.append({"phenotype": labels.pop() if len(labels) == 1 else "I", "cells": cells[:8],
                        "cell_count": len(cells), "on_marker_threshold": on_marker,
                        "conley_index": list(map(int, morse_graph.vertex_label(vertex)[2]))})
    return records


def phenotype_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(record["phenotype"] for record in records)
    return {name: counts.get(name, 0) for name in ("E", "I", "M")}


__all__ = [
    "EMT_MARKERS",
    "Marker",
    "attractor_phenotypes",
    "cell_phenotype",
    "epithelial_sides",
    "phenotype_counts",
    "side",
    "threshold_ranks",
]
