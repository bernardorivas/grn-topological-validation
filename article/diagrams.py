"""Check the AR and EMT diagrams in Figures 6 and 8 and Table 5 against the saved models."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx

from v3 import DATA, RESULTS
from v3.emt.verify import ACTIVATE, INCOMING, SOURCE
from v3.graphs import graph, same_graph

TIKZ = Path(__file__).with_name("tikz")


def ar_orders():
    """Reconstruct each panel of Figure 6 and compare the full and restricted orders."""
    archive = json.loads((RESULTS / "graphs.json").read_text())["mixed-2"]
    source = (TIKZ / "orders.tex").read_text()
    common, specific = source.split(r"\ifnum\region=712\relax")
    panels = specific.split(r"\fi")[0].split(r"\else")
    # The loop over source/target pairs draws the black arrows in both panels.
    shared = re.findall(r"\b([A-Z]+)/([A-Z]+)\b", common)
    vertices = re.findall(r"\\node\[(?:apex|middle|vertex)\] \(([A-Z]+)\).*?\{\$([012])\$\};", common)
    assert len(vertices) == 9 and len(shared) == 10
    for region, panel in zip(("712", "1492"), panels, strict=True):
        drawn = nx.DiGraph()
        for v, d in vertices:
            drawn.add_node(v, rank=tuple(int(j == int(d)) for j in range(3)))
        if r"\node[zero] (Z)" in panel:
            drawn.add_node("Z", rank=(0, 0, 0))
        drawn.add_edges_from(shared)
        drawn.add_edges_from(re.findall(r"\\draw\[throughzero\] \(([A-Z]+)\) -- \(([A-Z]+)\);", panel))
        assert same_graph(drawn, graph(archive[region])), region
    assert not same_graph(graph(archive["712"]), graph(archive["1492"]))
    assert same_graph(graph(archive["712"], drop=True), graph(archive["1492"], drop=True))
    print("Figure 6. Regions 712 and 1492 have different full graphs and the same nonzero-rank order.")


def emt_network():
    """Match the signed edges and the two highlighted contrasts in Table 5."""
    source = (TIKZ / "emt-network.tex").read_text()
    symbols = "TMSOZR"  # TGF beta, miR200, Snail1, Ovol2, Zeb1, miR34a
    target = {e: i for i, edges in enumerate(INCOMING) for e in edges}
    draws = re.findall(r"\\draw\[(activation|repression)(.*?)\s*;\s*% (\d+)", source, re.DOTALL)
    assert [int(index) for _, _, index in draws] == list(range(len(SOURCE)))
    for effect, path, index in draws:
        e = int(index)
        assert effect == ("activation" if e in ACTIVATE else "repression")
        assert re.findall(r"([A-Z])\.", path) == [symbols[SOURCE[e]], symbols[target[e]]]
        assert re.findall(r"\{(C[12])\}", path) == {3: ["C2"], 10: ["C1"]}.get(e, [])
    print("Table 5. Verified all 13 signed edges and the two contrast labels.")


def emt_orders():
    """Check every rank and cover in Figure 8 using the earlier fit with Snail1 hidden."""
    case = ("contrast-2", "3h", "hidden", "0", "fast-ls")
    keys = ("point", "design", "arm", "seed", "front")
    with (DATA / "emt-fits.csv").open(newline="") as stream:
        (fit,) = [r for r in csv.DictReader(stream) if tuple(r[k] for k in keys) == case]
    with (RESULTS / "emt/counts.csv").open(newline="") as stream:
        counts = {r["name"]: r for r in csv.DictReader(stream)}
    archive = json.loads((RESULTS / "regions.json").read_text())
    diagram = (TIKZ / "emt-orders.tex").read_text()
    nodes = re.findall(r"\\node\[d([012])[^]]*\] \(([gf])-(\d+)\).*\{\$([012])\$\};", diagram)
    edges = re.findall(r"\\draw\[cover[^]]*\] \(([gf])-(\d+)\) -- \(([gf])-(\d+)\);", diagram)
    assert all(a == b for a, _, b, _ in edges)
    assert all(style == label for style, _, _, label in nodes)
    for panel, region, key, expected in (
        ("g", fit["truth_region"], "generator/contrast-2/15", 5),
        ("f", fit["estimate_region"], "fit/" + "/".join(case), 6),
    ):
        row = counts[key]
        assert (row["d"], row["roots"], row["unstable"], row["hill"]) == ("15", "13", "7", "1/3/2")
        # The full reachability relation must be computed before removing zero-rank vertices.
        order = graph(archive[region], drop=True)
        labels = nx.get_node_attributes(order, "rank")
        assert all(sum(rank) == 1 for rank in labels.values())
        degree = {v: rank.index(1) for v, rank in labels.items()}
        assert Counter(degree.values()) == {0: 6, 1: 6, 2: 1}
        assert sorted((int(v), int(d)) for _, p, v, d in nodes if p == panel) == sorted(degree.items())
        covers = nx.transitive_reduction(order)
        assert sorted((int(v), int(w)) for p, v, _, w in edges if p == panel) == sorted(covers.edges)
        minima = {v for v in order if order.out_degree(v) == 0}
        assert minima == {v for v in order if degree[v] == 0}
        (top,) = [v for v in order if degree[v] == 2]
        reached = len(minima.intersection(order[top]))
        assert reached == expected
        print(
            f"Figure 8. Region {region} has {len(covers.edges)} covers and {reached} minima below degree two."
        )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to check the diagrams.")
    ar_orders()
    emt_network()
    emt_orders()


if __name__ == "__main__":
    main()
