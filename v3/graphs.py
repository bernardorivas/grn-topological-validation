"""Compare level-3 Conley–Morse graphs by directed isomorphism preserving rank labels."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx

from . import DATA, RESULTS
from .matched import METHODS, NOISE, PARAMS, rows


TRUTH_REGIONS = {"toggle": "4", "repressilator": "13", "mixed-2": "712"}


def graph(data, drop=False):
    result = nx.DiGraph()
    result.add_nodes_from((int(v), {"rank": tuple(rank)}) for v, rank in data["ranks"].items())
    assert all(int(v) in result for edge in data["arrows"] for v in edge)
    result.add_edges_from(data["arrows"])
    assert nx.is_directed_acyclic_graph(result)
    if drop:
        # Preserve reachability through a vertex with zero ranks before removing it.
        closure = nx.transitive_closure_dag(result)
        closure.remove_nodes_from(v for v in result if not any(result.nodes[v]["rank"]))
        return closure
    return result


def same_graph(first, second):
    return nx.is_isomorphic(first, second, node_match=lambda a, b: a["rank"] == b["rank"])


def graph_data(morse_graph):
    return {
        "ranks": {
            str(v): [int(rank) for rank in morse_graph.vertex_label(v)[-1]]
            for v in morse_graph.vertices()
        },
        "arrows": sorted([int(a), int(b)] for a, b in morse_graph.edges()),
    }


def check_toggle(backend):
    assert backend.parameter_graph.size() == 9
    for region in range(9):
        data = graph_data(backend.morse_graph(region))
        ranks = {int(v): tuple(rank) for v, rank in data["ranks"].items()}
        if region == 4:
            assert sorted(ranks.values()) == [(0, 1, 0), (1, 0, 0), (1, 0, 0)]
            assert set(map(tuple, data["arrows"])) == {
                (a, b) for a in ranks for b in ranks if ranks[a][1] and ranks[b][0]
            }
        else:
            assert list(ranks.values()) == [(1, 0, 0)] and not data["arrows"]


def build(fits):
    from companion.synthetic import backend_of
    from topological_validation.distinguishability import coordinates_region

    graphs = {}
    for key in PARAMS:
        backend = backend_of(key)
        assert backend.region_index(backend.template) == int(TRUTH_REGIONS[key])
        if key == "toggle":
            check_toggle(backend)
        regions = graphs[key] = {}
        for fit in fits:
            if fit["key"] != key:
                continue
            region = coordinates_region(backend, json.loads(fit["q"]))
            assert region == int(fit["estimate_region"]), fit
            if str(region) not in regions:
                regions[str(region)] = graph_data(backend.morse_graph(region))
    return graphs


def matches(graphs, key, drop=False):
    reference = graph(graphs[key][TRUTH_REGIONS[key]], drop)
    return {
        region
        for region, data in graphs[key].items()
        if same_graph(reference, graph(data, drop))
    }


def ar_pairs(fits, keep):
    """Compare the two estimators on each of the 400 shared AR data sets."""
    by_case = {
        (fit["epsilon"], int(fit["seed"]), fit["front"]): fit
        for fit in fits
        if fit["key"] == "mixed-2" and fit["front"] in METHODS[:2]
    }
    assert len(by_case) == 800
    total = Counter()
    for sigma in NOISE:
        counts = Counter()
        for seed in range(100):
            a, b = (by_case[sigma, seed, method] for method in METHODS[:2])
            assert a["observations_sha256"] == b["observations_sha256"]
            counts[a["estimate_region"] in keep, b["estimate_region"] in keep] += 1
        print(
            "AR", sigma, "LS and weak graph recovery",
            counts[True, True] + counts[True, False], counts[True, True] + counts[False, True],
        )
        total.update(counts)
    return tuple(total[k] for k in ((True, True), (True, False), (False, True), (False, False)))


def rebuild_emt_region(region):
    from companion.emt import backend

    return graph_data(backend().morse_graph(int(region)))


def emt(rebuild=False, jobs=1, *, verbose=True):
    """Compare the archived EMT fits with their level-3 cubical graphs."""
    regions = json.loads((RESULTS / "regions.json").read_text(encoding="utf-8"))
    with (DATA / "emt-fits.csv").open(encoding="utf-8", newline="") as source:
        fits = [fit for fit in csv.DictReader(source) if fit["front"] in METHODS[:2]]

    assert len(fits) == 170
    assert set(regions) == {fit[k] for fit in fits for k in ("truth_region", "estimate_region")}
    bases = {fit["point"]: fit["truth_region"] for fit in fits}
    assert {point: len(regions[region]["ranks"]) for point, region in bases.items()} == {
        "grounded": 27, "contrast-1": 23, "contrast-2": 21,
    }
    if rebuild:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for region, data in zip(regions, pool.map(rebuild_emt_region, regions), strict=True):
                assert same_graph(graph(data), graph(regions[region])), region
        print(f"Rebuilt and verified {len(regions)} EMT graphs")

    reduced = {}
    for drop in (False, True):
        graphs = {region: graph(data, drop) for region, data in regions.items()}
        tally = Counter()
        for fit in fits:
            equal = same_graph(graphs[fit["truth_region"]], graphs[fit["estimate_region"]])
            if not drop:
                assert int(fit["signature_match"]) == equal, fit
            else:
                reduced[fit["truth_region"], fit["estimate_region"]] = equal
            group = "paired"
            if fit["arm"] == "hidden":
                group = "hidden"
            elif fit["design"] == "gse":
                group = "sparse"
            tally[fit["front"], group] += equal
        if verbose:
            print("EMT", "nonzero ranks" if drop else "full", dict(sorted(tally.items())))
        assert (
            tally[METHODS[0], "paired"], tally[METHODS[1], "paired"],
            tally[METHODS[0], "sparse"], tally[METHODS[0], "hidden"],
        ) == ((41, 37, 8, 14) if drop else (30, 17, 3, 10))
    return reduced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the three small circuits with DSGRN.")
    parser.add_argument("--rebuild-emt", action="store_true", help="Rebuild all archived EMT graphs with DSGRN.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of worker processes for --rebuild-emt.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")

    fits = rows()
    archive = json.loads((RESULTS / "graphs.json").read_text(encoding="utf-8"))
    if args.rebuild:
        rebuilt = build(fits)
        assert rebuilt.keys() == archive.keys()
        for key, regions in rebuilt.items():
            assert regions.keys() == archive[key].keys(), key
            for region, data in regions.items():
                assert same_graph(graph(data), graph(archive[key][region])), (key, region)
        print("Rebuilt and verified all fitted small circuit graphs and the nine toggle regions")

    emt(rebuild=args.rebuild_emt, jobs=args.jobs)
    for key in PARAMS:
        kept = matches(archive, key)
        pruned = matches(archive, key, True)
        print(
            key, "regions", len(archive[key]), "match", sorted(kept, key=int),
            "after pruning", sorted(pruned, key=int),
        )
        if key == "mixed-2":
            comparisons = (
                ("full", kept, (267, 105, 12, 16)),
                ("nonzero ranks", pruned, (398, 0, 2, 0)),
            )
            for name, regions, expected in comparisons:
                comparison = ar_pairs(fits, regions)
                print(name, "both / LS only / weak only / neither", comparison)
                assert comparison == expected
        for fit in fits:
            if fit["key"] == key:
                assert (fit["estimate_region"] in kept) == (fit["signature_match"] == "True"), fit
        for method in METHODS:
            group = [
                fit for fit in fits
                if fit["key"] == key and fit["front"] == method and int(fit["seed"]) < 20
            ]
            print(
                method, "before and after pruning",
                *(sum(fit["estimate_region"] in indices for fit in group) for indices in (kept, pruned)),
            )


if __name__ == "__main__":
    main()
