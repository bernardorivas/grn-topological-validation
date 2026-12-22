"""Check region membership and labeled graph isomorphism for every comparison row."""

import argparse
import json
import math
from fractions import Fraction
from functools import lru_cache

from fair import score
from fair.design import generator
from topological_validation.distinguishability import coordinates_region
from topological_validation.identifiability import invariant_log_error
from topological_validation.parameterization import LUTParameterization
from v3.emt import verify as iv
from v3.emt.robust import walls
from v3.graphs import graph, same_graph

from . import DATA
from .comparison import load


def archive():
    """Preserve all ranks and directed arrows, including vertices with zero ranks."""
    raw = json.loads((DATA / "graphs.json").read_text())
    return {(key, int(i)): graph(g) for key, by_id in raw.items() for i, g in by_id.items()}


@lru_cache(maxsize=None)
def reference(key, point):
    model, truth, _ = generator(key, point)
    q = LUTParameterization(model, truth).encode(truth)
    return model, q, score.margins(model, q)


def verify(rows, *, rebuild=False):
    """Recheck graph matches with saved graphs, or additionally regenerate them using DSGRN."""
    graphs = archive()
    assert set(graphs) == {(r["key"], r[field]) for r in rows for field in ("truth_region", "region_id")}
    if rebuild:
        score.check_fork()
        for (key, index), expected in graphs.items():
            assert same_graph(score.graph(key, index), expected), (key, index)
    emt_walls = {p: walls(iv.EMT(u, Fraction(0), 15)) for p, _, u in iv.generators()}
    matches = {}
    for r in rows:
        key, point, q = r["key"], r["point"], json.loads(r["q"])
        model, truth, base = reference(key, point)
        estimates = score.margins(model, q)
        assert estimates.keys() == base.keys()
        assert all(v != 0 for v in estimates.values())
        same = all(v * base[k] > 0 for k, v in estimates.items())
        assert same == r["region"], (r["case"], r["method"])
        error = invariant_log_error(model, q, truth, floor_fraction=0.)
        assert math.isclose(r["E"], error, abs_tol=1e-12, rel_tol=1e-12)
        if key == "emt":
            fitted = iv.EMT(iv.from_q([Fraction(x) for x in q]), Fraction(0), 15)
            assert (walls(fitted) == emt_walls[point]) == same
        if rebuild:
            backend = score.backend(key)
            assert coordinates_region(backend, truth) == r["truth_region"]
            assert coordinates_region(backend, q) == r["region_id"]
        pair = (key, r["truth_region"]), (key, r["region_id"])
        if pair not in matches:
            matches[pair] = same_graph(graphs[pair[0]], graphs[pair[1]])
        assert matches[pair] == r["graph"], (r["case"], r["method"])
    print(f"Checked {len(rows):,} estimates against {len(graphs)} labeled graphs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Recompute all region indices and graphs with DSGRN.")
    verify(load(), rebuild=parser.parse_args().rebuild)
