"""Tables 1–6. Only Tables 2 and 6 use the four-method comparison."""

import csv
import json
from statistics import median

import numpy as np
import pandas as pd

from topological_validation.examples import BUILDERS
from v3 import matched
from v3.tables import load as earlier_fits

from . import DATA, OUTPUT
from .comparison import CIRCUITS, METHODS, SECONDARY, check_recovery, load, radius, totals


def parameters(key):
    """Production levels and scaled thresholds in the model's edge order."""
    model, p = BUILDERS[key]()
    labels = [name.replace("TGFb", "TGFβ") for name in model.node_names]
    edges = []
    for e, edge in enumerate(model.edges):
        edges.append((e, labels[edge.source], "→" if edge.activating else "⊣",
                      labels[edge.target], p.low[e], p.high[e], p.gamma[edge.source] * p.theta[e]))
    return edges, p


def small_parameters():
    rows = []
    for key, circuit in CIRCUITS.items():
        edges, params = parameters(key)
        assert np.all(params.gamma == 1)
        assert np.all(params.hill_exponent == params.hill_exponent[0])
        assert np.allclose(np.r_[params.low, params.high - params.low, params.theta],
                           matched.PARAMS[key], atol=1e-14, rtol=0)
        for i, source, arrow, target, low, high, threshold in edges:
            if key != "mixed-2" and i:
                assert (low, high, threshold) == edges[0][-3:]
                continue
            interaction = source + arrow + target
            if key != "mixed-2":
                interaction = ", ".join("".join(edge[1:4]) for edge in edges)
            fmt = ".2f" if key == "repressilator" else "g"
            rows.append([circuit, interaction, format(low, fmt), format(high, fmt), f"{threshold:g}",
                         int(params.hill_exponent[i]), f"{radius(key):.5f}"])
    return pd.DataFrame(rows, columns=["Circuit", "Interaction", "L", "U", "T", "d", "Radius"])


def small_table(rows):
    result = []
    for key, title in CIRCUITS.items():
        for method in METHODS:
            group = [r for r in rows if r["key"] == key and r["method"] == method]
            assert len(group) == 40
            errors = [f"{median(r[k] for r in group):.4f}" for k in ("E", "trajectory")]
            inside = sum(r["E"] < radius(key) for r in group)
            result.append([title, method, *errors, inside, *totals(group)])
    return pd.DataFrame(result, columns=["Circuit", "Method", "E", "D_traj", "Inside",
                                        "Correct region", "Graph", "Sink count"])


def examples(data):
    result = []
    for key, front, seed in (("toggle", "fast-ls", 18), ("mixed-2", "fast-ls", 0),
                             ("mixed-2", "wendy-wnll-d", 0)):
        r = data[key, front, "0.2", seed]
        result.append([CIRCUITS[key], "LS" if front == "fast-ls" else "WENDy", seed,
                       f"{r['error']:.5f}", f"{radius(key):.5f}", f"{r['rms']:.5f}",
                       "Yes" if r["region"] else "No", "Yes" if r["graph"] else "No",
                       matched.SINKS[key], r["sinks"]])
    return pd.DataFrame(result, columns=["Circuit", "Method", "Seed", "E", "Radius", "D_traj",
                                         "Region", "Graph", "True sinks", "Fitted sinks"])


def paired_ar(data):
    result = []
    for sigma in matched.NOISE:
        row = [f"{float(sigma):.2f}"]
        for front in matched.METHODS[:2]:
            fits = [data["mixed-2", front, sigma, seed] for seed in range(100)]
            row.extend(sum(r[field] for r in fits) for field in ("region", "graph", "correct"))
            thresholds = [np.exp(json.loads(r["q"])[11]) for r in fits]
            row.extend((f"{median(thresholds):.3f}", f"{median(r['rms'] for r in fits):.5f}"))
        result.append(row)
    columns = [f"{method} {field}" for method in METHODS[:2]
               for field in ("region", "graph", "sinks", "T_yy", "D_traj")]
    return pd.DataFrame(result, columns=["Sigma", *columns])


def emt_parameters():
    edges, _ = parameters("emt")
    return pd.DataFrame(
        [[*edge[:4], *(f"{x:.2f}" for x in edge[4:])] for edge in edges],
        columns=["Edge", "Source", "Sign", "Target", "L", "U", "T"],
    )


def emt_table(rows):
    result = []
    for grid, schedule in (("3h", "Three hours"), ("dense-early", "Dense early"), (None, "Pooled")):
        for method in METHODS:
            group = [r for r in rows if r["key"] == "emt" and r["method"] == method
                     and (grid is None or r["grid"] == grid)]
            assert len(group) == (48 if grid is None else 24)
            result.append([schedule, method, len(group), *totals(group)])
    return pd.DataFrame(result, columns=["Schedule", "Method", "Fits", "Correct region", "Graph", "Sink count"])


def sensitivity(rows):
    """Appendix C. Compare the first-ranked refinement with the best of three."""
    result = []
    for emt, title in ((False, "Small circuits"), (True, "EMT")):
        for method in (METHODS[2], SECONDARY[0], METHODS[3], SECONDARY[1]):
            group = [r for r in rows if (r["key"] == "emt") == emt and r["method"] == method]
            result.append([title, method, len(group), *totals(group)])
    return pd.DataFrame(result, columns=["Panel", "Method", "Fits", "Correct region", "Graph", "Sink count"])


def all_tables(rows):
    """Keep the examples and AR pairs from the earlier study separate from new fits."""
    check_recovery(rows)
    original = earlier_fits()
    assert not {r["seed"] for r in rows}.intersection(k[-1] for k in original)
    return {
        "1-generators": small_parameters(), "2-small": small_table(rows),
        "3-examples": examples(original), "4-paired-ar": paired_ar(original),
        "5-emt-parameters": emt_parameters(), "6-emt": emt_table(rows),
    }


def verify(tables):
    """Compare all displayed cells with the transcription of the manuscript tables."""
    for name, frame in tables.items():
        with (DATA / "tables" / f"{name}.csv").open(encoding="utf-8") as f:
            header, *body = list(csv.reader(f))
        assert header == list(frame.columns), name
        assert frame.astype(str).values.tolist() == body, f"Table {name} differs from the article"


def write_tables(rows):
    tables = all_tables(rows)
    verify(tables)
    output = OUTPUT / "tables"
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(output / (name + ".csv"), index=False)
        print(f"\nTable {name[0]}")
        print(frame.to_string(index=False))
    sensitivity(rows).to_csv(output / "appendix-c.csv", index=False)
    print("\nAll six tables match the article. CSV files are in runs/article/tables/.")


if __name__ == "__main__":
    write_tables(load())
