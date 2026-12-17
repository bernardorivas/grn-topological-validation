"""Assemble Tables 2, 3, 4, and 6, including the induced orders on nonzero ranks."""

import csv
import json
import math
from collections import defaultdict
from statistics import median

import pandas as pd

from companion.results import METHOD as LABELS, NETWORK_LABEL

from . import OUTPUT, RESULTS
from .emt.design import fit_scores
from .emt.equilibria import fit_name
from .graphs import emt, matches
from .matched import METHODS, NOISE, PARAMS, SINKS, signature
from .tables import group, load


def synthetic_tables(data):
    """Combine the graph comparisons, error scores and sink counts for each fit."""
    graphs = json.loads((RESULTS / "graphs.json").read_text())
    main, examples, by_noise = [], [], []
    for key in PARAMS:
        circuit = NETWORK_LABEL[key]
        full = matches(graphs, key)
        reduced = matches(graphs, key, drop=True)
        for method in METHODS:
            label = LABELS[method]
            rows = group(data, key, method)
            for r in rows:
                assert r["graph"] == (r["estimate_region"] in full)
            main.append({
                "Circuit": circuit, "Method": label,
                "E": median(r["error"] for r in rows),
                "D_traj": median(r["rms"] for r in rows),
                "Inside": sum(r["inside"] for r in rows),
                "Region": sum(r["region"] for r in rows),
                "G": sum(r["graph"] for r in rows),
                "G+": sum(r["estimate_region"] in reduced for r in rows),
                "Count": sum(r["correct"] for r in rows),
                "Both": sum(r["graph"] and r["correct"] for r in rows),
            })
    for key, method, seed in (("toggle", METHODS[0], 18), ("mixed-2", METHODS[0], 0),
                              ("mixed-2", METHODS[1], 0)):
        r = data[key, method, "0.2", seed]
        examples.append({
            "Circuit": NETWORK_LABEL[key], "Method": LABELS[method], "Seed": seed,
            "E": r["error"], "Radius": min(map(abs, signature(key, PARAMS[key])[1])) / 2,
            "D_traj": r["rms"], "Region": r["region"], "G": r["graph"],
            "True sinks": SINKS[key], "Fit sinks": r["sinks"],
        })

    ar = "mixed-2"
    reduced = matches(graphs, ar, drop=True)
    for sigma in NOISE:
        for method in METHODS[:2]:
            rows = [data[ar, method, sigma, seed] for seed in range(100)]
            by_noise.append({
                "Sigma": float(sigma), "Method": LABELS[method],
                "G": sum(r["graph"] for r in rows),
                "G+": sum(r["estimate_region"] in reduced for r in rows),
                "Count": sum(r["correct"] for r in rows),
                "T_yy": median(math.exp(json.loads(r["q"])[11]) for r in rows),
                "D_traj": median(r["rms"] for r in rows),
            })
    return pd.DataFrame(main), pd.DataFrame(examples), pd.DataFrame(by_noise)


def emt_table():
    """Return the four EMT schedule groups and the combined LS row."""
    scores, _, _ = fit_scores()
    reduced = emt(verbose=False)
    groups = defaultdict(list)
    for r, (region, full, count, hill, switching) in scores:
        label = LABELS[r["front"]]
        schedule = ("Hidden, all three" if r["arm"] == "hidden" else
                    "Measured, ten times" if r["design"] == "gse" else "Measured, first two")
        result = (region, full, reduced[r["truth_region"], r["estimate_region"]], count, switching, hill)
        groups[schedule, label].append(result)
        if label == "LS":
            groups["All LS fits", label].append(result)
    order = [("Measured, first two", "LS"), ("Measured, first two", "JointWENDy"),
             ("Measured, ten times", "LS"), ("Hidden, all three", "LS"), ("All LS fits", "LS")]
    assert set(groups) == set(order)
    columns = ["Snail1 and schedule", "Method", "Fits", "Region", "G", "G+", "Count",
               "Switching triple", "Hill triple"]
    return pd.DataFrame(
        [[*key, len(groups[key]), *map(sum, zip(*groups[key], strict=True))] for key in order],
        columns=columns,
    )


def timing_medians():
    """Check each recorded duration against its fit key before taking the median in seconds."""
    scores, _, _ = fit_scores()
    expected = {fit_name(r) for r, _ in scores if r["arm"] == "observed" and r["design"] != "gse"}
    times = defaultdict(list)
    with (RESULTS / "emt" / "timings.csv").open() as f:
        for r in csv.DictReader(f):
            expected.remove(fit_name(r))
            times[r["design"], LABELS[r["front"]]].append(float(r["seconds"]))
    assert not expected and all(len(values) == 24 for values in times.values())
    medians = {key: round(median(values)) for key, values in times.items()}
    assert medians == {("3h", "LS"): 367, ("3h", "JointWENDy"): 325,
                       ("dense-early", "LS"): 458, ("dense-early", "JointWENDy"): 356}
    return medians


def write_tables():
    main, examples, paired = synthetic_tables(load())
    markers = emt_table()
    assert main["Inside"].sum() == 407
    assert main["Both"].tolist() == [80, 80, 77, 80, 80, 0, 62, 55, 0]
    assert examples["Fit sinks"].tolist() == [2, 3, 4]
    assert paired.groupby("Method")["Count"].sum().to_dict() == {"LS": 369, "JointWENDy": 400}
    assert markers["Hill triple"].tolist() == [39, 39, 16, 35, 90]
    dest = OUTPUT / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in (("2-main", main), ("3-examples", examples), ("4-paired-ar", paired), ("6-emt", markers)):
        frame.to_csv(dest / f"{name}.csv", index=False)
        print(f"\nTable {name.split('-')[0]}")
        print(frame.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nMedian fitting times in seconds", timing_medians())
    print("Wrote the four comparison tables to runs/v3/tables.", flush=True)
