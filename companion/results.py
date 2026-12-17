"""Read scored fits. Counts always include refusals and failed jobs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
NETWORK_LABEL = {"toggle": "Toggle", "repressilator": "Repressilator", "mixed-2": "AR", "mixed-3": "Toggle–repressilator", "emt": "EMT"}
METHOD = {
    "fast-ls": "LS",
    "fast-ls-wendy-init": "LS from JointWENDy",
    "wendy-wnll-d": "JointWENDy",
    "pinn": "PINN",
    "fast-ls-oracle": "LS from truth",
}
OUTCOMES = {
    "fit-gate": "Failed",
    "unsupported": "Unsupported",
    "ambiguous": "Ambiguous",
    "certified-right": "Correct",
    "certified-wrong": "Wrong",
    "recovery-only": "Point only",
}
FIT = ["point", "design", "arm", "seed"]
COLORS = {"LS": "#156198", "JointWENDy": "#bd510e", "PINN": "#007968"}


def synthetic(section=None, network=None):
    rows = pd.read_csv(
        DATA / "synthetic.csv.gz",
        float_precision="round_trip",
        dtype={
            "estimate_region": "Int64",
            "gate": "boolean",
            "converged": "boolean",
            "thresholds_supported": "boolean",
            "signature_is_target": "boolean",
            "extra_seed": "Int64",
            "pilot_reuse": "boolean",
        },
    )
    rows["variant"] = rows.variant.fillna("")
    if section is not None:
        rows = rows[rows.section == section]
    if network is not None:
        rows = rows[rows.key == network]
    return annotate(rows)


def emt():
    scores = pd.read_csv(DATA / "emt-fits.csv", float_precision="round_trip")
    estimates = pd.read_csv(DATA / "emt-parameters.csv.gz")
    rows = scores.merge(estimates, on=FIT + ["front"], validate="one_to_one", how="outer", indicator=True)
    assert rows.pop("_merge").eq("both").all()
    return annotate(rows)


def annotate(rows):
    return rows.assign(
        method=rows.front.map(METHOD),
        correct=rows.outcome.eq("certified-right"),
        wrong=rows.outcome.eq("certified-wrong"),
    )


def recovery(rows, by=("method",)):
    """Graph and region compare all estimates with truth. Correct and Wrong count accepted graphs."""
    keys = list(by)
    counts = rows.groupby(keys).agg(
        Runs=("seed", "size"), Graph=("signature_match", "sum"), Region=("region_match", "sum")
    )
    outcomes = rows.groupby(keys + ["outcome"]).size().unstack(fill_value=0)
    outcomes = outcomes.reindex(columns=list(OUTCOMES), fill_value=0).rename(columns=OUTCOMES)
    assert counts.Runs.equals(outcomes.sum(axis=1))
    if not outcomes["Point only"].any():
        outcomes = outcomes.drop(columns="Point only")
    return counts.join(outcomes)


def example(method):
    """The same four toggle trajectories for all three introductions."""
    from .synthetic import box_starts, simulate
    from .protocol import fit_template
    from topological_validation.parameterization import LUTParameterization

    model, truth, template = fit_template("toggle")
    rows = synthetic("core", "toggle")
    (row,) = rows[
        (rows.method == method) & (rows.design == "box") & (rows.epsilon == 0.05) & (rows.seed == 7)
    ].itertuples(index=False)
    data = simulate(model, truth, box_starts(model, truth), row.epsilon, row.seed)
    estimate = LUTParameterization(model, template).decode(json.loads(row.q))
    return row, model, estimate, data


def trajectories(model, parameters, starts, times):
    from topological_validation.simulation import simulate_smooth

    return np.stack([simulate_smooth(model, parameters, x0, times, kind="hill").states for x0 in starts])


def trace(times, observed, fitted, label):
    """First species of one trajectory. Lines always represent ODE integrations."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 2.35), layout="constrained")
    ax.scatter(times, observed[:, 0], color="#6f7d89", s=10, alpha=0.65, label="Observations")
    ax.plot(times, fitted[:, 0], lw=2, color=COLORS[label], label=f"Hill solution ({label})")
    ax.set(xlabel="Time", ylabel="Concentration of x", xlim=(times[0], times[-1]))
    ax.legend(frameon=False, ncols=2)
    plt.show()
