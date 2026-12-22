"""Independent checks used in the method and experiment notebooks."""

import io
import json

import numpy as np
import pandas as pd

from v3 import matched
from v3.trajectories import simulate

from .comparison import METHODS, load


def ar_example():
    """One data set shared by notebooks 01–04, with all four primary estimates."""
    rows = [r for r in load() if r["seed"] == 86000207 and r["method"] in METHODS]
    assert len(rows) == 4 and len({r["sha256"] for r in rows}) == 1
    return {r["method"]: r for r in rows}


def check_fit(fit):
    """Reintegrate an AR estimate and count equilibria independently of the training loss."""
    assert fit["key"] == "mixed-2"
    q = json.loads(fit["q"])
    ref, x = simulate(fit["key"], np.array([matched.PARAMS[fit["key"]], np.exp(q)]), 1e-11)
    distance = np.sqrt(np.mean(np.log(x / ref)**2))
    assert abs(distance - fit["trajectory"]) < 1e-9
    check = matched.score(dict(fit, region_match=str(fit["region"]), signature_match=str(fit["graph"]),
                               front=fit["method"], epsilon=fit["sigma"]))
    assert (check["roots"], check["sinks"]) == (fit["roots"], fit["count"])
    return {"Method": fit["method"], "Start": fit["start"], "E": check["error"], "D_traj": distance,
            "Region": fit["region_id"], "Graph match": fit["graph"],
            "Equilibria": check["roots"], "Hill sinks": check["sinks"]}


def summary(*methods):
    fits = ar_example()
    return pd.DataFrame(check_fit(fits[m]) for m in methods).set_index("Method").round(5)


def show(figure):
    """Display the same plot as the article, including its labels outside the axes."""
    from IPython.display import Image, display
    from matplotlib import pyplot as plt
    buf = io.BytesIO()
    figure.savefig(buf, format="png", dpi=160, bbox_inches="tight", pad_inches=.04)
    plt.close(figure)
    display(Image(data=buf.getvalue(), width=760))
