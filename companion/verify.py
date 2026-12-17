"""Verify the published cohorts and optionally recompute DSGRN regions from fitted parameters."""

import argparse
import json

import numpy as np

from . import results


def cohorts():
    rows = results.synthetic()
    keys = ["section", "key", "design", "variant", "epsilon", "seed"]
    assert not rows.duplicated(keys + ["front"]).any()
    assert rows.groupby("section").size().to_dict() == {
        "ambiguity": 320,
        "core": 7680,
        "mixed3": 125,
        "neighbors": 720,
        "toggle9": 960,
    }
    assert rows.groupby(keys).observations_sha256.nunique().eq(1).all()
    observations = rows.drop_duplicates(keys)
    assert len(observations) == 6500 and observations.observations_sha256.nunique() == 6460
    reused = observations[observations.duplicated("observations_sha256", keep=False)]
    assert reused.section.value_counts().to_dict() == {"core": 40, "toggle9": 40}
    assert (
        reused.key.eq("toggle")
        & reused.seed.lt(20)
        & reused.design.eq("box")
        & reused.truth_region.eq(4)
        & reused.epsilon.isin([0.05, 0.1])
    ).all()
    assert rows.pilot_reuse.sum() == 60
    assert rows.solver_crash.eq(rows.q.isna()).all() and rows.solver_crash.sum() == 3
    for front, n, accepted, wrong in [("fast-ls", 3545, 2605, 1), ("wendy-wnll-d", 6020, 4290, 38)]:
        group = rows[rows.front.str.startswith(front)]
        assert len(group) == n and group.wrong.sum() == wrong and group.correct.sum() + wrong == accepted
        assert group.gate.eq(group.converged & group.ratio.le(1.5)).all()
        supported = group.gate & group.thresholds_supported
        passed = supported & group.reached_signatures.eq(1)
        assert group.correct.eq(passed & group.signature_match).all()
        assert group.wrong.eq(passed & ~group.signature_match).all()
    neural = rows[rows.front == "pinn"]
    assert len(neural) == 240 and neural.outcome.eq("recovery-only").all() and neural.gate.isna().all()
    # Check that the interval calculations use exactly the selected point estimates.
    from .equilibria import read

    for name in ("mixed-2", "repressilator", "toggle"):
        section = "ambiguity" if name == "toggle" else "core"
        subset = rows[(rows.section == section) & (rows.key == name)]
        if name != "repressilator":
            subset = subset[subset.correct & subset.truth_region.eq(subset.target_region)]
        inputs = {(r.front, r.design, r.epsilon, r.seed): r for r in subset.itertuples()}
        for (front, design, noise, seed, region), logs in read(name):
            fit = inputs.pop((front, design, float(noise), seed))
            assert fit.estimate_region == region and list(map(float, logs)) == json.loads(fit.q)
        assert not inputs
    fits = results.emt()
    assert len(fits) == 224 and fits.groupby(results.FIT).observations_sha256.nunique().eq(1).all()
    assert fits.region_match.eq(fits.truth_region == fits.estimate_region).all()
    assert fits.phenotype_match.eq(fits.EIM == fits.truth_EIM).all()
    assert fits.joint_match.eq(fits.signature_match & fits.phenotype_match).all()
    counts = fits.groupby("method")[["signature_match", "phenotype_match", "joint_match"]]
    assert counts.size().to_dict() == {"LS": 122, "LS from truth": 54, "JointWENDy": 48}
    assert counts.sum().T.to_dict("list") == {
        "LS": [43, 62, 32],
        "LS from truth": [26, 28, 23],
        "JointWENDy": [17, 39, 12],
    }
    assert fits.correct.sum() == 5 and fits.wrong.sum() == 0
    print(f"{len(rows):,} synthetic outcomes, {len(fits)} EMT fits. Cohort and screening checks passed.")


def check_emt_graphs(backend, fits):
    """Distinguish the pinned level-3 rules from older builds with the same version number."""
    (example,) = fits.query(
        "point == 'contrast-1' and design == '3h' and arm == 'observed' and method == 'LS' and seed == 3"
    ).itertuples()
    assert not example.signature_match and example.phenotype_match
    for region, expected in ((example.truth_region, (23, 35)), (example.estimate_region, (20, 31))):
        graph = backend.morse_graph(region)
        size = len(list(graph.vertices())), len(list(graph.edges()))
        assert size == expected, (
            f"EMT region {region} has {size} vertices and edges, expected {expected}. "
            "Install the DSGRN revision in requirements-fit.txt and use its level-3 transition rules."
        )


def regions():
    from . import emt, synthetic
    from topological_validation.distinguishability import coordinates_region
    from topological_validation.identifiability import invariant_log_error
    from topological_validation.parameterization import LUTParameterization

    fits = results.emt()
    check_emt_graphs(emt.backend(), fits)
    for name, group in results.synthetic().groupby("key"):
        backend = synthetic.backend_of(name)
        codec = LUTParameterization(backend.model, backend.template)
        truth = {}
        for r in group.itertuples():
            cell = synthetic.Cell(r.section, r.key, r.design, r.variant, r.epsilon, r.seed)
            index = (cell.section, cell.variant)
            if index not in truth:
                point = synthetic.truth_of(cell)
                truth[index] = (backend.region_index(point), codec.encode(point))
            region, q0 = truth[index]
            assert region == r.truth_region, cell
            if r.solver_crash:
                continue
            q = np.array(json.loads(r.q))
            fit = coordinates_region(backend, q)
            assert fit == r.estimate_region, cell
            match = backend.morse_signature(fit) == backend.morse_signature(region)
            assert match == r.signature_match and (fit == region) == r.region_match, cell
            assert np.isclose(invariant_log_error(backend.model, q, q0), r.invariant_log_error, rtol=1e-10)
        print(f"{results.NETWORK_LABEL[name]}: verified regions, graph recovery and log errors", flush=True)
    for r in fits.itertuples():
        assert emt.backend().region_index(emt.truth_point(r.point)) == r.truth_region
        assert coordinates_region(emt.backend(), np.array(json.loads(r.q))) == r.estimate_region
    print("EMT: verified all fitted and generating regions and the contrast 1 graph example")


def notebooks():
    import nbformat
    from nbclient import NotebookClient

    root = results.DATA.parent
    for path in sorted(root.glob("*.ipynb")):
        doc = nbformat.read(path, as_version=4)
        nbformat.validate(doc)
        NotebookClient(
            doc, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(root)}}
        ).execute()
        print(path.name, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", action="store_true")
    parser.add_argument("--notebooks", action="store_true")
    args = parser.parse_args()
    cohorts()
    if args.regions:
        regions()
    if args.notebooks:
        notebooks()
