"""Compare original and bias-corrected JointWENDy on the same 48 measured EMT datasets.

Run `python -m companion.emt_bias prepare` to regenerate just the observations and starts. Use `run` to prepare, fit and score both candidates, or `score` to reuse existing results. Use `verify` to recompute the published recovery outcomes from the saved estimates.

The paired CSV contains two rows per dataset. Both fits must use the same inputs. The reference_match column indicates whether the observations also match the archive byte for byte. Recovery is assessed at the selected point even when no start converged, following the original JointWENDy comparison.
"""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from topological_validation.distinguishability import coordinates_region
from topological_validation.identifiability import invariant_log_error
from topological_validation.joint_study import JULIA_PROJECT
from topological_validation.parameterization import LUTParameterization
from topological_validation.wendy_exchange import load_joint_wendy_result

from . import emt, results
from .emt_checks import counts
from .verify import check_emt_graphs

ROOT = emt.ROOT / "runs" / "emt-bias"
FILES = {"original": emt.RESULTS["wendy-wnll-d"], "corrected": "corrected.json"}


def study(args):
    """Use the archived JointWENDy rows for the run plan and observation hashes only."""
    rows = results.emt().query("front == 'wendy-wnll-d'")
    if len(rows) != 48 or rows.duplicated(results.FIT).any():
        raise ValueError("Expected 48 distinct JointWENDy datasets.")
    for key in ("point", "design", "seed"):
        value = getattr(args, key)
        if value is not None:
            rows = rows[rows[key] == value]
    return {emt.Cell(r.point, r.design, r.seed, r.arm): r.observations_sha256 for r in rows.itertuples()}


def check_bundle(directory, cell, reference):
    """Hash the actual trajectory files used by Julia in trajectory, time, node order."""
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    for name in [manifest["times_file"], *manifest["trajectory_files"]]:
        if sha256((directory / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Changed bundle file: {directory / name}")
    observed = np.array(
        [np.loadtxt(directory / name, delimiter=",") for name in manifest["trajectory_files"]], dtype="<f8"
    )
    digest = sha256(observed.tobytes()).hexdigest()
    grid = np.loadtxt(directory / manifest["times_file"])
    if observed.shape != (29, len(grid), 6) or not np.array_equal(grid, emt.TIMES[cell.design]):
        raise ValueError(f"Unexpected measurement design for {cell.label()}.")
    if digest != reference:
        print(f"Observation hash differs from the archive for {cell.label()}. Check the numerical environment.")
    expected_seed = emt.noise_seed(cell.point, cell.design, cell.seed)
    if manifest["noise_seed"] != expected_seed or len(manifest["starts"]) != 8:
        raise ValueError(f"Unexpected seed or number of starts for {cell.label()}.")
    return sha256(raw).hexdigest(), manifest["starts"], digest


def fit(cells):
    """Run each candidate in one Julia invocation, skipping completed fits."""
    for candidate, name in FILES.items():
        pending = [cell.path() for cell in cells if not (cell.path() / name).exists()]
        if not pending:
            continue
        command = [
            "julia",
            f"--project={JULIA_PROJECT}",
            "--threads=1",
            str(JULIA_PROJECT / "run_joint_wendy.jl"),
            *pending,
            "--solver=weak_nll",
            "--d-eff-mode=none",
            "--kmax=20",
            "--iterations=500",
            "--max-outer=30",
            "--time-limit=600",
            "--blas-threads=1",
            f"--result-name={name}",
        ]
        if candidate == "corrected":
            command.append("--bias-correction")
        subprocess.run(command, check=True)


def estimate(path, candidate, cell, reference, bundle):
    digest, starts, observations = bundle
    doc = load_joint_wendy_result(path)
    optimizer_starts = [s["initial_coordinates"] for s in doc["starts"]]
    if doc["bundle_manifest_sha256"] != digest or optimizer_starts != starts:
        raise ValueError(f"Unexpected input bundle or optimizer starts in {path}")
    if doc["settings"].get("bias_correction", False) != (candidate == "corrected"):
        raise ValueError(f"Wrong correction setting in {path}")
    if doc["solver"] != "weak_nll" or doc["d_eff_mode"] != "none":
        raise ValueError(f"Unexpected estimator or Hill exponents in {path}")
    controls = {
        "kmax": 20, "radius_min": 6, "bump_power": 10, "iterations": 500,
        "max_outer": 30, "time_limit": 600, "sigma_source": "data_estimated",
    }
    if doc["fit_family"] != "hill" or doc["noise_model"] != "lognormal" or doc["effective_hill_exponent"] != [15] * 13:
        raise ValueError(f"Unexpected Hill model or noise in {path}")
    if any(doc["settings"][key] != value for key, value in controls.items()):
        raise ValueError(f"Unexpected solver settings in {path}")
    best = doc["best"] or {}
    q = best.get("coordinates")
    return {
        "point": cell.point,
        "design": cell.design,
        "arm": cell.arm,
        "seed": cell.seed,
        "candidate": candidate,
        "noise_seed": emt.noise_seed(cell.point, cell.design, cell.seed),
        "observations_sha256": observations,
        "reference_match": int(observations == reference),
        "starts_sha256": sha256(np.asarray(starts, dtype="<f8").tobytes()).hexdigest(),
        "converged": int(bool(best.get("converged"))),
        "converged_starts": sum(bool(s["converged"]) for s in doc["starts"]),
        "best_start": best.get("start_index"),
        "objective": best.get("objective"),
        "q": json.dumps(list(q)) if q is not None else None,
    }


def recover(rows, workers):
    """Recompute switching regions, graph signatures, phenotype counts and parameter errors."""
    check_emt_graphs(emt.backend(), results.emt())
    model, _, template = emt.network()
    codec = LUTParameterization(model, template)
    threshold = 2 * model.edge_count + 4  # Snail1 self-repression
    for row in rows:
        truth = emt.truth_point(row["point"])
        q0 = codec.encode(truth)
        q = json.loads(row["q"]) if pd.notna(row["q"]) else None
        row.update(
            truth_region=emt.backend().region_index(truth),
            estimate_region=coordinates_region(emt.backend(), q) if q is not None else None,
            invariant_log_error=invariant_log_error(model, q, q0) if q is not None else None,
            snail1_self_threshold_ratio=np.exp(q[threshold] - q0[threshold]) if q is not None else None,
        )
    emt.ensure_morse({r[k] for r in rows for k in ("truth_region", "estimate_region")}, workers)
    for row in rows:
        target = emt.morse_info(row["truth_region"])
        estimate_info = emt.morse_info(row["estimate_region"])
        graph = estimate_info is not None and estimate_info["signature"] == target["signature"]
        phenotype = estimate_info is not None and counts(estimate_info) == counts(target)
        row.update(
            truth_EIM=counts(target),
            EIM=counts(estimate_info) if estimate_info else None,
            signature_match=int(graph),
            phenotype_match=int(phenotype),
            joint_match=int(graph and phenotype),
            region_match=int(row["truth_region"] == row["estimate_region"]),
        )
    table = pd.DataFrame(rows)
    table["estimate_region"] = table["estimate_region"].astype("Int64")
    return table


def verify(cells, workers):
    """Check the reference archive without rerunning the fits or using cached graphs."""
    table = pd.read_csv(results.DATA / "emt-bias/pairs.csv.gz", dtype={"estimate_region": "Int64"})
    rows = []
    for cell, digest in cells.items():
        pair = table.loc[(table.point == cell.point) & (table.design == cell.design) &
                         (table.seed == cell.seed) & (table.arm == cell.arm)]
        if sorted(pair.candidate) != sorted(FILES) or not pair.observations_sha256.eq(digest).all():
            raise ValueError(f"Missing or mismatched pair for {cell.label()}.")
        if (pair.starts_sha256.isna().any() or pair.starts_sha256.nunique() != 1
                or not pair.reference_match.eq(1).all()):
            raise ValueError(f"Input mismatch for {cell.label()}.")
        rows.append(pair)
    expected = pd.concat(rows, ignore_index=True)
    with TemporaryDirectory() as directory:
        emt.MORSE = Path(directory)
        scored = recover(expected[results.FIT + ["candidate", "q"]].to_dict("records"), workers)
    numerical = ["invariant_log_error", "snail1_self_threshold_ratio"]
    exact = scored.columns.drop(numerical)
    pd.testing.assert_frame_equal(scored[exact], expected[exact], check_exact=True)
    np.testing.assert_allclose(scored[numerical], expected[numerical], rtol=1e-11, atol=1e-12)
    print(f"Verified {len(rows)} paired comparisons from the saved parameter vectors.")


def score(rows, workers, output):
    table = recover(rows, workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, compression={"method": "gzip", "mtime": 0} if output.suffix == ".gz" else None)
    print(
        table.groupby("candidate")[["converged", "signature_match", "phenotype_match", "joint_match"]].sum()
    )
    print(f"Wrote {len(rows) // 2} pairs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "score", "verify"))
    parser.add_argument("--point", choices=emt.POINTS)
    parser.add_argument("--design", choices=emt.WENDY_DESIGNS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=1, help="Processes for computing level-3 graphs")
    parser.add_argument("--cells", type=Path, help="Score bundles with original results under this directory")
    parser.add_argument("--corrected", type=Path, help="Score corrected.json files in a parallel directory")
    parser.add_argument("--partial", action="store_true", help="Score only completed pairs")
    parser.add_argument("--output", type=Path, default=ROOT / "pairs.csv.gz")
    args = parser.parse_args()
    if args.action != "score" and (args.cells or args.corrected or args.partial):
        parser.error("--cells, --corrected and --partial apply only to score")
    if args.workers < 1:
        parser.error("--workers must be positive")
    cells = study(args)
    if not cells:
        parser.error("No JointWENDy inputs match these filters.")
    emt.TMP, emt.MORSE, emt.TIMING = ROOT, ROOT / "morse", ROOT / "timing.jsonl"
    if args.action == "verify":
        return verify(cells, args.workers)
    if args.action != "score":
        for cell, digest in cells.items():
            emt.generate_pair((cell.point, cell.design, cell.seed, [cell.arm]))
            check_bundle(cell.path(), cell, digest)
            print(f"Prepared {cell.label()}", flush=True)
        if args.action == "prepare":
            return
        fit(cells)
    rows = []
    for cell, digest in cells.items():
        relative = cell.path().relative_to(ROOT / "cells")
        directory = (args.cells or ROOT / "cells") / relative
        corrected = args.corrected / relative if args.corrected else directory
        paths = {"original": directory / FILES["original"], "corrected": corrected / FILES["corrected"]}
        if args.partial and not all(p.exists() for p in paths.values()):
            continue
        bundle = check_bundle(directory, cell, digest)
        for candidate, path in paths.items():
            rows.append(estimate(path, candidate, cell, digest, bundle))
    if rows:
        score(rows, args.workers, args.output)
    else:
        print("No completed pairs yet.")


if __name__ == "__main__":
    main()
