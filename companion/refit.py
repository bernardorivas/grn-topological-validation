"""Regenerate and score selected fits. Keep fresh computations separate from the reference data."""

import json
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from . import emt, synthetic
from topological_validation.fast_ls import run_fast_ls
from topological_validation.joint_study import run_julia


def _weak(directory):
    result = directory / synthetic.RESULT["wendy-wnll-d"]
    if not result.exists():
        codes = run_julia(
            [directory],
            solver="weak_nll",
            iterations=500,
            result_name=result.name,
            log_directory=directory / "logs",
        )
        if any(codes) or not result.exists():
            raise RuntimeError(f"JointWENDy failed. See {directory / 'logs'}")


@lru_cache(maxsize=None)
def _scorer(network):
    return synthetic.Scorer(network)


def _fit(cell, front):
    """Generate prerequisite datasets or estimates when the design uses them."""
    directory = cell.path()
    if cell.design == "two-stage":
        _fit(cell.box(), front)
        error = synthetic.generate_two_stage(cell, _scorer(cell.key).walls_of)
    else:
        if cell.design in {"dense", "oracle"}:
            error = synthetic.generate(cell.box())
            if error:
                raise RuntimeError(error)
        error = synthetic.generate(cell)
    if error:
        raise RuntimeError(error)
    if front == "pinn":
        synthetic.pinn_fit(cell)
    elif front == "wendy-wnll-d":
        _weak(directory)
    elif front in ("fast-ls", "fast-ls-wendy-init"):
        warm = front == "fast-ls-wendy-init"
        if warm:
            _weak(directory)
            directory = synthetic.wendy_init_bundle(directory)
            if directory is None:
                raise RuntimeError("JointWENDy returned no finite start.")
        if not (directory / "fast-ls.json").exists():
            run_fast_ls(directory, result_name="fast-ls.json", threads=1, measure=False, truth=not warm)
    else:
        raise ValueError(front)


def synthetic_fit(row):
    """Accept a row from results.synthetic() or results.example()."""
    cell = synthetic.Cell(row.section, row.key, row.design, row.variant, row.epsilon, int(row.seed))
    _fit(cell, row.front)
    with np.load(cell.path() / "dataset.npz") as data:
        result = _scorer(cell.key).score(cell, row.front, data["observed"])
    return result


def emt_fit(row):
    """Run one archived EMT design, including the initialization used for this arm."""
    cell = emt.Cell(row.point, row.design, int(row.seed), row.arm)
    emt.generate_pair((cell.point, cell.design, cell.seed, [cell.arm]))
    if row.front == "wendy-wnll-d":
        emt.fit_wendy(cell)
    elif row.front in {"fast-ls", "fast-ls-oracle"}:
        emt.fit_task((cell, "oracle" if row.front == "fast-ls-oracle" else "fit"))
    else:
        raise ValueError(row.front)
    path = cell.path() / emt.RESULTS[row.front]
    if not path.exists():
        raise RuntimeError(f"Missing {path}. See {emt.TMP / 'logs'}")
    return path


def emt_scores(*, profiles=False, workers=1):
    """Score all new EMT results together. Profiling depends on this set of fits."""
    options = SimpleNamespace(
        workers=workers, morse_workers=workers, minutes=float("inf"), cap=20, path_limit=90
    )
    emt.score(options)
    if profiles:
        emt.profile(options)
    return json.loads((emt.TMP / "rows.json").read_text())


def main():
    import argparse
    from . import results

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["core", "mixed3", "neighbors", "toggle9", "ambiguity", "emt"])
    parser.add_argument("--network")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--profiles", action="store_true", help="EMT only. Refit selected walls after scoring."
    )
    args = parser.parse_args()
    if args.study == "emt" and args.network:
        parser.error("EMT has a single network.")
    if args.study != "emt" and args.profiles:
        parser.error("--profiles applies only to EMT.")
    rows = results.emt() if args.study == "emt" else results.synthetic(args.study, args.network)
    if args.seed is not None:
        rows = rows[rows.seed == args.seed]
    if rows.empty:
        parser.error("No runs match this selection.")
    print(f"Requested {len(rows)} fits", flush=True)
    for i, row in enumerate(rows.itertuples(index=False), 1):
        print(i, row.method, row.design, row.seed, flush=True)
        if args.study == "emt":
            emt_fit(row)
        else:
            score = synthetic_fit(row)
            directory = synthetic.Cell(
                row.section, row.key, row.design, row.variant, row.epsilon, row.seed
            ).path()
            (directory / f"{row.front}-score.json").write_text(json.dumps(score, default=float) + "\n")
    if args.study == "emt":
        emt_scores(profiles=args.profiles)


if __name__ == "__main__":
    main()
