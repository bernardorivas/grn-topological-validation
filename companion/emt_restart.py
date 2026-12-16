"""Reproduce the EMT optimization sensitivity analysis in a separate output tree."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "emt-restart"
OUT = ROOT / "runs/emt-restart"
ARCHIVE = OUT / "inputs"
ROUND = 1


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False) + "\n")


def prepare():
    """Regenerate the simulated observations, including masking, independently of the old sweep."""
    import numpy as np
    from . import emt as c
    from topological_validation.wendy_exchange import export_joint_wendy_trajectories

    model, _, template = c.network()
    for name, doc in read(DATA / "inputs.json").items():
        point, design, seed, arm = name.split("/")
        seed = int(seed[4:])
        target = ARCHIVE / "cells" / name
        data = c.simulate(point, design, seed).observed_states.copy()
        if arm == "hidden":
            data[:, :, model.node_names.index(c.HIDDEN)] = 1.0
        if sha256(data.astype("<f8").tobytes()).hexdigest() != doc["sha256"]:
            raise ValueError(f"Regenerated observations differ from the original experiment for {name}")
        req = doc.pop("request")
        export_joint_wendy_trajectories(
            target,
            case="emt",
            model=model,
            template=template,
            times=[c.TIMES[design]] * len(data),
            observed=list(data),
            initial_conditions=c.initial_conditions(),
            noise_model="lognormal",
            generator_family="hill",
            epsilon=c.EPSILON,
            seed=c.noise_seed(point, design, seed),
            fit_family="hill",
            starts=[req["estimate"]],
            start_policy="retained estimate",
            truth=c.truth_point(point),
        )
        np.savez(target / "dataset.npz", observed=data, times=c.TIMES[design])
        write(target / "profile-request.json", req)
        write(target / "profile.json", doc)
        print(name, "observations match", flush=True)


def affected():
    for f in sorted((ARCHIVE / "cells").glob("**/profile.json")):
        indices = [i for i, w in enumerate(read(f)["inequalities"], 1) if w["chi2_drop"] < 0]
        if indices:
            yield f.parent, OUT / f.parent.relative_to(ARCHIVE), indices


def candidates(dest, indices):
    for i in indices:
        for t in read(dest / "restart" / f"{i:02}.json")["trials"]:
            if t["finite"]:
                yield f"wall-{i}-{t['damping']}", t


def folder(dest, number):
    return dest if number == 1 else dest / f"round-{number}"


def followup(dest, number):
    base = folder(dest, number)
    return [
        w["index"]
        for w in map(read, sorted((base / "profiles").glob("*.json")))
        if w["delta"] is not None and w["delta"] < 0
    ]


def incumbent(case, index, number):
    name = f"{index:02}.json"
    first = next(
        read(case / path / name)["replay"] for path in ("prior", "restart") if (case / path / name).exists()
    )
    previous = [first] + [read(folder(case, n) / "profiles" / name) for n in range(1, number)]
    return min((x for x in previous if x["rss"] is not None), key=lambda x: x["rss"])


def generate(action):
    for src, case, indices in affected():
        dest = folder(case, ROUND)
        if ROUND > 1:
            indices = followup(case, ROUND - 1)
            if not indices:
                continue
        if action == "release":
            for i in indices:
                yield dict(
                    src=str(src),
                    dst=str(dest / "restart" / f"{i:02}.json"),
                    wall=str(folder(case, ROUND - 1) / "profiles" / f"{i:02}.json"),
                )
        if action == "restart":
            for i in indices:
                yield dict(src=str(src), dst=str(dest / "restart" / f"{i:02}.json"), index=i)
        if action == "prior":
            for i in range(1, 1 + len(read(src / "profile.json")["inequalities"])):
                if i not in indices:
                    yield dict(src=str(src), dst=str(dest / "prior" / f"{i:02}.json"), index=i)
        if action == "original":
            yield dict(src=str(src), dst=str(dest / "original.json"), initial=None)
        if action == "refine":
            start = min(candidates(dest, indices), key=lambda x: x[1]["rss"])[1]
            yield dict(src=str(src), dst=str(dest / "refine.json"), initial=start)
        if action == "estimate":
            names = ("refine", "original") if ROUND == 1 else ("refine",)
            options = list(candidates(dest, indices)) + [
                (name, read(dest / f"{name}.json")) for name in names
            ]
            source, best = min(options, key=lambda x: x[1]["rss"])
            yield dict(src=str(src), dst=str(dest / "best.json"), initial=best, source=source)
        if action == "profile":
            for i in range(1, 1 + len(read(src / "profile-request.json")["inequalities"])):
                job = dict(
                    src=str(src),
                    dst=str(dest / "profiles" / f"{i:02}.json"),
                    index=i,
                    best=str(dest / "best.json"),
                )
                if ROUND >= 3:
                    job["incumbent"] = incumbent(case, i, ROUND)
                yield job
        if action in ("verify", "continue"):
            p, d, s, a = src.relative_to(ARCHIVE / "cells").parts
            report = OUT / ("pre-precision" if action == "continue" else "report") / "endpoints.json"
            points = read(report if report.exists() else DATA / "endpoints.json")[f"{p}/{d}/{a}/{int(s[4:])}"]
            digest = sha256(json.dumps(points, sort_keys=True).encode()).hexdigest()
            if action == "verify":
                yield dict(src=str(src), dst=str(OUT / "verification" / f"{digest}.json"), points=points)
            else:
                directory = report.parent if report.exists() else DATA
                with (directory / "profiles.csv").open(newline="") as file:
                    pending = {
                        w["label"]
                        for w in csv.DictReader(file)
                        if w["converged"] == "0"
                        and (w["point"], w["design"], int(w["seed"]), w["arm"]) == (p, d, int(s[4:]), a)
                    }
                for w in points["walls"]:
                    if w["label"] in pending:
                        path = OUT / "continue" / f"{digest}-{w['index']}.json"
                        yield dict(src=str(src), dst=str(path), point=w, best=points["best"])


def batch(action, workers):
    jobs = [job for job in generate(action) if not Path(job["dst"]).exists()]
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(action, len(jobs), "new tasks", flush=True)

    def worker(n):
        spec = logs / f"{action}-{os.getpid()}-{n}.json"
        write(spec, jobs[n::workers])
        cmd = [
            "julia",
            "--threads=1",
            "--startup-file=no",
            f"--project={ROOT / 'julia'}",
            str(HERE / "emt_restart.jl"),
            action,
            str(spec),
        ]
        with spec.with_suffix(".log").open("w") as log:
            subprocess.run(
                cmd,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker, range(min(len(jobs), workers))))


def verify(workers):
    """Check feasibility and replay every saved RSS. Reintegrate without changing the parameters."""
    batch("verify", workers)
    rows = []
    for job in generate("verify"):
        check = read(Path(job["dst"]))
        point, design, seed, arm = Path(job["src"]).relative_to(ARCHIVE / "cells").parts
        assert check["best_rss"] < check["old_rss"]
        for w in check["walls"]:
            rows.append(
                dict(
                    point=point,
                    design=design,
                    arm=arm,
                    seed=int(seed[4:]),
                    old_rss=check["old_rss"],
                    best_rss=check["best_rss"],
                    **w,
                )
            )
    assert len(rows) == 61
    with (OUT / "verification.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Tighter integration",
        len(rows),
        "walls, min D",
        min(r["delta"] for r in rows),
        "negative",
        sum(r["delta"] < 0 for r in rows),
        "max constraint error",
        max(r["wall_error"] for r in rows),
    )


def precision_pass(workers):
    """Continue the unconverged constrained fits once with tighter integration."""
    before = OUT / "pre-precision"
    before.mkdir(exist_ok=True)
    for name in ("fits.csv", "profiles.csv", "endpoints.json", "graphs.json"):
        if not (before / name).exists():
            shutil.copyfile(OUT / "report" / name, before / name)
    batch("continue", workers)
    with (before / "fits.csv").open(newline="") as file:
        fits = list(csv.DictReader(file))
    rows = []
    for job in generate("continue"):
        src = Path(job["src"])
        point, design, seed, arm = src.relative_to(ARCHIVE / "cells").parts
        seed = int(seed[4:])
        base = next(
            w
            for w in fits
            if (w["point"], w["design"], int(w["seed"]), w["arm"]) == (point, design, seed, arm)
        )
        case = folder(OUT / src.relative_to(ARCHIVE), int(base["rounds"]))
        saved = job["point"]
        rss, s2 = float(base["final_rss"]), float(base["s2"])
        prior = (saved["rss"] - rss) / s2
        trial = read(Path(job["dst"]))
        assert trial["label"] == saved["label"]
        d = trial["ordinary_delta"]
        retain = trial["in_box"] and d is not None and d < prior
        rows.append(
            dict(
                point=point,
                design=design,
                seed=seed,
                arm=arm,
                label=saved["label"],
                original_D=prior,
                tighter_start_rss=trial["initial_rss"],
                tighter_end_rss=trial["rss"],
                tighter_D=trial["delta"],
                study_D=d,
                iterations=trial["iterations"],
                converged=int(trial["converged"]),
                retained=int(retain),
            )
        )
        if retain:
            name = f"{saved['index']:02}.json"
            old = case / "profiles-before-precision" / name
            current = case / "profiles" / name
            if not old.exists():
                write(old, read(current))
            trial.update(
                index=saved["index"],
                estimate_rss=rss,
                s2=s2,
                tight_rss=trial["rss"],
                rss=rss + s2 * d,
                path="tight",
                on_wall=True,
                delta=d,
            )
            write(current, trial)
    if rows:
        with (OUT / "continuations.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def experiment(workers):
    """Keep the original wall list. Repeat only for cases with a newly improved feasible point."""
    global ROUND
    for action in ("restart", "prior", "original", "refine", "estimate", "profile"):
        batch(action, workers)
    while any(followup(case, ROUND) for _, case, _ in affected()):
        ROUND += 1
        if ROUND > 6:
            raise RuntimeError("Lower wall points remain after six rounds. Inspect the raw residuals.")
        print("Round", ROUND, flush=True)
        for action in ("release", "refine", "estimate", "profile"):
            batch(action, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "run",
            "prepare",
            "restart",
            "prior",
            "original",
            "refine",
            "estimate",
            "profile",
            "release",
            "verify",
            "continue",
        ],
    )
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--archive", type=Path, help="use original EMT bundles instead of regenerated inputs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    ROUND = args.round
    if (
        ROUND < 1
        or (ROUND == 1 and args.action == "release")
        or (
            ROUND > 1
            and args.action in ("restart", "prior", "original", "prepare", "run", "verify", "continue")
        )
    ):
        parser.error("use restart and original in round 1, release only in later rounds")
    OUT = args.out.resolve()
    ARCHIVE = args.archive.resolve() if args.archive else OUT / "inputs"
    if not args.archive and args.action in ("prepare", "run", "verify"):
        prepare()
    if args.action == "prepare":
        if args.archive:
            parser.error("prepare writes only to a fresh input tree under --out")
    else:
        if sum(len(indices) for _, _, indices in affected()) != 29:
            parser.error("run prepare first, or provide the EMT archive")
        if args.action == "run":
            experiment(args.workers)
        elif args.action == "continue":
            precision_pass(args.workers)
            experiment(args.workers)
        elif args.action == "verify":
            verify(args.workers)
        else:
            batch(args.action, args.workers)
