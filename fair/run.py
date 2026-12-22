"""Run the matched comparison locally, resuming from saved fits."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .design import FORK, ROOT, digest, panel, prepare, save_json

HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT / "data/comparison/protocol.md"


def sources():
    """Freeze the public implementation for each new set of fits."""
    paths = [
        PROTOCOL, PROTOCOL.with_suffix(".json"), ROOT / "requirements.txt", ROOT / "requirements-fit.txt",
        ROOT / "companion/protocol.py", ROOT / "companion/equilibria.py",
        ROOT / "v3/emt/verify.py", ROOT / "v3/matched.py",
        ROOT / "julia/Manifest.toml", ROOT / "julia/Project.toml",
    ]
    for directory, suffix in (("topological_validation", "*.py"), ("fair", "*.py"),
                              ("fair", "*.jl"), ("julia/src", "*.jl")):
        paths.extend((ROOT / directory).rglob(suffix))
    return sorted(paths)


def freeze(output, cases, development):
    checksums = {str(p.relative_to(ROOT)): digest(p) for p in sources()}
    plan = dict(development=development, cases=[asdict(c) for c in cases],
                files=checksums, dsgrn=FORK)
    if not development:
        original = json.loads(PROTOCOL.with_suffix(".json").read_text())
        if plan["cases"] != original["cases"] or plan["dsgrn"] != original["dsgrn"]:
            raise RuntimeError("The case design or DSGRN revision differs from the archived study")
    root = output / ("development" if development else "comparison")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise RuntimeError("Frozen files or design changed. Choose a new output directory.")
    else:
        if any(root.iterdir()):
            raise RuntimeError("A study without a protocol cannot be resumed")
        save_json(path, plan)
    print("Protocol SHA-256", digest(path), flush=True)
    return root


def prepare_one(task):
    root, case = task
    prepare(root, case)
    return case.name


def pinn_hardware(requested, root, cases):
    from topological_validation.inference.devices import device_dtype, device_name, resolve_device

    device = resolve_device(requested)
    hardware = dict(requested=requested, device=str(device), name=device_name(device),
                    dtype=str(device_dtype(device)), linear_dtype="torch.float64")
    for case in cases:
        saved = root / case.name / "PINN.json"
        if saved.exists() and json.loads(saved.read_text())["dtype"] != hardware["dtype"]:
            raise RuntimeError("PINN precision differs from saved fits. Choose a new output directory.")
    return hardware


def run_fit(args, paths, env):
    julia = ["julia", "--threads=1", f"--project={ROOT / 'julia'}", str(HERE / "fit.jl")]
    pinn = [sys.executable, "-B", "-m", "fair.pinn", "--device", args.device]
    jobs = []
    if args.stage in ("all", "julia"):
        todo = [p for p in paths if not all((p / f"{method}.json").exists() for method in ("LS", "WENDy"))]
        # Balance the much longer EMT fits across workers.
        todo.sort(key=lambda p: not p.name.startswith("emt_"))
        jobs.extend(julia + [str(p) for p in todo[i::args.workers]]
                    for i in range(min(args.workers, len(todo))))
    if args.stage in ("all", "pinn"):
        todo = [str(p) for p in paths if not (p / "PINN.json").exists()]
        if todo:
            jobs.append(pinn + todo)
    with ThreadPoolExecutor(max_workers=args.workers + 1) as pool:
        tasks = [pool.submit(subprocess.run, job, env=env, check=True) for job in jobs]
        for task in tasks:
            task.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--development", action="store_true", help="Reuse the development seeds")
    parser.add_argument("--stage", choices=["prepare", "pinn", "julia", "score", "all"], default="all")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
                        help="PINN device. By default try CUDA, then MPS, then CPU.")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--part", choices=["small", "emt", "all"], default="all")
    parser.add_argument("--replicate", type=int, choices=range(10))
    parser.add_argument("--case", help="Fit a single case by name, e.g. toggle_reference_box_0.01_86001000")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one worker is required")
    cases = list(panel(args.development))
    selected = [c for c in cases if (args.case is None or c.name == args.case)
                and (args.part == "all" or (c.key == "emt") == (args.part == "emt"))
                and (args.replicate is None or c.seed % 100 == args.replicate)]
    if not selected:
        parser.error("No cases belong to this subset")
    root = freeze(args.output.resolve(), cases, args.development)
    print(len(selected), "of", len(cases), "cases at", root, flush=True)
    hardware = {}
    if args.stage in ("all", "pinn"):
        hardware = pinn_hardware(args.device, root, cases)
        args.device = hardware["device"]
        print("PINN device", hardware["name"], hardware["dtype"], flush=True)
    if args.stage in ("all", "julia"):
        subprocess.run(["julia", f"--project={ROOT / 'julia'}", "-e",
                        'using Optim, JSON3, Statistics, DelimitedFiles; println(VERSION)'], check=True)
    if args.stage in ("all", "julia", "score"):
        from .score import check_fork, report
        check_fork()
    start = datetime.now(timezone.utc)
    packages = ["numpy", "scipy", "networkx"]
    if hardware:
        packages.append("torch")
    if args.stage in ("all", "score"):
        packages.append("DSGRN")
    record = dict(case=args.case, stage=args.stage, part=args.part, replicate=args.replicate, workers=args.workers, pinn=hardware,
                  host=platform.platform(), python=sys.version,
                  packages={k: version(k) for k in packages})
    save_json(root / f"session-{start.strftime('%Y%m%dT%H%M%S%f')}.json", record)
    if args.stage in ("prepare", "all", "pinn", "julia"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name in pool.map(prepare_one, [(root, c) for c in selected]):
                print("Ready", name, flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.stage in ("all", "pinn", "julia"):
        run_fit(args, [root / case.name for case in selected], env)
    if args.stage in ("all", "score"):
        suffix = f"-{args.case}" if args.case is not None else f"-{args.part}-{args.replicate}"
        report(root, selected, suffix="" if selected == cases else suffix)
        print("Completed", len(selected), "paired datasets", flush=True)


if __name__ == "__main__":
    main()
