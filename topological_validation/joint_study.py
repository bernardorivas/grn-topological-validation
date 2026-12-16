"""Run the JointWENDy weak likelihood solver."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import os
from pathlib import Path
import subprocess

JULIA_PROJECT = Path(__file__).resolve().parents[1] / "julia"
SOLVERS = ("irls", "weak_nll", "wls")
D_EFF_MODES = ("none", "data_estimated")


def run_julia(
    directories: list[Path],
    *,
    processes: int = 1,
    kmax: int = 20,
    iterations: int = 200,
    evaluate_only: bool = False,
    log_directory: Path | None = None,
    solver: str = "irls",
    d_eff_mode: str = "none",
    result_name: str = "joint-result.json",
    max_outer: int = 30,
    time_limit: float = 600.0,
) -> list[int]:
    """Run ``run_joint_wendy.jl`` on the bundles in ``processes`` parallel groups.

    ``solver`` is ``irls`` (default), ``weak_nll`` (IRLS warm start, then the
    weak negative log-likelihood), or ``wls``; ``d_eff_mode`` is ``none`` (fit
    with the bundle's Hill exponents) or ``data_estimated`` (``d_eff`` from the
    noise scale the engine estimates from the data).  Each bundle receives
    ``result_name``.  BLAS threads default to one per process: the blocks are
    small and many processes run in parallel.
    """

    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    if d_eff_mode not in D_EFF_MODES:
        raise ValueError(f"d_eff_mode must be one of {D_EFF_MODES}")
    if not directories:
        return []
    groups = [directories[index::processes] for index in range(processes)]
    groups = [group for group in groups if group]
    blas_threads = int(os.environ.get("PINN_DSGRN_BLAS_THREADS", 1))

    def launch(indexed_group):
        index, group = indexed_group
        command = [
            "julia",
            f"--project={JULIA_PROJECT}",
            str(JULIA_PROJECT / "run_joint_wendy.jl"),
            *[str(directory) for directory in group],
            f"--kmax={kmax}",
            f"--iterations={iterations}",
            f"--blas-threads={blas_threads}",
            f"--solver={solver}",
            f"--d-eff-mode={d_eff_mode}",
            f"--result-name={result_name}",
            f"--max-outer={max_outer}",
            f"--time-limit={time_limit}",
        ]
        if evaluate_only:
            command.append("--evaluate-only")
        completed = subprocess.run(command, capture_output=True, text=True)
        if log_directory is not None:
            log_directory.mkdir(parents=True, exist_ok=True)
            (log_directory / f"julia-{index:02d}.log").write_text(completed.stdout + "\n" + completed.stderr)
        return completed.returncode

    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        return list(pool.map(launch, enumerate(groups)))
