"""Run FastLS on log concentrations with shared kinetics and trajectory-specific initial states.

The fitted coordinates are lifted to q = (log L, log(U - L), log T). The working covariance for the synthetic screen uses the larger of the residual variance and the estimated noise variance. Hidden scale directions are excluded from the pushed covariance. The EMT gate accounts for sample size and sampling times.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import comb
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

MAD_NORMAL = 0.6744897501960817

FAST_LS_RESULT_SCHEMA = "pinn-dsgrn.fast-ls-result.v1"
FAST_LS_SIMULATION_SCHEMA = "pinn-dsgrn.fast-ls-simulation.v1"
JULIA_PROJECT = Path(__file__).resolve().parents[1] / "julia"
RUNNER = JULIA_PROJECT / "run_fast_ls.jl"
PROFILE_RUNNER = JULIA_PROJECT / "profile_fast_ls.jl"
FAST_LS_PROFILE_SCHEMA = "pinn-dsgrn.fast-ls-profile.v1"
MATRIX_KEYS = (
    "gauss_newton",
    "fisher",
    "eq8",
    "fisher_sigma_hat",
    "dispersion_fisher",
    "fisher_information",
    "gram",
    "sandwich_middle",
    "hessian",
)


def julia_executable() -> str:
    """``PINN_DSGRN_JULIA``, else ``julia`` on the path, or a clear error if Julia is missing."""

    path = os.environ.get("PINN_DSGRN_JULIA") or shutil.which("julia")
    if not path:
        raise FileNotFoundError("Install Julia and put julia on PATH to run FastLS.")
    return path


@dataclass(frozen=True)
class FastLSRun:
    """One runner invocation: the result path(s), return code, wall time, and peak memory."""

    outputs: tuple[Path, ...]
    return_code: int
    wall_seconds: float | None
    max_rss_bytes: int | None
    stderr: str


def run_fast_ls(
    bundles: str | Path | Sequence[str | Path],
    *,
    result_name: str = "fast-ls-result.json",
    output: str | Path | None = None,
    observed_species: Sequence[str] | None = None,
    unobserved_species: Sequence[str] | None = None,
    starts: int | None = None,
    threads: int = 1,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    max_iterations: int = 500,
    time_limit: float = 3600.0,
    decrement_tol: float = 1e-4,
    z_bound: float = 15.0,
    noise_model: str | None = None,
    damping: str = "both",
    select: str = "converged",
    starts_from: str | Path | None = None,
    start_indices: Sequence[int] | None = None,
    truth_start: bool = False,
    policy: str = "full",
    passes: Sequence[str] | None = None,
    screen_iterations: int = 100,
    race_keep: int = 4,
    polish_iterations: int = 300,
    extra_starts: str | Path | None = None,
    mode: str = "fit",
    truth: bool = True,
    measure: bool = True,
    check: bool = True,
) -> FastLSRun:
    """Run ``julia/run_fast_ls.jl`` on one or more bundles.

    Every start is fitted with the More damping and with ``mu I`` (``damping="both"``) and the
    better pass is kept; ``damping="more"`` or ``"identity"`` runs one pass.  ``select="lowest"``
    keeps the start with the lowest objective, converged or not;
    ``starts_from`` (a FastLS result of the same bundle: a file name inside the bundle or a
    path) starts every fit at the end point of the corresponding start of that result;
    ``start_indices`` fits only the listed (0-based) starts; ``truth_start`` fits once from the
    bundle's truth (an oracle reference, start index -1).  ``passes`` names the damping passes
    (overriding ``damping``); ``policy="race"`` runs every (start, pass) for
    ``screen_iterations``, continues the ``race_keep`` lowest, and polishes the lowest;
    ``extra_starts`` is a JSON file ``{"starts": [q, ...]}`` appended to the starts of the
    bundle.  A start that fails numerically is recorded and leaves the others alone.  With ``measure``
    (macOS or Linux ``/usr/bin/time``), the wall time and peak resident set size of the whole
    Julia process (start-up and compilation included) are recorded.
    """

    paths = [Path(bundles)] if isinstance(bundles, (str, Path)) else [Path(item) for item in bundles]
    if observed_species and unobserved_species:
        raise ValueError("give observed_species or unobserved_species, not both")
    command = [
        julia_executable(),
        f"--project={JULIA_PROJECT}",
        f"--threads={max(1, int(threads))}",
        str(RUNNER),
    ]
    command += [str(path) for path in paths]
    command += [
        f"--mode={mode}",
        f"--result-name={result_name}",
        f"--rtol={rtol:g}",
        f"--atol={atol:g}",
        f"--max-iterations={max_iterations}",
        f"--time-limit={time_limit:g}",
        f"--decrement-tol={decrement_tol:g}",
        f"--z-bound={z_bound:g}",
        f"--damping={damping}",
        f"--select={select}",
    ]
    if starts_from is not None:
        command.append(f"--starts-from={starts_from}")
    if start_indices is not None:
        command.append("--start-indices=" + ",".join(str(int(k)) for k in start_indices))
    command += [
        f"--policy={policy}",
        f"--screen-iterations={screen_iterations}",
        f"--race-keep={race_keep}",
        f"--polish-iterations={polish_iterations}",
    ]
    if passes:
        command.append("--passes=" + ",".join(passes))
    if extra_starts is not None:
        command.append(f"--extra-starts={Path(extra_starts)}")
    if output is not None:
        command.append(f"--output={Path(output)}")
    if observed_species:
        command.append("--observed=" + ",".join(observed_species))
    if unobserved_species:
        command.append("--unobserved=" + ",".join(unobserved_species))
    if starts is not None:
        command.append(f"--starts={int(starts)}")
    if noise_model is not None:
        command.append(f"--noise-model={noise_model}")
    if not truth:
        command.append("--no-truth")
    if truth_start:
        command.append("--truth-start")
    timer = Path("/usr/bin/time")
    if measure and timer.exists():
        command = [str(timer), "-l" if sys.platform == "darwin" else "-v", *command]
    completed = subprocess.run(command, capture_output=True, text=True)
    wall, rss = _parse_time(completed.stderr) if measure else (None, None)
    outputs = tuple(
        Path(line.strip()) for line in completed.stdout.splitlines() if line.strip().endswith(".json")
    )
    if check and completed.returncode != 0:
        raise RuntimeError(f"run_fast_ls.jl failed ({completed.returncode}):\n{completed.stderr[-3000:]}")
    return FastLSRun(outputs, completed.returncode, wall, rss, completed.stderr)


def _parse_time(stderr: str) -> tuple[float | None, int | None]:
    wall = re.search(r"([\d.]+)\s+real", stderr)
    rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    if wall is None:  # GNU time -v
        elapsed = re.search(r"Elapsed \(wall clock\) time.*: (?:(\d+):)?(\d+):([\d.]+)", stderr)
        if elapsed:
            hours = int(elapsed.group(1) or 0)
            wall = hours * 3600 + int(elapsed.group(2)) * 60 + float(elapsed.group(3))
        kib = re.search(r"Maximum resident set size \(kbytes\): (\d+)", stderr)
        return (wall if isinstance(wall, float) else None), (int(kib.group(1)) * 1024 if kib else None)
    return float(wall.group(1)), (int(rss.group(1)) if rss else None)


def _as_array(value: Any) -> Any:
    return None if value is None else np.asarray(value, dtype=np.float64)


def load_fast_ls_result(path: str | Path) -> dict[str, Any]:
    """Load a result and convert coordinates and covariance rows to arrays."""

    document = json.loads(Path(path).read_text())
    if document.get("schema") != FAST_LS_RESULT_SCHEMA:
        raise ValueError(f"unsupported fast LS result schema in {path}")
    size = len(document["parameter_names"])
    for key in ("best", "truth"):
        record = document.get(key)
        if not record or record.get("coordinates") is None:
            continue
        record["coordinates"] = np.asarray(record["coordinates"], dtype=np.float64)
        if record["coordinates"].shape != (size,):
            raise ValueError(f"{key} coordinates have the wrong size")
        record["u"] = _as_array(record.get("u"))
        covariance = record.get("covariance") or {}
        for name in MATRIX_KEYS:
            if covariance.get(name) is not None:
                matrix = np.asarray(covariance[name], dtype=np.float64)
                if matrix.shape != (size, size):
                    raise ValueError(f"{key} covariance {name} has the wrong shape")
                covariance[name] = matrix
        for name, rows in list((covariance.get("u_space") or {}).items()):
            covariance["u_space"][name] = _as_array(rows)
    for record in document.get("starts", []):
        for name in ("coordinates", "u", "initial_coordinates"):
            if record.get(name) is not None:
                record[name] = np.asarray(record[name], dtype=np.float64)
    return document


def load_fast_ls_simulation(path: str | Path) -> list[NDArray[np.float64]]:
    """Log states (rows: observation times) of every trajectory from ``--mode=simulate``."""

    document = json.loads(Path(path).read_text())
    if document.get("schema") != FAST_LS_SIMULATION_SCHEMA:
        raise ValueError(f"unsupported fast LS simulation schema in {path}")
    return [np.asarray(states, dtype=np.float64) for states in document["log_states"]]


def simulate_bundle(
    bundle: str | Path,
    *,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    output: str | Path | None = None,
    threads: int = 1,
) -> list[NDArray[np.float64]]:
    """Integrate every trajectory of ``bundle`` at its truth from its recorded initial conditions."""

    run = run_fast_ls(
        bundle,
        mode="simulate",
        rtol=rtol,
        atol=atol,
        output=output,
        threads=threads,
        result_name="fast-ls-simulation.json",
        measure=False,
    )
    return load_fast_ls_simulation(run.outputs[0])


def fit_gate(result: dict[str, Any], threshold: float = 1.5) -> bool | None:
    """Converged and ``s2 / mean(sigma_hat^2) <= threshold``; ``None`` when no noise estimate exists."""

    best = result.get("best")
    if not best:
        return False
    ratio = best.get("fit_gate_ratio")
    if ratio is None or not result.get("sigma_available", True):
        return None
    return bool(best.get("converged")) and float(ratio) <= threshold


def noise_estimate_spread(
    times: ArrayLike, trajectories: int, species: int, *, draws: int = 100, seed: int = 0
) -> tuple[float, float]:
    """Bias and standard deviation of ``mean(sigma_hat^2) / sigma^2`` on pure noise.

    ``sigma_hat`` is the engine's estimate (``julia/src/weakform/noise.jl``: the smaller of the
    MADs of the normalized differences of orders 4 and 6, on the uniform segments of at least 12
    points, the finest ones first), simulated on white noise with the sampling of the data:
    ``trajectories`` copies of the grid ``times``, ``species`` independent species.
    """

    from .datasets import uniform_segments

    grid = np.asarray(times, dtype=np.float64)
    segments = [seg for seg in uniform_segments(grid) if len(seg) >= 12]
    if not segments:
        return float("nan"), float("nan")
    steps = [float(np.median(np.diff(grid[list(seg)]))) for seg in segments]
    finest = [seg for seg, step in zip(segments, steps) if step <= 1.5 * min(steps)]
    if trajectories * sum(len(seg) - 6 for seg in finest) < 40:
        finest = segments
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for draw in range(draws):
        estimates = []
        for order in (4, 6):
            scale = np.sqrt(float(comb(2 * order, order)))
            pooled: list[NDArray[np.float64]] = []
            for seg in finest:
                noise = rng.standard_normal((trajectories, len(seg)))
                pooled.append(np.abs(np.diff(noise, n=order, axis=1)).ravel() / scale)
            estimates.append(float(np.median(np.concatenate(pooled))) / MAD_NORMAL)
        values[draw] = min(estimates) ** 2
    return float(values.mean() - 1.0), float(values.std(ddof=1) / np.sqrt(max(1, species)))


def fit_gates(
    result: dict[str, Any],
    *,
    times: ArrayLike | None = None,
    sigma: float | None = None,
    legacy_threshold: float = 1.5,
    width: float = 3.0,
    p_threshold: float = 1e-3,
) -> dict[str, Any]:
    """The legacy gate and the sample-size-aware gates of a fit.

    - ``legacy``: converged and ``s2 / mean(sigma_hat^2) <= 1.5``;
    - ``chi2``: converged and ``ratio <= 1 + width sqrt(2 / dof)``, the noise variance taken as
      known (``p_value`` is the matching upper tail of ``dof ratio`` under ``chi^2_dof``);
    - ``chi2_noise_aware``: the same with ``width sqrt(2 / dof + v)``, ``v`` the sampling variance
      of ``mean(sigma_hat^2) / sigma^2`` (:func:`noise_estimate_spread`, needs ``times``) and its
      bias removed.  ``sigma_hat`` is itself estimated, so ``chi2`` alone rejects good fits more
      often than its nominal level.

    ``sigma`` (a known or external noise level) replaces the estimate, with ``v = 0``; a gate
    without any noise level is ``None``.
    """

    best = result.get("best")
    out: dict[str, Any] = {
        "converged": bool(best and best.get("converged")),
        "ratio": None,
        "dof": result.get("dof"),
        "legacy": False,
        "chi2": False,
        "chi2_noise_aware": False,
        "noise_source": None,
    }
    if not best or best.get("s2") is None:
        return out
    dof = int(result["dof"])
    bias = spread = 0.0
    if sigma is not None:
        ratio, out["noise_source"] = float(best["s2"]) / float(sigma) ** 2, "external"
    elif result.get("sigma_available") and best.get("fit_gate_ratio") is not None:
        ratio, out["noise_source"] = float(best["fit_gate_ratio"]), "finite differences"
        if times is not None:
            bias, spread = noise_estimate_spread(
                times, int(result["trajectory_count"]), len(result["observed_species"])
            )
    else:
        out.update({"legacy": None, "chi2": None, "chi2_noise_aware": None})
        return out
    naive = 1.0 + width * np.sqrt(2.0 / dof)
    aware = 1.0 + width * np.sqrt(2.0 / dof + spread**2)
    corrected = ratio * (1.0 + bias)
    p_value = float(chi2.sf(dof * ratio, dof))
    converged = out["converged"]
    out.update(
        {
            "ratio": ratio,
            "threshold_chi2": float(naive),
            "threshold_noise_aware": float(aware),
            "sigma_bias": float(bias),
            "sigma_spread": float(spread),
            "ratio_bias_corrected": float(corrected),
            "p_value": p_value,
            "p_gate": converged and p_value > p_threshold,
            "legacy": converged and ratio <= legacy_threshold,
            "chi2": converged and ratio <= float(naive),
            "chi2_noise_aware": converged and corrected <= float(aware),
        }
    )
    return out


def start_spread(result: dict[str, Any], *, window: float = 10.0) -> dict[str, Any]:
    """Objectives of the starts against the selected one, in chi-square units (``2 (f - f_best) / s2``).

    ``within_window`` counts the starts within ``window`` units of the selected estimate (one means
    that no other start confirms it); ``lower_start`` is true when some start, converged or not, ends
    more than ``0.1`` unit below it.
    """

    best = result.get("best") or {}
    if best.get("s2") is None:
        return {
            "starts": len(result.get("starts", [])),
            "finite": 0,
            "within_window": 0,
            "lower_start": None,
            "gaps": [],
        }
    gaps = [
        2.0 * (float(s["objective"]) - float(best["objective"])) / float(best["s2"])
        for s in result.get("starts", [])
        if s.get("objective") is not None
    ]
    return {
        "starts": len(result.get("starts", [])),
        "finite": len(gaps),
        "within_window": sum(1 for gap in gaps if gap <= window),
        "lower_start": any(gap < -0.1 for gap in gaps),
        "gaps": sorted(float(gap) for gap in gaps),
    }


def profile_request(
    bundle: str | Path,
    result: dict[str, Any],
    inequalities: Sequence[dict[str, Any]],
    output: str | Path,
    *,
    max_iterations: int = 100,
    path_limit: float | None = None,
    s2: float | None = None,
) -> dict[str, Any]:
    """Request of ``profile_fast_ls.jl`` for the best estimate of ``result`` (a loaded FastLS result).

    ``inequalities`` follow the wall schema of ``profile_fast_ls.jl``
    (:func:`topological_validation.distinguishability.wall_specification`).
    """

    best = result["best"]
    return {
        "bundle": str(Path(bundle).resolve()),
        "estimate": np.asarray(best["coordinates"], dtype=float).tolist(),
        "log_initial_conditions": [list(map(float, column)) for column in best["log_initial_conditions"]],
        "observed_species": list(result["observed_species"]),
        "rtol": result["settings"]["rtol"],
        "atol": result["settings"]["atol"],
        "max_iterations": int(max_iterations),
        "path_limit": path_limit,
        "s2": float(best["s2"]) if s2 is None else float(s2),
        "inequalities": [wall for wall in inequalities if wall is not None],
        "output": str(Path(output).resolve()),
    }


def profile_fast_ls(
    requests: Sequence[str | Path] | str | Path, *, threads: int = 1, check: bool = True
) -> list[dict[str, Any]]:
    """Run ``profile_fast_ls.jl`` on request files in one Julia process; returns the loaded results."""

    paths = [Path(requests)] if isinstance(requests, (str, Path)) else [Path(item) for item in requests]
    command = [
        julia_executable(),
        f"--project={JULIA_PROJECT}",
        f"--threads={max(1, int(threads))}",
        str(PROFILE_RUNNER),
    ]
    completed = subprocess.run([*command, *map(str, paths)], capture_output=True, text=True)
    if check and completed.returncode != 0:
        raise RuntimeError(f"profile_fast_ls.jl failed ({completed.returncode}):\n{completed.stderr[-3000:]}")
    return [
        load_fast_ls_profile(line.strip())
        for line in completed.stdout.splitlines()
        if line.strip().endswith(".json")
    ]


def load_fast_ls_profile(path: str | Path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text())
    if document.get("schema") != FAST_LS_PROFILE_SCHEMA:
        raise ValueError(f"unsupported fast LS profile schema in {path}")
    return document


def scorer_record(result: dict[str, Any], covariance: str = "dispersion_fisher") -> dict[str, Any] | None:
    """The best estimate in the form :meth:`RegionScorer.score_point` expects.

    ``covariance`` names the matrix used for every Wald test (``eq8``, ``fisher``, and
    ``dispersion_fisher`` all receive it).  The information matrices are dropped so that the
    scorer does not recompute a gauge-aware inverse that ignores hidden-scale directions.
    """

    best = result.get("best")
    if not best or best.get("coordinates") is None:
        return None
    matrix = best["covariance"].get(covariance)
    if matrix is None:
        matrix = best["covariance"]["gauss_newton"]
    return {
        "coordinates": best["coordinates"],
        "objective": best["objective"],
        "gradient_norm": best.get("gradient_norm"),
        "converged": best.get("converged"),
        "solver": "fast_ls",
        "newton_decrement": best.get("decrement"),
        "covariance": {"eq8": matrix, "fisher": matrix, "dispersion_fisher": matrix},
    }


def best_start_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Convergence counts and timing over the starts."""

    starts = result.get("starts", [])
    best = result.get("best") or {}
    return {
        "starts": len(starts),
        "converged_starts": sum(1 for item in starts if item.get("converged")),
        "best_converged": best.get("converged"),
        "best_start": best.get("start_index"),
        "unconverged_start_with_lower_objective": best.get("unconverged_start_with_lower_objective"),
        "start_objectives": [item.get("objective") for item in starts],
        "start_seconds": [item.get("seconds") for item in starts],
        "fit_seconds": result.get("fit_seconds"),
        "engine_seconds": result.get("seconds"),
    }


__all__ = [
    "FAST_LS_PROFILE_SCHEMA",
    "FAST_LS_RESULT_SCHEMA",
    "FAST_LS_SIMULATION_SCHEMA",
    "FastLSRun",
    "best_start_summary",
    "fit_gate",
    "fit_gates",
    "julia_executable",
    "load_fast_ls_profile",
    "load_fast_ls_result",
    "load_fast_ls_simulation",
    "noise_estimate_spread",
    "profile_fast_ls",
    "profile_request",
    "run_fast_ls",
    "scorer_record",
    "simulate_bundle",
    "start_spread",
]
