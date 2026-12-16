"""Exchange trajectory bundles between Python and Julia."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import RegulatoryModel, RegulatoryParameters
from .parameterization import LUTParameterization

JOINT_WENDY_BUNDLE_SCHEMA = "pinn-dsgrn.wendy-bundle.v2"
JOINT_WENDY_BUNDLE_SCHEMA_V3 = "pinn-dsgrn.wendy-bundle.v3"
JOINT_WENDY_RESULT_SCHEMA = "pinn-dsgrn.wendy-joint-result.v2"
LEGACY_JOINT_WENDY_RESULT_SCHEMA = "pinn-dsgrn.wendy-joint-result.v1"
JOINT_WENDY_RESULT_SCHEMAS = (JOINT_WENDY_RESULT_SCHEMA, LEGACY_JOINT_WENDY_RESULT_SCHEMA)

ENGINE = "pinn-dsgrn native weak-form engine (julia/src/JointWENDy.jl)"
COVARIANCE_KEYS = ("eq8", "fisher", "dispersion_fisher", "hessian_inverse", "sandwich")
INFORMATION_KEYS = ("fisher_information", "gram", "sandwich_middle", "hessian")


def _finite_vector(values: ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return result


def is_equispaced(times: ArrayLike) -> bool:
    """One constant step (relative tolerance 1e-10)."""

    steps = np.diff(np.asarray(times, dtype=np.float64))
    return steps.size > 0 and bool(np.allclose(steps, steps[0], rtol=1e-10, atol=1e-12))


def export_joint_wendy_trajectories(
    directory: str | Path,
    *,
    case: str,
    model: RegulatoryModel,
    template: RegulatoryParameters,
    times: Sequence[ArrayLike],
    observed: Sequence[ArrayLike],
    initial_conditions: ArrayLike,
    noise_model: str,
    generator_family: str,
    epsilon: float,
    seed: int | None,
    fit_family: str,
    starts: ArrayLike,
    start_policy: str,
    truth: RegulatoryParameters | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Joint bundle from one time vector and one observation matrix per trajectory.

    Trajectories may have different, non-uniform grids (schema v3 with
    ``times_files``); a common grid is written once (``times_file``, schema v2
    when equispaced, v3 otherwise).
    """

    if fit_family not in {"hill", "ramp"}:
        raise ValueError("fit_family must be 'hill' or 'ramp'")
    if noise_model not in {"normal", "lognormal"}:
        raise ValueError("noise_model must be 'normal' or 'lognormal'")
    if len(times) != len(observed) or not observed:
        raise ValueError("one time vector per observed trajectory is required")
    time_arrays = [np.asarray(values, dtype=np.float64) for values in times]
    state_arrays = [np.asarray(values, dtype=np.float64) for values in observed]
    for grid, states in zip(time_arrays, state_arrays):
        if grid.ndim != 1 or grid.size < 3 or not np.all(np.isfinite(grid)):
            raise ValueError("each trajectory needs at least three finite observation times")
        if np.any(np.diff(grid) <= 0):
            raise ValueError("observation times must be strictly increasing")
        if states.shape != (grid.size, model.node_count) or not np.all(np.isfinite(states)):
            raise ValueError("each trajectory must be a finite (time, node) matrix matching its times")
        if noise_model == "lognormal" and np.any(states <= 0):
            raise ValueError("log-normal noise needs positive observations")
    codec = LUTParameterization(model, template)
    start_array = np.asarray(starts, dtype=np.float64)
    if start_array.ndim != 2 or start_array.shape[1] != codec.size:
        raise ValueError(f"starts must have shape (count, {codec.size})")
    if not np.all(np.isfinite(start_array)):
        raise ValueError("starts must be finite")
    if not start_policy.strip():
        raise ValueError("start_policy must describe how the starts were chosen")

    common = all(
        grid.shape == time_arrays[0].shape and np.array_equal(grid, time_arrays[0]) for grid in time_arrays
    )
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    time_fields: dict[str, Any]
    time_files: list[str]
    if common:
        np.savetxt(target / "times.csv", time_arrays[0], delimiter=",", fmt="%.17g")
        time_files = ["times.csv"]
        time_fields = {"times_file": "times.csv"}
        schema = JOINT_WENDY_BUNDLE_SCHEMA if is_equispaced(time_arrays[0]) else JOINT_WENDY_BUNDLE_SCHEMA_V3
    else:
        time_files = []
        for index, grid in enumerate(time_arrays):
            name = f"times-{index:03d}.csv"
            np.savetxt(target / name, grid, delimiter=",", fmt="%.17g")
            time_files.append(name)
        time_fields = {"times_files": time_files}
        schema = JOINT_WENDY_BUNDLE_SCHEMA_V3
    trajectory_files: list[str] = []
    for index, states in enumerate(state_arrays):
        filename = f"trajectory-{index:03d}.csv"
        np.savetxt(target / filename, states, delimiter=",", fmt="%.17g")
        trajectory_files.append(filename)
    checksums = {
        filename: hashlib.sha256((target / filename).read_bytes()).hexdigest()
        for filename in [*time_files, *trajectory_files]
    }
    manifest = {
        "schema": schema,
        "case": str(case),
        "fit_family": fit_family,
        "generator_family": generator_family,
        "noise_model": noise_model,
        "state_names": list(model.node_names),
        "parameter_names": list(codec.names),
        "parameter_transform": "log_L_log_U_minus_L_log_T",
        "starts": start_array.tolist(),
        "start_policy": start_policy,
        "truth_coordinates": None if truth is None else codec.encode(truth).tolist(),
        "gamma": template.gamma.tolist(),
        "hill_exponent": template.hill_exponent.tolist(),
        "ramp_width": template.ramp_width.tolist(),
        "edges": [
            {
                "source": edge.source,
                "target": edge.target,
                "activating": edge.activating,
                "name": edge.name,
            }
            for edge in model.edges
        ],
        "logic": [
            [[int(edge_index) for edge_index in factor] for factor in factors] for factors in model.logic
        ],
        **time_fields,
        "trajectory_files": trajectory_files,
        "trajectory_policy": "joint",
        "initial_conditions": np.asarray(initial_conditions, dtype=np.float64).tolist(),
        "epsilon": float(epsilon),
        "noise_seed": seed,
        "sha256": checksums,
        "engine": ENGINE,
        "metadata": dict(metadata or {}),
    }
    with (target / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return target


def bundle_times(directory: str | Path) -> list[NDArray[np.float64]]:
    """One time vector per trajectory of a joint bundle (v2 or v3)."""

    source = Path(directory)
    manifest = json.loads((source / "manifest.json").read_text())
    count = len(manifest["trajectory_files"])
    if manifest.get("times_files"):
        return [np.loadtxt(source / name, delimiter=",", ndmin=1) for name in manifest["times_files"]]
    grid = np.loadtxt(source / manifest["times_file"], delimiter=",", ndmin=1)
    return [grid] * count


def load_joint_wendy_result(path: str | Path) -> dict[str, Any]:
    """Load a joint-runner result and convert covariance rows to arrays.

    Accepts the current schema (native engine, quotient coordinates) and the
    legacy v1 schema written by the WENDy.jl-based runner.  Covariances that the
    runner withheld (``null``, for example the sandwich when there are no more
    trajectories than quotient parameters) stay ``None``.
    """

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("schema") not in JOINT_WENDY_RESULT_SCHEMAS:
        raise ValueError(f"unsupported joint WENDy result schema in {source}")
    size = len(document["parameter_names"])
    for key in ("truth", "best"):
        record = document.get(key)
        if not record or record.get("coordinates") is None or "covariance" not in record:
            continue
        record["coordinates"] = _finite_vector(record["coordinates"], size, f"{key} coordinates")
        if record.get("u") is not None:
            record["u"] = np.asarray(record["u"], dtype=np.float64)
        covariance = record["covariance"]
        for name in (*COVARIANCE_KEYS, *INFORMATION_KEYS):
            rows = covariance.get(name)
            if rows is None:
                continue
            matrix = np.asarray(rows, dtype=np.float64)
            if matrix.shape != (size, size):
                raise ValueError(f"{key} covariance {name} has the wrong shape")
            covariance[name] = matrix
        u_space = covariance.get("u_space")
        if u_space:
            for name, rows in list(u_space.items()):
                u_space[name] = None if rows is None else np.asarray(rows, dtype=np.float64)
    return document
