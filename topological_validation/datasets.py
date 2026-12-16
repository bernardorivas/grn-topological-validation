"""Shared synthetic trajectory and measurement-noise experiment contract.

A dataset holds one common time grid.  The grid need not be equispaced: a
piecewise-uniform design (for instance dense sampling early and sparse later,
``piecewise_uniform_times``) is exported as a ``wendy-bundle.v3`` and split by
the Julia engine into the disjoint uniform segments of ``uniform_segments``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import RegulatoryModel, RegulatoryParameters, ResponseKind
from .noise import (
    ScaleKind,
    add_gaussian_measurement_noise,
    add_lognormal_measurement_noise,
    per_state_scale,
)
from .simulation import SwitchingEvent, simulate


@dataclass(frozen=True, slots=True)
class TrajectoryDataset:
    """Common-time-grid observations from independent initial conditions."""

    times: NDArray[np.float64]
    initial_conditions: NDArray[np.float64]
    clean_states: NDArray[np.float64]
    observed_states: NDArray[np.float64]
    state_scale: NDArray[np.float64]
    generator_family: ResponseKind
    epsilon: float
    seed: int | None
    truncate_at: float | None
    events: tuple[tuple[SwitchingEvent, ...], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    noise_model: str = "normal"

    def __post_init__(self) -> None:
        trajectory_count, time_count, state_count = self.observed_states.shape
        if self.clean_states.shape != (trajectory_count, time_count, state_count):
            raise ValueError("clean and observed states must have the same shape")
        if self.initial_conditions.shape != (trajectory_count, state_count):
            raise ValueError("initial_conditions have an incompatible shape")
        if self.times.shape != (time_count,):
            raise ValueError("times have an incompatible shape")
        if self.state_scale.shape != (state_count,):
            raise ValueError("state_scale must have one entry per state")

    @property
    def trajectory_count(self) -> int:
        return int(self.observed_states.shape[0])

    @property
    def state_count(self) -> int:
        return int(self.observed_states.shape[2])

    def weak_trajectories(self) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Return independent trajectories without concatenating artificial jumps."""

        return [(self.times, values) for values in self.observed_states]


def uniform_segments(times: ArrayLike, *, rtol: float = 1e-6) -> list[range]:
    """Maximal runs of equal steps, as index ranges, with no shared observation.

    The step joining two runs belongs to neither, so segment noise is
    independent.  Mirrors ``uniform_segments`` in ``julia``.
    """

    grid = np.asarray(times, dtype=np.float64)
    if grid.ndim != 1:
        raise ValueError("times must be one-dimensional")
    if grid.size < 2:
        return [range(grid.size)]
    steps = np.diff(grid)
    if np.any(steps <= 0):
        raise ValueError("observation times must be strictly increasing")
    tolerance = rtol * float(np.median(steps))
    segments: list[range] = []
    start = 0
    while start < grid.size:
        stop = start
        while stop < grid.size - 1 and abs(steps[stop] - steps[start]) <= tolerance:
            stop += 1
        segments.append(range(start, stop + 1))
        start = stop + 1
    return segments


def piecewise_uniform_times(pieces: Sequence[tuple[float, float, float]]) -> NDArray[np.float64]:
    """Concatenate uniform grids ``(start, stop, step)``, each including ``stop``.

    Pieces must be increasing and disjoint; for example
    ``[(0, 48, 0.25), (51, 288, 3)]`` is the dense-early EMT design (193 samples
    every 15 min, then 80 samples every 3 h).
    """

    grids = []
    for start, stop, step in pieces:
        if step <= 0 or stop < start:
            raise ValueError("each piece needs step > 0 and stop >= start")
        count = int(round((stop - start) / step)) + 1
        grids.append(start + step * np.arange(count, dtype=np.float64))
    times = np.concatenate(grids)
    if np.any(np.diff(times) <= 0):
        raise ValueError("pieces must be increasing and disjoint")
    return times


def generate_clean_trajectories(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    initial_conditions: ArrayLike,
    sample_times: ArrayLike,
    *,
    kind: ResponseKind = "switching",
    simulation_options: Mapping[str, Any] | None = None,
) -> tuple[NDArray[np.float64], tuple[tuple[SwitchingEvent, ...], ...]]:
    initial = np.asarray(initial_conditions, dtype=np.float64)
    times = np.asarray(sample_times, dtype=np.float64)
    if initial.ndim != 2 or initial.shape[1] != model.node_count:
        raise ValueError("initial_conditions must have shape (trajectory, node)")
    states: list[NDArray[np.float64]] = []
    events: list[tuple[SwitchingEvent, ...]] = []
    options = dict(simulation_options or {})
    for state in initial:
        result = simulate(model, parameters, state, times, kind=kind, **options)
        states.append(result.states)
        events.append(result.events)
    return np.stack(states), tuple(events)


def generate_dataset(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    initial_conditions: ArrayLike,
    sample_times: ArrayLike,
    *,
    kind: ResponseKind = "switching",
    epsilon: float = 0.0,
    seed: int | None = None,
    noise_model: str = "normal",
    scale: ArrayLike | None = None,
    scale_kind: ScaleKind = "global_rms",
    truncate_at: float | None = None,
    simulation_options: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> TrajectoryDataset:
    """Simulate latent trajectories and add unclamped measurement noise.

    ``noise_model="normal"`` adds Gaussian noise with the declared scale;
    ``noise_model="lognormal"`` multiplies by ``exp(epsilon Z)`` and ignores the
    scale, which is still recorded for reference.
    """

    initial = np.asarray(initial_conditions, dtype=np.float64)
    times = np.asarray(sample_times, dtype=np.float64)
    clean, events = generate_clean_trajectories(
        model,
        parameters,
        initial,
        times,
        kind=kind,
        simulation_options=simulation_options,
    )
    state_scale = (
        per_state_scale(clean, kind=scale_kind)
        if scale is None
        else np.asarray(scale, dtype=np.float64)
    )
    if noise_model == "normal":
        observed = add_gaussian_measurement_noise(
            clean,
            epsilon,
            seed=seed,
            scale=state_scale,
            truncate_at=truncate_at,
        )
    elif noise_model == "lognormal":
        if truncate_at is not None:
            raise ValueError("truncation is defined only for Gaussian noise")
        observed = add_lognormal_measurement_noise(clean, epsilon, seed=seed)
    else:
        raise ValueError("noise_model must be 'normal' or 'lognormal'")
    return TrajectoryDataset(
        times=times.copy(),
        initial_conditions=initial.copy(),
        clean_states=clean,
        observed_states=observed,
        state_scale=state_scale.copy(),
        generator_family=kind,
        epsilon=float(epsilon),
        seed=seed,
        truncate_at=truncate_at,
        events=events,
        metadata=dict(metadata or {}),
        noise_model=noise_model,
    )
