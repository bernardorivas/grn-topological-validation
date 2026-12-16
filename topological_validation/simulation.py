"""Trajectory simulation for switching, ramp, and Hill regulatory systems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from .model import RegulatoryModel, RegulatoryParameters, ResponseKind


class SwitchingSimulationError(RuntimeError):
    """Base class for switching trajectories outside the generic event regime."""


class ThresholdInitialConditionError(SwitchingSimulationError):
    """Raised when an initial state lies on a switching threshold."""


class NonTransverseSwitchError(SwitchingSimulationError):
    """Raised for grazing or immediate recrossing at a switching threshold."""


class SimultaneousSwitchError(SwitchingSimulationError):
    """Raised when simultaneous events occur under a strict event policy."""


@dataclass(frozen=True, slots=True)
class SwitchingEvent:
    time: float
    edge_index: int
    source: int
    threshold: float
    direction: Literal[-1, 1]
    simultaneous: bool = False


@dataclass(frozen=True, slots=True)
class SimulationResult:
    times: NDArray[np.float64]
    states: NDArray[np.float64]
    kind: ResponseKind
    events: tuple[SwitchingEvent, ...] = ()


def _validate_inputs(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    initial_state: ArrayLike,
    sample_times: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    model.validate_parameters(parameters)
    state = np.asarray(initial_state, dtype=np.float64)
    times = np.asarray(sample_times, dtype=np.float64)
    if state.shape != (model.node_count,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain one finite value per node")
    if times.ndim != 1 or times.size == 0 or not np.all(np.isfinite(times)):
        raise ValueError("sample_times must be a nonempty finite vector")
    if np.any(np.diff(times) <= 0):
        raise ValueError("sample_times must be strictly increasing")
    return state, times


def _affine_solution(
    state: NDArray[np.float64],
    equilibrium: NDArray[np.float64],
    gamma: NDArray[np.float64],
    delta: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    delta_array = np.asarray(delta, dtype=np.float64)
    if delta_array.ndim == 0:
        return equilibrium + (state - equilibrium) * np.exp(-gamma * delta_array)
    return equilibrium + (state - equilibrium) * np.exp(
        -delta_array[..., None] * gamma
    )


def _candidate_event_times(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    state: NDArray[np.float64],
    equilibrium: NDArray[np.float64],
    *,
    time_tolerance: float,
) -> NDArray[np.float64]:
    candidate = np.full(model.edge_count, np.inf, dtype=np.float64)
    for edge_index, edge in enumerate(model.edges):
        source = edge.source
        denominator = state[source] - equilibrium[source]
        numerator = parameters.theta[edge_index] - equilibrium[source]
        if abs(denominator) <= time_tolerance:
            continue
        ratio = numerator / denominator
        if not (0.0 < ratio < 1.0):
            continue
        delta = -np.log(ratio) / parameters.gamma[source]
        if delta > time_tolerance:
            candidate[edge_index] = delta
    return candidate


def _check_post_event_direction(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    state: NDArray[np.float64],
    sides: NDArray[np.bool_],
    production: NDArray[np.float64],
    *,
    threshold_tolerance: float,
) -> None:
    derivative = -parameters.gamma * state + production
    for edge_index, edge in enumerate(model.edges):
        source = edge.source
        if abs(state[source] - parameters.theta[edge_index]) > threshold_tolerance:
            continue
        speed = derivative[source]
        if abs(speed) <= threshold_tolerance:
            raise NonTransverseSwitchError(
                f"grazing threshold event on edge {edge_index}"
            )
        moves_above = speed > 0
        if bool(sides[edge_index]) != moves_above:
            raise NonTransverseSwitchError(
                f"immediate threshold recrossing on edge {edge_index}"
            )


def simulate_switching(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    initial_state: ArrayLike,
    sample_times: ArrayLike,
    *,
    max_events: int = 100_000,
    time_tolerance: float = 1e-11,
    threshold_tolerance: float = 1e-10,
    simultaneous_tolerance: float = 1e-9,
    simultaneous_policy: Literal["record", "raise"] = "record",
) -> SimulationResult:
    """Simulate the discontinuous system by exact threshold-to-threshold flow.

    Between threshold events the production vector is constant, hence every
    coordinate is integrated analytically.  The routine is intended for the
    generic transverse-crossing regime.  Grazing and immediate recrossing are
    reported as errors rather than silently resolved through a Filippov rule.
    Simultaneous events are either recorded explicitly or rejected.
    """

    state, times = _validate_inputs(model, parameters, initial_state, sample_times)
    source_values = state[model.sources]
    on_threshold = np.isclose(
        source_values,
        parameters.theta,
        atol=threshold_tolerance,
        rtol=0.0,
    )
    if np.any(on_threshold):
        indices = np.flatnonzero(on_threshold).tolist()
        raise ThresholdInitialConditionError(
            f"initial state lies on threshold edge(s) {indices}"
        )

    sides = source_values > parameters.theta
    states = np.empty((times.size, model.node_count), dtype=np.float64)
    states[0] = state
    sample_index = 1
    current_time = float(times[0])
    events: list[SwitchingEvent] = []

    while sample_index < times.size:
        if len(events) >= max_events:
            raise SwitchingSimulationError("maximum number of switching events reached")

        production = model.production(
            state, parameters, "switching", switching_sides=sides
        )
        _check_post_event_direction(
            model,
            parameters,
            state,
            sides,
            production,
            threshold_tolerance=threshold_tolerance,
        )
        equilibrium = production / parameters.gamma
        candidate = _candidate_event_times(
            model,
            parameters,
            state,
            equilibrium,
            time_tolerance=time_tolerance,
        )
        next_delta = float(np.min(candidate))
        next_event_time = current_time + next_delta

        if not np.isfinite(next_delta) or next_event_time > times[-1] + time_tolerance:
            deltas = times[sample_index:] - current_time
            states[sample_index:] = _affine_solution(
                state, equilibrium, parameters.gamma, deltas
            )
            break

        while (
            sample_index < times.size
            and times[sample_index] <= next_event_time + time_tolerance
        ):
            delta = float(times[sample_index] - current_time)
            states[sample_index] = _affine_solution(
                state, equilibrium, parameters.gamma, delta
            )
            sample_index += 1

        state = _affine_solution(state, equilibrium, parameters.gamma, next_delta)
        current_time = next_event_time
        tied = np.flatnonzero(
            np.isclose(candidate, next_delta, atol=simultaneous_tolerance, rtol=0.0)
        )
        if tied.size > 1 and simultaneous_policy == "raise":
            raise SimultaneousSwitchError(
                f"simultaneous switching events on edges {tied.tolist()}"
            )

        for edge_index in tied:
            edge = model.edges[int(edge_index)]
            speed = parameters.gamma[edge.source] * (
                equilibrium[edge.source] - parameters.theta[edge_index]
            )
            if abs(speed) <= threshold_tolerance:
                raise NonTransverseSwitchError(
                    f"grazing threshold event on edge {edge_index}"
                )
            direction: Literal[-1, 1] = 1 if speed > 0 else -1
            sides[edge_index] = direction > 0
            # Force the analytically evaluated coordinate to the shared wall.
            state[edge.source] = parameters.theta[edge_index]
            events.append(
                SwitchingEvent(
                    time=current_time,
                    edge_index=int(edge_index),
                    source=edge.source,
                    threshold=float(parameters.theta[edge_index]),
                    direction=direction,
                    simultaneous=tied.size > 1,
                )
            )

    return SimulationResult(
        times=times.copy(), states=states, kind="switching", events=tuple(events)
    )


def simulate_smooth(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    initial_state: ArrayLike,
    sample_times: ArrayLike,
    *,
    kind: Literal["ramp", "hill"],
    rtol: float = 1e-9,
    atol: float = 1e-11,
    method: str = "LSODA",
) -> SimulationResult:
    """Simulate a continuous ramp or Hill realization with ``solve_ivp``."""

    state, times = _validate_inputs(model, parameters, initial_state, sample_times)
    solution = solve_ivp(
        lambda t, x: model.rhs(t, x, parameters, kind),
        (float(times[0]), float(times[-1])),
        state,
        t_eval=times,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success or solution.y.shape != (model.node_count, times.size):
        raise RuntimeError(f"smooth simulation failed: {solution.message}")
    return SimulationResult(
        times=times.copy(), states=solution.y.T.copy(), kind=kind
    )


def simulate(
    model: RegulatoryModel,
    parameters: RegulatoryParameters,
    initial_state: ArrayLike,
    sample_times: ArrayLike,
    *,
    kind: ResponseKind,
    **kwargs: object,
) -> SimulationResult:
    """Unified simulation entry point."""

    if kind == "switching":
        return simulate_switching(
            model, parameters, initial_state, sample_times, **kwargs
        )
    return simulate_smooth(
        model, parameters, initial_state, sample_times, kind=kind, **kwargs
    )
