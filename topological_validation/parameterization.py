"""Constraint-preserving coordinates for inference of ``(L, U, T)``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import RegulatoryModel, RegulatoryParameters, ResponseKind


@dataclass(frozen=True, slots=True)
class LUTParameterization:
    """Log-coordinate codec enforcing ``L>0``, ``U>L``, and ``T>0``.

    Gamma, Hill exponents, and ramp half-widths are copied from ``template``.
    The decoded threshold is ``theta_e = T_e / gamma_source(e)``.
    """

    model: RegulatoryModel
    template: RegulatoryParameters

    @property
    def size(self) -> int:
        return 3 * self.model.edge_count

    @property
    def names(self) -> tuple[str, ...]:
        edge_names = tuple(
            edge.name or f"edge_{index}" for index, edge in enumerate(self.model.edges)
        )
        return tuple(
            [f"log_L[{name}]" for name in edge_names]
            + [f"log_U_minus_L[{name}]" for name in edge_names]
            + [f"log_T[{name}]" for name in edge_names]
        )

    def encode(self, parameters: RegulatoryParameters) -> NDArray[np.float64]:
        self.model.validate_parameters(parameters)
        gap = parameters.high - parameters.low
        products = self.model.threshold_products(parameters)
        return np.concatenate([np.log(parameters.low), np.log(gap), np.log(products)])

    def decode(self, coordinates: ArrayLike) -> RegulatoryParameters:
        values = np.asarray(coordinates, dtype=np.float64)
        if values.shape != (self.size,) or not np.all(np.isfinite(values)):
            raise ValueError(f"coordinates must be a finite vector of length {self.size}")
        edge_count = self.model.edge_count
        result = self.template.copy()
        result.low = np.exp(values[:edge_count])
        result.high = result.low + np.exp(values[edge_count : 2 * edge_count])
        products = np.exp(values[2 * edge_count :])
        result.theta = products / result.gamma[self.model.sources]
        self.model.validate_parameters(result)
        return result

    def coordinate_bounds(
        self,
        *,
        log_minimum: float = -12.0,
        log_maximum: float = 12.0,
        ramp_clearance: float = 1e-8,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return broad bounds that stay inside the shared parameter domain.

        Even a Hill-only fit carries a fixed ramp width in the common parameter
        object, whose invariant requires ``theta > ramp_width``.  The lower
        ``log(T)`` bounds therefore enforce
        ``T > gamma_source * ramp_width`` so finite-difference optimizers cannot
        leave the model domain while probing a candidate.
        """

        if not np.isfinite(log_minimum) or not np.isfinite(log_maximum):
            raise ValueError("log coordinate bounds must be finite")
        if log_minimum >= log_maximum:
            raise ValueError("log_minimum must be smaller than log_maximum")
        if ramp_clearance <= 0 or not np.isfinite(ramp_clearance):
            raise ValueError("ramp_clearance must be finite and positive")
        lower = np.full(self.size, log_minimum, dtype=np.float64)
        upper = np.full(self.size, log_maximum, dtype=np.float64)
        minimum_products = (
            self.template.gamma[self.model.sources]
            * self.template.ramp_width
            * (1.0 + ramp_clearance)
        )
        threshold_slice = slice(2 * self.model.edge_count, None)
        lower[threshold_slice] = np.maximum(
            lower[threshold_slice], np.log(minimum_products)
        )
        if np.any(lower >= upper):
            raise ValueError("requested bounds leave no valid threshold interval")
        return lower, upper

    def rhs(self, kind: ResponseKind):
        """Return an RHS whose parameter vector is log ``LUT``."""

        def evaluate(time: float, state: NDArray[np.float64], coordinates: NDArray[np.float64]):
            parameters = self.decode(coordinates)
            return self.model.rhs(time, state, parameters, kind)

        return evaluate

    def state_jacobian(self, kind: ResponseKind):
        """Return the analytic state Jacobian in log-``LUT`` coordinates."""

        def evaluate(time: float, state: NDArray[np.float64], coordinates: NDArray[np.float64]):
            parameters = self.decode(coordinates)
            return self.model.state_jacobian(time, state, parameters, kind)

        return evaluate

    def as_mapping(self, parameters: RegulatoryParameters) -> dict[str, NDArray[np.float64]]:
        return {
            "low": parameters.low.copy(),
            "high": parameters.high.copy(),
            "theta": parameters.theta.copy(),
            "threshold_products": self.model.threshold_products(parameters),
            "gamma": parameters.gamma.copy(),
            "hill_exponent": parameters.hill_exponent.copy(),
            "ramp_width": parameters.ramp_width.copy(),
        }
