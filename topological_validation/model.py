"""Regulatory-network model families with fixed wiring and logic.

The model separates network structure from numerical parameters.  Production
logic follows DSGRN's product-of-sums convention: each node has one or more
factors, a factor is a sum of edge signals, and the factors are multiplied.
This covers the toggle, repressilator, activator–repressor, and coupled toggle–repressilator examples while
keeping the inference problem restricted to parameters rather than structure.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


ResponseKind = Literal["switching", "ramp", "hill"]


@dataclass(frozen=True, slots=True)
class Edge:
    """A signed regulatory edge, indexed source first and target second."""

    source: int
    target: int
    activating: bool
    name: str = ""


@dataclass(slots=True)
class RegulatoryParameters:
    """Continuous parameters for a fixed :class:`RegulatoryModel`.

    Arrays ``low``, ``high``, ``theta``, ``hill_exponent``, and ``ramp_width``
    have one entry per edge.  ``gamma`` has one entry per node.  The DSGRN-facing
    threshold product for edge ``e`` is ``gamma[source(e)] * theta[e]``.
    """

    low: NDArray[np.float64]
    high: NDArray[np.float64]
    theta: NDArray[np.float64]
    gamma: NDArray[np.float64]
    hill_exponent: NDArray[np.float64]
    ramp_width: NDArray[np.float64]

    @classmethod
    def from_arrays(
        cls,
        *,
        low: ArrayLike,
        high: ArrayLike,
        theta: ArrayLike,
        gamma: ArrayLike,
        hill_exponent: ArrayLike | float = 10.0,
        ramp_width: ArrayLike | float = 0.1,
    ) -> "RegulatoryParameters":
        low_array = np.asarray(low, dtype=np.float64)
        high_array = np.asarray(high, dtype=np.float64)
        theta_array = np.asarray(theta, dtype=np.float64)
        gamma_array = np.asarray(gamma, dtype=np.float64)
        if low_array.ndim != 1:
            raise ValueError("low must be one-dimensional")
        edge_count = low_array.size

        def edge_array(value: ArrayLike | float, name: str) -> NDArray[np.float64]:
            array = np.asarray(value, dtype=np.float64)
            if array.ndim == 0:
                array = np.full(edge_count, float(array), dtype=np.float64)
            if array.shape != (edge_count,):
                raise ValueError(f"{name} must have one entry per edge")
            return array

        params = cls(
            low=low_array.copy(),
            high=edge_array(high_array, "high").copy(),
            theta=edge_array(theta_array, "theta").copy(),
            gamma=gamma_array.copy(),
            hill_exponent=edge_array(hill_exponent, "hill_exponent").copy(),
            ramp_width=edge_array(ramp_width, "ramp_width").copy(),
        )
        params.validate(edge_count=edge_count)
        return params

    def validate(self, *, edge_count: int, node_count: int | None = None) -> None:
        for name in ("low", "high", "theta", "hill_exponent", "ramp_width"):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != (edge_count,):
                raise ValueError(f"{name} must have one entry per edge")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
        if self.gamma.ndim != 1 or not np.all(np.isfinite(self.gamma)):
            raise ValueError("gamma must be a finite one-dimensional array")
        if node_count is not None and self.gamma.shape != (node_count,):
            raise ValueError("gamma must have one entry per node")
        if np.any(self.low <= 0):
            raise ValueError("low production levels must be positive")
        if np.any(self.high <= self.low):
            raise ValueError("every high production level must exceed its low level")
        if np.any(self.theta <= 0) or np.any(self.gamma <= 0):
            raise ValueError("thresholds and degradation rates must be positive")
        if np.any(self.hill_exponent <= 0):
            raise ValueError("Hill exponents must be positive")
        if np.any(self.ramp_width <= 0):
            raise ValueError("ramp half-widths must be positive")
        if np.any(self.ramp_width >= self.theta):
            raise ValueError("ramp half-widths must be smaller than their thresholds")

    def copy(self) -> "RegulatoryParameters":
        return replace(
            self,
            low=self.low.copy(),
            high=self.high.copy(),
            theta=self.theta.copy(),
            gamma=self.gamma.copy(),
            hill_exponent=self.hill_exponent.copy(),
            ramp_width=self.ramp_width.copy(),
        )


@dataclass(frozen=True, slots=True)
class RegulatoryModel:
    """Fixed network structure and DSGRN product-of-sums production logic."""

    node_names: tuple[str, ...]
    edges: tuple[Edge, ...]
    # Per node: product over factors; each factor is a tuple of edge indices to sum.
    logic: tuple[tuple[tuple[int, ...], ...], ...]
    network_spec: str
    target_region: int | None = None
    name: str = ""
    # DSGRN ``edge_blowup`` option for the cubical complex; None keeps DSGRN's default.
    edge_blowup: str | None = None

    def __post_init__(self) -> None:
        node_count = len(self.node_names)
        if node_count == 0:
            raise ValueError("a model needs at least one node")
        if len(self.logic) != node_count:
            raise ValueError("logic must have one entry per node")
        for edge_index, edge in enumerate(self.edges):
            if not 0 <= edge.source < node_count or not 0 <= edge.target < node_count:
                raise ValueError(f"edge {edge_index} has an invalid endpoint")
        used: list[int] = []
        for node, factors in enumerate(self.logic):
            if not factors or any(not factor for factor in factors):
                raise ValueError("each node needs nonempty product-of-sums logic")
            for factor in factors:
                for edge_index in factor:
                    if not 0 <= edge_index < len(self.edges):
                        raise ValueError("logic contains an invalid edge index")
                    if self.edges[edge_index].target != node:
                        raise ValueError("logic may only use edges targeting its node")
                    used.append(edge_index)
        if sorted(used) != list(range(len(self.edges))):
            raise ValueError("each edge must occur exactly once in the production logic")

    @property
    def node_count(self) -> int:
        return len(self.node_names)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def sources(self) -> NDArray[np.int64]:
        return np.asarray([edge.source for edge in self.edges], dtype=np.int64)

    def validate_parameters(self, parameters: RegulatoryParameters) -> None:
        parameters.validate(edge_count=self.edge_count, node_count=self.node_count)

    def threshold_products(
        self, parameters: RegulatoryParameters
    ) -> NDArray[np.float64]:
        """Return DSGRN coordinates ``T_e = gamma_source(e) * theta_e``."""

        self.validate_parameters(parameters)
        return parameters.gamma[self.sources] * parameters.theta

    def with_threshold_products(
        self,
        parameters: RegulatoryParameters,
        threshold_products: ArrayLike,
    ) -> RegulatoryParameters:
        """Return a parameter copy whose thresholds realize the supplied ``T``."""

        products = np.asarray(threshold_products, dtype=np.float64)
        if products.shape != (self.edge_count,) or np.any(products <= 0):
            raise ValueError("threshold_products must be positive with one per edge")
        result = parameters.copy()
        result.theta = products / result.gamma[self.sources]
        self.validate_parameters(result)
        return result

    def _edge_signals(
        self,
        state: NDArray[np.float64],
        parameters: RegulatoryParameters,
        kind: ResponseKind,
        *,
        switching_sides: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate every edge signal; the final axis indexes edges."""

        source_values = state[..., self.sources]
        low = parameters.low
        high = parameters.high
        span = high - low

        if kind == "switching":
            if switching_sides is None:
                if np.any(np.isclose(source_values, parameters.theta, rtol=0, atol=1e-12)):
                    raise ValueError("switching response is undefined on a threshold")
                above = source_values > parameters.theta
            else:
                above = np.asarray(switching_sides, dtype=np.bool_)
                if above.shape != (self.edge_count,):
                    raise ValueError("switching_sides must have one entry per edge")
            active_fraction = above.astype(np.float64)
        elif kind == "ramp":
            left = parameters.theta - parameters.ramp_width
            active_fraction = np.clip(
                (source_values - left) / (2.0 * parameters.ramp_width), 0.0, 1.0
            )
        elif kind == "hill":
            power = parameters.hill_exponent
            state_power = np.power(source_values, power)
            theta_power = np.power(parameters.theta, power)
            active_fraction = state_power / (theta_power + state_power)
        else:
            raise ValueError(f"unknown response kind: {kind}")

        activating = np.asarray(
            [edge.activating for edge in self.edges], dtype=np.bool_
        )
        fraction = np.where(activating, active_fraction, 1.0 - active_fraction)
        return low + span * fraction

    def production(
        self,
        state: ArrayLike,
        parameters: RegulatoryParameters,
        kind: ResponseKind,
        *,
        switching_sides: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate the production vector for one state or a batch of states."""

        self.validate_parameters(parameters)
        values = np.asarray(state, dtype=np.float64)
        if values.shape[-1:] != (self.node_count,):
            raise ValueError("state's final axis must index model nodes")
        signals = self._edge_signals(
            values, parameters, kind, switching_sides=switching_sides
        )
        output = np.ones(values.shape[:-1] + (self.node_count,), dtype=np.float64)
        for node, factors in enumerate(self.logic):
            node_value = np.ones(values.shape[:-1], dtype=np.float64)
            for factor in factors:
                node_value *= np.sum(signals[..., list(factor)], axis=-1)
            output[..., node] = node_value
        return output

    def rhs(
        self,
        _time: float,
        state: ArrayLike,
        parameters: RegulatoryParameters,
        kind: ResponseKind,
        *,
        switching_sides: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate ``-Gamma x + production(x)``."""

        values = np.asarray(state, dtype=np.float64)
        return -parameters.gamma * values + self.production(
            values, parameters, kind, switching_sides=switching_sides
        )

    def state_jacobian(
        self,
        _time: float,
        state: ArrayLike,
        parameters: RegulatoryParameters,
        kind: ResponseKind,
        *,
        switching_sides: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        """Analytic state Jacobian away from switching/ramp corners."""

        self.validate_parameters(parameters)
        values = np.asarray(state, dtype=np.float64)
        if values.shape != (self.node_count,):
            raise ValueError("state_jacobian expects one state vector")
        signals = self._edge_signals(
            values, parameters, kind, switching_sides=switching_sides
        )
        source_values = values[self.sources]
        activating = np.asarray(
            [edge.activating for edge in self.edges], dtype=np.bool_
        )
        span = parameters.high - parameters.low
        if kind == "switching":
            signal_derivative = np.zeros(self.edge_count, dtype=np.float64)
        elif kind == "ramp":
            interior = (
                np.abs(source_values - parameters.theta) < parameters.ramp_width
            )
            magnitude = span / (2.0 * parameters.ramp_width)
            signal_derivative = np.where(interior, magnitude, 0.0)
            signal_derivative = np.where(
                activating, signal_derivative, -signal_derivative
            )
        elif kind == "hill":
            exponent = parameters.hill_exponent
            theta_power = np.power(parameters.theta, exponent)
            state_power = np.power(source_values, exponent)
            derivative_fraction = (
                exponent
                * theta_power
                * np.power(source_values, exponent - 1.0)
                / np.square(theta_power + state_power)
            )
            signal_derivative = span * derivative_fraction
            signal_derivative = np.where(
                activating, signal_derivative, -signal_derivative
            )
        else:
            raise ValueError(f"unknown response kind: {kind}")

        jacobian = -np.diag(parameters.gamma)
        for node, factors in enumerate(self.logic):
            factor_values = [float(np.sum(signals[list(factor)])) for factor in factors]
            for factor_index, factor in enumerate(factors):
                other_product = float(
                    np.prod(
                        [
                            value
                            for index, value in enumerate(factor_values)
                            if index != factor_index
                        ]
                    )
                )
                for edge_index in factor:
                    source = self.edges[edge_index].source
                    jacobian[node, source] += (
                        other_product * signal_derivative[edge_index]
                    )
        return jacobian


def product_logic(*factors: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Convenience constructor for a node's product-of-sums logic."""

    return tuple(tuple(int(edge) for edge in factor) for factor in factors)
