"""Test functions for data-based initial guesses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
RHS = Callable[[float, FloatArray, FloatArray], ArrayLike]


@dataclass(frozen=True, slots=True)
class TestFunctionMatrices:
    """Discrete test functions ``V`` and derivatives ``Vp``.

    Rows act on time-indexed data.  The matrices already include trapezoidal
    quadrature weights.  If ``orthogonalized`` is true, the raw bump rows were
    transformed by a truncated SVD, with the same linear transformation
    applied to their derivative rows.
    """

    V: FloatArray
    Vp: FloatArray
    radii_steps: tuple[int, ...]
    centers: tuple[tuple[int, ...], ...]
    singular_values: FloatArray
    raw_row_count: int
    orthogonalized: bool

    @property
    def n_test_functions(self) -> int:
        return int(self.V.shape[0])

    @property
    def n_time_points(self) -> int:
        return int(self.V.shape[1])


def _uniform_time_grid(time: ArrayLike) -> tuple[FloatArray, float]:
    t = np.asarray(time, dtype=np.float64)
    if t.ndim != 1 or t.size < 5:
        raise ValueError("time must be a one-dimensional array with at least 5 points")
    if not np.all(np.isfinite(t)):
        raise ValueError("time values must be finite")
    differences = np.diff(t)
    if np.any(differences <= 0):
        raise ValueError("time values must be strictly increasing")
    dt = float(np.mean(differences))
    tolerance = 1e-10 * max(1.0, abs(dt))
    if not np.allclose(differences, dt, rtol=1e-8, atol=tolerance):
        raise ValueError("the current test-function implementation requires a uniform grid")
    return t, dt


def _select_centers(
    n_time: int,
    radius: int,
    max_per_radius: int | None,
) -> tuple[int, ...]:
    available = np.arange(radius, n_time - radius, dtype=int)
    if available.size == 0:
        raise ValueError(f"radius {radius} leaves no interior test-function centers")
    if max_per_radius is None or available.size <= max_per_radius:
        return tuple(int(value) for value in available)
    if max_per_radius < 1:
        raise ValueError("max_per_radius must be positive or None")
    selected = np.linspace(0, available.size - 1, max_per_radius)
    indices = np.unique(np.rint(selected).astype(int))
    return tuple(int(value) for value in available[indices])


def _bump_and_derivative(
    scaled_time: FloatArray,
    support_radius_time: float,
    eta: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate a compact exponential bump and its time derivative."""

    bump = np.zeros_like(scaled_time)
    derivative = np.zeros_like(scaled_time)
    interior = np.abs(scaled_time) < 1.0
    s = scaled_time[interior]
    denominator = 1.0 - s**2
    values = np.exp(-eta / denominator)
    bump[interior] = values
    derivative[interior] = values * (-2.0 * eta * s) / denominator**2 / support_radius_time
    return bump, derivative


def build_bump_test_functions(
    time: ArrayLike,
    radii_steps: Iterable[int],
    *,
    eta: float = 9.0,
    max_per_radius: int | None = 50,
    orthogonalize: bool = True,
    max_test_functions: int | None = 200,
    svd_rcond: float = 1e-10,
) -> TestFunctionMatrices:
    """Build compactly supported exponential-bump test matrices.

    ``radii_steps`` contains half-support widths in samples.  Each raw bump is
    normalized to unit discrete Euclidean norm before composite trapezoidal
    quadrature is applied.  With ``orthogonalize=True``, a truncated SVD of the
    raw test-function matrix produces an orthonormal row basis.
    """

    t, dt = _uniform_time_grid(time)
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    if not np.isfinite(svd_rcond) or not 0 < svd_rcond < 1:
        raise ValueError("svd_rcond must lie strictly between zero and one")
    if max_test_functions is not None and max_test_functions < 1:
        raise ValueError("max_test_functions must be positive or None")

    radii = tuple(int(radius) for radius in radii_steps)
    if not radii:
        raise ValueError("at least one test-function radius is required")
    if any(radius < 2 for radius in radii):
        raise ValueError("each test-function radius must be at least 2 samples")
    if len(set(radii)) != len(radii):
        raise ValueError("test-function radii must be distinct")

    quadrature = np.full(t.size, dt, dtype=np.float64)
    quadrature[[0, -1]] = dt / 2.0
    raw_V: list[FloatArray] = []
    raw_Vp: list[FloatArray] = []
    centers_by_radius: list[tuple[int, ...]] = []

    for radius in radii:
        if 2 * radius + 1 > t.size:
            raise ValueError(f"radius {radius} is too large for a grid with {t.size} points")
        centers = _select_centers(t.size, radius, max_per_radius)
        centers_by_radius.append(centers)
        offsets = np.arange(-radius, radius + 1, dtype=np.float64)
        scaled = offsets / radius
        bump, derivative = _bump_and_derivative(scaled, radius * dt, eta)
        normalizer = float(np.linalg.norm(bump))
        if normalizer == 0 or not np.isfinite(normalizer):
            raise ValueError("test-function normalization failed")
        bump /= normalizer
        derivative /= normalizer

        for center in centers:
            indices = slice(center - radius, center + radius + 1)
            row = np.zeros(t.size, dtype=np.float64)
            derivative_row = np.zeros(t.size, dtype=np.float64)
            row[indices] = bump * quadrature[indices]
            derivative_row[indices] = derivative * quadrature[indices]
            raw_V.append(row)
            raw_Vp.append(derivative_row)

    V_raw = np.vstack(raw_V)
    Vp_raw = np.vstack(raw_Vp)
    if not orthogonalize:
        return TestFunctionMatrices(
            V=V_raw,
            Vp=Vp_raw,
            radii_steps=radii,
            centers=tuple(centers_by_radius),
            singular_values=np.empty(0, dtype=np.float64),
            raw_row_count=V_raw.shape[0],
            orthogonalized=False,
        )

    left, singular_values, right_transpose = np.linalg.svd(V_raw, full_matrices=False)
    numerical_rank = int(np.sum(singular_values >= singular_values[0] * svd_rcond))
    keep = numerical_rank
    if max_test_functions is not None:
        keep = min(keep, int(max_test_functions))
    if keep < 1:
        raise ValueError("SVD truncation removed every test function")

    # If V_raw = Q Sigma V^T, A = Sigma^-1 Q^T gives A V_raw = V^T.
    # Apply exactly the same A to the derivative rows so integration by parts
    # remains valid after orthogonalization.
    V = right_transpose[:keep].copy()
    Vp = (left[:, :keep].T @ Vp_raw) / singular_values[:keep, None]
    return TestFunctionMatrices(
        V=V,
        Vp=Vp,
        radii_steps=radii,
        centers=tuple(centers_by_radius),
        singular_values=singular_values,
        raw_row_count=V_raw.shape[0],
        orthogonalized=True,
    )
