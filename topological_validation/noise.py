"""Synthetic observation-noise utilities.

Noise is applied to measurements, never to the latent clean trajectory.  The
functions do not silently clamp negative observations; positivity handling is
part of the observation model and must be chosen explicitly by an experiment.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import truncnorm


ScaleKind = Literal["global_rms", "range", "std", "rms"]


def per_state_scale(
    clean: ArrayLike,
    *,
    kind: ScaleKind = "range",
    floor: float = 1e-12,
) -> NDArray[np.float64]:
    """Compute one scale per state from an array whose last axis is state."""

    values = np.asarray(clean, dtype=np.float64)
    if values.ndim < 2:
        raise ValueError("clean data must have at least a sample and a state axis")
    if not np.all(np.isfinite(values)):
        raise ValueError("clean data must be finite")
    if floor <= 0:
        raise ValueError("floor must be positive")

    reduction_axes = tuple(range(values.ndim - 1))
    if kind == "global_rms":
        # Original WENDy synthetic-data convention: every observed component
        # receives the same absolute noise standard deviation, scaled by the
        # RMS of the complete clean trajectory ensemble.
        shared = float(np.sqrt(np.mean(values**2)))
        scale = np.full(values.shape[-1], shared, dtype=np.float64)
    elif kind == "range":
        scale = np.ptp(values, axis=reduction_axes)
    elif kind == "std":
        scale = np.std(values, axis=reduction_axes)
    elif kind == "rms":
        scale = np.sqrt(np.mean(values**2, axis=reduction_axes))
    else:
        raise ValueError(f"unknown scale kind: {kind}")

    return np.maximum(np.asarray(scale, dtype=np.float64), floor)


def add_gaussian_measurement_noise(
    clean: ArrayLike,
    epsilon: float,
    *,
    seed: int | None = None,
    scale: ArrayLike | None = None,
    scale_kind: ScaleKind = "global_rms",
    truncate_at: float | None = None,
) -> NDArray[np.float64]:
    """Add per-state Gaussian or symmetrically truncated-Gaussian noise.

    ``epsilon`` is the noise standard deviation as a fraction of the supplied
    or data-derived scale.  The default ``global_rms`` convention matches the
    original WENDy synthetic-data generator:

    ``Y = X_clean + epsilon * RMS(X_clean) * Z``, ``Z_ij iid N(0, 1)``.

    This scaling makes ``epsilon`` dimensionless; it does not truncate or
    clamp the Gaussian draws.  If ``truncate_at=a`` is explicitly provided,
    draws are instead conditioned on ``|Z| <= a`` and rescaled to retain unit
    variance, so epsilon keeps the same interpretation across robustness arms.
    """

    values = np.asarray(clean, dtype=np.float64)
    if epsilon < 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite and nonnegative")
    if values.ndim < 2:
        raise ValueError("clean data must have at least a sample and a state axis")
    if not np.all(np.isfinite(values)):
        raise ValueError("clean data must be finite")

    if scale is None:
        state_scale = per_state_scale(values, kind=scale_kind)
    else:
        state_scale = np.asarray(scale, dtype=np.float64)
        if state_scale.shape != (values.shape[-1],):
            raise ValueError("scale must have one entry per state")
        if np.any(state_scale <= 0) or not np.all(np.isfinite(state_scale)):
            raise ValueError("scale entries must be finite and positive")

    if epsilon == 0:
        return values.copy()

    rng = np.random.default_rng(seed)
    if truncate_at is None:
        standardized = rng.standard_normal(size=values.shape)
    else:
        if truncate_at <= 0 or not np.isfinite(truncate_at):
            raise ValueError("truncate_at must be finite and positive")
        variance = float(truncnorm.var(-truncate_at, truncate_at))
        standardized = truncnorm.rvs(
            -truncate_at,
            truncate_at,
            size=values.shape,
            random_state=rng,
        ) / np.sqrt(variance)

    return values + epsilon * state_scale * standardized


def add_lognormal_measurement_noise(
    clean: ArrayLike,
    epsilon: float,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Multiply every observation by ``exp(epsilon * Z)``, ``Z`` iid ``N(0, 1)``.

    This is the multiplicative log-normal measurement model that WENDy.jl
    handles with ``noiseDist=Val(LogNormal)``; ``epsilon`` is the standard
    deviation of the logarithmic noise.  Observations stay positive, so the
    clean data must be positive.
    """

    values = np.asarray(clean, dtype=np.float64)
    if epsilon < 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite and nonnegative")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("log-normal noise needs finite, positive clean data")
    if epsilon == 0:
        return values.copy()
    rng = np.random.default_rng(seed)
    return values * np.exp(epsilon * rng.standard_normal(size=values.shape))
