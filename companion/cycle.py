"""Repressilator traces for the finite-exponent check."""

import numpy as np
from scipy.integrate import solve_ivp


def box_starts():
    grid = np.meshgrid(*([[0.5, np.sqrt(1.1 * 3.2)]] * 3), indexing="ij")
    starts = np.array(grid).reshape(3, -1).T
    starts *= np.exp(0.15 * np.random.default_rng(7).uniform(-1, 1, starts.shape))
    np.testing.assert_allclose(
        starts[0], [0.5191208659399554, 0.5632774080742751, 0.5431110470134337], rtol=1e-14, atol=1e-14
    )
    return starts


def integrate(parameters, starts, times):
    # Simultaneous independent copies, with one state for each parameter and start.
    L, G, T = np.split(parameters[:, None, :], 3, axis=2)
    shape = (len(parameters), len(starts), 3)

    def rhs(t, y):
        x = y.reshape(shape)
        return (L + G / (1 + (x[:, :, [2, 0, 1]] / T) ** 5) - x).ravel()

    sol = solve_ivp(
        rhs,
        (0, times[-1]),
        np.broadcast_to(starts, shape).ravel(),
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
        t_eval=times,
    )
    assert sol.success
    return sol.y.reshape(*shape, -1)
