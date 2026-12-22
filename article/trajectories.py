"""Reintegrate the 1,008 fitted systems in concentration coordinates (Appendix C)."""

from collections import defaultdict
import json

import numpy as np
from scipy.integrate import solve_ivp

from v3.matched import iv
from v3.trajectories import simulate, starts

from .comparison import load


def simulate_emt(logs, initial, gamma, times):
    """Integrate in scaled concentrations, independently of the log-state solver."""
    from scipy.special import expit

    low, gap, threshold = np.split(logs[:, None, :], 3, axis=2)
    basal = np.exp(np.stack([low[:, :, group].sum(axis=-1) for group in iv.INCOMING], axis=-1))
    gain = np.exp(gap - low)
    slope = 15 * np.array([1 if j in iv.ACTIVATE else -1 for j in range(13)])
    shape = (len(logs), *initial.shape)

    def rhs(t, flat):
        z = flat.reshape(shape)
        # Use the limiting response at zero for nonpositive trial stages.
        signal = np.log(np.maximum(z[:, :, iv.SOURCE], np.finfo(float).tiny))
        factors = 1 + gain * expit(slope * (signal - threshold))
        production = basal * np.stack([factors[:, :, g].prod(axis=-1) for g in iv.INCOMING], axis=-1)
        return (gamma * (production - z)).ravel()

    z0 = np.broadcast_to(initial * gamma, shape)
    sol = solve_ivp(rhs, (0., times[-1]), z0.ravel(), method="DOP853", t_eval=times,
                    rtol=1e-11, atol=1e-13)
    assert sol.success and np.all(sol.y > 0)
    return sol.y.reshape(*shape, -1).transpose(0, 1, 3, 2) / gamma


def check_comparison(group):
    """Check one circuit or one EMT generator and schedule at a time."""
    from fair.design import generator, clean, GRIDS

    key, point, grid = group[0]["key"], group[0]["point"], group[0]["grid"]
    _, truth, x0 = generator(key, point)
    reference = clean(key, point, grid)
    step = 6 if key == "emt" else 16
    maximum = 0.
    for j in range(0, len(group), step):
        subset = group[j:j+step]
        logs = np.array([json.loads(r["q"]) for r in subset])
        if key == "emt":
            x = simulate_emt(logs, x0, truth.gamma, GRIDS[grid])
        else:
            assert np.allclose(starts(key), x0, atol=0., rtol=1e-14)
            x = simulate(key, np.exp(logs), 1e-11)
        errors = np.sqrt(np.mean(np.log(x/reference)**2, axis=(1, 2, 3)))
        for r, error in zip(subset, errors, strict=True):
            delta = abs(error - r["trajectory"])
            assert delta < 1e-9, (r["case"], r["method"], delta)
            maximum = max(maximum, delta)
    print(key, point, grid, "largest change in trajectory error", maximum, flush=True)


def main():
    groups = defaultdict(list)
    for r in load():
        groups[r["key"], r["point"], r["grid"]].append(r)
    for group in groups.values():
        check_comparison(group)


if __name__ == "__main__":
    main()
