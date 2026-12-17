"""Simulate every fitted vector field from the same noiseless initial states."""

import csv
from itertools import product
import json

import numpy as np
from scipy.integrate import solve_ivp

from . import OUTPUT, RESULTS
from .matched import METHODS, PARAMS, rows as fit_rows


def starts(key):
    levels, top = {
        "toggle": ([[3]]*2, [5]*2),
        "repressilator": ([[1]]*3, [3.2]*3),
        "mixed-2": ([[2.5, 4], [1.5, 3]], [6, 8]),
    }[key]
    axes = []
    for thresholds, max_rate in zip(levels, top):
        ends = [thresholds[0]/4, *thresholds, max(1.1*max_rate, 1.2*thresholds[-1])]
        axes.append(np.sqrt(np.array(ends[:-1])*ends[1:]))
    x = np.array(list(product(*axes)))
    return x*np.exp(.15*np.random.default_rng(7).uniform(-1, 1, x.shape))


def simulate(key, params, tolerance, *, x0=None, times=None, method="DOP853"):
    if x0 is None:
        x0 = starts(key)
    if times is None:
        times = np.linspace(0., 20., 101)
    shape = (len(params), *x0.shape)
    L, G, T = np.split(params[:, None, :], 3, axis=2)

    def rhs(t, y):
        x = y.reshape(shape)
        if key == "mixed-2":
            a, b, c, d = (x[:, :, [0, 1, 0, 1]] / T).transpose(2, 0, 1)
            h = np.stack((1/(1+a**-17), 1/(1+b**-17), 1/(1+c**17), 1/(1+d**-17)), axis=-1)
            f = L + G*h
            p = np.stack((f[:, :, 0]+f[:, :, 1], f[:, :, 2]*f[:, :, 3]), axis=-1)
        else:
            degree = 6 if key == "toggle" else 5
            p = L+G/(1+(np.roll(x, 1, axis=2)/T)**degree)
        return (p-x).ravel()

    sol = solve_ivp(rhs, (0., times[-1]), np.broadcast_to(x0, shape).ravel(), method=method,
                    rtol=tolerance, atol=tolerance*.01, t_eval=times)
    assert sol.success and np.all(sol.y > 0)
    return sol.y.reshape(*shape, -1).transpose(0, 1, 3, 2)


def persistence(data, sigma, end, *, verbose=True):
    """Continue the last of the nine AR initial states with both seed-zero fits."""
    key = "mixed-2"
    x0 = starts(key)[-1:]
    rows = [data[key, m, sigma, 0] for m in METHODS[:2]]
    assert rows[0]["observations_sha256"] == rows[1]["observations_sha256"]
    params = np.vstack((PARAMS[key], np.exp([json.loads(r["q"]) for r in rows])))
    times = np.linspace(0, end, 50*end + 1)
    y = simulate(key, params, 1e-11, x0=x0, times=times)[:,0]
    check = simulate(key, params, 1e-10, x0=x0, times=times, method="Radau")[:,0]
    diff = np.max(np.abs(y - check))
    assert diff < 1e-8
    original = simulate(key, params, 1e-11)
    assert np.max(np.abs(y[:,:1001:10] - original[:,-1])) < 1e-7
    for i, row in enumerate(rows, 1):
        rms = np.sqrt(np.mean(np.log(original[i]/original[0])**2))
        assert abs(row["rms"] - rms) < 1e-8
    if verbose:
        print("AR seed 0", sigma, "start", x0[0], "largest solver discrepancy", diff,
              "y for generator, LS and weak at t = 20 and", end, y[:,[1000,-1],1])
    return times, y


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the calculations.")
    fits = fit_rows()
    output = []
    for key, anchor in PARAMS.items():
        rows = [r for r in fits if r["key"] == key]
        p = np.exp([json.loads(r["q"]) for r in rows])
        scores = []
        for tol, size in [(1e-9, 24), (1e-11, 16)]:
            ref = simulate(key, np.array([anchor]), tol)[0]
            cur = []
            for j in range(0, len(p), size):
                y = simulate(key, p[j:j+size], tol)
                cur.extend(np.sqrt(np.mean(np.log(y/ref)**2, axis=(1, 2, 3))))
            scores.append(np.array(cur))
        diff = np.max(abs(scores[1]-scores[0]))
        print(key, "max change", diff)
        assert diff < 1e-5
        for row, err in zip(rows, scores[1], strict=True):
            output.append([key, row["front"], row["epsilon"], row["seed"], err])
        for method in METHODS:
            print(method, np.median([v for k,m,s,i,v in output if k == key and m == method and int(i) < 20]))
    header = ["key", "method", "sigma", "seed", "rms"]
    with (RESULTS / "trajectory.csv").open() as f:
        data = csv.reader(f)
        assert next(data) == header
        for a, b in zip(output, data, strict=True):
            assert a[:4] == b[:4] and abs(a[-1] - float(b[-1])) < 1e-5, (a, b)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(output)
    print(f"Verified {len(output)} trajectory errors at two solver tolerances.")


if __name__ == "__main__":
    main()
