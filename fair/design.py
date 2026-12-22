"""Matched observations and eight shared initial proposals for the comparison."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from companion.protocol import box_centers, emt_starts
from topological_validation.datasets import generate_clean_trajectories, piecewise_uniform_times
from topological_validation.designs import data_informed_starts
from topological_validation.examples import BUILDERS
from topological_validation.noise import add_lognormal_measurement_noise
from topological_validation.threshold_profile import profile_starts
from topological_validation.wendy_exchange import export_joint_wendy_trajectories

ROOT = Path(__file__).resolve().parents[1]

SMALL = ("mixed-2", "toggle", "repressilator")
POINTS = ("grounded", "contrast-1", "contrast-2")
SIGMAS = (.01, .05, .10, .20)
FORK = "0dd438c5aa97c2a5dd7767bac271c5c086a54c0f"
GRIDS = {
    "box": np.arange(0., 20.01, .2),
    "3h": np.arange(0., 289., 3.),
    "dense-early": piecewise_uniform_times([(0., 48., .25), (51., 288., 3.)]),
}


@dataclass(frozen=True)
class Case:
    key: str
    point: str
    grid: str
    sigma: float
    seed: int

    @property
    def name(self):
        return f"{self.key}_{self.point}_{self.grid}_{self.sigma:g}_{self.seed}"


def panel(development=False):
    """Disjoint evaluation seeds per cell. Seed zero is reserved for development."""
    for rep in range(1 if development else 10):
        for i, key in enumerate(SMALL):
            for j, sigma in enumerate(SIGMAS):
                seed = 0 if development else 86_000_000 + 1000 * i + 100 * j + rep
                yield Case(key, "reference", "box", sigma, seed)
        if rep < 8:
            for i, point in enumerate(POINTS):
                for j, grid in enumerate(("3h", "dense-early")):
                    seed = 1_000_000 + 10000 * i + 1000 * j if development else 87_000_000 + 1000 * i + 100 * j + rep
                    yield Case("emt", point, grid, .10, seed)


def generator(key, point):
    model, truth = BUILDERS[key]()
    if key == "emt":
        initial, _ = emt_starts(model, truth, np.random.default_rng(3))
        if point != "grounded":
            e, threshold = {"contrast-1": (10, .08), "contrast-2": (3, .23)}[point]
            truth.theta[e] = threshold / truth.gamma[model.edges[e].source]
    else:
        centers = box_centers(model, truth)
        initial = centers * np.exp(.15 * np.random.default_rng(7).uniform(-1., 1., centers.shape))
    return model, truth, initial


@lru_cache(maxsize=9)
def clean(key, point, grid):
    model, truth, initial = generator(key, point)
    return generate_clean_trajectories(model, truth, initial, GRIDS[grid], kind="hill")[0]


def proposals(model, gamma, exponents, t, x, seed):
    """Use a uniform subset for the profile, and all data for the remaining starts."""
    grid = GRIDS["3h"] if model.name == "emt" else t
    indices = np.searchsorted(t, grid)
    if not np.array_equal(t[indices], grid):
        raise ValueError("Missing samples on the profile grid")
    first = profile_starts(model, x[:, indices], grid, gamma, exponents, max_starts=4, structured_sweeps=60)
    rest = data_informed_starts(model, gamma, SimpleNamespace(observed_states=x),
                                8 - len(first), seed=seed + 20000)
    raw = np.vstack((first, rest))
    q = raw.copy()
    # The 0.12 floor is shared, only at initialization. It is independent of
    # the finite-previous-cost guard in the alternating least-squares sweep.
    e = model.edge_count
    for factors in model.logic:
        for factor in factors:
            basal = np.logaddexp.reduce(q[:, factor], axis=1)
            for edge in factor:
                q[:, e + edge] = np.maximum(q[:, e + edge], basal + np.log(.12))
    # Keep extreme, poorly constrained profile thresholds inside the common domain.
    q[:, 2*e:] = np.clip(q[:, 2*e:], -20., 20.)
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite shared proposal")
    return raw, q, len(first)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path)


def read_inputs(path):
    m = json.loads((path / "manifest.json").read_text())
    for file, sha in m["sha256"].items():
        if digest(path / file) != sha:
            raise ValueError(f"Checksum mismatch for {path / file}")
    t = np.loadtxt(path / m["times_file"], delimiter=",")
    x = np.stack([np.loadtxt(path / file, delimiter=",") for file in m["trajectory_files"]])
    q = np.asarray(m["starts"])
    if len(q) != 8 or any(k in m for k in ("initial_conditions", "truth_coordinates", "epsilon", "noise_seed")):
        raise ValueError("Expected a blinded eight-start bundle")
    return m, t, x, q


def prepare(root, case):
    directory = root / case.name
    if directory.exists():
        record = json.loads((directory / "case.json").read_text())
        if record["case"] != asdict(case) or digest(directory / "input/manifest.json") != record["sha256"]:
            raise ValueError(f"Input identity changed for {case.name}")
        read_inputs(directory / "input")
        return
    model, truth, _ = generator(case.key, case.point)
    times = GRIDS[case.grid]
    latent = clean(case.key, case.point, case.grid)
    x = add_lognormal_measurement_noise(latent, case.sigma, seed=case.seed)
    raw, starts, count = proposals(model, truth.gamma, truth.hill_exponent, times, x, case.seed)
    with TemporaryDirectory(dir=root) as scratch:
        work = Path(scratch) / case.name
        path = work / "input"
        template = truth.copy()
        template.ramp_width = np.full(model.edge_count, 1.e-12)
        export_joint_wendy_trajectories(
            path, case=case.key, model=model, template=template, times=[times] * len(x),
            observed=list(x), initial_conditions=x[:, 0], noise_model="lognormal",
            generator_family="hill", epsilon=0., seed=None, fit_family="hill",
            starts=starts, start_policy=f"profile_v2:{count}+latin:{8-count}, relative floor 0.12",
        )
        manifest = json.loads((path / "manifest.json").read_text())
        for key in ("initial_conditions", "truth_coordinates", "epsilon", "noise_seed"):
            manifest.pop(key)
        save_json(path / "manifest.json", manifest)
        _, t, y, q = read_inputs(path)
        for before, after in ((times, t), (x, y), (starts, q)):
            np.testing.assert_array_equal(before, after)
        save_json(work / "case.json", dict(case=asdict(case), sha256=digest(path / "manifest.json"),
                                           before_floor=raw.tolist()))
        work.rename(directory)
