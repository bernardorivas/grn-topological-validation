"""Synthetic designs, fixed-exponent PINN fits and graph scoring."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import protocol

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
TMP = ROOT / "runs" / "synthetic"
CASES = ("toggle", "repressilator", "mixed-2")
NOISE = (0.01, 0.05, 0.10, 0.20)
DESIGNS = ("box", "dense", "two-stage", "oracle")
FRONTS = ("wendy-wnll-d", "fast-ls")
DENSE_AXIS = {"toggle": 3, "repressilator": 3, "mixed-2": 5}
NOISE_OFFSET = {"box": 0, "oracle": 100_000, "two-stage": 200_000, "dense": 300_000}
GATE = 1.5

TIMES = protocol.TIMES
DELTA = 1.0  # toggle construction: thresholds 5 - DELTA (region 4) and 5 + DELTA (region 1)
RESULT = {"wendy-wnll-d": "wendy-wnll-d.json", "fast-ls": "fast-ls.json"}


@dataclass(frozen=True)
class Cell:
    section: str
    key: str
    design: str
    variant: str
    epsilon: float
    seed: int

    def __post_init__(self):
        # Pandas scalar types must be converted before writing a JSON bundle.
        object.__setattr__(self, "epsilon", float(self.epsilon))
        object.__setattr__(self, "seed", int(self.seed))

    def path(self) -> Path:
        parts = [self.section, self.key, self.design] + ([self.variant] if self.variant else [])
        return TMP.joinpath(*parts) / f"eps{self.epsilon:g}" / f"seed{self.seed:02d}"

    def box(self) -> "Cell":
        variant = "" if self.design == "two-stage" else self.variant
        return Cell(self.section, self.key, "box", variant, self.epsilon, self.seed)


# ---------------------------------------------------------------- truths
@lru_cache(maxsize=None)
def backend_of(key):
    from topological_validation import DSGRNTopologyBackend

    model, truth, template = protocol.fit_template(key)
    return DSGRNTopologyBackend(model, truth)


def toggle_anchor(t_y, t_x):
    """Toggle point with ``theta[y_to_x] = t_y`` and ``theta[x_to_y] = t_x`` (L = 1, U = 5, d = 6)."""
    _, truth, _ = protocol.fit_template("toggle")
    point = truth.copy()
    point.theta = np.array([t_y, t_x], dtype=float)
    return point


@lru_cache(maxsize=None)
def toggle_regions():
    """Region -> anchor for the nine toggle regions: each threshold at 0.33, 3 or 15 (``protocol.moved``
    puts a moved toggle threshold at 0.33 or 15, so the neighbors of the target are among these)."""
    backend = backend_of("toggle")
    anchors = {}
    for t_y in (0.33, 3.0, 15.0):
        for t_x in (0.33, 3.0, 15.0):
            point = toggle_anchor(t_y, t_x)
            anchors[int(backend.region_index(point))] = point
    assert len(anchors) == 9, anchors
    return anchors


@lru_cache(maxsize=None)
def neighbor_points(key):
    """Up to three signature-changing neighbors of the target, across the signature walls with the
    smallest design ``z1``.  Each is realized by ``protocol.moved``: one threshold moved past its
    neighbor in the source chain, to the geometric middle of the next gap.  Returns
    ``[(region, point, wall label)]``."""
    model, truth, _ = protocol.fit_template(key)
    walls = json.loads((OUT / "signature-walls.json").read_text())[key]["walls"]
    changing = sorted((w for w in walls if w.get("same_signature") is False), key=lambda w: w["z1_phase1b"])
    backend = backend_of(key)
    candidates = {}
    for e in range(model.edge_count):
        for direction in (-1, 1):
            partner, _ = protocol.moved(model, truth, e, direction)
            if partner is not None:
                candidates.setdefault(int(backend.region_index(partner)), partner)
    chosen = []
    for wall in changing:
        region = int(wall["region"])
        if region in candidates and region not in [c[0] for c in chosen]:
            chosen.append((region, candidates[region], wall["inequality"]))
        if len(chosen) == 3:
            break
    return tuple(chosen)


def truth_of(cell: Cell):
    model, truth, _ = protocol.fit_template(cell.key)
    if cell.section in ("core", "mixed3", "warm"):
        return truth
    region = int(cell.variant.replace("region", ""))
    if cell.section == "toggle9":
        return toggle_regions()[region]
    if cell.section == "neighbors":
        return next(point for r, point, _ in neighbor_points(cell.key) if r == region)
    if cell.section == "ambiguity":
        return toggle_anchor(5.0 - DELTA if region == 4 else 5.0 + DELTA, 3.0)
    raise ValueError(cell)


# ---------------------------------------------------------------- cells


def box_starts(model, point):
    centers = protocol.box_centers(model, point)
    return centers * np.exp(0.15 * np.random.default_rng(7).uniform(-1.0, 1.0, centers.shape))


def near_threshold_copies(model, point, thresholds, edges, rng_seed):
    """Unjittered box centers with the source of each edge at 0.9 and 1.1 times ``thresholds[e]``
    (unique rows, as ``the box design``); the other coordinates jittered by at most 15%."""
    centers = protocol.box_centers(model, point)
    rng = np.random.default_rng(rng_seed)
    extra = []
    for e in edges:
        source = model.edges[e].source
        for factor in (0.9, 1.1):
            moved = centers.copy()
            moved[:, source] = factor * thresholds[e]
            moved = np.unique(moved, axis=0)
            jitter = np.exp(0.15 * rng.uniform(-1.0, 1.0, moved.shape))
            jitter[:, source] = 1.0
            extra.append(moved * jitter)
    return np.vstack(extra)


def oracle_edges(model):
    self_activating = [
        e for e, edge in enumerate(model.edges) if edge.source == edge.target and edge.activating
    ]
    return self_activating or list(range(model.edge_count))


def dense_starts(model, box_observed, m):
    samples = np.asarray(box_observed).reshape(-1, model.node_count)
    low, high = np.quantile(samples, 0.01, axis=0), np.quantile(samples, 0.99, axis=0)
    axes = [low[i] * (high[i] / low[i]) ** ((np.arange(m) + 0.5) / m) for i in range(model.node_count)]
    grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(model.node_count, -1).T
    return grid * np.exp(0.15 * np.random.default_rng(8).uniform(-1.0, 1.0, grid.shape))


def simulate(model, point, initial, epsilon, seed):
    from topological_validation.datasets import generate_dataset

    return generate_dataset(
        model,
        point,
        initial,
        TIMES,
        kind="hill",
        epsilon=epsilon,
        seed=seed,
        noise_model="lognormal",
        scale_kind="global_rms",
    )


def optimizer_starts(model, template, observed, seed):
    from topological_validation.designs import data_informed_starts
    from topological_validation.threshold_profile import profile_starts

    profiled = profile_starts(model, observed, TIMES, template.gamma, template.hill_exponent, max_starts=4)
    extra = data_informed_starts(
        model,
        template.gamma,
        SimpleNamespace(observed_states=observed),
        8 - len(profiled),
        seed=20_000 + seed,
    )
    return np.vstack(
        [profiled, extra]
    ), f"threshold_profile_v1:{len(profiled)}+data_informed_latin_hypercube_v1:{len(extra)}"


def write_bundle(cell: Cell, initial, clean, observed, metadata):
    from topological_validation.wendy_exchange import export_joint_wendy_trajectories

    model, _, template = protocol.fit_template(cell.key)
    point = truth_of(cell)
    starts, policy = optimizer_starts(model, template, observed, cell.seed)
    directory = cell.path()
    export_joint_wendy_trajectories(
        directory,
        case=cell.key,
        model=model,
        template=template,
        times=[TIMES] * observed.shape[0],
        observed=list(observed),
        initial_conditions=initial,
        noise_model="lognormal",
        generator_family="hill",
        epsilon=cell.epsilon,
        seed=cell.seed,
        fit_family="hill",
        starts=starts,
        start_policy=policy,
        truth=point,
        metadata={"section": cell.section, "design": cell.design, "variant": cell.variant, **metadata},
    )
    np.savez(
        directory / "dataset.npz",
        times=TIMES,
        initial_conditions=initial,
        clean=clean,
        observed=observed,
        starts=starts,
    )


def generate(cell: Cell):
    """Write a bundle and return an error message on failure."""
    directory = cell.path()
    if (directory / "manifest.json").exists() and (directory / "dataset.npz").exists():
        return None
    try:
        model, _, _ = protocol.fit_template(cell.key)
        point = truth_of(cell)
        if cell.design == "box":
            initial = box_starts(model, point)
            data = simulate(model, point, initial, cell.epsilon, cell.seed)
            write_bundle(cell, initial, data.clean_states, data.observed_states, {"noise_seed": cell.seed})
        elif cell.design in ("single", "two-ic"):
            initial = np.array([[5.5, 0.5]] if cell.design == "single" else [[5.5, 0.5], [0.5, 5.0]])
            data = simulate(model, point, initial, cell.epsilon, cell.seed)
            write_bundle(cell, initial, data.clean_states, data.observed_states, {"noise_seed": cell.seed})
        elif cell.design == "dense":
            box = np.load(cell.box().path() / "dataset.npz")
            initial = dense_starts(model, box["observed"], DENSE_AXIS[cell.key])
            seed = cell.seed + NOISE_OFFSET["dense"]
            data = simulate(model, point, initial, cell.epsilon, seed)
            write_bundle(
                cell,
                initial,
                data.clean_states,
                data.observed_states,
                {"noise_seed": seed, "range_from": str(cell.box().path())},
            )
        elif cell.design == "oracle":
            box = np.load(cell.box().path() / "dataset.npz")
            edges = oracle_edges(model)
            extra = near_threshold_copies(model, point, np.asarray(point.theta), edges, rng_seed=11)
            seed = cell.seed + NOISE_OFFSET["oracle"]
            data = simulate(model, point, extra, cell.epsilon, seed)
            write_bundle(
                cell,
                np.vstack([box["initial_conditions"], extra]),
                np.concatenate([box["clean"], data.clean_states]),
                np.concatenate([box["observed"], data.observed_states]),
                {"noise_seed_extra": seed, "oracle_edges": edges, "box": str(cell.box().path())},
            )
        else:
            raise ValueError(cell.design)
    except Exception as error:  # noqa: BLE001
        return f"{cell}: {type(error).__name__}: {error}"
    return None


# ---------------------------------------------------------------- two-stage
def stage2_edges(cell: Cell, front, walls_of):
    """Edges whose thresholds enter the weakest estimated signature walls of the front's box fit."""
    from topological_validation.distinguishability import coordinates_region, region_zscores

    model, _, _ = protocol.fit_template(cell.key)
    count = len(oracle_edges(model))
    best, covariance = load_best(cell.box().path(), front)
    info = {"stage1_front": front, "edge_budget": count}
    if best is None:
        info["fallback"] = "no stage-1 estimate"
        return list(range(count)), None, info
    q = np.asarray(best["coordinates"], dtype=float)
    region = coordinates_region(walls_of.backend, q)
    info["stage1_region"] = region
    E = model.edge_count
    if region is not None and covariance is not None and np.all(np.isfinite(covariance)):
        walls, changing = walls_of(region)
        z = region_zscores(region, walls, q, covariance)
        pool = [(value, label) for label, value in zip(z.labels, z.z) if label in changing] or [
            (value, label) for label, value in zip(z.labels, z.z)
        ]
        edges = []
        for value, label in sorted(pool):
            for e in re.findall(r"T__(\d+)", label):
                if int(e) not in edges:
                    edges.append(int(e))
            if len(edges) >= count:
                break
        info["walls"] = [[label, float(value)] for value, label in sorted(pool)][: count + 2]
        if edges:
            return edges[:count], q, info
    variances = np.diag(covariance)[2 * E :] if covariance is not None else np.zeros(E)
    info["fallback"] = "no region or covariance: largest threshold variance"
    return list(np.argsort(-np.nan_to_num(variances, nan=np.inf))[:count]), q, info


def generate_two_stage(cell: Cell, walls_of):
    directory = cell.path()
    if (directory / "manifest.json").exists() and (directory / "dataset.npz").exists():
        return None
    model, _, _ = protocol.fit_template(cell.key)
    point = truth_of(cell)
    box = np.load(cell.box().path() / "dataset.npz")
    edges, q, info = stage2_edges(cell, cell.variant, walls_of)
    E = model.edge_count
    if q is None:  # no estimate: straddle the data-informed midpoints (the median source value)
        samples = box["observed"].reshape(-1, model.node_count)
        thresholds = np.array([np.median(samples[:, edge.source]) for edge in model.edges])
    else:
        thresholds = np.exp(q[2 * E :]) / point.gamma[[edge.source for edge in model.edges]]
    extra = near_threshold_copies(model, point, thresholds, edges, rng_seed=11)
    seed = cell.seed + NOISE_OFFSET["two-stage"]
    data = simulate(model, point, extra, cell.epsilon, seed)
    write_bundle(
        cell,
        np.vstack([box["initial_conditions"], extra]),
        np.concatenate([box["clean"], data.clean_states]),
        np.concatenate([box["observed"], data.observed_states]),
        {
            "noise_seed_extra": seed,
            "stage2_edges": [int(e) for e in edges],
            "stage2_thresholds": thresholds.tolist(),
            "box": str(cell.box().path()),
            **info,
        },
    )
    return None


def wendy_init_bundle(directory: Path):
    """Copy of a bundle whose only start is its ``wendy-wnll-d`` estimate (``wendy-init/``)."""
    target = directory / "wendy-init"
    if (target / "manifest.json").exists():
        return target
    best, _ = load_best(directory, "wendy-wnll-d")
    if best is None:
        return None
    target.mkdir(exist_ok=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in list(manifest["sha256"]):
        shutil.copy2(directory / name, target / name)
    manifest["starts"] = [np.asarray(best["coordinates"], dtype=float).tolist()]
    manifest["start_policy"] = "wendy-wnll-d estimate on the same data (truth-independent)"
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return target


# ---------------------------------------------------------------- PINN (box design, recovery only)
def pinn_fit(cell: Cell):
    path = cell.path() / "pinn.json"
    if path.exists():
        return None
    import torch
    from topological_validation.datasets import TrajectoryDataset
    from topological_validation.inference.pinn import PINNConfig, fit_pinn

    torch.set_num_threads(1)
    data = np.load(cell.path() / "dataset.npz")

    model, _, template = protocol.fit_template(cell.key)
    scale = np.sqrt(np.mean(data["clean"] ** 2, axis=(0, 1)))
    dataset = TrajectoryDataset(
        times=data["times"],
        initial_conditions=data["observed"][:, 0, :].copy(),
        clean_states=data["clean"],
        observed_states=data["observed"],
        state_scale=scale,
        generator_family="hill",
        epsilon=cell.epsilon,
        seed=cell.seed,
        truncate_at=None,
        noise_model="lognormal",
    )
    lower, upper = PINNConfig().log_coordinate_bounds
    started = perf_counter()
    result = fit_pinn(
        model,
        template,
        dataset,
        config=PINNConfig(fitted_family="hill", seed=0),
        initial_coordinates=np.clip(data["starts"][0], lower + 1e-6, upper - 1e-6),
    )
    path.write_text(
        json.dumps(
            {
                "coordinates": list(map(float, result.metadata["log_coordinates"])),
                "final_data_loss": result.metadata["final_data_loss"],
                "final_physics_loss": result.metadata["final_physics_loss"],
                "runtime_seconds": perf_counter() - started,
            }
        )
        + "\n"
    )
    return None


# ---------------------------------------------------------------- scoring
def load_best(directory: Path, front):
    """Best record and the working covariance (dispersion-scaled Fisher) of a front's result."""
    path = directory / RESULT.get(front, f"{front}.json")
    if front == "fast-ls-wendy-init":
        path = directory / "wendy-init" / RESULT["fast-ls"]
    if not path.exists():
        return None, None
    document = json.loads(path.read_text())
    best = document.get("best")
    if not best:
        return None, None
    covariance = (best.get("covariance") or {}).get("dispersion_fisher")
    return best, None if covariance is None else np.asarray(covariance, dtype=float)


class Scorer:
    def __init__(self, key):
        from topological_validation.parameterization import LUTParameterization

        self.key = key
        self.model, self.truth, self.template = protocol.fit_template(key)
        self.walls_of = protocol.SignatureWalls(key)
        self.backend = self.walls_of.backend
        self.codec = LUTParameterization(self.model, self.template)
        self.target = self.backend.region_index(self.truth)
        self.target_signature = self.backend.morse_signature(self.target)
        self._signature = {}

    def signature(self, region):
        if region is None:
            return None
        if region not in self._signature:
            self._signature[region] = self.backend.morse_signature(region)
        return self._signature[region]

    def calibration(self, region, q, q_truth, covariance):
        walls, changing = self.walls_of(region)
        return [
            float(
                (w.value(q) - w.value(q_truth))
                / np.sqrt(max(w.gradient(q) @ covariance @ w.gradient(q), 1e-300))
            )
            for w in walls
            if w.label in changing
        ]

    def truth_z(self, region, record):
        """Smallest Wald z over the signature walls of ``region`` at the truth, with the output-error
        Fisher covariance of the design (``fisher_sigma_hat`` of the FastLS truth record)."""
        from topological_validation.distinguishability import region_zscores

        if not record or not record.get("covariance"):
            return None
        covariance = record["covariance"].get("fisher_sigma_hat")
        if covariance is None:
            return None
        covariance = np.asarray(covariance, dtype=float)
        if not np.all(np.isfinite(covariance)):
            return None
        walls, changing = self.walls_of(region)
        z = region_zscores(region, walls, np.asarray(record["coordinates"], dtype=float), covariance)
        values = [value for label, value in zip(z.labels, z.z) if label in changing]
        return float(min(values)) if values else None

    def score(self, cell: Cell, front, observed):
        from topological_validation.distinguishability import coordinates_region
        from topological_validation.identifiability import invariant_log_error

        directory = cell.path()
        point = truth_of(cell)
        q_truth = self.codec.encode(point)
        truth_region = int(self.backend.region_index(point))
        truth_signature = self.signature(truth_region)
        row = {
            "section": cell.section,
            "key": cell.key,
            "design": cell.design,
            "variant": cell.variant,
            "epsilon": cell.epsilon,
            "seed": cell.seed,
            "front": front,
            "truth_region": truth_region,
            "target_region": int(self.target),
            "trajectories": int(observed.shape[0]),
            "truth_supported": bool(protocol.supported(self.model, q_truth, self.template.gamma, observed)),
        }
        if front == "pinn":
            path = directory / "pinn.json"
            if not path.exists():
                raise FileNotFoundError(path)
            result = json.loads(path.read_text())
            q = np.asarray(result["coordinates"], dtype=float)
            region = coordinates_region(self.backend, q)
            signature = self.signature(region)
            row.update(
                {
                    "estimate_region": region,
                    "region_match": region == truth_region,
                    "signature_match": signature is not None and signature == truth_signature,
                    "invariant_log_error": invariant_log_error(self.model, q, q_truth),
                    "seconds": result.get("runtime_seconds"),
                    "reused": "reused_from" in result,
                    "gate": None,
                    "outcome": "recovery-only",
                }
            )
            return row
        name = "wendy-init/fast-ls.json" if front == "fast-ls-wendy-init" else RESULT[front]
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(path)
        document = json.loads(path.read_text())
        best = document.get("best")
        starts = document.get("starts", [])
        row.update(
            {
                "starts": len(starts),
                "converged_starts": sum(1 for s in starts if s.get("converged")),
                "seconds": document.get("fit_seconds")
                if "fast-ls" in front
                else sum(s.get("seconds", 0.0) for s in starts),
            }
        )
        if "fast-ls" in front and document.get("truth"):
            row["truth_objective"] = document["truth"].get("objective")
            row["truth_ic_profiled_objective"] = document["truth"].get("ic_profiled_objective")
            row["truth_z_min_signature"] = self.truth_z(truth_region, document["truth"])
        if not best:
            row.update(
                {"gate": False, "outcome": "fit-gate", "error": "no finite start", "signature_match": False}
            )
            return row
        q = np.asarray(best["coordinates"], dtype=float)
        covariance = (best.get("covariance") or {}).get("dispersion_fisher")
        covariance = None if covariance is None else np.asarray(covariance, dtype=float)
        if front == "wendy-wnll-d":
            ratio = (best.get("covariance") or {}).get("dispersion_raw")
            row["dispersion"] = ratio
        else:
            ratio = best.get("fit_gate_ratio")
            row["s2_over_sigma_hat2"] = ratio
            row["objective"] = best.get("objective")
        converged = bool(best.get("converged"))
        gate = converged and ratio is not None and float(ratio) <= GATE
        region = coordinates_region(self.backend, q)
        signature = self.signature(region)
        supported = protocol.supported(self.model, q, self.template.gamma, observed)
        row.update(
            {
                "converged": converged,
                "ratio": ratio,
                "gate": bool(gate),
                "lower_unconverged": bool(best.get("unconverged_start_with_lower_objective")),
                "best_start": best.get("start_index"),
                "estimate_region": region,
                "region_match": region == truth_region,
                "signature_match": signature is not None and signature == truth_signature,
                "signature_is_target": signature is not None and signature == self.target_signature,
                "thresholds_supported": bool(supported),
                "invariant_log_error": invariant_log_error(self.model, q, q_truth),
            }
        )
        certified = False
        if gate and region is not None and covariance is not None and np.all(np.isfinite(covariance)):
            report = protocol.certificate(self.walls_of, region, q, covariance)
            row.update(
                {
                    "z_min_signature": report["z_min_signature"],
                    "z_min_region": report["z_min_region"],
                    "reached_regions": report["reached_regions"],
                    "reached_signatures": report["reached_signatures"],
                }
            )
            certified = bool(supported and report["reached_signatures"] == 1)
            if region == truth_region:
                row["calibration_t"] = self.calibration(truth_region, q, q_truth, covariance)
        row["certified"] = certified
        if not gate:
            outcome = "fit-gate"
        elif not supported:
            outcome = "unsupported"
        elif not certified:
            outcome = "ambiguous"
        else:
            outcome = "certified-right" if row["signature_match"] else "certified-wrong"
        row["outcome"] = outcome
        row["certified_target"] = bool(certified and row["signature_is_target"])
        return row
