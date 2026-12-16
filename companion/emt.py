"""EMT measurements, initialization, fitting, graph comparisons and constrained refits."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import repeat
import json
from pathlib import Path
import threading
from time import perf_counter, strftime, time
from types import SimpleNamespace

import numpy as np

from topological_validation.datasets import generate_dataset, piecewise_uniform_times
from . import protocol
from topological_validation.identifiability import production_signature, invariant_log_error

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
TMP = ROOT / "runs" / "emt"

POINTS = ("grounded", "contrast-1", "contrast-2")
DESIGNS = ("3h", "dense-early", "gse")
ARMS = ("observed", "hidden")
TIMES = {
    "3h": np.arange(0.0, 288.0 + 1e-9, 3.0),
    "dense-early": piecewise_uniform_times([(0.0, 48.0, 0.25), (51.0, 288.0, 3.0)]),
    "gse": np.array([0.0, 4.0, 24.0, 48.0, 72.0, 96.0, 120.0, 144.0, 192.0, 288.0]),
}
PROFILE_GRID = np.arange(0.0, 288.0 + 1e-9, 3.0)  # the threshold profiles need a uniform grid
EPSILON = 0.10
HIDDEN = "Snail1"
WENDY_DESIGNS = ("3h", "dense-early")
ORACLE_SEEDS = range(3)
PASSES = ("identity", "running_max_accelerated")
COARSE_INDICES = (0, 1, 2, 3, 8)  # hidden dense-early: the first surrogate profiles and the coarse estimate
TIMING = TMP / "timing.jsonl"


@lru_cache(maxsize=None)
def network():
    return protocol.fit_template("emt")


@lru_cache(maxsize=None)
def truth_point(point):
    model, truth, _ = network()
    if point == "grounded":
        return truth
    a, b, direction = protocol.EMT_CONTRASTS[int(point[-1]) - 1]
    edge = next(i for i, e in enumerate(model.edges) if e.name == f"{a}_to_{b}")
    return protocol.moved(model, truth, edge, direction)[0]


@lru_cache(maxsize=None)
def initial_conditions():
    model, truth, _ = network()
    return protocol.emt_starts(model, truth, np.random.default_rng(3))[0]


@lru_cache(maxsize=None)
def backend():
    from topological_validation.dsgrn_backend import nonessential_backend

    model, _, template = network()
    return nonessential_backend(model, template)


def noise_seed(point, design, seed):
    return 1_000_000 + 10_000 * POINTS.index(point) + 1_000 * DESIGNS.index(design) + seed


def simulate(point, design, seed, epsilon=EPSILON):
    model, _, _ = network()
    return generate_dataset(
        model,
        truth_point(point),
        initial_conditions(),
        TIMES[design],
        kind="hill",
        epsilon=epsilon,
        seed=noise_seed(point, design, seed),
        noise_model="lognormal",
        scale_kind="global_rms",
    )


# ---------------------------------------------------------------- stage: support of the true thresholds
def signature_wall_labels():
    walls = json.loads((OUT / "signature-walls.json").read_text())["emt"]["walls"]
    extra = json.loads((OUT / "emt-extra-neighbors.json").read_text())
    changed = [w["inequality"] for w in walls if w["status"] == "changes the Morse graph"]
    return [w["inequality"] for w in walls], changed + [w["label"] for w in extra]


@dataclass(frozen=True)
class Cell:
    point: str
    design: str
    seed: int
    arm: str

    def path(self) -> Path:
        return TMP / "cells" / self.point / self.design / f"seed{self.seed:02d}" / self.arm

    def has_wendy(self):
        return self.arm == "observed" and self.design in WENDY_DESIGNS

    def has_oracle(self):
        return self.seed in ORACLE_SEEDS

    def label(self):
        return f"{self.point}/{self.design}/{self.arm}/seed{self.seed:02d}"


def surrogate(observed, a, b, floors):
    """Stand-in for Snail1 in the starts of the hidden arm: quasi-steady response to its two other regulators
    through the known signs and exponents (TGFb activates with half-level ``a``, miR34a represses with
    half-level ``b``), ``floors`` the two leak levels.  Only its shape matters: the scale of Snail1 is not
    identified when it is unobserved."""
    model, _, template = network()
    names = model.node_names
    edge = {model.node_names[e.source]: k for k, e in enumerate(model.edges) if names[e.target] == HIDDEN}
    tgfb, mir34 = (observed[:, :, names.index(name)] for name in ("TGFb", "miR34a"))
    d = template.hill_exponent
    return (floors[0] + 1.0 / (1.0 + (a / tgfb) ** d[edge["TGFb"]])) * (
        floors[1] + 1.0 / (1.0 + (mir34 / b) ** d[edge["miR34a"]])
    )


def ranked_surrogates(observed, count):
    """Surrogates over a 5 x 5 grid of half-levels (log-range fractions of the 1--99% range) and two leak
    patterns, ranked by the weak-form cost of the two observed species that Snail1 enters with one other
    regulator (miR200, miR34a), each cost relative to the best; the ``count`` best, at most one per pair of
    half-levels.  Reads only observed species."""
    from topological_validation.threshold_profile import NodeProfile
    from topological_validation.weak_form import build_bump_test_functions

    model, _, template = network()
    names = model.node_names
    column = names.index(HIDDEN)
    ranges = {
        name: np.log(np.quantile(observed[:, :, names.index(name)], (0.01, 0.99)))
        for name in ("TGFb", "miR34a")
    }
    tests = build_bump_test_functions(PROFILE_GRID, (2,), max_per_radius=30, max_test_functions=60)
    candidates = []
    for f in (0.1, 0.3, 0.5, 0.7, 0.9):
        for g in (0.1, 0.3, 0.5, 0.7, 0.9):
            for floors in ((0.1, 0.03), (0.03, 0.1)):
                a, b = (
                    np.exp(lo + t * (hi - lo)) for t, (lo, hi) in ((f, ranges["TGFb"]), (g, ranges["miR34a"]))
                )
                data = observed.copy()
                data[:, :, column] = surrogate(observed, a, b, floors)
                costs = []
                for target in ("miR200", "miR34a"):
                    node = names.index(target)
                    fit = NodeProfile(
                        model, node, data, PROFILE_GRID, template.gamma, template.hill_exponent, tests
                    )
                    axes = []
                    for e in fit.edges:
                        source = model.edges[e].source
                        values = template.gamma[source] * data[:, :, source]
                        axes.append(np.geomspace(*np.quantile(values, (0.02, 0.98)), 15))
                    costs.append(min(fit.solve(np.array([x, y]))[0] for x in axes[0] for y in axes[1]))
                candidates.append(((f, g), costs, data))
    best = np.min([c for _, c, _ in candidates], axis=0)
    candidates.sort(key=lambda item: float(np.sum(np.log(np.array(item[1]) / best))))
    chosen, used = [], set()
    for pair, _, data in candidates:
        if pair not in used:
            used.add(pair)
            chosen.append(data)
        if len(chosen) == count:
            break
    return chosen


def on_profile_grid(times, observed):
    """The data on the 3 h grid of the threshold profiles: a subset where the design contains it, else
    log-linear interpolation (``gse``)."""
    index = np.searchsorted(times, PROFILE_GRID)
    if np.allclose(times[np.minimum(index, times.size - 1)], PROFILE_GRID):
        return observed[:, index, :]
    return np.exp(
        np.array(
            [[np.interp(PROFILE_GRID, times, np.log(x[:, i])) for i in range(x.shape[1])] for x in observed]
        ).transpose(0, 2, 1)
    )


def bundle_starts(design, observed, arm, seed):
    """Eight truth-independent starts from the data of the arm."""
    from topological_validation.designs import data_informed_starts
    from topological_validation.threshold_profile import profile_starts

    model, _, template = network()

    data = on_profile_grid(TIMES[design], observed)

    def profiled(values, count):
        return profile_starts(
            model, values, PROFILE_GRID, template.gamma, template.hill_exponent, max_starts=count
        )

    if arm == "observed":
        first = profiled(data, 4)
        data = observed
    else:  # the Snail1 column is overwritten before anything reads it
        data = data.copy()
        data[:, :, model.node_names.index(HIDDEN)] = 1.0
        versions = ranked_surrogates(data, 6)
        first = np.vstack([profiled(values, 1) for values in versions])
        data = versions[0]
    extra = data_informed_starts(
        model, template.gamma, SimpleNamespace(observed_states=data), 8 - len(first), seed=20_000 + seed
    )
    return np.vstack(
        [first, extra]
    ), f"threshold_profile:{len(first)}+latin_hypercube:{len(extra)} ({arm} data)"


def generate_pair(task):
    """The missing bundles (Snail1 observed, hidden) of one dataset."""
    from topological_validation.wendy_exchange import export_joint_wendy_trajectories

    point, design, seed, arms = task
    cells = [
        c
        for c in (Cell(point, design, seed, arm) for arm in arms)
        if not (c.path() / "manifest.json").exists()
    ]
    if not cells:
        return None
    model, _, template = network()
    data = simulate(point, design, seed)
    column = model.node_names.index(HIDDEN)
    for cell in cells:
        observed = data.observed_states.copy()
        starts, policy = bundle_starts(design, observed, cell.arm, seed)
        if cell.arm == "hidden":
            observed[:, :, column] = 1.0
        directory = cell.path()
        export_joint_wendy_trajectories(
            directory,
            case="emt",
            model=model,
            template=template,
            times=[TIMES[design]] * len(observed),
            observed=list(observed),
            initial_conditions=initial_conditions(),
            noise_model="lognormal",
            generator_family="hill",
            epsilon=EPSILON,
            seed=noise_seed(point, design, seed),
            fit_family="hill",
            starts=starts,
            start_policy=policy,
            truth=truth_point(point),
            metadata={"point": point, "design": design, "arm": cell.arm},
        )
        np.savez(directory / "dataset.npz", times=TIMES[design], observed=observed)
    return None


# ---------------------------------------------------------------- fits
_LOCK = threading.Lock()


def log_timing(record):
    with _LOCK:
        TMP.mkdir(parents=True, exist_ok=True)
        with TIMING.open("a") as handle:
            handle.write(json.dumps({**record, "at": strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def ls_options(cell, oracle):
    options = {
        "unobserved_species": [HIDDEN] if cell.arm == "hidden" else None,
        "threads": 1,
        "check": False,
        "measure": False,
        "select": "lowest",
        "passes": PASSES,
    }
    return (
        {**options, "truth_start": True, "max_iterations": 500} if oracle else {**options, "policy": "race"}
    )


def fit_wendy(cell):
    from topological_validation.joint_study import run_julia

    if (cell.path() / "wendy-wnll-d.json").exists():
        return
    started = perf_counter()
    codes = run_julia(
        [cell.path()],
        processes=1,
        kmax=20,
        iterations=500,
        solver="weak_nll",
        d_eff_mode="none",
        result_name="wendy-wnll-d.json",
        max_outer=30,
        time_limit=600,
        log_directory=TMP / "logs" / "wendy" / cell.label().replace("/", "_"),
    )
    if codes[0] or not (cell.path() / "wendy-wnll-d.json").exists():
        raise RuntimeError(f"JointWENDy failed for {cell.label()}. See {TMP / 'logs'}.")
    log_timing(
        {"front": "wendy-wnll-d", "cell": cell.label(), "seconds": perf_counter() - started, "code": codes[0]}
    )


def wendy_start(cell):
    """The ``wendy-wnll-d`` estimate as an extra start, or None."""
    path = cell.path() / "wendy-wnll-d.json"
    best = json.loads(path.read_text()).get("best") if path.exists() else None
    if (
        not best
        or best.get("coordinates") is None
        or not np.all(np.isfinite(np.asarray(best["coordinates"], float)))
    ):
        return None
    target = cell.path() / "wendy-start.json"
    target.write_text(json.dumps({"starts": [best["coordinates"]]}) + "\n")
    return target


def coarse_start(cell):
    """Hidden ``dense-early``: the estimate of the same fit on the 3 h subset of the same data, as an extra start
    (the dense early samples make the landscape rougher than the 3 h grid does)."""
    from topological_validation import fast_ls
    from topological_validation.wendy_exchange import export_joint_wendy_trajectories

    model, _, template = network()
    directory = cell.path() / "coarse"
    manifest = json.loads((cell.path() / "manifest.json").read_text())
    data = np.load(cell.path() / "dataset.npz")
    if not (directory / "manifest.json").exists():
        export_joint_wendy_trajectories(
            directory,
            case="emt",
            model=model,
            template=template,
            times=[PROFILE_GRID] * len(data["observed"]),
            observed=list(on_profile_grid(data["times"], data["observed"])),
            initial_conditions=initial_conditions(),
            noise_model="lognormal",
            generator_family="hill",
            epsilon=EPSILON,
            seed=cell.seed,
            fit_family="hill",
            starts=np.asarray(manifest["starts"]),
            start_policy=manifest["start_policy"],
            truth=truth_point(cell.point),
        )
    if not (directory / "fast-ls.json").exists():
        fast_ls.run_fast_ls(directory, result_name="fast-ls.json", truth=False, **ls_options(cell, False))
    best = (
        json.loads((directory / "fast-ls.json").read_text()).get("best")
        if (directory / "fast-ls.json").exists()
        else None
    )
    if not best:
        return None
    target = cell.path() / "coarse-start.json"
    target.write_text(json.dumps({"starts": [best["coordinates"]]}) + "\n")
    return target


def fit_task(task):
    """One unit of work of the sweep: the fits of one cell, in order, skipping finished ones."""
    from topological_validation import fast_ls

    cell, kind = task
    if kind == "fit" and cell.has_wendy():
        fit_wendy(cell)
    name = "fast-ls.json" if kind == "fit" else "fast-ls-oracle.json"
    if (cell.path() / name).exists():
        return None
    started = perf_counter()
    extra, options = None, ls_options(cell, kind == "oracle")
    if kind == "fit" and cell.has_wendy():
        extra = wendy_start(cell)
    elif kind == "fit" and cell.arm == "hidden" and cell.design == "dense-early":
        extra = coarse_start(cell)
        if extra is not None:
            options["start_indices"] = COARSE_INDICES
    run = fast_ls.run_fast_ls(cell.path(), result_name=name, extra_starts=extra, **options)
    seconds = perf_counter() - started
    logs = TMP / "logs" / "fast-ls"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / (cell.label().replace("/", "_") + f"-{kind}.log")).write_text(run.stderr[-20000:])
    if run.return_code or not (cell.path() / name).exists():
        raise RuntimeError(f"FastLS failed for {cell.label()}. See {logs}.")
    log_timing(
        {
            "front": "fast-ls" if kind == "fit" else "fast-ls-oracle",
            "cell": cell.label(),
            "seconds": seconds,
            "code": run.return_code,
        }
    )
    return f"{cell.label()} {kind}: {seconds:.0f} s, code {run.return_code}"


MORSE = TMP / "morse-level3"


def morse_worker(region, directory=None):
    # Spawned workers must use the parent process's selected graph directory.
    directory = MORSE if directory is None else directory
    path = directory / f"{region}.json"
    if path.exists():
        return region
    from topological_validation.dsgrn_backend import canonical_morse_signature, conley_morse_graph
    from topological_validation.emt_phenotypes import attractor_phenotypes, phenotype_counts

    started = perf_counter()
    b = backend()
    parameter = b.parameter_graph.parameter(region)
    graph, stg, graded = conley_morse_graph(parameter)
    records = attractor_phenotypes(parameter, b.network, graph, stg, graded)
    info = {
        "region": region,
        "signature": repr(canonical_morse_signature(graph)),
        "morse_nodes": len(list(graph.vertices())),
        "attractors": records,
        "phenotypes": phenotype_counts(records),
        "seconds": perf_counter() - started,
    }
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(info) + "\n")
    temporary.replace(path)
    return region


@lru_cache(maxsize=None)
def _morse_file(directory, region):
    return json.loads((directory / f"{region}.json").read_text())


def morse_info(region):
    """Cached Morse graph record of a region, or None when not computed yet."""
    return _morse_file(MORSE, region) if region is not None and (MORSE / f"{region}.json").exists() else None


def ensure_morse(regions, workers):
    missing = sorted({int(r) for r in regions if r is not None and not (MORSE / f"{int(r)}.json").exists()})
    if not missing:
        return
    started = perf_counter()
    print(f"[{strftime('%H:%M:%S')}] {len(missing)} Morse graphs", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(missing))) as pool:
        for k, _ in enumerate(pool.map(morse_worker, missing, repeat(MORSE))):
            if (k + 1) % 20 == 0:
                print(f"[{strftime('%H:%M:%S')}]   {k + 1}/{len(missing)}", flush=True)
    log_timing(
        {
            "stage": "morse",
            "regions": len(missing),
            "wall_seconds": perf_counter() - started,
            "workers": workers,
        }
    )


# ---------------------------------------------------------------- facets and the Wald walk
Z_ALPHA = 3.0
FLAT = 1.05
WALK_LIMIT = 60


@lru_cache(maxsize=None)
def walls(region):
    from topological_validation.distinguishability import region_inequalities

    return region_inequalities(backend(), region)


@lru_cache(maxsize=None)
def across(region):
    """Facet label -> region on its other side (``protocol.SignatureWalls.across``)."""
    pairs = {(w.lower, w.upper): w.label for w in walls(region)}
    mapping = {}
    for neighbor in backend().parameter_graph.adjacencies(region):
        flipped = [pairs[(w.upper, w.lower)] for w in walls(int(neighbor)) if (w.upper, w.lower) in pairs]
        if len(flipped) == 1:
            mapping[flipped[0]] = int(neighbor)
    return mapping


def wald(region, q, covariance):
    from topological_validation.distinguishability import region_zscores

    z = region_zscores(region, walls(region), q, covariance)
    return dict(zip(z.labels, map(float, z.z)))


def walk(region, q, covariance):
    """Adjacency walk of ``protocol.reachable``: regions reached from ``region`` across facets with Wald z < 3, in
    increasing z.  Stops at the second Morse graph or past ``WALK_LIMIT`` regions.  Returns ``(status, regions,
    missing)``: status ``constant``, ``ambiguous``, ``limit``, or ``pending`` (with the next regions whose Morse graph
    is needed)."""
    import heapq

    own = morse_info(region)
    if own is None:
        return "pending", [region], [region]
    seen, order, heap, missing = {region}, [region], [], []

    def push(current):
        z = wald(current, q, covariance)
        for label, other in across(current).items():
            if z.get(label, np.inf) < Z_ALPHA and other not in seen:
                seen.add(other)
                heapq.heappush(heap, (z[label], other))

    push(region)
    while heap:
        _, other = heapq.heappop(heap)
        order.append(other)
        info = morse_info(other)
        if info is None:
            missing.append(other)
            if len(missing) >= 2:
                return "pending", order, missing
            continue
        if info["signature"] != own["signature"]:
            return "ambiguous", order, []
        push(other)
        if len(seen) > WALK_LIMIT:
            return "limit", order, []
    return ("pending", order, missing) if missing else ("constant", order, [])


# ---------------------------------------------------------------- scoring
RESULTS = {
    "fast-ls": "fast-ls.json",
    "fast-ls-oracle": "fast-ls-oracle.json",
    "wendy-wnll-d": "wendy-wnll-d.json",
}


def contrast_margins(q):
    """``g`` and gradient of the two contrast walls, positive on the grounded side: ``T[Snail1->Zeb1]`` against
    ``L5 L6 U4`` (lowest but one Snail1 production), ``T[Zeb1->miR200]`` against ``L8 U9 U10``."""
    E = network()[0].edge_count
    out = {}
    for name, threshold, low, high in (("contrast-1", 10, (5, 6), (4,)), ("contrast-2", 3, (8,), (9, 10))):
        gradient = np.zeros(3 * E)
        value = q[2 * E + threshold]
        gradient[2 * E + threshold] = 1.0
        for e in low:
            value -= q[e]
            gradient[e] -= 1.0
        for e in high:
            total = np.logaddexp(q[e], q[E + e])
            value -= total
            gradient[e] -= np.exp(q[e] - total)
            gradient[E + e] -= np.exp(q[E + e] - total)
        out[name] = (float(value), gradient)
    return out


def signature_sides(q, q_truth, covariance):
    """The 22 signature walls of the grounded region, each one resolved (|Wald z| at least 3) on the side of the
    truth, resolved on the wrong side, or unresolved."""
    changing = set(signature_wall_labels()[1])
    grounded = int(backend().region_index(truth_point("grounded")))
    right, wrong, unresolved = 0, {}, []
    for wall in walls(grounded):
        if wall.label not in changing:
            continue
        gradient = wall.gradient(q)
        z = wall.value(q) / float(np.sqrt(max(gradient @ covariance @ gradient, 1e-300)))
        z *= np.sign(wall.value(q_truth))
        if abs(z) < Z_ALPHA:
            unresolved.append(wall.label)
        elif z > 0:
            right += 1
        else:
            wrong[wall.label] = float(z)
    return {"right": right, "wrong": wrong, "unresolved": unresolved}


def side_class(margins):
    """Which of the three points the sides of the two contrast walls select."""
    a, b = margins["contrast-1"] > 0, margins["contrast-2"] > 0
    return {(True, True): "grounded", (False, True): "contrast-1", (True, False): "contrast-2"}.get(
        (a, b), "both"
    )


def supported(q, observed, hidden, best):
    """Thresholds inside the 1--99% range of their source: the data, or for a hidden source its fitted states.
    Returns the unsupported edges."""
    model, _, template = network()
    E = model.edge_count
    samples = observed.reshape(-1, model.node_count)
    out = []
    for e, edge in enumerate(model.edges):
        name = model.node_names[edge.source]
        if name in hidden:
            ranges = best["state_quantiles"][name]
            low, high = ranges[0], ranges[-1]
        else:
            low, high = np.quantile(samples[:, edge.source], (0.01, 0.99))
        gamma = template.gamma[edge.source]
        if not gamma * low < np.exp(q[2 * E + e]) < gamma * high:
            out.append(edge.name)
    return out


def all_cells():
    for path in sorted((TMP / "cells").glob("*/*/seed*/*/manifest.json")):
        arm, seed, design, point = (
            path.parent.name,
            path.parents[1].name,
            path.parents[2].name,
            path.parents[3].name,
        )
        yield Cell(point, design, int(seed[4:]), arm)


def hidden_aligned_error(model, q, q_truth, hidden):
    """Invariant log error after shifting each hidden species' scale (midrange of its affected errors)."""
    E = model.edge_count
    q = np.array(q, dtype=float)
    for name in hidden:
        j = model.node_names.index(name)
        nodes = production_signature(model, q, floor_fraction=0.05) - production_signature(
            model, q_truth, floor_fraction=0.05
        )
        # affected entries: production values of j and thresholds of edges out of j
        sizes = [2 ** sum(len(f) for f in factors) for factors in model.logic]
        start = sum(sizes[:j])
        affected = list(nodes[start : start + sizes[j]])
        out_edges = [e for e, edge in enumerate(model.edges) if edge.source == j]
        offset = sum(sizes)
        affected += [nodes[offset + e] for e in out_edges]
        shift = 0.5 * (max(affected) + min(affected))
        for e, edge in enumerate(model.edges):
            if (
                edge.target == j
            ):  # production of j: scale L and U - L of every edge into j by exp(-shift / m_j)
                m = len(model.logic[j])
                q[e] -= shift / m
                q[E + e] -= shift / m
            if edge.source == j:
                q[2 * E + e] -= shift
    return invariant_log_error(model, q, q_truth), q


def load_fit(cell, front):
    path = cell.path() / RESULTS[front]
    if not path.exists():
        return None
    if front == "wendy-wnll-d":
        from topological_validation.wendy_exchange import load_joint_wendy_result

        return load_joint_wendy_result(path)
    from topological_validation.fast_ls import load_fast_ls_result

    return load_fast_ls_result(path)


def base_row(task):
    """Everything about one fit that needs no Morse graph."""
    from topological_validation.distinguishability import coordinates_region
    from topological_validation.fast_ls import fit_gates, start_spread
    from topological_validation.identifiability import invariant_log_error
    from topological_validation.parameterization import LUTParameterization

    cell, front = task
    result = load_fit(cell, front)
    if result is None:
        return None
    model, _, template = network()
    truth = truth_point(cell.point)
    q_truth = LUTParameterization(model, template).encode(truth)
    best = result.get("best")
    row = {
        "point": cell.point,
        "design": cell.design,
        "arm": cell.arm,
        "seed": cell.seed,
        "front": front,
        "truth_region": int(backend().region_index(truth)),
    }
    starts = result.get("starts", [])
    row.update(
        {
            "starts": len(starts),
            "converged_starts": sum(bool(x.get("converged")) for x in starts),
            "start_objectives": [x.get("objective") for x in starts],
        }
    )
    if front == "wendy-wnll-d":
        row["seconds"] = sum(x.get("seconds") or 0.0 for x in starts)
    else:
        row.update(
            {"seconds": result.get("seconds"), "failed_starts": len(result.get("failed_starts") or [])}
        )
    if not best or best.get("coordinates") is None:
        row["error"] = "no finite start"
        return row
    q = np.asarray(best["coordinates"], dtype=float)
    margins = contrast_margins(q)
    row.update(
        {
            "coordinates": q.tolist(),
            "converged": bool(best.get("converged")),
            "best_start": best.get("start_index"),
            "message": best.get("message"),
            "objective": best.get("objective"),
            "estimate_region": coordinates_region(backend(), q),
            "contrast_margins": {k: v for k, (v, _) in margins.items()},
            "contrast_margins_truth": {k: v for k, (v, _) in contrast_margins(q_truth).items()},
            "side_class": side_class({k: v for k, (v, _) in margins.items()}),
        }
    )
    row["region_match"] = row["estimate_region"] == row["truth_region"]
    # inequalities of the true region that the estimate violates
    row["violated_walls"] = [w.label for w in walls(row["truth_region"]) if w.value(q) <= 0]
    hidden = [HIDDEN] if cell.arm == "hidden" else []
    if hidden:
        row["invariant_log_error"], q = hidden_aligned_error(model, q, q_truth, hidden)
    else:
        row["invariant_log_error"] = invariant_log_error(model, q, q_truth)
    E = model.edge_count
    fitted = np.asarray(best["coordinates"], dtype=float)
    # edges fitted with no effect (U < 1.05 L; the smallest true ratio is 1.78): their thresholds carry no information
    row["flat_edges"] = [
        model.edges[e].name for e in range(E) if np.exp(fitted[E + e] - fitted[e]) < FLAT - 1.0
    ]
    row["snail1_self_threshold_ratio"] = float(np.exp(q[2 * E + 4] - q_truth[2 * E + 4]))
    row["snail1_self_fold"] = float(1.0 + np.exp(q[E + 4] - q[4]))
    row["snail1_self_fold_truth"] = float(1.0 + np.exp(q_truth[E + 4] - q_truth[4]))
    if front == "wendy-wnll-d":
        return row
    q = np.asarray(best["coordinates"], dtype=float)
    gates = fit_gates(result, times=TIMES[cell.design], sigma=EPSILON if cell.design == "gse" else None)
    row.update(
        {
            "s2": best["s2"],
            "dof": result["dof"],
            "gates": gates,
            "spread": start_spread(result),
            "gate_legacy": gates["legacy"],
            "gate_chi2": gates["chi2"],
            "gate": gates["chi2_noise_aware"],
            "identifiable_decrement_over_s2": (best.get("identifiable_decrement_over_s2")),
        }
    )
    record = result.get("truth") or {}
    if record.get("ic_profiled_objective") is not None:
        # chi-square units of the known noise variance
        row["truth_objective"] = record["ic_profiled_objective"]
        row["excess_over_truth"] = 2.0 * (best["objective"] - record["ic_profiled_objective"]) / EPSILON**2
    covariance = (best.get("covariance") or {}).get("dispersion_fisher")
    if covariance is not None and np.all(np.isfinite(covariance)):
        row["contrast_z"] = {
            k: v / float(np.sqrt(max(g @ covariance @ g, 1e-300))) for k, (v, g) in margins.items()
        }
        row["has_covariance"] = True
        row["signature_sides"] = signature_sides(q, q_truth, covariance)
        gradient = np.zeros(
            3 * E
        )  # the order of Snail1's two lowest thresholds, T[Snail1->Zeb1] < T[Snail1->miR34a]
        gradient[2 * E + 10], gradient[2 * E + 11] = -1.0, 1.0
        row["order_wall"] = {
            "margin": float(gradient @ q),
            "se": float(np.sqrt(max(gradient @ covariance @ gradient, 0.0))),
            "T_Zeb1": float(np.exp(q[2 * E + 10])),
            "T_miR34a": float(np.exp(q[2 * E + 11])),
        }
    observed = np.load(cell.path() / "dataset.npz")["observed"]
    row["unsupported"] = supported(q, observed, hidden, best)
    return row


def score(args):
    """Score every finished fit: region, Morse graph, phenotypes, gates, and the Wald walk."""
    tasks = [
        (cell, front) for cell in all_cells() for front in RESULTS if (cell.path() / RESULTS[front]).exists()
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for row in pool.map(base_row, tasks, chunksize=4) if row is not None]
    regions = {row.get("estimate_region") for row in rows} | {row["truth_region"] for row in rows}
    print(f"{len(rows)} fits, {len(regions)} regions", flush=True)
    ensure_morse(regions, args.morse_workers)
    # Wald walks, in rounds: each round computes the Morse graphs the pending walks ask for
    pending = {}
    for k, row in enumerate(rows):
        if (
            row["front"] == "fast-ls"
            and row.get("gate")
            and not row["unsupported"]
            and row.get("has_covariance")
            and row["estimate_region"] is not None
        ):
            result = load_fit(Cell(row["point"], row["design"], row["seed"], row["arm"]), "fast-ls")
            pending[k] = (
                row["estimate_region"],
                np.asarray(row["coordinates"]),
                result["best"]["covariance"]["dispersion_fisher"],
            )
    print(f"{len(pending)} Wald walks", flush=True)
    deadline = time() + 60 * args.minutes
    while pending:
        needed = set()
        for k in list(pending):
            status, reached, missing = walk(*pending[k])
            rows[k]["walk"] = {"status": status, "regions": len(reached)}
            if status == "pending":
                needed.update(missing)
            else:
                region, q, covariance = pending.pop(k)
                z = wald(region, q, covariance)
                rows[k]["z_facets_below_3"] = sum(1 for label in across(region) if z[label] < Z_ALPHA)
        if not pending:
            break
        if time() > deadline:
            print(f"walk deadline: {len(pending)} walks unresolved", flush=True)
            break
        ensure_morse(needed, args.morse_workers)
    for row in rows:
        own, target = morse_info(row.get("estimate_region")), morse_info(row["truth_region"])
        row["truth_phenotypes"] = target["phenotypes"]
        row["truth_morse_nodes"] = target["morse_nodes"]
        if own is not None:
            row.update(
                {
                    "morse_nodes": own["morse_nodes"],
                    "attractors": len(own["attractors"]),
                    "phenotypes": own["phenotypes"],
                    "signature_match": own["signature"] == target["signature"],
                    "phenotype_match": own["phenotypes"] == target["phenotypes"],
                    "signature_class": next(
                        (
                            p
                            for p in POINTS
                            if morse_info(int(backend().region_index(truth_point(p))))
                            and morse_info(int(backend().region_index(truth_point(p))))["signature"]
                            == own["signature"]
                        ),
                        "other",
                    ),
                }
            )
        else:
            row.update({"signature_match": False, "phenotype_match": False, "signature_class": "none"})
        if row["front"] == "fast-ls":
            status = row.get("walk", {}).get("status")
            row["outcome"] = (
                "fit-gate"
                if not row.get("gate")
                else "unsupported"
                if row.get("unsupported")
                else "no-region"
                if row.get("estimate_region") is None
                else "unresolved"
                if status in (None, "pending")
                else "ambiguous"
                if status != "constant"
                else "certified-right"
                if row["signature_match"]
                else "certified-wrong"
            )
        else:
            row["outcome"] = "recovery-only"  # point recovery only for these fits
    (TMP / "rows.json").write_text(json.dumps(rows, default=float) + "\n")
    print(f"wrote {TMP / 'rows.json'}", flush=True)


# ---------------------------------------------------------------- profile likelihood-ratio roots at the walls
PROFILE_WALLS = 8  # facets per fit, by increasing Wald z
CONTRAST_LABELS = ("L__5*L__6*U__4 < T__10", "L__8*U__10*U__9 < T__3")


def profile_request_of(task):
    """Request file of one fit: its weakest facets by Wald z, the two contrast walls, and (a diagnosis, it uses the
    truth) the signature walls that the estimate resolves on the wrong side."""
    from topological_validation.distinguishability import wall_specification
    from topological_validation.fast_ls import profile_request

    cell, row, limit = task
    region = row["estimate_region"]
    result = load_fit(cell, "fast-ls")
    best = result["best"]
    q, covariance = best["coordinates"], best["covariance"]["dispersion_fisher"]
    z = wald(region, q, covariance)
    facets = sorted((z[label], label) for label in across(region))
    wanted = [label for value, label in facets[:PROFILE_WALLS]]
    extra = CONTRAST_LABELS + tuple(row["signature_sides"]["wrong"])
    for label in extra + tuple(" < ".join(reversed(x.split(" < "))) for x in extra):
        if label in z and label not in wanted:
            wanted.append(label)
    items = [wall_specification(w, q) for w in walls(region) if w.label in wanted]
    target = cell.path() / "profile-request.json"
    target.write_text(
        json.dumps(
            profile_request(
                cell.path(), result, items, cell.path() / "profile.json", max_iterations=200, path_limit=limit
            )
        )
        + "\n"
    )
    return target


def select_profiles(rows, cap):
    """Passing fits (gate and threshold support) of the ``3h`` and ``dense-early`` designs: the first seed of every
    point, design and arm; then every certified fit; then (a diagnosis, it uses the truth) Snail1-observed fits
    with a signature wall resolved on the wrong side; then more seeds of the grounded point."""
    good = [
        r
        for r in rows
        if r["front"] == "fast-ls"
        and r.get("gate")
        and not r.get("unsupported")
        and r.get("estimate_region") is not None
        and r.get("has_covariance")
        and r["design"] != "gse"
    ]
    order = {"grounded": 0, "contrast-1": 1, "contrast-2": 2}
    good.sort(key=lambda r: (order[r["point"]], DESIGNS.index(r["design"]), r["arm"] == "hidden", r["seed"]))
    first, second = [], []
    for r in good:
        rank = sum(all(r[k] == x[k] for k in ("point", "design", "arm")) for x in first + second)
        (first if rank == 0 else second).append(r)
    certified = [r for r in second if r["outcome"].startswith("certified")]
    wrong = [r for r in second if r["arm"] == "observed" and r["signature_sides"]["wrong"]]
    rest = [r for r in second if r["point"] == "grounded" and r not in wrong and r not in certified]
    return (first + certified + wrong + rest)[:cap]


def profile(args):
    """Profile likelihood-ratio roots of up to ``--cap`` passing fits, one Julia process per fit."""
    from topological_validation import fast_ls

    rows = json.loads((TMP / "rows.json").read_text())
    chosen = select_profiles(rows, args.cap)
    cells = [Cell(r["point"], r["design"], r["seed"], r["arm"]) for r in chosen]
    for cell, row in zip(cells, chosen):
        if not (cell.path() / "profile.json").exists():
            profile_request_of((cell, row, args.path_limit))
    print(f"[{strftime('%H:%M:%S')}] {len(cells)} fits", flush=True)

    def run(cell):
        if (cell.path() / "profile.json").exists():
            return
        started = perf_counter()
        fast_ls.profile_fast_ls(cell.path() / "profile-request.json")
        log_timing({"stage": "profile", "cell": cell.label(), "seconds": perf_counter() - started})
        print(f"[{strftime('%H:%M:%S')}] {cell.label()} {perf_counter() - started:.0f} s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, cells))
    # Morse graphs across the facets that were profiled, to tell which of them are signature walls
    needed = []
    for cell, row in zip(cells, chosen):
        document = json.loads((cell.path() / "profile.json").read_text())
        mapping = across(row["estimate_region"])
        needed += [mapping[item["label"]] for item in document["inequalities"] if item["label"] in mapping]
    ensure_morse(needed, args.workers)
    out = []
    for cell, row in zip(cells, chosen):
        document = json.loads((cell.path() / "profile.json").read_text())
        mapping = across(row["estimate_region"])
        own = morse_info(row["estimate_region"])["signature"]
        items = []
        for item in document["inequalities"]:
            other = mapping.get(item["label"])
            items.append(
                {
                    key: item[key]
                    for key in (
                        "label",
                        "margin",
                        "wald_z",
                        "signed_root",
                        "chi2_drop",
                        "converged",
                        "path",
                        "below_estimate",
                    )
                }
                | {
                    "facet": other is not None,
                    "changes_morse_graph": None if other is None else morse_info(other)["signature"] != own,
                }
            )
        changing = [x for x in items if x["changes_morse_graph"]]
        out.append(
            {
                "point": cell.point,
                "design": cell.design,
                "arm": cell.arm,
                "seed": cell.seed,
                "outcome_wald_walk": row["outcome"],
                "signature_match": row["signature_match"],
                "walls": items,
                "flat_edges": row["flat_edges"],
                "wrong_walls": row["signature_sides"]["wrong"],
                "signature_walls_profiled": len(changing),
                "wald_first_layer": all(x["wald_z"] >= Z_ALPHA for x in changing),
                "lr_first_layer": all(
                    x["signed_root"] is not None and x["signed_root"] >= Z_ALPHA for x in changing
                ),
                "seconds": document["seconds"],
            }
        )
    (TMP / "profiles.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
