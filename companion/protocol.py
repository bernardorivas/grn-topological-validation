"""Designs, parameter walls and the graph recovery screen."""

from itertools import product

import numpy as np

from topological_validation import DSGRNTopologyBackend
from topological_validation.distinguishability import region_inequalities, region_zscores
from topological_validation.examples import BUILDERS

EMT_CONTRASTS = (("Snail1", "Zeb1", -1), ("Zeb1", "miR200", -1))
TIMES = np.arange(0.0, 20.0 + 1e-9, 0.2)


def fit_template(key, hill_exponent=None):
    """Known quantities only: network, gamma, Hill exponent; negligible ramp width."""
    model, truth = BUILDERS[key]()
    template = truth.copy()
    template.ramp_width = np.full(model.edge_count, 1e-6)
    if hill_exponent is not None:
        template.hill_exponent = np.full(model.edge_count, float(hill_exponent))
    return model, truth, template


class SignatureWalls:
    """Facets of DSGRN regions, the region across each (via adjacency), and Morse signatures; cached."""

    def __init__(self, key):
        self.model, _, self.template = fit_template(key)
        self.backend = DSGRNTopologyBackend(self.model, self.template)
        self._walls, self._across = {}, {}

    def walls(self, region):
        if region not in self._walls:
            self._walls[region] = region_inequalities(self.backend, region)
        return self._walls[region]

    def across(self, region):
        """Facet label -> region on its other side."""
        if region not in self._across:
            pairs = {(w.lower, w.upper): w.label for w in self.walls(region)}
            mapping = {}
            for neighbor in self.backend.parameter_graph.adjacencies(region):
                flipped = [
                    pairs[(w.upper, w.lower)]
                    for w in self.walls(int(neighbor))
                    if (w.upper, w.lower) in pairs
                ]
                if len(flipped) == 1:
                    mapping[flipped[0]] = int(neighbor)
            self._across[region] = mapping
        return self._across[region]

    def __call__(self, region):
        """The region's inequalities and the facets across which the Morse graph changes."""
        own = self.backend.morse_signature(region)
        changing = {
            label
            for label, other in self.across(region).items()
            if self.backend.morse_signature(other) != own
        }
        return self.walls(region), changing


def reachable(walls_of, region, q, covariance, z_alpha=3.0, limit=60):
    """Explore neighbors at signed Wald distance below the cutoff. Stop at the region limit."""
    seen, queue = {region}, [region]
    while queue:
        current = queue.pop()
        walls = walls_of.walls(current)
        z = region_zscores(current, walls, q, covariance)
        for label, value in zip(z.labels, z.z):
            other = walls_of.across(current).get(label)
            if other is not None and value < z_alpha and other not in seen:
                seen.add(other)
                queue.append(other)
                if len(seen) > limit:
                    return None
    return {r: walls_of.backend.morse_signature(r) for r in seen}


def supported(model, q, gamma, observed):
    E = model.edge_count
    samples = observed.reshape(-1, model.node_count)
    for e, edge in enumerate(model.edges):
        low, high = np.quantile(gamma[edge.source] * samples[:, edge.source], (0.01, 0.99))
        if not low < np.exp(q[2 * E + e]) < high:
            return False
    return True


def certificate(walls_of, region, q, covariance):
    walls, changing = walls_of(region)
    z = region_zscores(region, walls, q, covariance)
    signature_z = [value for label, value in zip(z.labels, z.z) if label in changing]
    reached = reachable(walls_of, region, q, covariance)
    return {
        "z_min_signature": float(min(signature_z)) if signature_z else float("inf"),
        "z_min_region": float(z.minimum),
        "signature_walls": len(changing),
        "facets_and_implied": len(walls),
        "reached_regions": None if reached is None else len(reached),
        "reached_signatures": None if reached is None else len(set(reached.values())),
    }


def chain(model, point, node):
    """Input values and out-thresholds T = gamma theta of a node, sorted: (value, label, edge or None)."""
    ins = [e for e, edge in enumerate(model.edges) if edge.target == node]
    items = []
    for bits in product((0, 1), repeat=len(ins)):
        level = {e: (point.high[e] if b else point.low[e]) for e, b in zip(ins, bits)}
        value = float(np.prod([sum(level[e] for e in factor) for factor in model.logic[node]]))
        items.append((value, "p" + "".join("U" if b else "L" for b in bits), None))
    products = model.threshold_products(point)
    items += [
        (float(products[e]), f"T[{model.edges[e].name}]", e)
        for e, edge in enumerate(model.edges)
        if edge.source == node
    ]
    return sorted(items)


def moved(model, point, e, direction):
    """Partner point with threshold e moved past its neighbor, or None at a chain end."""
    source = model.edges[e].source
    items = chain(model, point, source)
    k = next(i for i, item in enumerate(items) if item[2] == e) + direction
    if not 0 <= k < len(items):
        return None, None
    beyond = k + direction
    new_T = (
        np.sqrt(items[k][0] * items[beyond][0])
        if 0 <= beyond < len(items)
        else items[k][0] * (3.0 if direction > 0 else 1 / 3.0)
    )
    partner = point.copy()
    partner.theta[e] = float(f"{new_T:.2g}") / point.gamma[source]
    return partner, items[k][1]


def box_centers(model, point):
    """Log-centers of all threshold boxes."""
    top = (
        1.1
        * np.array([np.prod([sum(point.high[e] for e in f) for f in factors]) for factors in model.logic])
        / point.gamma
    )
    axes = []
    for i in range(model.node_count):
        levels = sorted(point.theta[e] for e, edge in enumerate(model.edges) if edge.source == i)
        grid = [levels[0] / 4] + levels + [max(top[i], 1.2 * levels[-1])]
        axes.append([np.sqrt(a * b) for a, b in zip(grid[:-1], grid[1:])])
    return np.array(list(product(*axes)))


def emt_starts(model, point, rng):
    """EMT: attracting states (switching focal points), perturbations, and a TGFb pulse."""
    cells = [
        (0, 2, 0, 2, 0, 1),
        (0, 1, 0, 0, 2, 1),
        (0, 2, 0, 0, 1, 1),
        (0, 2, 3, 0, 1, 0),
        (0, 2, 3, 2, 0, 0),
        (0, 1, 3, 0, 3, 0),
        (1, 0, 4, 0, 3, 0),
    ]  # E, I x4, M x2
    top = (
        1.1
        * np.array([np.prod([sum(point.high[e] for e in f) for f in factors]) for factors in model.logic])
        / point.gamma
    )
    starts = []
    for cell in cells:
        x = np.empty(model.node_count)
        for i in range(model.node_count):
            levels = sorted(point.theta[e] for e, edge in enumerate(model.edges) if edge.source == i)
            grid = [levels[0] / 4] + levels + [max(top[i], 1.2 * levels[-1])]
            x[i] = np.sqrt(grid[cell[i]] * grid[cell[i] + 1])
        focal = model.production(x, point, "switching") / point.gamma
        starts.append(focal)
        starts += [focal * np.exp(0.7 * rng.standard_normal(model.node_count)) for _ in range(3)]
    pulse = starts[0].copy()
    tgfb = model.node_names.index("TGFb")
    pulse[tgfb] = 10 * max(point.theta[e] for e, edge in enumerate(model.edges) if edge.source == tgfb)
    starts.append(pulse)
    return np.array(starts), cells
