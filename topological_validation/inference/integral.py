"""Integral PINN for fully observed Hill systems on a common, possibly irregular grid.

Each trajectory has its own tanh network. All trajectories in a dataset share one kinetic vector. The batch axis indexes alternative starts. Only measurements and the known model enter the fit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import torch

from ..model import RegulatoryModel
from .devices import device_dtype, resolve_device


def _linear_tensor(value):
    """Form and solve the normal equations in double precision, including on Macs."""
    if value.dtype != torch.float64:
        return value.to(device="cpu", dtype=torch.float64)
    return value


class HillField:
    """Quotient coordinates and log-state field for products of sums.

    A factor with basal sum B contributes B (1 + sum_e g_e h_e), with g_e = (U_e - L_e) / B. Only the product of a node's basal sums is identifiable. Threshold coordinates are log(gamma_source * theta).
    """

    def __init__(self, model: RegulatoryModel, gamma, exponent, *, device="auto"):
        device = resolve_device(device)
        dtype = device_dtype(device)
        self.n, self.e = model.node_count, model.edge_count
        self.gamma = torch.as_tensor(gamma, dtype=dtype, device=device)
        d = torch.as_tensor(exponent, dtype=dtype, device=device)
        if self.gamma.shape != (self.n,) or d.shape != (self.e,):
            raise ValueError("Supply one decay rate per node and one exponent per edge")
        if not all(torch.isfinite(x).all() and (x > 0).all() for x in (self.gamma, d)):
            raise ValueError("Decay rates and Hill exponents must be finite and positive")
        self.slope = d * d.new_tensor([1 if edge.activating else -1 for edge in model.edges])
        self.source = torch.tensor([edge.source for edge in model.edges], device=device)
        self.target = torch.tensor([edge.target for edge in model.edges], device=device)
        self.offset = self.gamma.log()[self.source]
        factors = [f for node in model.logic for f in node]
        membership = [0] * self.e
        for i, edges in enumerate(factors):
            for e in edges:
                membership[e] = i
        self.factor = torch.tensor(membership, device=device)
        self.edge_factor = torch.nn.functional.one_hot(self.factor, len(factors)).to(dtype)
        self.factor_node = torch.nn.functional.one_hot(
            self.target[[f[0] for f in factors]], self.n
        ).to(dtype)
        self.edge_node = torch.nn.functional.one_hot(self.target, self.n).to(dtype)
        self.edge_source = torch.nn.functional.one_hot(self.source, self.n).to(dtype)
        self.edges_per_factor = self.edge_factor.sum(0)[self.factor]
        self.factors_per_node = self.factor_node.sum(0)[self.target]
        self.upper = d.new_tensor([30.] * self.n + [20.] * (2 * self.e))

    def encode(self, q):
        low, gap, threshold = q.split(self.e, dim=-1)
        sums = (low.exp() @ self.edge_factor).log()
        return torch.cat((sums @ self.factor_node, gap - sums[..., self.factor], threshold), -1)

    def decode(self, u):
        base, gain, threshold = u.split((self.n, self.e, self.e), dim=-1)
        share = base[..., self.target] / self.factors_per_node
        return torch.cat((share - self.edges_per_factor.log(), gain + share, threshold), -1)

    def __call__(self, z, u, jac=False):
        """Return dz/dt and optionally its derivatives in z and u."""
        base, gain, threshold = u[:, None, None].split((self.n, self.e, self.e), -1)
        h = torch.sigmoid(self.slope * (z.index_select(-1, self.source) + self.offset - threshold))
        increments = gain.exp() * h
        factors = 1 + increments @ self.edge_factor
        rate = (base - z + factors.log() @ self.factor_node).exp()
        f = rate - self.gamma
        if not jac:
            return f
        dg = rate.index_select(-1, self.target) * increments / factors.index_select(-1, self.factor)
        by_gain = dg.unsqueeze(-2) * self.edge_node.T
        by_input = by_gain * (self.slope * (1 - h)).unsqueeze(-2)
        diagonal = torch.diag_embed(rate)
        return f, by_input @ self.edge_source - diagonal, torch.cat((diagonal, by_gain, -by_input), -1)


@dataclass(frozen=True)
class Stage:
    units: int
    adaptive: bool
    substeps: int
    width: float
    schedule: tuple[tuple[float, int], ...]


SCREEN = Stage(55, False, 1, 1.35, ((.22, 6), (.85, 9), (3., 10), (10., 14)))
REFINE = Stage(108, True, 2, 1.45, ((1., 8), (5., 12), (25., 20), (100., 32)))


class IntegralNet:
    """Log trajectories, interval defects, and optional terminal restoration."""

    def __init__(self, field, times, observed, stage, *, restore=False):
        self.field, self.stage = field, stage
        self.sub = stage.substeps
        t, x = (torch.as_tensor(v, dtype=field.gamma.dtype, device=field.gamma.device)
                for v in (times, observed))
        if t.ndim != 1 or t.numel() < 2 or not torch.isfinite(t).all() or not (t.diff() > 0).all():
            raise ValueError("Times must be a strictly increasing finite grid")
        if x.ndim != 3 or not len(x) or x.shape[1:] != (len(t), field.n):
            raise ValueError("Expected an array of trajectories by times by nodes")
        if not torch.isfinite(x).all() or not (x > 0).all():
            raise ValueError("All observed concentrations must be finite and positive")
        self.y = x.log()
        self.r, self.m, n = x.shape
        self.k = (stage.units + 1) * n
        self.dim = self.k + (2 * stage.units if stage.adaptive else 0)
        self.eye = torch.eye(n, device=t.device, dtype=t.dtype)

        # Split each observation interval separately, including across a change of cadence.
        dt = t.diff()
        fractions = torch.arange(self.sub, device=t.device, dtype=t.dtype) / self.sub
        left = (t[:-1, None] + dt[:, None] * fractions).flatten()
        grid = torch.cat((left, t[-1:]))
        self.nt = len(grid)
        self.h = grid.diff()[:, None]
        shifts = t.new_tensor([.5 - .5 / math.sqrt(3), .5 + .5 / math.sqrt(3)])
        quad = left[:, None] + self.h * shifts
        all_t = torch.cat((grid, quad.flatten())) - t[0]
        # Resolve the initial transient when the horizon spans many fast lifetimes.
        span = (t[-1] - t[0]) * field.gamma.max()
        if span > 40:
            position = torch.log1p(all_t * field.gamma.max()) / torch.log1p(span)
        else:
            position = all_t / (t[-1] - t[0])
        centers = torch.arange(stage.units, device=t.device, dtype=t.dtype) + .5
        self.basis = (position[:, None] * stage.units - centers) / stage.width
        self.gate = None
        if restore:
            if self.m < 40:
                raise ValueError("Terminal restoration requires at least 40 observations")
            # Estimate noise from second differences at equal spacings only.
            # Use the original grid precision for determining equally spaced triples.
            dt_gate = dt if t.dtype == torch.float64 else torch.as_tensor(times, device="cpu", dtype=torch.float64).diff()
            uniform = torch.isclose(dt_gate[1:], dt_gate[:-1], rtol=1e-9, atol=0.)
            if not uniform.any():
                raise ValueError("Noise estimation requires triples of equally spaced samples")
            values = _linear_tensor(self.y)
            sd = values.diff(n=2, dim=1)[:, uniform.to(values.device)].abs().median().to(self.y) / (.67448975 * math.sqrt(6))
            self.gate = self.y[:, -40:].var(1).mean(1).sqrt() < 1.35 * sd
            self.radius = 2 * sd / math.sqrt(40)
            self.directions = torch.cat((self.eye, -self.eye))

    def initial(self, count):
        a = self.basis[:self.nt:self.sub].tanh()
        a = _linear_tensor(torch.cat((a, torch.ones_like(a[:, :1])), -1))
        ridge = .12 * torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
        ridge[-1, -1] = 0
        coeff = (torch.linalg.solve(a.T @ a + ridge, a.T) @ _linear_tensor(self.y)).to(self.y)
        w = self.y.new_zeros((count, self.r, self.dim))
        w[..., :self.k] = coeff.flatten(-2)
        return w

    def network(self, w, jac):
        coeff = w[..., :self.k].reshape(*w.shape[:2], -1, self.field.n)
        if self.stage.adaptive:
            scale, shift = w[..., self.k:].chunk(2, -1)
            loc = self.basis * scale.exp().unsqueeze(-2)
            hidden = (loc + shift.unsqueeze(-2)).tanh()
        else:
            hidden = self.basis.tanh().expand(*w.shape[:2], -1, -1)
        y = hidden @ coeff[..., :-1, :] + coeff[..., -1:, :]
        if not jac:
            return y, None
        a = torch.cat((hidden, torch.ones_like(hidden[..., :1])), -1)
        jw = (a[..., None, :, None] * self.eye[:, None, :]).flatten(-2)
        if self.stage.adaptive:
            bias = (1 - hidden.square()).unsqueeze(-2) * coeff[..., :-1, :].mT.unsqueeze(-3)
            jw = torch.cat((jw, bias * loc.unsqueeze(-2), bias), -1)
        return y, jw

    def terminal(self, g, u, weight, jw, part):
        center = g[:, :, -40:].mean(2, keepdim=True)
        pts = torch.cat((center, center + self.radius * self.directions), 2)
        values = self.field(pts, u, jw is not None)
        f, jz, ju = values if jw is not None else (values, None, None)
        # The velocity and the restoring margin use each component's decay time.
        scale = weight * self.gate[part, None, None] / self.field.gamma
        v = self.directions * f[:, :, 1:] + self.directions.abs() * .5 * self.radius * self.field.gamma
        res = scale * torch.cat((f[:, :, :1], v.relu()), 2)
        if jw is None:
            return res
        slope = torch.cat((torch.ones_like(f[:, :, :1]), self.directions * (v > 0)), 2)
        mult = (scale * slope).unsqueeze(-1)
        jc = jw[:, :, -40:].mean(2, keepdim=True)
        return res, (jz @ jc) * mult, ju * mult

    def residual(self, w, u, weight, *, jac=False, part=slice(None)):
        y, jw = self.network(w[:, part], jac)
        grid = y[:, :, :self.nt]
        g = grid[:, :, ::self.sub]
        values = self.field(y[:, :, self.nt:], u, jac)
        f, jz, ju = values if jac else (values, None, None)

        def mean_nodes(a):
            return (a[:, :, ::2] + a[:, :, 1::2]) * .5

        scale = weight / (math.sqrt(self.sub) * self.field.gamma)
        data = g - self.y[part]
        phys = (grid.diff(dim=2) / self.h - mean_nodes(f)) * scale
        residuals = [data, phys]
        if jac:
            jd = jw[:, :, :self.nt:self.sub]
            jp = jw[:, :, :self.nt].diff(dim=2) / self.h.unsqueeze(-1)
            weights = [jd, (jp - mean_nodes(jz @ jw[:, :, self.nt:])) * scale[:, None]]
            kinetics = [u.new_zeros((*jd.shape[:-1], u.shape[-1])), -mean_nodes(ju) * scale[:, None]]
        if self.gate is not None:
            tail = self.terminal(g, u, weight, jd if jac else None, part)
            if jac:
                weights.append(tail[1])
                kinetics.append(tail[2])
            residuals.append(tail[0] if jac else tail)
        res = torch.cat(residuals, 2).flatten(2)
        if not jac:
            return res
        return res, torch.cat(weights, 2).flatten(2, 3), torch.cat(kinetics, 2).flatten(2, 3)


def _step(net, w, u, weight, mu, ridge, chunk):
    """Eliminate each trajectory block before solving for shared kinetics.

    Retain only the Cholesky factors and the small coupling blocks between chunks of trajectories.
    """
    d = net.dim
    p = u.shape[-1]
    mu, ridge = _linear_tensor(mu), _linear_tensor(ridge)
    schur = mu.new_zeros((len(u), p, p + 1))
    schur.diagonal(dim1=-2, dim2=-1).add_(mu[:, None] * net.r)
    ok = torch.ones_like(mu, dtype=torch.bool)
    blocks = []
    cost = u.new_zeros(len(u))
    for start in range(0, net.r, chunk):
        part = slice(start, start + chunk)
        res, jw, ju = net.residual(w, u, weight, jac=True, part=part)
        cost += res.square().sum((1, 2))
        j = _linear_tensor(torch.cat((jw, ju, res.unsqueeze(-1)), -1))
        del jw, ju
        normal = j.mT[..., :-1, :] @ j
        del j
        a = normal[..., :d, :d]
        a.diagonal(dim1=-2, dim2=-1).add_(mu[:, None, None] + ridge)
        b = normal[..., :d, d:]
        b[..., -1].add_(ridge * _linear_tensor(w[:, part]))
        chol, info = torch.linalg.cholesky_ex(a)
        ok &= (info == 0).all(1)
        coupling = torch.linalg.solve_triangular(chol, b, upper=False)
        schur += (normal[..., d:, d:] - coupling[..., :p].mT @ coupling).sum(1)
        blocks.append((chol, coupling))
    du, flag = torch.linalg.solve_ex(schur[..., :p], -schur[..., p:])
    dw = [torch.linalg.solve_triangular(chol.mT, -c[..., -1:] - c[..., :p] @ du[:, None], upper=True)
          for chol, c in blocks]
    return (torch.cat(dw, 1).squeeze(-1).to(w), du.squeeze(-1).to(u),
            cost, (ok & (flag == 0)).to(u.device))


@torch.no_grad()
def optimize(net, initial, *, chunk=4):
    """Fit a batch of proposed kinetic vectors with damped Gauss-Newton steps."""
    if chunk < 1:
        raise ValueError("The number of trajectories per chunk must be positive")
    u = net.field.encode(initial)
    bound = net.field.upper
    if not torch.isfinite(u).all() or (u.abs() > bound).any():
        raise ValueError("Invalid common initial coordinates")
    w = net.initial(len(u))
    ridge = w.new_full((net.dim,), .002**2)
    ridge[net.k:] *= .25
    mu = u.new_full((len(u),), .5)
    accepted, rejected = [], []
    for stage, (weight, steps) in enumerate(net.stage.schedule):
        if stage:
            mu = (mu * 3).clamp(.00005, 5.)
        count = torch.zeros_like(mu)
        failed = torch.zeros_like(mu)
        for _ in range(steps):
            dw, du, cost, ok = _step(net, w, u, weight, mu, ridge, chunk)
            size = torch.maximum(dw.abs().amax((1, 2)) / 1.5, du.abs().amax(1) / .8)
            fraction = 1 / size.clamp_min(1)
            wn = w + fraction[:, None, None] * dw
            un = (u + fraction[:, None] * du).clamp(-bound, bound)
            if net.stage.adaptive:
                split = net.k + net.stage.units
                wn[..., net.k:split].clamp_(-1.25, 1.25)
                wn[..., split:].clamp_(-2.5, 2.5)
            candidate = net.residual(wn, un, weight).square().sum((1, 2))
            decrease = cost - candidate + ((w.square() - wn.square()) * ridge).sum((1, 2))
            valid = ok & torch.isfinite(decrease)
            take = valid & (decrease > 0)
            u = torch.where(take[:, None], un, u)
            w = torch.where(take[:, None, None], wn, w)
            mu = (mu * torch.where(take, .42, 6.)).clamp(2e-9, 1.e10)
            count += take
            failed += ~valid
        accepted.append(count)
        rejected.append(failed)

    res = net.residual(w, u, weight)
    size = net.m * net.field.n
    end = size + (net.nt - 1) * net.field.n
    # Use the actual residual lengths for both regular and irregular designs.
    def score(start, stop):
        return res[..., start:stop].square().sum((1, 2)) / (net.r * size)
    loss = score(0, None)
    components = torch.stack((loss, score(0, size), score(size, end), score(end, None)), 1)
    return net.field.decode(u), components, torch.stack(accepted, 1), torch.stack(rejected, 1)


def _fits(net, proposals, batch, chunk):
    rows = []
    for group in proposals.split(batch):
        q, scores, accepted, failed = (x.tolist() for x in optimize(net, group, chunk=chunk))
        for point, losses, counts, errors in zip(q, scores, accepted, failed, strict=True):
            finite = all(map(math.isfinite, point + losses)) and sum(counts) > 0
            rows.append(dict(q=point if finite else None, score=losses[0] if finite else None,
                             components=losses[1:] if finite else None,
                             accepted=counts, linear_or_nonfinite_failures=errors))
    return rows


def fit_integral(field, times, observed, starts, *, refinements=3, batch=1, chunk=4,
                 screen=SCREEN, refine=REFINE):
    """Screen once and compare plain and regularized refinements from identical starts.

    Return all attempts. The first and best refined proposals can be scored separately without refitting.
    """
    q = torch.as_tensor(starts, device=field.gamma.device, dtype=field.gamma.dtype)
    if q.ndim != 2 or q.shape[1] != 3 * field.e or not 1 <= refinements <= len(q) or batch < 1:
        raise ValueError("Invalid proposals, batch size or refinement count")
    net = IntegralNet(field, times, observed, screen)
    start = perf_counter()
    screened = _fits(net, q, batch, chunk)
    times_by_stage = {"screen": perf_counter() - start}
    order = sorted((i for i, row in enumerate(screened) if row["score"] is not None),
                   key=lambda i: screened[i]["score"])[:refinements]
    results = dict(screen=screened, order=order, times_by_stage=times_by_stage)
    if not order:
        return dict(results, plain=[], restore=[])
    chosen = q.new_tensor([screened[i]["q"] for i in order])
    net = IntegralNet(field, times, observed, refine)
    start = perf_counter()
    results["plain"] = _fits(net, chosen, batch, chunk)
    times_by_stage["plain"] = perf_counter() - start
    net = IntegralNet(field, times, observed, refine, restore=True)
    results["gate"] = net.gate.tolist()
    results["radius"] = net.radius.item()
    start = perf_counter()
    results["restore"] = _fits(net, chosen, batch, chunk) if any(results["gate"]) else results["plain"]
    times_by_stage["restore"] = perf_counter() - start if any(results["gate"]) else 0.
    return results
