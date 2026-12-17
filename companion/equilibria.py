"""Check the finite-exponent equilibria using Python integer arithmetic and the included CSVs."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
from math import ceil, factorial, floor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "data" / "finite_hill"
S = 10**30  # One integer unit represents 10^(-30).


class Interval:
    """An interval with integer endpoints in units of 1/S. All divisions round outward."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        assert lo <= hi
        self.lo, self.hi = lo, hi

    def midpoint(self):
        return (self.lo + self.hi) / (2 * S)  # For display only.

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        if isinstance(other, int) and other > 0:
            return Interval(self.lo * other, self.hi * other)
        if self.lo >= 0 and other.lo >= 0:
            return Interval(self.lo * other.lo // S, -(-self.hi * other.hi // S))
        products = (self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi)
        return Interval(min(products) // S, -(-max(products) // S))

    def __truediv__(self, other):
        assert other.lo > 0
        lower = other.hi if self.lo >= 0 else other.lo
        upper = other.lo if self.hi >= 0 else other.hi
        return Interval(self.lo * S // lower, -(-self.hi * S // upper))

    def __pow__(self, n):
        assert self.lo > 0 and n >= 1
        denom = S ** (n - 1)
        return Interval(self.lo**n // denom, -(-(self.hi**n) // denom))

    def sign(self):
        return int(self.lo > 0) - int(self.hi < 0)


def point(k):
    return Interval(k, k)


def exact(values):
    out = []
    for value in map(Fraction, values):
        assert S % value.denominator == 0
        out.append(point(int(value * S)))
    return tuple(out)


ONE = point(S)
FOUR = point(4 * S)
THREE = point(3 * S)


def exp_interval(log_value):
    """Enclose exp of both the archived log's decimal value and the binary64 it represents."""
    a = Fraction(log_value) * S
    b = Fraction(float(log_value)) * S
    q = Interval(floor(min(a, b)), ceil(max(a, b)))
    assert -3 * S <= q.lo and q.hi <= 3 * S
    # At |q| <= 3 the terms after degree 50 total less than 2 * 3^51 / 51!.
    assert 2 * 3**51 * S < factorial(51)
    term = total = ONE
    for k in range(1, 51):
        z = term * q
        term = Interval(z.lo // k, -(-z.hi // k))
        total = total + term
    return total + Interval(-1, 1)


def read(key):
    with (HERE / f"{key}.csv").open() as source:
        rows = csv.reader(source)
        next(rows)
        for method, design, sigma, seed, region, *logs in rows:
            yield (method, design, sigma, int(seed), int(region)), logs


def hill(x, t, d):
    """Enclose x^d / (x^d + t^d) by monotonicity in both arguments."""
    assert x.lo > 0 and t.lo > 0
    a, b = x.lo**d, x.hi**d
    return Interval(a * S // (a + t.hi**d), -(-b * S // (b + t.lo**d)))


def check_chains(p):
    """Check the strict switch inequalities of the generating region of the activator–repressor circuit."""
    a, b, c, e, A, B, C, E, u, v, w, z = p
    for chain in [
        (a + b, w, a + b + B, u, a + A + b, a + A + b + B),
        (c * e, v, (c + C) * e, z, c * (e + E), (c + C) * (e + E)),
    ]:
        assert all(r.hi < s.lo for r, s in zip(chain, chain[1:]))


def mixed_roots(p, refine=False):
    """Reduce the AR circuit to a scalar equation in y. Enclose all roots and classify the original Jacobian."""
    a, b, c, e, A, B, C, E, u, v, w, z = p  # L, G and theta in the order xx, yx, xy, yy.
    k = (u / w) ** 17
    assert k.lo > S

    def evaluate(y):
        sy = hill(y, z, 17)
        h = e + E * sy
        r = (y / h - c) / C
        if r.hi <= 0 or r.lo >= S:
            return None
        # Equilibria require 0 < r < 1. Use this restriction only for exclusion.
        clipped = Interval(max(0, r.lo), min(S, r.hi))
        den = ONE + (k - ONE) * clipped
        sx = (ONE - clipped) / den
        s = hill(y, v, 17)
        x = a + A * sx + b + B * s
        f = hill(w, x, 17) - clipped
        return f, r, den, x, sx, sy, s, h

    initial = Interval((c * e).lo, ((c + C) * (e + E)).hi)
    queue, roots = [initial], []
    while queue:
        y = queue.pop()
        state = evaluate(y)
        if state is None:
            continue
        f, r, den, x, sx, sy, s, h = state
        if f.sign():
            continue
        if 0 < r.lo and r.hi < S:
            hy = E * sy * (ONE - sy) * 17 / y
            rprime = (ONE - y / h * hy) / (C * h)
            bprime = B * s * (ONE - s) * 17 / y
            xprime = bprime - (A * k / den**2) * rprime
            response = hill(w, x, 17)
            slope = response * (ONE - response) * 17 / x
            # f' = -slope*xprime - rprime.
            if (slope * xprime + rprime).sign():
                left, right = evaluate(point(y.lo))[0], evaluate(point(y.hi))[0]
                signs = left.sign() * right.sign()
                if signs == 1:
                    continue
                if signs == -1 and (not refine or max(x.hi - x.lo, y.hi - y.lo) < 10**21):
                    # Evaluate the Jacobian only at roots, where the two response fractions equal sx and r.
                    j11 = A * sx * (ONE - sx) * 17 / x - ONE
                    j22 = (c + C * r) * hy - ONE
                    determinant = j11 * j22 + bprime * C * slope * h
                    trace = j11 + j22
                    if determinant.hi < 0:
                        roots.append((x, y, "saddle"))
                        continue
                    if determinant.lo > 0 and trace.sign():
                        roots.append((x, y, "source" if trace.lo > 0 else "sink"))
                        continue
        mid = (y.lo + y.hi) // 2
        if mid <= y.lo or y.hi - y.lo < 1000:
            raise ArithmeticError(f"Unresolved AR interval [{y.lo},{y.hi}] / {S}")
        queue.extend((Interval(mid, y.hi), Interval(y.lo, mid)))
    return roots


def cases():
    generator = exact([1, 1, 1, 1, 3, 1, 1, 3, 4, "1.5", "2.5", 3])
    [q] = [logs for key, logs in read("mixed-2") if key == ("fast-ls", "box", "0.2", 3, 712)]
    fit = tuple(map(exp_interval, q))
    a, b, c, e, A, B, C, E, u, v, w, z = fit
    assert (a + b).hi < w.lo < w.hi < (a + b + B).lo
    assert (a + b + B).hi < u.lo and u.hi < FOUR.lo and FOUR.hi < (a + A + b).lo
    assert (c * e).hi < v.lo < v.hi < ((c + C) * e).lo
    assert ((c + C) * e).hi < THREE.lo and THREE.hi < z.lo and z.hi < (c * (e + E)).lo
    yield "Generator", generator, (4, 4, 1)
    yield "LS fit", fit, (2, 1, 0)
    yield "Restore xx", fit[:8] + (FOUR, v, w, z), (3, 2, 0)
    yield "Restore yy", fit[:8] + (u, v, w, THREE), (3, 2, 0)
    yield "Restore both", fit[:8] + (FOUR, v, w, THREE), (4, 4, 1)


def corners(regions):
    if regions:
        import numpy as np
        from topological_validation.dsgrn_backend import DSGRNTopologyBackend
        from topological_validation.examples import mixed_2

        model, template = mixed_2()
        assert [(e.source, e.target, e.activating) for e in model.edges] == [
            (0, 0, True),
            (1, 0, True),
            (0, 1, False),
            (1, 1, True),
        ]
        backend = DSGRNTopologyBackend(model, template)
    for name, p, expected in cases():
        check_chains(p)
        if regions:
            low, gap, theta = np.array([v.midpoint() for v in p]).reshape(3, 4)
            u = template.copy()
            u.low, u.high, u.theta = low, low + gap, theta
            u.gamma = np.ones(2)
            u.ramp_width = theta * 1e-12
            assert backend.region_index(u) == 712
            print(name, "region 712")
        roots = mixed_roots(p, refine=True)
        counts = Counter(r[2] for r in roots)
        print(name, counts)
        assert tuple(counts[kind] for kind in ("sink", "saddle", "source")) == expected
        for x, y, kind in roots:
            print(f"  {x.midpoint():.8f} {y.midpoint():.8f} {kind}")


def mixed():
    counts = Counter()
    box = Counter()
    for case, logs in read("mixed-2"):
        try:
            assert case[-1] == 712
            p = tuple(map(exp_interval, logs))
            check_chains(p)
            roots = mixed_roots(p)
        except Exception:
            print("Case", case)
            raise
        sinks = sum(kind == "sink" for _, _, kind in roots)
        counts[(case[0], sinks)] += 1
        if case[:3] == ("fast-ls", "box", "0.2"):
            box[sinks] += 1
        if sinks != 4:
            print(case, sinks, "sinks")
    print("AR", counts)
    print("LS box at 20% noise", box)
    assert box == {4: 3, 3: 3, 2: 1}
    assert counts == {("fast-ls", 4): 308, ("fast-ls", 3): 7, ("fast-ls", 2): 1, ("wendy-wnll-d", 4): 828}


REPRESSILATOR = ["0.32"] * 3 + ["2.88"] * 3 + [1] * 3


def cycle_roots(p, d):
    """Return enclosures of K at every equilibrium of a cycle of two or three repressors."""
    n = len(p) // 3
    assert n in (2, 3)
    L, G, T = p[:n], p[n : 2 * n], p[2 * n :]
    order = (*range(1, n), 0)

    def evaluate(x, slopes=True):
        v = x
        K = ONE
        for i in order:
            r = hill(T[i], v, d)
            if slopes:
                K = K * (G[i] * r * (ONE - r) * d / v)
            v = L[i] + G[i] * r
        return v - x, K

    def sign(x):
        return evaluate(point(x), slopes=False)[0].sign()

    left, right = L[0].lo, (L[0] + G[0]).hi
    if n == 3:
        # The return map is strictly decreasing. Narrow its unique fixed point.
        assert sign(left) == 1 and sign(right) == -1
        while right - left > 10**18:
            mid = (left + right) // 2
            s = sign(mid)
            assert s != 0
            if s > 0:
                left = mid
            else:
                right = mid
        K = evaluate(Interval(left, right))[1]
        assert K.hi - K.lo < 10**22 and (K - point(8 * S)).sign()
        return [K]

    queue, roots = [Interval(left, right)], []
    while queue:
        x = queue.pop()
        f, K = evaluate(x)
        if f.sign():
            continue
        if (K - ONE).sign():
            signs = sign(x.lo) * sign(x.hi)
            if signs == 1:
                continue
            if signs == -1:
                roots.append(K)
                continue
        # The symmetric toggle has an exact root at the midpoint of [1,5].
        mid = (5 * x.lo + 6 * x.hi) // 11
        if x.hi - x.lo < 1000:
            raise ArithmeticError(f"Unresolved toggle interval [{x.lo},{x.hi}] / {S}")
        queue.extend((Interval(mid, x.hi), Interval(x.lo, mid)))
    return roots


def cycles():
    for t, expected in [(3, (3, 2)), ("3.5", (3, 2)), (4, (1, 1)), (6, (1, 1)), ("6.5", (1, 1))]:
        ks = cycle_roots(exact([1, 1, 4, 4, t, 3]), 6)
        counts = len(ks), sum(k.hi < S for k in ks)
        print("Toggle", t, "roots and sinks", counts)
        assert counts == expected
    counts = Counter()
    for case, logs in read("toggle"):
        [K] = cycle_roots(tuple(map(exp_interval, logs)), 6)
        assert case[-1] == 4 and K.hi < S
        counts[case[0]] += 1
    print("Two-start toggle fits with one equilibrium, a sink", counts)
    assert sum(counts.values()) == 78

    [K] = cycle_roots(exact(REPRESSILATOR), 5)
    print("Generating repressilator K", K.midpoint())
    assert K.lo > 8 * S
    gains, total = {}, Counter()
    for case, logs in read("repressilator"):
        method = case[0]
        total[method] += 1
        p = tuple(map(exp_interval, logs))
        L, G, T = p[:3], p[3:6], p[6:]
        within = all(L[i - 1].hi < T[i].lo and T[i].hi < (L[i - 1] + G[i - 1]).lo for i in range(3))
        outside = any(T[i].hi < L[i - 1].lo or T[i].lo > (L[i - 1] + G[i - 1]).hi for i in range(3))
        assert within != outside and within == (case[-1] == 13)
        if within:
            [K] = cycle_roots(p, 5)
            gains.setdefault(method, []).append(K)
            assert (K.hi < 8 * S) == (method == "pinn")
    for method, ks in gains.items():
        print(
            method,
            len(ks),
            "of",
            total[method],
            "in region 13, K between",
            min(k.lo for k in ks) / S,
            "and",
            max(k.hi for k in ks) / S,
        )
    assert total == {"fast-ls": 520, "wendy-wnll-d": 1600, "pinn": 80}
    assert {m: len(ks) for m, ks in gains.items()} == {"fast-ls": 520, "wendy-wnll-d": 1600, "pinn": 69}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also check the synthetic fit tables.")
    parser.add_argument(
        "--regions", action="store_true", help="Use the project backend to verify region numbers."
    )
    args = parser.parse_args()
    corners(args.regions)
    if args.all:
        mixed()
        cycles()
