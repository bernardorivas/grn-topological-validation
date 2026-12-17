"""Exhaustive count of equilibria of the EMT Hill model with integer interval arithmetic."""

from __future__ import annotations

from fractions import Fraction

SCALE = 10**30
INCOMING = ((0, 1), (2, 3), (4, 5, 6), (7,), (8, 9, 10), (11, 12))
SOURCE = (1, 3, 2, 4, 2, 5, 0, 4, 1, 3, 2, 2, 4)
ACTIVATE = {6, 10}
MARKERS = (8, 9, 3, 10)


class Interval:
    """A closed interval with endpoints equal to integers divided by SCALE."""

    __slots__ = ("hi", "lo")

    def __init__(self, lo, hi=None):
        if type(lo) is not int or (hi is not None and type(hi) is not int):
            raise TypeError("interval endpoints must be scaled integers")
        self.lo = lo
        self.hi = lo if hi is None else hi
        if self.lo > self.hi:
            raise ValueError("empty interval")

    def __repr__(self):
        return f"[{self.lo / SCALE:.10g},{self.hi / SCALE:.10g}]"

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other):
        if self.lo >= 0 and other.lo >= 0:
            return Interval(
                self.lo * other.lo // SCALE, -((-self.hi * other.hi) // SCALE)
            )
        p = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Interval(min(p) // SCALE, -((-max(p)) // SCALE))

    def __truediv__(self, other):
        if other.lo <= 0:
            raise ValueError("nonpositive denominator")
        return self * Interval(SCALE**2 // other.hi, -((-(SCALE**2)) // other.lo))

    def mid(self):
        return (self.lo + self.hi) // 2

    def width(self):
        return self.hi - self.lo

    def contains(self, other):
        return self.lo <= other.lo and self.hi >= other.hi

    def disjoint(self, other):
        return self.lo > other.hi or self.hi < other.lo

    def intersect(self, other):
        return Interval(max(self.lo, other.lo), min(self.hi, other.hi))

    def mag(self):
        return max(abs(self.lo), abs(self.hi))


ZERO, ONE = Interval(0), Interval(SCALE)


def enclose(x):
    a = x * SCALE
    return Interval(a.numerator // a.denominator, -((-a.numerator) // a.denominator))


def exponential(x):
    """For |x/256| <= 1/4, sum through degree 22 and bound the tail by twice term 23."""
    if not isinstance(x, Fraction) or abs(x) > 64:
        raise ValueError("exponential bound requires |x| <= 64")
    t = enclose(x / 256)
    p = v = ONE
    for j in range(1, 24):
        v = v * t
        v = Interval(v.lo // j, -((-v.hi) // j))
        if j < 23:
            p = p + v
    p = p + Interval(-2 * v.mag(), 2 * v.mag())
    for _ in range(8):
        p = p * p
    if p.lo <= 0:
        raise ArithmeticError("precision insufficient for exponential")
    return p


def fraction(s, t, d):
    """Exact rational endpoint evaluations of s^d / (s^d + t^d)."""
    if min(s.lo, t.lo) <= 0:
        raise ValueError("nonpositive Hill input")
    if not isinstance(d, int):
        return d.fraction(s, t)
    a, b = s.lo**d, s.hi**d
    return Interval(a * SCALE // (a + t.hi**d), -((-b * SCALE) // (b + t.lo**d)))


class EMT:
    def __init__(self, center, radius, d=15):
        if (
            type(d) is not int
            or d <= 0
            or not isinstance(radius, Fraction)
            or radius < 0
        ):
            raise ValueError(
                "expected a positive integer exponent and a nonnegative rational radius"
            )
        self.d = d
        self.exponent = Interval(d * SCALE)
        r = exponential(radius)
        factor = Interval((ONE / r).lo, r.hi)
        u = [x * factor for x in center]
        if len(u) != 32 or min(x.lo for x in u) <= 0:
            raise ValueError("invalid coefficient enclosure")
        self.base, self.gain, self.threshold = u[:6], u[6:19], u[19:]

    def edge_exponent(self, edge):
        """Return the response exponent and its enclosure for differentiation."""
        return self.d, self.exponent

    def evaluate(self, s, z, derivative=False):
        """Return production ranges and, if requested, the reduced residual Jacobian."""
        state = [None, None, s, None, z, None]
        partial = [None, None, (ONE, ZERO), None, (ZERO, ONE), None]
        for i in (1, 3, 5, 0, 2, 4):
            p = self.base[i]
            a = b = ZERO
            for e in INCOMING[i]:
                j = SOURCE[e]
                x = state[j]
                t, nu = self.threshold[e], self.gain[e]
                d, d_interval = self.edge_exponent(e)
                h = fraction(x, t, d) if e in ACTIVATE else fraction(t, x, d)
                g = ONE + nu * h
                if derivative:
                    c = d_interval * nu * h * (ONE - h) / x
                    if e not in ACTIVATE:
                        c = -c
                    dx, dy = partial[j]
                    a, b = a * g + p * c * dx, b * g + p * c * dy
                p = p * g
            if i == 2:
                ps, row_s = p, (a - ONE, b)
            elif i == 4:
                pz, row_z = p, (a, b - ONE)
            else:
                state[i], partial[i] = p, (a, b)
        return ps, pz, (row_s, row_z), state

    def bounds(self, i):
        b = self.base[i]
        for e in INCOMING[i]:
            b = b * (ONE + self.gain[e])
        return Interval(self.base[i].lo, b.hi)


def krawczyk(model, s, z):
    """Return the interval Krawczyk image, the contraction test and Jacobian bounds."""
    x, y = Interval(s.mid()), Interval(z.mid())
    ps, pz, _, _ = model.evaluate(x, y)
    _, _, jac, _ = model.evaluate(s, z, True)
    (a, b), (c, d) = jac
    det = a.mid() * d.mid() - b.mid() * c.mid()
    if not det:
        return None
    i, j, k, l = (
        Interval(n * SCALE**2 // det) for n in (d.mid(), -b.mid(), -c.mid(), a.mid())
    )
    if i.lo * l.lo == k.lo * j.lo:
        return None
    m, n = ONE - i * a - j * c, -(i * b + j * d)
    o, p = -(k * a + l * c), ONE - k * b - l * d
    ks = x - i * (ps - x) - j * (pz - y) + m * (s - x) + n * (z - y)
    kz = y - k * (ps - x) - l * (pz - y) + o * (s - x) + p * (z - y)
    u, v = s.width(), z.width()
    contraction = (
        m.mag() * u + n.mag() * v < SCALE * u and o.mag() * u + p.mag() * v < SCALE * v
    )
    return ks, kz, contraction, jac


def classify(model, s, z, jac, label_sinks):
    (a, b), (c, d) = jac
    det = a * d - b * c
    if det.hi < 0 or a.lo > 0 or d.lo > 0:
        return "unstable"
    if not (a.hi < 0 and d.hi < 0 and det.lo > 0):
        return None
    if not label_sinks:
        return "sink"
    *_, state = model.evaluate(s, z)
    signs = ""
    for e in MARKERS:
        v = state[SOURCE[e]] - model.threshold[e]
        if v.lo <= 0 <= v.hi:
            return None
        signs += "+" if v.lo > 0 else "-"
    return {"++--": "E", "--++": "M"}.get(signs, "I")


def inside(s, z, boxes):
    return any(x.contains(s) and y.contains(z) for x, y, _ in boxes)


def enlarge(a):
    # Allow a root to straddle a subdivision boundary.
    r = (a.width() + 1) // 2
    return Interval(max(1, a.lo // 2, a.lo - r), a.hi + r)


def verify(model, *, label_sinks=True):
    """Cover the search domain, returning disjoint root boxes and visit count.

    Every root in an active box lies in its intersection with each range and Krawczyk bound. A successful contraction on an enlarged image covers that image and contains exactly one root per parameter. Overlapping attempts are subdivided further.
    """
    todo = [(model.bounds(2), model.bounds(4))]
    boxes = []
    count = 0
    while todo:
        count += 1
        s, z = todo.pop()
        if count > 20000:
            raise ArithmeticError(f"too many boxes near {s}, {z}")
        if inside(s, z, boxes):
            continue
        ps, pz, _, _ = model.evaluate(s, z)
        if ps.disjoint(s) or pz.disjoint(z):
            continue
        x, y = s.intersect(ps), z.intersect(pz)
        if (x.width() + y.width()) * 2 < s.width() + z.width():
            todo.append((x, y))
            continue
        s, z = x, y
        # Prefer centered enclosures once both sides are small on a relative scale.
        if max(4 * s.width() - s.mid(), 4 * z.width() - z.mid()) < 0:
            result = krawczyk(model, s, z)
            if result:
                ks, kz, *_ = result
                if ks.disjoint(s) or kz.disjoint(z):
                    continue
                x, y = s.intersect(ks), z.intersect(kz)
                if (x.width() + y.width()) * 2 < s.width() + z.width():
                    todo.append((x, y))
                    continue
                if inside(x, y, boxes):
                    continue
                # Expand the full Newton image to cover roots on either side of a cut.
                if ks.lo > 0 and kz.lo > 0:
                    u, v = enlarge(ks), enlarge(kz)
                    proof = krawczyk(model, u, v)
                    if proof:
                        a, b, contracts, J = proof
                        disjoint = all(
                            u.disjoint(i) or v.disjoint(j) for i, j, _ in boxes
                        )
                        if (
                            contracts
                            and disjoint
                            and u.contains(ks)
                            and v.contains(kz)
                            and u.contains(a)
                            and v.contains(b)
                        ):
                            label = classify(model, a, b, J, label_sinks)
                            if label:
                                boxes.append((u, v, label))
                                continue
                s, z = x, y
        if max(s.width(), z.width()) <= 1:
            raise ArithmeticError(f"unresolved near {s}, {z}")
        if (
            s.width() * z.mid() >= z.width() * s.mid() and s.width() > 1
        ) or z.width() <= 1:
            todo.extend(((Interval(s.lo, s.mid()), z), (Interval(s.mid(), s.hi), z)))
        else:
            todo.extend(((s, Interval(z.lo, z.mid())), (s, Interval(z.mid(), z.hi))))
    return boxes, count


def sinks(model, boxes):
    """Refine the enclosures and bound all six coordinates of each sink."""
    for s, z, label in boxes:
        if label == "unstable":
            continue
        for _ in range(6):
            result = krawczyk(model, s, z)
            if result is None:
                break
            ks, kz, *_ = result
            ps, pz, *_ = model.evaluate(s, z)
            s, z = s.intersect(ks).intersect(ps), z.intersect(kz).intersect(pz)
        *_, state = model.evaluate(s, z)
        yield state, label


def generators(paired=False):
    """Tabulated decimal levels and T values, plus optional exact alternatives."""
    low = [32, 31, 32, 32, 28, 170, 13, 400, 13, 75, 18, 22, 22]
    high = [320, 290, 320, 310, 47, 790, 57, 790, 42, 750, 32, 100, 110]

    for point, eim in zip(
        ("grounded", "contrast-1", "contrast-2"), ("1/4/2", "0/4/2", "1/3/2")
    ):
        T = [32, 630, 35, 42, 21, 52, 310, 13, 320, 500, 13, 16, 75]
        if point == "contrast-1":
            T[10] = 8
        if point == "contrast-2":
            T[3] = 23
        levels = [Fraction(t, 100) for t in low]
        gaps = [Fraction(b - a, 100) for a, b in zip(low, high)]
        thresholds = [Fraction(t, 100) for t in T]
        if paired:
            k, t = (
                (10, Fraction("0.104"))
                if point == "contrast-1"
                else (11, Fraction("0.1299"))
            )
            x = Fraction("0.47") * Fraction("1.70") * Fraction("0.13")
            scale = (1 + (x / t) ** 15) / (1 + (x / thresholds[k]) ** 15)
            if k == 10:
                levels[k] += gaps[k] * (1 - scale)
            gaps[k] *= scale
            thresholds[k] = t
        A = []
        for edges in INCOMING:
            a = Fraction(1)
            for e in edges:
                a *= levels[e]
            A.append(a)
        gains = [g / a for g, a in zip(gaps, levels)]
        yield point, eim, [enclose(t) for t in A + gains + thresholds]


def from_q(q):
    if len(q) != 39 or not all(isinstance(v, Fraction) for v in q):
        raise ValueError("expected log L, log Delta and log T")
    a = [sum(q[e] for e in edges) for edges in INCOMING]
    gains = [q[e + 13] - q[e] for e in range(13)]
    return [exponential(x) for x in a + gains + q[26:]]
