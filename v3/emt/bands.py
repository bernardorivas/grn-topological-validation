"""Bounds for variable Hill exponents and Gaussian decision errors."""

from fractions import Fraction as F
from functools import lru_cache
from math import factorial

from . import verify as iv
from .robust import check
from .verify import SCALE, Interval


def root(n, k):
    """Floor of an integer kth root, with final integer inequalities checked."""
    if not n:
        return 0
    if k == 1:
        return n
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            break
        x = y
    check(x**k <= n < (x + 1) ** k)
    return x


@lru_cache(32768)
def scaled_power(a, b, d):
    p, q = d.numerator, d.denominator
    check(a >= 0 and b > 0 and p > 0)
    return root((SCALE**q * a**p) // b**p, q)


class Band:
    """Every edge exponent varies independently between the two endpoints."""

    def __init__(self, lo, hi):
        self.lo, self.hi = F(lo), F(hi)
        check(0 < self.lo <= self.hi)

    def fraction(self, s, t):
        a = scaled_power(s.lo, t.hi, self.hi if s.lo < t.hi else self.lo)
        b = 1 + scaled_power(s.hi, t.lo, self.lo if s.hi < t.lo else self.hi)
        return Interval((SCALE * a) // (a + SCALE), -((-SCALE * b) // (b + SCALE)))

    def inverse(self, h, upper):
        small = 2 * h < SCALE
        d = self.hi if small == upper else self.lo
        return scaled_power(h, SCALE - h, 1 / d)


def system(center, radius, lo, hi):
    m = iv.EMT(center, F(radius))
    m.d = Band(lo, hi)
    m.exponent = Interval(iv.enclose(m.d.lo).lo, iv.enclose(m.d.hi).hi)
    return m


def tail(high, low, n, m, threshold, bound):
    """A lower bound on the z-score and an upper bound on its Gaussian tail."""
    t = (F(high) - F(low)) / (F(high) + F(low))
    check(0 < t < 1)
    ell = 2 * sum(t ** (2 * j + 1) / (2 * j + 1) for j in range(5))
    variance = F(".01") * (F(1, n) + F(1, m))
    x = F(threshold)
    check(ell**2 > x**2 * variance)
    # The odd Taylor partial sum for exp(-s) is a global lower bound when s>=0.
    integral = sum(
        (-1) ** j * x ** (2 * j + 1) / (2**j * factorial(j) * (2 * j + 1))
        for j in range(22)
    )
    c = F(".39886")
    check(integral > 0 and c**2 * 44 < 7)
    p = F(1, 2) - c * integral
    check(p < F(bound))
    print("Gaussian error upper bound", float(p))
    return p


class Mixed(iv.EMT):
    """Only the repression of Ovol2 by Zeb1 is less steep."""

    def edge_exponent(self, edge):
        return (6, Interval(6 * SCALE)) if edge == 7 else super().edge_exponent(edge)


def extended(center, family):
    if family == "moderate":
        return system(center, ".003", 6, "6.25")
    model = system(center, ".003", 14, 15)
    if family == "mixed":
        band = Band(6, "6.25")
        default = model.edge_exponent

        def choose(edge):
            if edge == 7:
                return band, Interval(6 * SCALE, 625 * SCALE // 100)
            return default(edge)

        model.edge_exponent = choose
    return model
