"""Interval enclosures for EMT production and observation windows."""

from fractions import Fraction as F

from . import verify as iv
from .verify import ACTIVATE, INCOMING, ONE, SCALE, SOURCE, Interval

NSTEP = 16  # Steps per hour.
BASE = "1 1 .25 .2 .75 .2"


def vector(text):
    return tuple(F(value) for value in text.split())


def hull(*xs):
    return Interval(min(x.lo for x in xs), max(x.hi for x in xs))


def production(model, state):
    """Enclose the production rates and the normalized Zeb1 production."""
    result = []
    normalized = ONE
    for i, edges in enumerate(INCOMING):
        p = model.base[i]
        for e in edges:
            g = model.gain[e]
            x, t = state[SOURCE[e]], model.threshold[e]
            if e not in ACTIVATE:
                x, t = t, x
            h = iv.fraction(x, t, model.edge_exponent(e)[0])
            p = p * (ONE + g * h)
            if i == 4:
                # (1 + g*h)/(1+g) is decreasing in g.
                g_hi, g_lo = Interval(g.hi), Interval(g.lo)
                y = Interval(
                    ((ONE + g_hi * h) / (ONE + g_hi)).lo,
                    ((ONE + g_lo * h) / (ONE + g_lo)).hi,
                )
                normalized = normalized * y
        result.append(p)
    return [*result, normalized]


def decays(steps=NSTEP, lower=F(".9"), upper=F("1.1")):
    """Enclose the decay over one step in each coordinate."""
    # log 2 = 2 atanh(1/3). Bound the omitted terms by a geometric series.
    lo = 2 * sum(F(1, 3) ** (2 * k + 1) / (2 * k + 1) for k in range(40))
    hi = lo + 2 * F(1, 3) ** 81 * F(9, 8)
    rates = [(F(".9"), F(".9"))]
    rates.extend((lo / h, hi / h) for h in (F(24), F(25, 60), F(8), F("2.5"), F(24)))
    return [
        hull(
            iv.exponential(-b * upper / steps), iv.exponential(-a * lower / steps)
        )
        for a, b in [*rates, rates[4]]
    ]


def step(initial, ranges, factors):
    """Enclose each component at the step endpoint by variation of constants."""
    result = []
    for x, p, decay in zip(initial, ranges, factors):
        # Evaluate at both extreme decay factors before taking their hull.
        ends = [Interval(a) for a in (decay.lo, decay.hi)]
        result.append(hull(*(a * x + (ONE - a) * p for a in ends)))
    return result


def observe(model, high, base=BASE, start=12, stop=14):
    """Enclose normalized Zeb1 throughout the entire observation window."""
    w = model.base[4]
    for e in INCOMING[4]:
        w = w * (ONE + model.gain[e])

    def tighten(x):
        x[4] = x[4].intersect(x[6] * w)
        x[6] = x[6].intersect(x[4] / w)
        return x

    x0 = list(vector(base))
    if high:
        x0[5] = F(2)
    tolerance = hull(iv.enclose(F(".9") ** 2), iv.enclose(F("1.1") ** 2))
    cur = [iv.enclose(x) * tolerance for x in x0]
    cur.append(cur[4] / w)
    global_range = [model.bounds(i) for i in range(6)] + [Interval(0, SCALE)]
    factors = decays()
    window = []
    for k in range(stop * NSTEP):
        bounds = global_range
        for j in range(5):
            nxt = step(cur, bounds, factors)
            tube = tighten([hull(a, b) for a, b in zip(cur, nxt)])
            if j < 4:
                bounds = production(model, tube)
        if k >= start * NSTEP:
            window.append(tube[6])
        cur = tighten(nxt)
    return hull(*window)


def trace(model, base, start, stop, steps, ovol_rate=1):
    """Bounds at nominal physical starts with an optional Ovol2 decay multiplier."""
    cur = [iv.enclose(x) for x in vector(base)]
    global_range = [model.bounds(i) for i in range(6)]
    factors = decays(steps, F(1), F(1))[:6]
    if ovol_rate != 1:
        cur[3] = cur[3] * iv.enclose(ovol_rate)
        factors[3] = decays(steps, ovol_rate, ovol_rate)[3]
    for k in range(stop * steps):
        bounds = global_range
        for j in range(4):
            nxt = step(cur, bounds, factors)
            tube = [hull(a, b) for a, b in zip(cur, nxt)]
            if j < 3:
                bounds = production(model, tube)[:6]
        if k >= start * steps:
            yield tube
        cur = nxt
