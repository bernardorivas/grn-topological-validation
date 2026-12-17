"""Continuation checks for equilibria throughout EMT parameter boxes."""

from collections import Counter
from itertools import combinations, product

from . import verify as iv
from .verify import ACTIVATE, INCOMING, ONE, SCALE, SOURCE, ZERO, Interval


def check(test):
    if not test:
        raise ArithmeticError("inequality failed")


def inverse_hill(a, d, upper=False):
    """Integer floor of SCALE*(a/(SCALE-a))^(1/d) for 0 <= a < SCALE."""
    check(0 <= a < SCALE)
    if not isinstance(d, int):
        return d.inverse(a, upper)
    y = a * SCALE**d
    lo, hi = 0, 100 * SCALE
    while hi**d * (SCALE - a) <= y:
        hi *= 2
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if mid**d * (SCALE - a) <= y:
            lo = mid
        else:
            hi = mid
    check(lo**d * (SCALE - a) <= y < hi**d * (SCALE - a))
    return lo


def propagate(model, s, z):
    """Narrow only by identities that hold at every equilibrium."""
    ps, pz, _, w = model.evaluate(s, z)
    if s.disjoint(ps) or z.disjoint(pz):
        return None
    w[2], w[4] = s.intersect(ps), z.intersect(pz)
    h = [Interval(0, SCALE)] * 13
    for _ in range(3):
        for i in (2, 4, 0, 5, 1, 3):
            p = model.base[i]
            for e in INCOMING[i]:
                x, t = w[SOURCE[e]], model.threshold[e]
                direct = (
                    iv.fraction(x, t, model.edge_exponent(e)[0])
                    if e in ACTIVATE
                    else iv.fraction(t, x, model.edge_exponent(e)[0])
                )
                if h[e].disjoint(direct):
                    return None
                h[e] = h[e].intersect(direct)
                p = p * (ONE + model.gain[e] * h[e])
            if p.disjoint(w[i]):
                return None
            w[i] = w[i].intersect(p)
            for e in INCOMING[i]:
                den = model.base[i]
                for k in INCOMING[i]:
                    if k != e:
                        den = den * (ONE + model.gain[k] * h[k])
                bound = (w[i] / den - ONE) / model.gain[e]
                if h[e].disjoint(bound):
                    return None
                if bound.contains(h[e]):
                    continue
                h[e] = h[e].intersect(bound)
                # Invert the increasing fraction for the input bound.
                y = h[e] if e in ACTIVATE else ONE - h[e]
                j, t = SOURCE[e], model.threshold[e]
                lower = t.lo * inverse_hill(y.lo, model.edge_exponent(e)[0]) // SCALE
                upper = (
                    t.hi
                    * (inverse_hill(y.hi, model.edge_exponent(e)[0], upper=True) + 1)
                    // SCALE
                    + 1
                    if y.hi < SCALE
                    else w[j].hi
                )
                if lower > w[j].hi or upper < w[j].lo:
                    return None
                w[j] = w[j].intersect(Interval(lower, upper))
    return w, h


def derivative(model, h):
    """Jacobian of the reduced log residual at a zero."""
    gradients = [None, None, (ONE, ZERO), None, (ZERO, ONE), None]
    for i in (1, 3, 5, 0, 2, 4):
        a = b = ZERO
        for e in INCOMING[i]:
            x, y = gradients[SOURCE[e]]
            g, r = model.gain[e], h[e]

            _, degree = model.edge_exponent(e)

            def magnitude(t, g=g, degree=degree):
                return degree * g * t * (ONE - t) / (ONE + g * t)

            # The magnitude is unimodal in the Hill fraction at every gain.
            lower = min(magnitude(Interval(t)).lo for t in (r.lo, r.hi))
            c = Interval(lower, min(degree.hi, magnitude(r).hi))
            if e not in ACTIVATE:
                c = -c
            a, b = a + c * x, b + c * y
        if i == 2:
            row_s = a - ONE, b
        elif i == 4:
            row_z = a, b - ONE
        else:
            gradients[i] = a, b
    return row_s, row_z


def regularity(model, limit=20000):
    """Exclude singular equilibria and marker ties at sinks throughout a box."""
    todo = [(model.bounds(2), model.bounds(4))]
    visits = 0
    while todo:
        visits += 1
        check(visits < limit)
        s, z = todo.pop()
        ps, pz, _, _ = model.evaluate(s, z)
        if ps.disjoint(s) or pz.disjoint(z):
            continue
        x, y = s.intersect(ps), z.intersect(pz)
        if 2 * (x.width() + y.width()) < s.width() + z.width():
            todo.append((x, y))
            continue
        result = propagate(model, x, y)
        if result is None:
            continue
        w, h = result
        s, z = w[2], w[4]
        (a, b), (c, d) = derivative(model, h)
        det = a * d - b * c
        if det.hi < 0 or (det.lo > 0 and (a.lo > 0 or d.lo > 0)):
            continue
        if (
            det.lo > 0
            and a.hi < 0
            and d.hi < 0
            and all(w[SOURCE[e]].disjoint(model.threshold[e]) for e in iv.MARKERS)
        ):
            continue
        check(max(s.width(), z.width()) > 1)
        if (
            s.width() * z.mid() >= z.width() * s.mid()
            and s.width() > 1
            or z.width() <= 1
        ):
            todo.extend(((Interval(s.lo, s.mid()), z), (Interval(s.mid(), s.hi), z)))
        else:
            todo.extend(((s, Interval(z.lo, z.mid())), (s, Interval(z.mid(), z.hi))))
    return visits


def walls(model):
    """Orient every threshold ordering and threshold versus production comparison."""

    def sign(a, b):
        check(a.disjoint(b))
        return 1 if a.lo > b.hi else -1

    signs = []
    for i, edges in enumerate(INCOMING):
        out_edges = [j for j, src in enumerate(SOURCE) if src == i]
        signs.extend(
            sign(model.threshold[j], model.threshold[k])
            for j, k in combinations(out_edges, 2)
        )
        for active_set in product((False, True), repeat=len(edges)):
            p = model.base[i]
            for e, active_e in zip(edges, active_set):
                if active_e:
                    p = p * (ONE + model.gain[e])
            signs.extend(sign(p, model.threshold[j]) for j in out_edges)
    check(len(signs) == 87)
    return signs


def counts(model):
    boxes, _ = iv.verify(model)
    labels = Counter(k for _, _, k in boxes)
    return len(boxes), tuple(labels[k] for k in "EIM")
