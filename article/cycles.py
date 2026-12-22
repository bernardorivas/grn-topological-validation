"""Check the fixed-exponent hypotheses for the toggle and repressilator flows."""

import json
from collections import Counter, defaultdict
from fractions import Fraction

from v3.matched import rows, METHODS, NOISE, PARAMS, S, cy, hill_counts, logbox


def maximum_gain_product_power(p):
    """Upper bound for the fifth power of the product of the three maximum slopes."""
    # At the maximum, (input / threshold)^5 = 2/3, so no radical is needed.
    bound = Fraction(1)
    for gain, threshold in zip(p[3:6], p[6:9], strict=True):
        assert gain.lo > 0 and threshold.lo > 0
        bound *= (Fraction(9, 5) * Fraction(gain.hi, threshold.lo))**5 * Fraction(2, 3)**4
    return bound


def toggle_boxes(p):
    """Check the sign test along the y nullcline with the two proposed upper points."""
    lx, ly, gx, gy, ty, tx = p
    ux, uy = lx + gx, ly + gy
    assert lx.hi < tx.lo < ux.lo and tx.hi < ux.lo
    assert ly.hi < ty.lo < uy.lo and ty.hi < uy.lo

    def composition(x):
        y = ly + gy * cy.hill(tx, x, 6)
        return y, lx + gx * cy.hill(ty, y, 6)

    r = (lx + tx) / cy.point(2*S)
    y, x = composition(r)
    assert lx.hi < r.lo <= r.hi < tx.lo
    assert y.lo > ty.hi and x.hi < r.lo
    for weight in [1, 3]:
        s = (tx + ux * weight) / cy.point((1+weight)*S)
        y, x = composition(s)
        assert tx.hi < s.lo <= s.hi < ux.lo
        if y.hi < ty.lo and x.lo > s.hi:
            return weight
    raise AssertionError("No upper test point verified")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the interval checks are enabled.")
    expected = {(c, m, s, i) for c in ("toggle", "repressilator")
                for m in METHODS for s in NOISE for i in range(20)}
    counts = defaultdict(Counter)
    products = defaultdict(list)
    bounds = []
    witnesses = Counter()
    for row in rows():
        key, method = row["key"], row["front"]
        if key not in ("toggle", "repressilator"):
            continue
        expected.remove((key, method, row["epsilon"], int(row["seed"])))
        logs = json.loads(row["q"], parse_float=str, parse_int=str)
        p = list(map(logbox, logs))
        if key == "toggle":
            assert row["estimate_region"] == "4"
            roots = hill_counts(key, p)
            counts[method][roots] += 1
            if roots == (3, 2):
                witnesses[toggle_boxes(p)] += 1
        else:
            [k] = cy.cycle_roots(p, 5)
            products[method].append(k)
            if method == "pinn":
                bounds.append(maximum_gain_product_power(p))
    assert not expected
    assert counts[METHODS[0]] == counts[METHODS[1]] == {(3, 2): 80}
    assert counts["pinn"] == {(3, 2): 77, (1, 1): 3}
    assert witnesses == {1: 231, 3: 6}
    print("Toggle fits with both sinks in the predicted boxes, by test weight", witnesses)
    for method in METHODS:
        lo = min(k.lo for k in products[method])
        hi = max(k.hi for k in products[method])
        print(method, "toggle (roots, sinks)", counts[method], "repressilator K", lo/S, hi/S)
        if method == "pinn":
            assert hi < 8*S
        else:
            assert lo > (1597 if method == METHODS[0] else 1655)*S//100
    toggle = cy.exact(list(map(str, PARAMS["toggle"])))
    assert hill_counts("toggle", toggle) == (3, 2)
    assert toggle_boxes(toggle) == 1
    [k] = cy.cycle_roots(cy.exact(list(map(str, PARAMS["repressilator"]))), 5)
    assert k.lo > 8*S
    assert len(bounds) == 80 and max(bounds) < Fraction("5.831")**5 < 8**5
    print("Repressilator generator K", k.lo/S, k.hi/S)
    print("All 80 PINN slope products are below 5.831.")


if __name__ == "__main__":
    main()
