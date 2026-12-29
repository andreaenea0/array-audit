"""Certified binary64 absolute/relative tolerance decisions.

All supported finite float values and CLI tolerances are exact binary64
numbers. Outward-rounded interval arithmetic proves the ordinary comparisons.
Only ambiguous boundary cases use integer-rational arithmetic, so decisions
do not depend on the platform's longdouble format or incidental rounding.
"""

from fractions import Fraction

import numpy as np


def certified_float_close(x, y, atol, rtol):
    """Return exact |y-x| <= atol + rtol*|x| for finite floating pairs.

    The interval fast path assumes ordinary IEEE-754 binary64 NumPy
    operations. Separate multiplication and addition deliberately avoid FMA.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    result = x == y
    if atol == 0 and rtol == 0:
        return result
    idx = np.flatnonzero(~result)
    if not idx.size:
        return result
    a, b = x[idx], y[idx]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        d = np.abs(b - a)
        dlo = np.maximum(0.0, np.nextafter(d, -np.inf))
        dhi = np.nextafter(d, np.inf)
        if rtol == 0:
            tlo = thi = atol
        else:
            p = rtol * np.abs(a)
            plow = np.maximum(0.0, np.nextafter(p, -np.inf))
            phigh = np.nextafter(p, np.inf)
            exactly_zero = a == 0
            plow[exactly_zero] = 0.0
            phigh[exactly_zero] = 0.0
            if atol == 0:
                tlo, thi = plow, phigh
            else:
                tlo = np.maximum(0.0, np.nextafter(atol + plow, -np.inf))
                thi = np.nextafter(atol + phigh, np.inf)
                # With x=0 the relative term vanishes exactly.
                tlo[exactly_zero] = atol
                thi[exactly_zero] = atol
        yes = dhi <= tlo
        no = dlo > thi

    # For exact equalities, overflow boundaries, subnormal products or a
    # difference narrower than the intervals, decide with exact rationals.
    unknown = np.flatnonzero(~(yes | no))
    if unknown.size:
        af, rf = Fraction(atol), Fraction(rtol)
        for i in unknown:
            ref, cand = Fraction(float(a[i])), Fraction(float(b[i]))
            yes[i] = abs(cand - ref) <= af + rf * abs(ref)
    result[idx] = yes
    return result
