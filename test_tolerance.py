"""Exact rational reference and challenging IEEE-754 tolerance cases."""

import unittest
from fractions import Fraction

import numpy as np

from array_audit_tolerance import certified_float_close


def oracle(a, b, atol, rtol):
    ar, rr = Fraction(float(atol)), Fraction(float(rtol))
    return np.array(
        [
            abs(Fraction(float(y)) - Fraction(float(x)))
            <= ar + rr * abs(Fraction(float(x)))
            for x, y in zip(a, b, strict=True)
        ]
    )


class CertifiedTolerance(unittest.TestCase):
    def assertOracle(self, a, b, tol):
        atol, rtol = tol
        np.testing.assert_array_equal(
            certified_float_close(a, b, atol, rtol), oracle(a, b, atol, rtol)
        )

    def test_exact_boundary_and_nextafter(self):
        tiny = np.nextafter(0.0, 1.0)
        high = np.finfo(np.float64).max
        a = np.array([1.0, 1.0, 1.0, 0.0, 0.0, -high, high, tiny, -tiny, 1.0e-300])
        b = np.array(
            [
                1.5,
                np.nextafter(1.5, -np.inf),
                np.nextafter(1.5, np.inf),
                tiny,
                -tiny,
                high,
                -high,
                -tiny,
                tiny,
                1.0e300,
            ]
        )
        for tol in [
            (0.0, 0.0),
            (0.5, 0.0),
            (0.0, 0.5),
            (tiny, 0.0),
            (0.0, tiny),
            (0.0, 2.0),
            (high, high),
            (1e-300, 1e300),
        ]:
            self.assertOracle(a, b, tol)

    def test_random_float_bit_patterns(self):
        rng = np.random.default_rng(907)
        x = rng.integers(0, np.iinfo(np.uint64).max, size=4096, dtype=np.uint64).view(
            np.float64
        )
        y = rng.integers(0, np.iinfo(np.uint64).max, size=4096, dtype=np.uint64).view(
            np.float64
        )
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        for tol in [
            (0.0, 0.0),
            (1e-8, 1e-6),
            (0.0, 1.0),
            (0.0, 2.0),
            (1e-320, 1e-300),
            (1e300, 1e300),
            (0.0, np.nextafter(0.0, 1.0)),
        ]:
            self.assertOracle(x, y, tol)

    def test_adversarial_rounded_thresholds(self):
        rng = np.random.default_rng(41)
        exponents = rng.integers(-900, 900, size=1024)
        a = np.ldexp(rng.uniform(0.5, 1.0, size=1024), exponents)
        for atol, rtol in ((0.0, 0.2), (1e-12, 0.1), (1e-200, 1e100)):
            with np.errstate(over="ignore", under="ignore"):
                nominal = a + (atol + rtol * a)
                for b in (
                    nominal,
                    np.nextafter(nominal, -np.inf),
                    np.nextafter(nominal, np.inf),
                ):
                    v = np.isfinite(b)
                    self.assertOracle(a[v], b[v], (atol, rtol))

    def test_float32_and_float16(self):
        rng = np.random.default_rng(99)
        for dt in (np.float16, np.float32):
            a = rng.uniform(-50, 50, size=500).astype(dt)
            b = np.nextafter(a, np.full_like(a, np.inf), dtype=dt)
            for tol in ((0.0, 0.0), (1e-5, 0.0), (0.0, 0.001)):
                self.assertOracle(a, b, tol)


if __name__ == "__main__":
    unittest.main()
