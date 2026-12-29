import contextlib
import io
import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_audit import compare, main
from array_audit_balance import balance_metrics
from array_audit_contracts import compare_balance, compare_subspace
from array_audit_subspace import subspace_metrics


def decode(v):
    return Fraction(int(v["mantissa"])) * Fraction(2) ** v["exponent2"]


def oracle(a):
    return sum(
        (
            Fraction(float(x)) if a.dtype.kind == "f" else Fraction(int(x))
            for x in a.flat
        ),
        Fraction(0),
    )


class Guarded:
    def __init__(self, a, limit):
        self.a, self.shape, self.dtype, self.limit = a, a.shape, a.dtype, limit
        self.reads = 0

    def __array__(self, *args, **kwargs):
        raise AssertionError("whole array materialized")

    def __getitem__(self, key):
        x = self.a[key]
        if x.size > self.limit:
            raise AssertionError("unbounded read")
        self.reads += 1
        return x


class BalanceTests(unittest.TestCase):
    def assert_oracle(self, a, b, atol=0.0, rtol=0.0):
        sa, sb = oracle(a), oracle(b)
        drift, budget = sb - sa, Fraction(atol) + Fraction(rtol) * abs(sa)
        previous = None
        for k in (1, 7, 64, 4096):
            r = balance_metrics(
                Guarded(a, k), Guarded(b, k), chunk_elements=k, atol=atol, rtol=rtol
            )
            self.assertEqual(decode(r["reference_sum"]), sa)
            self.assertEqual(decode(r["candidate_sum"]), sb)
            self.assertEqual(decode(r["drift"]), drift)
            self.assertEqual(decode(r["budget"]), budget)
            self.assertEqual(r["passed"], abs(drift) <= budget)
            self.assertEqual(
                r, balance_metrics(a, b, chunk_elements=k, atol=atol, rtol=rtol)
            )
            if previous is not None:
                self.assertEqual(r, previous)
            previous = r
            json.dumps(r, allow_nan=False)
        return previous

    def test_cancellation(self):
        a = np.array([1e16, 1.0, -1e16])
        b = np.array([1e16, 0.0, -1e16])
        self.assertEqual(np.sum(a), np.sum(b))
        self.assertFalse(self.assert_oracle(a, b)["passed"])
        self.assertTrue(self.assert_oracle(a, b, atol=1.0)["passed"])
        self.assertFalse(
            self.assert_oracle(a, b, atol=np.nextafter(1.0, 0.0))["passed"]
        )

    def test_overflow_subnormal(self):
        m = np.finfo("f8").max
        s = np.nextafter(0.0, 1.0)
        self.assertFalse(
            self.assert_oracle(
                np.array([m, m, -m, -m, s]), np.array([m, m, -m, -m, 0.0])
            )["passed"]
        )
        self.assert_oracle(np.array([m, m]), np.array([m, m]))

    def test_random_float_bits(self):
        rng = np.random.default_rng(128)
        a, b = [rng.integers(0, np.iinfo("u8").max, 129, dtype="u8") for _ in range(2)]
        for z in (a, b):
            idx = ((z >> 52) & 2047) == 2047
            z[idx] ^= np.uint64(1 << 52)
        a, b = a.view("f8").reshape(3, 43), b.view("f8").reshape(3, 43)
        self.assert_oracle(a, b, atol=0.01, rtol=1e-5)
        self.assert_oracle(a[:, ::-1], b[:, ::-1], atol=0.01, rtol=1e-5)

    def test_mixed_endian_integer(self):
        a = np.array([-(1 << 63), (1 << 63) - 1, 7], dtype=">i8")
        b = np.array([(1 << 64) - 1, 0, 9], dtype="<u8")
        self.assert_oracle(a, b)
        self.assert_oracle(a, np.array([1.0, 2.0, 3.0], dtype=">f8"), rtol=2.0)
        self.assert_oracle(
            np.array([1, 0, 1], dtype=bool), np.array([2, 0, 0], dtype="f2")
        )

    def test_layout_scalar_empty(self):
        a = np.arange(21, dtype="f4").reshape(3, 7).T
        self.assert_oracle(a, np.asfortranarray(a))
        self.assert_oracle(np.array(7), np.array(7.0, dtype="f2"))
        self.assert_oracle(np.empty((0, 5)), np.empty((0, 5), dtype="u2"))

    def test_nonfinite(self):
        a = np.array([1.0, np.nan, np.inf, -np.inf])
        b = np.ones(4)
        r = balance_metrics(a, b, chunk_elements=1)
        self.assertFalse(r["passed"])
        self.assertEqual(r["reason"], "nonfinite_input")
        self.assertEqual(r["nonfinite_reference"], 3)
        self.assertIsNone(r["reference_sum"])
        self.assertEqual(decode(r["candidate_sum"]), 4)
        self.assertFalse(balance_metrics(a, b[:-1])["passed"])
        for kw in (
            {"atol": float("nan")},
            {"rtol": -1},
            {"chunk_elements": 0},
            {"chunk_elements": True},
        ):
            with self.assertRaises(ValueError):
                balance_metrics(a, b, **kw)

    def test_coherent_drift(self):
        a = np.ones(10000)
        b = a + 2**-30
        self.assertTrue(np.allclose(a, b, rtol=0, atol=1e-8))
        self.assertFalse(balance_metrics(a, b, atol=1e-7)["passed"])

    def test_largest_bin(self):
        x = np.nextafter(2.0, 1.0)
        a = np.full(2**20, x)
        r = balance_metrics(a, np.zeros_like(a), chunk_elements=2**20)
        self.assertEqual(decode(r["reference_sum"]), Fraction(x) * 2**20)


class SubspaceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261229)
        self.q, _ = np.linalg.qr(self.rng.normal(size=(123, 8)))
        self.a = self.q[:, :4]

    def test_invertible_basis_guarded(self):
        b = self.a @ (self.rng.normal(size=(4, 4)) + 3 * np.eye(4))
        self.assertFalse(np.allclose(self.a, b))
        for chunk in (1, 3, 32, 256):
            x, y = Guarded(self.a, 4 * chunk), Guarded(b, 4 * chunk)
            r = subspace_metrics(x, y, chunk_rows=chunk, max_sin=1e-10)
            self.assertTrue(r["passed"])
            self.assertLess(r["max_sin"], 1e-12)
            self.assertEqual(x.reads, math.ceil(len(self.a) / chunk))
            self.assertEqual(x.reads, y.reads)

    def test_known_angles_dense_oracle(self):
        try:
            from scipy.linalg import subspace_angles
        except ImportError:
            self.skipTest("optional scipy absent")

        theta = np.array([0.0, 1e-9, 0.03, 1.2])
        b = self.a * np.cos(theta) + self.q[:, 4:] * np.sin(theta)
        for chunk in (1, 5, 64, 500):
            r = subspace_metrics(self.a, b, chunk_rows=chunk, max_sin=0.9)
            self.assertFalse(r["passed"])
            np.testing.assert_allclose(
                r["principal_sines"],
                np.sin(subspace_angles(self.a, b)),
                atol=1e-13,
                rtol=1e-7,
            )
            np.testing.assert_allclose(
                r["principal_sines"], np.sin(theta[::-1]), atol=1e-13
            )
            np.testing.assert_allclose(
                r["projector_frobenius_distance"],
                np.sqrt(2 * np.sum(np.sin(theta) ** 2)),
                atol=1e-13,
            )

    def test_small_angle(self):
        theta = 1e-10
        a = self.q[:, :1]
        b = a * np.cos(theta) + self.q[:, 1:2] * np.sin(theta)
        r = subspace_metrics(a, b, chunk_rows=7, max_sin=1e-11)
        self.assertFalse(r["passed"])
        self.assertAlmostEqual(r["max_sin"], theta, delta=5e-15)

    def test_complex_gauge(self):
        m = self.rng.normal(size=(109, 6)) + 1j * self.rng.normal(size=(109, 6))
        q, _ = np.linalg.qr(m)
        u, _ = np.linalg.qr(
            self.rng.normal(size=(3, 3)) + 1j * self.rng.normal(size=(3, 3))
        )
        a, b = q[:, :3], q[:, :3] @ u
        for chunk in (1, 19, 500):
            self.assertLess(
                subspace_metrics(a, b, chunk_rows=chunk, max_sin=1e-10)["max_sin"],
                1e-12,
            )
        b[:, 0] = q[:, 3]
        self.assertFalse(subspace_metrics(a, b, chunk_rows=13, max_sin=0.99)["passed"])

    def test_scaling(self):
        a = self.a.copy()
        a[:21] *= 1e-80
        a[49:] *= 8
        b = a * 1e-300
        a *= 1e300
        self.assertTrue(subspace_metrics(a, b, chunk_rows=11, max_sin=1e-10)["passed"])
        basis = np.eye(3)[:, :1]
        self.assertTrue(
            subspace_metrics(basis * np.nextafter(0.0, 1.0), basis, chunk_rows=1)[
                "passed"
            ]
        )

    def test_rank_invalid(self):
        duplicate = self.a.copy()
        duplicate[:, 1] = duplicate[:, 0]
        for b in (duplicate, np.zeros_like(duplicate)):
            r = subspace_metrics(self.a, b, chunk_rows=9)
            self.assertEqual(r["reason"], "rank_deficient_or_ill_conditioned")
            self.assertFalse(r["passed"])
        weak = np.eye(4)
        weak[:, -1] *= 1e-13
        self.assertFalse(subspace_metrics(np.eye(4), weak, rank_rtol=1e-12)["passed"])
        self.assertTrue(subspace_metrics(np.eye(4), weak, rank_rtol=1e-15)["passed"])
        self.assertTrue(
            subspace_metrics(np.eye(3), np.eye(3)[::-1], chunk_rows=1)["passed"]
        )
        bad = self.a.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            subspace_metrics(self.a, bad)

    def test_mixed_precision(self):
        b = self.a.astype("float32")
        self.assertTrue(subspace_metrics(self.a, b, max_sin=1e-6)["passed"])


class InterfaceTests(unittest.TestCase):
    def test_storage_and_cli(self):
        try:
            import h5py
            import zarr
        except ImportError:
            self.skipTest("optional formats missing")
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(d)
            a = np.array([[1 + 1j, 0], [0, 2j], [1, 1]], dtype="complex128")
            b = a @ np.array([[2, 1j], [-1j, 3]])
            np.save(root / "a.npy", a)
            with h5py.File(root / "b.h5", "w") as f:
                f["modes"] = b
            r = compare_subspace(
                root / "a.npy",
                root / "b.h5",
                candidate_dataset="modes",
                chunk_rows=1,
                max_sin=1e-12,
            )
            self.assertTrue(r["passed"])
            self.assertEqual(len(r["reference"]["sha256"]), 64)
            self.assertEqual(
                main(
                    [
                        "subspace",
                        str(root / "a.npy"),
                        str(root / "b.h5"),
                        "--candidate-dataset",
                        "modes",
                        "--max-sin",
                        "1e-12",
                    ]
                ),
                0,
            )
            with self.assertRaises(ValueError):
                compare(root / "a.npy", root / "a.npy")
            np.save(root / "a.npy", np.array([1e16, 0.0, -1e16]))
            group = zarr.open_group(str(root / "mass.zarr"), mode="w")
            group.create_array("m", data=np.array([1e16, 1.0, -1e16]))
            r = compare_balance(
                root / "a.npy",
                root / "mass.zarr",
                candidate_dataset="m",
                chunk_elements=1,
            )
            self.assertFalse(r["passed"])
            self.assertEqual(decode(r["drift"]), 1)
            self.assertEqual(
                main(
                    [
                        "balance",
                        str(root / "a.npy"),
                        str(root / "mass.zarr"),
                        "--candidate-dataset",
                        "m",
                    ]
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
