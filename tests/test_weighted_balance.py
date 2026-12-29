"""Independent exact arithmetic oracles for the streaming integral."""

import hashlib
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from array_audit import compare_balance
from array_audit.balance import balance_metrics
from tests.test_contracts import Guarded, decode


def exact(value):
    return Fraction(float(value)) if value.dtype.kind == "f" else Fraction(int(value))


def dot(x, weights):
    return sum(
        (exact(u) * exact(v) for u, v in zip(x.flat, weights.flat, strict=True)),
        Fraction(0),
    )


class ProductTests(unittest.TestCase):
    def check(self, a, b, w):
        sa, sb = dot(a, w), dot(b, w)
        budget = Fraction(1e-8) + Fraction(0.01) * abs(sa)
        expected = None
        for n in (1, 13, 4096):
            sources = [Guarded(z, n) for z in (a, b, w)]
            result = balance_metrics(
                *sources[:2], weights=sources[2], chunk_elements=n, atol=1e-8, rtol=0.01
            )
            self.assertEqual(len({s.reads for s in sources}), 1)
            for name, value in (
                ("reference_sum", sa),
                ("candidate_sum", sb),
                ("drift", sb - sa),
                ("budget", budget),
            ):
                self.assertEqual(decode(result[name]), value)
            self.assertEqual(result["passed"], abs(sb - sa) <= budget)
            json.dumps(result, allow_nan=False)
            if expected is not None:
                self.assertEqual(result, expected)
            expected = result

    def test_rounding_before_summation_loses_the_defect(self):
        eps = 2.0**-52
        a = np.zeros(2)
        b = np.array([1 + eps, -1.0])
        w = np.array([1 - eps, 1.0])
        self.assertEqual((b * w).sum(), 0)
        boundary = eps**2
        fail = balance_metrics(a, b, weights=w, atol=np.nextafter(boundary, 0.0))
        self.assertEqual(fail["drift"], {"mantissa": "-1", "exponent2": -104})
        self.assertFalse(fail["passed"])
        self.assertTrue(balance_metrics(a, b, weights=w, atol=boundary)["passed"])

    def test_products_outside_binary64_range(self):
        maximum, tiny = np.finfo("f8").max, np.nextafter(0.0, 1.0)
        x = np.array([maximum, -maximum, tiny])
        self.check(np.zeros(3), x, abs(x))
        self.check(x, abs(x), abs(x))
        result = balance_metrics(np.zeros(3), x, weights=abs(x), chunk_elements=1)
        self.assertEqual(result["drift"], {"mantissa": "1", "exponent2": -2148})
        self.assertFalse(result["passed"])

    def test_random_bits_layout_and_mixed_inputs(self):
        rng = np.random.default_rng(42)
        for dt in (">i8", "<u8", ">f2", "<f4", ">f8", "?", "i1"):

            def sample(dtype):
                dtype = np.dtype(dtype)
                data = np.frombuffer(rng.bytes(51 * dtype.itemsize), dtype=dtype).copy()
                data[~np.isfinite(data)] = 0
                return data.reshape((3, 17))

            a, b = sample(dt), sample("f8")
            for kind in (dt, "f8", "u8"):
                w = sample(kind)
                w[w < 0] = 0
                w[0, 0] = 1
                self.check(a[:, ::-1], np.asfortranarray(b), w)

    def test_full_width_carries_and_largest_bin(self):
        u = 2**64 - 1
        self.check(
            np.array([-(2**63), 2**63 - 1, 0], dtype=">i8"),
            np.array([u, u - 1, u - 2], dtype="u8"),
            np.array([u, u - 1, u], dtype=">u8"),
        )
        x = np.full(2**20 + 1, u, dtype=np.uint64)
        r = balance_metrics(x, x, weights=x, chunk_elements=2**22)
        self.assertEqual(decode(r["reference_sum"]), u * u * x.size)
        self.assertTrue(r["passed"])

    def test_scalar_weights_and_bad_inputs(self):
        self.check(np.array(2), np.array(-3.0), np.array(0.5))
        x = np.ones(2)
        for w in ([0, 0], [-1, 1], [1, np.nan], [1, np.inf], [1], [1j, 1j]):
            with self.subTest(w=w), self.assertRaises(ValueError):
                balance_metrics(x, x, weights=np.array(w))
        r = balance_metrics(np.array([np.nan, 3]), x, weights=np.array([0, 1]))
        self.assertEqual(r["reason"], "nonfinite_input")
        self.assertIsNone(r["reference_sum"])
        self.assertEqual(decode(r["candidate_sum"]), 1)


class SliceTests(unittest.TestCase):
    def test_nonleading_axes_static_and_dynamic_weights(self):
        a = np.arange(60, dtype=">i4").reshape((3, 4, 5))
        b = a.astype(float)
        b[1, 1, 2] += 1
        b[1, 2, 2] -= 2
        for axis in range(3):
            shape = a.shape[:axis] + a.shape[axis + 1 :]
            static = 1.0 + np.arange(np.prod(shape)).reshape(shape) / 8
            for w in (static, np.abs(b) + 1):
                expected = []
                for i in range(a.shape[axis]):
                    v = w if w.ndim == 2 else w.take(i, axis)
                    sa = dot(a.take(i, axis), v)
                    sb = dot(b.take(i, axis), v)
                    expected.append(sb - sa)
                for n in (1, 7, 1000):
                    r = balance_metrics(
                        Guarded(a, n),
                        Guarded(b, n),
                        weights=Guarded(w, n),
                        per_slice=axis,
                        chunk_elements=n,
                    )
                    self.assertEqual(r["failed_slices"], sum(bool(v) for v in expected))
                    first = next(i for i, d in enumerate(expected) if d)
                    self.assertEqual(r["first_failure"]["index"], first)
                    worst = max(range(len(expected)), key=lambda i: abs(expected[i]))
                    self.assertEqual(r["worst_finite_slice"]["index"], worst)
                    self.assertEqual(
                        decode(r["worst_finite_slice"]["drift"]), expected[worst]
                    )

    def test_first_failure_and_largest_excess_are_distinct(self):
        a = np.array([100.0, 2.0, 0.0, 0.0])
        b = np.array([111.0, 4.0, -3.0, 3.0])
        r = balance_metrics(a, b, per_slice=0, weights=np.array(1.0), rtol=0.1)
        self.assertEqual(r["failed_slices"], 4)
        self.assertEqual(r["first_failure"]["index"], 0)
        self.assertEqual(r["worst_finite_slice"]["index"], 2)

    def test_undefined_slices(self):
        x = np.ones((3, 2))
        y = x.copy()
        y[1, :] = [np.inf, np.nan]
        r = balance_metrics(x, y, per_slice=0)
        self.assertFalse(r["passed"])
        self.assertEqual(r["nonfinite_candidate"], 2)
        self.assertEqual(r["first_failure"]["index"], 1)
        self.assertEqual(r["worst_finite_slice"]["index"], 0)
        y[:] = np.inf
        self.assertIsNone(balance_metrics(x, y, per_slice=0)["worst_finite_slice"])
        for axis in (True, -1, 2, 0.0):
            with self.assertRaises(ValueError):
                balance_metrics(x, y, per_slice=axis)
        with self.assertRaises(ValueError):
            balance_metrics(x[:0], y[:0], per_slice=0)
        with self.assertRaises(ValueError):
            balance_metrics(
                x, x, weights=np.array([[1, 1], [0, 0], [1, 1]]), per_slice=0
            )


class WeightedStorageTests(unittest.TestCase):
    def test_changed_weight_during_audit(self):
        with tempfile.TemporaryDirectory() as d:
            field, weight = Path(d) / "a.npy", Path(d) / "w.npy"
            np.save(field, np.ones(5))
            np.save(weight, np.ones(5))

            def change(*args, **kwargs):
                result = balance_metrics(*args, **kwargs)
                with weight.open("ab") as stream:
                    stream.write(b"changed")
                return result

            with (
                patch("array_audit.balance.balance_metrics", side_effect=change),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                compare_balance(field, field, weights=weight)
            with self.assertRaises(ValueError):
                compare_balance(field, field, weights_dataset="w")

    def test_cross_format_weights_and_provenance(self):
        try:
            import h5py
            import zarr
        except ImportError:
            self.skipTest("optional formats missing")
        with tempfile.TemporaryDirectory() as d:
            field, candidate, weight = [
                Path(d) / n for n in ("a.npy", "b.zarr", "mesh.h5")
            ]
            a = np.ones((3, 4, 2))
            np.save(field, a)
            a[1, 2, :] += [-1, 1]
            zarr.create_array(store=str(candidate), data=a, chunks=(2, 2, 1))
            with h5py.File(weight, "w") as f:
                f["volume"] = np.tile([0.25, 1.0], (4, 1))
            r = compare_balance(
                field,
                candidate,
                weights=weight,
                weights_dataset="/volume",
                per_slice=0,
                chunk_elements=3,
            )
            self.assertEqual(
                r["weights"]["sha256"], hashlib.sha256(weight.read_bytes()).hexdigest()
            )
            self.assertEqual(r["weights"]["dataset"], "/volume")
            self.assertEqual(r["failed_slices"], 1)
            self.assertEqual(decode(r["first_failure"]["drift"]), Fraction(3, 4))
            self.assertNotIn(str(d), json.dumps(r, allow_nan=False))
