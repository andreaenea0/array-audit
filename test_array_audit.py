"""CLI and API tests using only synthetic arrays."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from array_audit import compare

SCRIPT = Path(__file__).with_name("array_audit.py")


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.a = Path(self.temp.name) / "reference.npy"
        self.b = Path(self.temp.name) / "candidate.npy"

    def tearDown(self):
        self.temp.cleanup()

    def save(self, a, b):
        np.save(self.a, a)
        np.save(self.b, b)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(self.a), str(self.b), *args],
            capture_output=True,
            text=True,
        )

    def test_exact_and_reproducibility(self):
        a = np.arange(60, dtype=np.float64).reshape(3, 5, 4)
        self.save(a, np.asfortranarray(a))
        r = compare(self.a, self.b, chunk_elements=7)
        self.assertTrue(r["passed"])
        self.assertEqual(r, compare(self.a, self.b, chunk_elements=11))
        self.assertEqual(r["statistics"]["exact_matches"], 60)
        self.assertEqual(
            r["reference"]["sha256"], hashlib.sha256(self.a.read_bytes()).hexdigest()
        )
        self.assertNotEqual(r["reference"]["sha256"], r["candidate"]["sha256"])

    def test_mismatch_crosses_chunk(self):
        a = np.zeros((3, 5), dtype=np.float32)
        b = a.copy()
        b.flat[7] = 0.125
        b.flat[12] = -0.5
        self.save(a, b)
        r = compare(self.a, self.b, atol=0.25, chunk_elements=7)
        self.assertEqual(r, compare(self.a, self.b, atol=0.25, chunk_elements=3))
        self.assertEqual(r["statistics"]["first_exact_mismatch"], [1, 2])
        self.assertEqual(r["statistics"]["first_tolerance_mismatch"], [2, 2])
        self.assertEqual(r["statistics"]["max_absolute_error"], 0.5)
        self.assertEqual(r["statistics"]["zero_reference_nonzero_candidate"], 2)
        self.assertIsNone(r["statistics"]["max_reference_relative_error"])

    def test_tolerance_reference_asymmetric(self):
        self.save(np.array([1.0]), np.array([2.0]))
        self.assertFalse(compare(self.a, self.b, rtol=0.5)["passed"])
        self.assertTrue(compare(self.b, self.a, rtol=0.5)["passed"])

    def test_numpy_isclose_common_case(self):
        rng = np.random.default_rng(42)
        a = rng.uniform(-5.0, 5.0, (31, 7))
        b = a + rng.normal(0.0, 0.01, a.shape)
        self.save(a, b)
        r = compare(self.a, self.b, atol=0.002, rtol=0.005, chunk_elements=11)
        expected = np.isclose(b, a, atol=0.002, rtol=0.005)
        self.assertEqual(int(expected.sum()), r["statistics"]["tolerance_matches"])

    def test_nan_and_inf(self):
        self.save(
            np.array([np.nan, np.inf, -np.inf, np.inf, 0.0, -0.0, np.nan]),
            np.array([np.nan, np.inf, -np.inf, -np.inf, -0.0, +0.0, 1.0]),
        )
        r = compare(self.a, self.b, equal_nan=True, atol=1e20)
        s = r["statistics"]
        self.assertEqual(s["nan_pairs"], 1)
        self.assertEqual(s["same_sign_inf_pairs"], 2)
        self.assertEqual(s["nonfinite_mismatches"], 2)
        self.assertEqual(s["exact_matches"], 5)
        self.assertEqual(compare(self.a, self.b)["statistics"]["exact_matches"], 4)
        self.assertFalse(r["passed"])

    def test_only_nan(self):
        self.save(np.array([np.nan]), np.array([np.nan]))
        r = compare(self.a, self.b, equal_nan=True)
        self.assertTrue(r["passed"])
        self.assertIsNone(r["statistics"]["max_absolute_error"])
        self.assertIsNone(r["statistics"]["max_reference_relative_error"])

    def test_integer_unsigned_precision(self):
        high = np.iinfo(np.uint64).max
        self.save(np.array([high, 0], np.uint64), np.array([high - 1, high], np.uint64))
        r = compare(self.a, self.b, chunk_elements=1)
        self.assertEqual(r["statistics"]["max_absolute_error"], high)
        self.assertEqual(r["statistics"]["first_exact_mismatch"], [0])
        self.assertEqual(r["statistics"]["zero_reference_nonzero_candidate"], 1)
        self.assertEqual(r["statistics"]["exact_matches"], 0)

    def test_signed_integer_overflow(self):
        limits = np.iinfo(np.int64)
        self.save(np.array([limits.min], np.int64), np.array([limits.max], np.int64))
        r = compare(self.a, self.b, rtol=2.0)
        self.assertTrue(r["passed"])
        self.assertEqual(r["statistics"]["max_absolute_error"], 2**64 - 1)
        self.assertEqual(r["statistics"]["max_reference_relative_error"], 2.0)

    def test_float_overflow_limit(self):
        h = np.finfo(np.float64).max
        self.save(np.array([h]), np.array([-h]))
        r = compare(self.a, self.b, rtol=1.5)
        self.assertFalse(r["passed"])
        self.assertTrue(r["statistics"]["max_absolute_error_overflow"])
        self.assertEqual(r["statistics"]["max_reference_relative_error"], 2.0)
        self.assertTrue(compare(self.a, self.b, rtol=2.0)["passed"])

    def test_subnormal(self):
        x = np.nextafter(np.float64(0.0), np.float64(1.0))
        self.save(np.array([0.0, x]), np.array([x, 0.0]))
        r = compare(self.a, self.b)
        self.assertEqual(r["statistics"]["max_absolute_error"], x)
        self.assertFalse(r["passed"])

    def test_scalar_and_empty(self):
        self.save(np.array(1.0, dtype=np.float32), np.array(2.0, dtype=np.float32))
        self.assertEqual(
            compare(self.a, self.b)["statistics"]["first_exact_mismatch"], []
        )
        self.save(np.empty((0, 3)), np.empty((0, 3)))
        r = compare(self.a, self.b)
        self.assertTrue(r["passed"])
        self.assertEqual(r["statistics"]["elements"], 0)
        self.assertIsNone(r["statistics"]["max_absolute_error"])

    def test_bool_and_endianness(self):
        self.save(np.array([True, False]), np.array([False, False]))
        self.assertEqual(compare(self.a, self.b)["statistics"]["max_absolute_error"], 1)
        self.save(np.array([1, 2], dtype=">i4"), np.array([1, 3], dtype=">i4"))
        self.assertEqual(
            compare(self.a, self.b)["statistics"]["first_exact_mismatch"], [1]
        )

    def test_dtype_shape(self):
        self.save(np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float64))
        self.assertEqual(compare(self.a, self.b)["reason"], "shape_or_dtype_mismatch")
        self.save(np.zeros(4), np.zeros((2, 2)))
        self.assertEqual(self.cli().returncode, 1)

    def test_real_cli_output_exit_codes(self):
        self.save(np.array([1.0]), np.array([1.0001]))
        r1 = self.cli()
        self.assertEqual(r1.returncode, 1)
        self.assertFalse(json.loads(r1.stdout)["passed"])
        r2 = self.cli("--atol", ".001")
        self.assertEqual(r2.returncode, 0)
        self.assertTrue(json.loads(r2.stdout)["passed"])
        self.assertEqual(self.cli("--chunk-elements", "0").returncode, 2)
        self.assertEqual(self.cli("--rtol", "nan").returncode, 2)
        self.assertEqual(self.cli("--atol", "-1").returncode, 2)
        self.assertEqual(self.cli("--atol", "inf").returncode, 2)

    def test_malformed_and_unsupported(self):
        self.save(np.array([object()]), np.array([object()]))
        self.assertEqual(self.cli().returncode, 2)
        self.save(np.array([1j]), np.array([1j]))
        self.assertEqual(self.cli().returncode, 2)
        self.a.write_text("not NPY")
        self.assertEqual(self.cli().returncode, 2)
        self.a.unlink()
        self.assertEqual(self.cli().returncode, 2)


if __name__ == "__main__":
    unittest.main()
