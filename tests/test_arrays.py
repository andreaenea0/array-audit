"""NumPy inputs share the file readers' comparison and provenance rules."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from array_audit import compare, compare_balance, compare_subspace, recheck


class ArrayTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.file = Path(work.name) / "old.npy"

    def test_strided_borrowed_array_and_file_agree_bit_for_bit(self):
        a = np.arange(60.0, dtype=">f8").reshape(5, 12).T[::-1, ::2]
        a[1, 2] = -0.0
        b = a.copy()
        b[4, 1] += 3.0
        b.flags.writeable = False
        np.save(self.file, a)
        receipt = compare(a, b, chunk_elements=2, frontier=True)
        other = compare(self.file, b, chunk_elements=29, frontier=True)
        self.assertEqual(receipt["statistics"], other["statistics"])
        self.assertEqual(receipt["diagnostics"], other["diagnostics"])
        self.assertEqual(receipt["reference"]["format"], "ndarray")
        for role in ("reference", "candidate"):
            self.assertEqual(
                receipt[role]["sha256"],
                other["diagnostics"]["logical_bit_sha256"][role],
            )
        self.assertEqual(recheck(receipt)["binding_witness"]["coordinate"], [4, 1])
        self.assertTrue(a.flags.writeable)
        self.assertFalse(b.flags.writeable)
        a[0, 0] = 999.0
        self.assertEqual(recheck(receipt)["minimum_atol"], 3.0)
        json.dumps(receipt, allow_nan=False)

    def test_region_retains_full_array_provenance(self):
        a = np.arange(100).reshape(10, 10)
        before = compare(a, a)
        np.save(self.file, a)
        mm = np.load(self.file, mmap_mode="r")
        r = compare(mm, a, region=[[1, 4], [4, 6]])
        self.assertEqual(before["reference"], r["reference"])
        self.assertNotEqual(
            r["reference"]["sha256"],
            r["diagnostics"]["logical_bit_sha256"]["reference"],
        )

    def test_scalar_empty_bool_and_mixed_precision(self):
        for x in (
            np.array(4),
            np.zeros((2, 0)),
            np.array([False, True]),
            np.array([np.nan, -0.0]),
        ):
            r = compare(x, x, frontier=True, equal_nan=True)
            self.assertTrue(recheck(r)["passed"])
            self.assertEqual(
                r["reference"]["sha256"],
                r["diagnostics"]["logical_bit_sha256"]["reference"],
            )
        x = np.array([1.0 + 2.0**-40])
        y = x.astype("f4")
        self.assertEqual(compare(x, y)["reason"], "shape_or_dtype_mismatch")
        self.assertEqual(
            recheck(compare(x, y, allow_mixed_float=True, frontier=True))[
                "minimum_atol"
            ],
            2.0**-40,
        )

    def test_exact_weighted_balance_and_complex_subspace(self):
        e = 2.0**-52
        mass = compare_balance(
            np.zeros(2), np.array([1.0 + e, -1.0]), weights=np.array([1.0 - e, 1.0])
        )
        self.assertEqual(mass["drift"], {"mantissa": "-1", "exponent2": -104})
        self.assertFalse(mass["passed"])
        u = np.eye(9, 2, dtype=complex)
        v = u[:, ::-1] * 1j
        sub = compare_subspace(u, v, weights=np.arange(1, 10), max_sin=1e-10)
        self.assertTrue(sub["passed"])
        self.assertEqual(sub["weights"]["sha256_scope"], "logical_array_bits")
        json.dumps(sub, allow_nan=False)

    def test_no_implicit_conversion_that_would_discard_semantics(self):
        for x in (
            np.ma.array([1, 2], mask=[True, False]),
            np.array([object()]),
            np.array([1j]),
            np.array(["text"]),
        ):
            with self.assertRaises(ValueError):
                compare(x, x)
        with self.assertRaisesRegex(ValueError, "selector"):
            compare(np.zeros(4), np.zeros(4), candidate_dataset="/data")
