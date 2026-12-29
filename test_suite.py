"""Contract validation and full-source coordinates for lazy region audits."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from array_audit import compare, main
from array_audit_suite import audit_suite, read_policy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.a = self.root / "a.npy"
        self.b = self.root / "b.npy"
        self.policy = self.root / "policy.json"
        self.x = np.arange(4 * 6 * 8, dtype="f4").reshape(4, 6, 8)
        self.y = self.x.copy()
        self.y[2, 3, 4] += 1
        self.y[0, 0, 0] += 1
        np.save(self.a, self.x)
        np.save(self.b, self.y)

    def tearDown(self):
        self.temp.cleanup()

    def test_region_full_coordinates_and_digest(self):
        region = [[1, 4], [2, 5], [3, 7]]
        r = compare(self.a, self.b, region=region, chunk_elements=3)
        self.assertEqual(r["reference"]["shape"], [4, 6, 8])
        self.assertEqual(r["compared_shape"], [3, 3, 4])
        self.assertEqual(r["statistics"]["elements"], 36)
        self.assertEqual(r["statistics"]["first_tolerance_mismatch"], [2, 3, 4])
        self.assertEqual(r["diagnostics"]["first_failures"][0]["coordinate"], [2, 3, 4])
        self.assertEqual(
            r["diagnostics"]["failure_bounds_inclusive"],
            {"min": [2, 3, 4], "max": [2, 3, 4]},
        )
        self.assertEqual(
            r["diagnostics"]["longest_c_order_failure_run_start"], [2, 3, 4]
        )
        self.assertEqual(r, compare(self.a, self.b, region=region, chunk_elements=17))
        c = self.root / "c.npy"
        d = self.root / "d.npy"
        np.save(c, self.x[1:4, 2:5, 3:7])
        np.save(d, self.y[1:4, 2:5, 3:7])
        self.assertEqual(
            r["diagnostics"]["logical_bit_sha256"],
            compare(c, d)["diagnostics"]["logical_bit_sha256"],
        )

    def test_bad_regions(self):
        for reg in (
            [],
            [[0, 5], [0, 6], [0, 8]],
            [[0, 1], [0, 6], [2, 2]],
            [[True, 3], [0, 1], [0, 1]],
        ):
            with self.assertRaises(ValueError):
                compare(self.a, self.b, region=reg)

    def test_cross_format_region(self):
        try:
            import h5py
            import zarr
        except ImportError:
            self.skipTest("optional formats missing")
        h5 = self.root / "x.h5"
        zs = self.root / "y.zarr"
        with h5py.File(h5, "w") as f:
            f.create_dataset("field", data=self.x, chunks=(2, 2, 3))
        zarr.create_array(store=str(zs), data=self.y, chunks=(1, 3, 2))
        reg = [[1, 4], [2, 5], [3, 7]]
        r = compare(h5, zs, reference_dataset="field", region=reg, chunk_elements=5)
        plain = compare(self.a, self.b, region=reg)
        self.assertEqual(r["statistics"], plain["statistics"])
        self.assertEqual(r["diagnostics"], plain["diagnostics"])

    def define(self, cases):
        self.policy.write_text(json.dumps({"version": 1, "cases": cases}))

    def case(self, name, **kw):
        return {
            "name": name,
            "reference": {"path": "a.npy"},
            "candidate": {"path": "b.npy"},
            **kw,
        }

    def test_suite_cases_and_exit(self):
        self.define(
            [
                self.case("whole", atol=2.0, units="K"),
                self.case("defect", region=[[1, 3], [2, 5], [3, 6]]),
            ]
        )
        r = audit_suite(self.policy, chunk_elements=3)
        self.assertFalse(r["passed"])
        self.assertEqual(
            (r["passed_cases"], r["failed_cases"], r["error_cases"]), (1, 1, 0)
        )
        self.assertEqual(r, audit_suite(self.policy, chunk_elements=17))
        self.assertEqual(r["cases"][0]["units"], "K")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["suite", str(self.policy)]), 1)
        self.assertEqual(json.loads(out.getvalue()), r)

    def test_suite_error_nonvacuous(self):
        self.define(
            [
                self.case("whole", atol=2.0),
                self.case("bad", candidate={"path": "missing.npy"}),
            ]
        )
        with contextlib.redirect_stderr(io.StringIO()):
            r = audit_suite(self.policy)
        self.assertEqual(
            (r["passed_cases"], r["failed_cases"], r["error_cases"]), (1, 0, 1)
        )
        self.assertFalse(r["passed"])
        with (
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["suite", str(self.policy)]), 2)

    def test_strict_policy_validation(self):
        for bad in (
            [self.case("x"), self.case("x")],
            [self.case("x", atoll=2.0)],
            [self.case("x", atol=True)],
            [self.case("x", equal_nan="yes")],
            [],
        ):
            self.define(bad)
            with self.assertRaises(ValueError):
                read_policy(self.policy)
        self.policy.write_text('{"version":1,"version":1,"cases":[]}')
        with self.assertRaises(ValueError):
            read_policy(self.policy)


if __name__ == "__main__":
    unittest.main()
