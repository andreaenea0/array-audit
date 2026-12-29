"""Public API, minimal install, cross-precision decisions and CI reports."""

import contextlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

import array_audit.storage as storage
from array_audit import audit_suite, compare, main
from array_audit.suite import read_policy


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.a, self.b, self.w = (self.root / f"{n}.npy" for n in "abw")
        self.policy = self.root / "policy.json"
        self.pair = {"reference": {"path": "a.npy"}, "candidate": {"path": "b.npy"}}

    def write(self, *cases):
        self.policy.write_text(
            json.dumps({"version": 1, "cases": [{**self.pair, **c} for c in cases]})
        )

    def command(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(map(str, args)))
        return code, out.getvalue(), err.getvalue()

    def test_mixed_float_preserves_original_logical_hash_and_precision(self):
        a = np.array([[0, -0.0, 1 + 2.0**-40], [np.nan, 3, np.inf]], dtype=">f8")
        b = a.astype("<f4")
        np.save(self.a, a)
        np.save(self.b, np.asfortranarray(b))
        self.assertFalse(compare(self.a, self.b, atol=1.0, equal_nan=True)["passed"])
        opts = dict(allow_mixed_float=True, equal_nan=True)
        r = compare(self.a, self.b, chunk_elements=1, **opts)
        self.assertEqual(r, compare(self.a, self.b, chunk_elements=29, **opts))
        self.assertFalse(r["passed"])
        self.assertEqual(r["statistics"]["first_tolerance_mismatch"], [0, 2])
        self.assertEqual(r["statistics"]["max_absolute_error"], 2.0**-40)
        self.assertIsNone(r["diagnostics"]["first_max_finite_ulp_coordinate"])
        self.assertIsNone(r["diagnostics"]["max_finite_ulp_distance"])
        for role, src in (("reference", self.a), ("candidate", self.b)):
            expected = compare(src, src)["diagnostics"]["logical_bit_sha256"][role]
            self.assertEqual(r["diagnostics"]["logical_bit_sha256"][role], expected)
        self.assertTrue(compare(self.a, self.b, atol=2.0**-40, **opts)["passed"])
        self.assertEqual(
            self.command(
                self.a, self.b, "--allow-mixed-float", "--atol", "1e-10", "--equal-nan"
            )[0],
            0,
        )
        np.save(self.a, np.ones_like(b, dtype="i8"))
        self.assertEqual(
            compare(self.a, self.b, **opts)["reason"], "shape_or_dtype_mismatch"
        )

    def test_suite_combines_all_modes_and_reuses_fingerprints(self):
        np.save(self.a, np.eye(4, 2))
        np.save(self.b, np.eye(4, 2, dtype="f4")[:, ::-1])
        np.save(self.w, [1, 2])
        self.write(
            {"name": "basis vectors", "allow_mixed_float": True},
            {"name": "cluster", "mode": "subspace", "max_sin": 1e-9, "chunk_rows": 1},
            {
                "name": "integral",
                "mode": "balance",
                "weights": {"path": "w.npy"},
                "per_slice": 0,
            },
        )
        with patch.object(
            storage, "fingerprint", wraps=storage.fingerprint
        ) as hash_file:
            r = audit_suite(self.policy, chunk_elements=1)
        self.assertEqual(hash_file.call_count, 3)
        self.assertEqual(
            (r["passed_cases"], r["failed_cases"], r["error_cases"]), (1, 2, 0)
        )
        self.assertTrue(r["cases"][1]["receipt"]["passed"])
        self.assertEqual(r["cases"][2]["receipt"]["failed_slices"], 2)
        self.assertNotIn(str(self.root), json.dumps(r))

    def test_cached_path_change_is_an_error(self):
        np.save(self.a, [1.0])
        np.save(self.b, [1.0])
        self.write({"name": "first"}, {"name": "second"})

        def changed(*args, **kwargs):
            result = compare(*args, **kwargs)
            np.save(self.a, [1.0, 2.0])
            return result

        with patch("array_audit.compare", side_effect=changed):
            code, out, err = self.command("suite", self.policy)
        self.assertEqual(code, 2)
        self.assertIn("changed", err)
        self.assertEqual(json.loads(out)["error_cases"], 1)

    def test_invalid_mode_fields_rejected_before_io(self):
        for options in (
            {"mode": "unknown"},
            {"mode": "balance", "equal_nan": True},
            {"mode": "balance", "weights": "w.npy"},
            {"mode": "balance", "per_slice": False},
            {"mode": "subspace"},
            {"mode": "subspace", "max_sin": 1.1},
            {"mode": "subspace", "max_sin": 0, "rank_rtol": 1},
            {"mode": "subspace", "max_sin": 1, "atol": 1},
            {"mode": "subspace", "max_sin": 0.2, "chunk_rows": 0},
            {"mode": "subspace", "max_sin": True},
            {"allow_mixed_float": 1},
            {"weights": {}},
        ):
            self.write({"name": "bad", **options})
            with self.subTest(options=options), self.assertRaises(ValueError):
                read_policy(self.policy)
        with self.assertRaises(ValueError):
            audit_suite(self.policy, chunk_elements=False)

    def test_junit_and_separate_stderr_summary(self):
        np.save(self.a, [1.0])
        np.save(self.b, [2.0])
        self.write(
            {"name": "T < 2 & flux"},
            {"name": "pass", "atol": 1.0},
            {"name": "error", "reference": {"path": "missing.npy"}, "mode": "balance"},
        )
        code, out, err = self.command(
            "suite", self.policy, "--format", "junit", "--summary"
        )
        self.assertEqual(code, 2)
        self.assertIn("1 passed, 1 failed, 1 error", err)
        root = ET.fromstring(out)
        self.assertEqual(
            [root.get(k) for k in ("tests", "failures", "errors")], ["3", "1", "1"]
        )
        self.assertEqual(root[0].get("name"), "T < 2 & flux")
        self.assertIn("first mismatch at [0]", root[0].find("failure").text)
        self.assertIsNotNone(root[2].find("error"))
        self.assertNotIn(str(self.root), out)
        code, out, err = self.command(self.a, self.b, "--summary")
        self.assertFalse(json.loads(out)["passed"])
        self.assertIn("FAIL", err)
        self.assertEqual(code, 1)

    def test_demo_runs_twice_without_overwrite(self):
        folder = self.root / "demo"
        code, out, err = self.command("demo", "--out", folder)
        self.assertEqual(code, 0, err)
        self.assertIn("1024/1024", out)
        self.assertIn("2/8 slices failed", out)
        policy = folder / "policy.json"
        self.assertEqual(self.command("suite", policy, "--format", "text")[0], 1)
        cmd = (
            "balance",
            folder / "reference.npy",
            folder / "candidate.npy",
            "--weights",
            folder / "volumes.npy",
            "--per-slice",
            "0",
            "--atol",
            "1e-4",
        )
        code, out, err = self.command(*cmd)
        self.assertEqual(code, 1, err)
        self.assertEqual(json.loads(out)["failed_slices"], 2)
        policy.write_text("custom")
        self.assertEqual(self.command("demo", "--out", folder)[0], 2)
        self.assertEqual(policy.read_text(), "custom")

    def test_empty_file_is_an_input_error(self):
        self.a.touch()
        code, out, err = self.command(self.a, self.b)
        self.assertEqual(code, 2)
        self.assertFalse(out)
        self.assertNotIn("Traceback", err)
