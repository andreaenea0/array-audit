"""Weighted principal angles versus analytic and dense whitened oracles."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from array_audit import audit_suite, compare_subspace, main
from array_audit.subspace import subspace_metrics
from tests.test_contracts import Guarded


class MetricTests(unittest.TestCase):
    def test_metric_changes_decision(self):
        a = np.array([[1.0], [0.0]])
        b = np.array([[1.0], [1e-4]])
        w = np.array([1.0, 1e8])
        self.assertTrue(subspace_metrics(a, b, max_sin=0.01)["passed"])
        for k in (1, 2):
            r = subspace_metrics(
                a, b, weights=Guarded(w, k), max_sin=0.01, chunk_rows=k
            )
            self.assertFalse(r["passed"])
            self.assertAlmostEqual(r["max_sin"], np.sqrt(0.5), delta=1e-14)
            self.assertEqual(r["inner_product"], "positive_diagonal")

    def test_avoid_intermediate_overflow_and_underflow(self):
        # The unscaled products of sqrt(w) with A and B would be inf and zero.
        for value in (np.finfo("f8").max, np.nextafter(0.0, 1.0)):
            a = np.array([[value], [0.0], [0.0]])
            b = np.array([[value], [value], [0.0]])
            w = np.array([value, value, np.finfo("f8").max])
            for k in (1, 2, 4):
                with np.errstate(over="raise", invalid="raise"):
                    r = subspace_metrics(a, b, weights=w, chunk_rows=k)
                self.assertAlmostEqual(r["max_sin"], np.sqrt(0.5), delta=1e-14)

    def test_complex_dense_oracle_with_nonuniform_metric(self):
        try:
            from scipy.linalg import subspace_angles
        except ImportError:
            self.skipTest("optional scipy absent")
        rng = np.random.default_rng(42)
        a, b = rng.normal(size=(2, 157, 4)) + 1j * rng.normal(size=(2, 157, 4))
        w = np.geomspace(1e-6, 1e6, len(a))
        scale = np.sqrt(w)[:, None]
        expected = np.sin(subspace_angles(a * scale, b * scale))
        for k in (1, 11, 500):
            r = subspace_metrics(a, b, weights=Guarded(w, k), chunk_rows=k)
            np.testing.assert_allclose(
                r["principal_sines"], expected, atol=1e-13, rtol=1e-13
            )
            rotated = subspace_metrics(a, a[:, ::-1] * 1j, weights=w, chunk_rows=k)
            self.assertLess(rotated["max_sin"], 1e-13)

    def test_strictly_positive_metric_and_weighted_rank(self):
        a = np.eye(2)
        for w in ([1], [[1], [1]], [1, 0], [1, -1], [1, np.nan], [1, np.inf], [1, 1j]):
            with self.subTest(w=w), self.assertRaises(ValueError):
                subspace_metrics(a, a, weights=np.array(w))
        r = subspace_metrics(a, a, weights=np.array([1.0, 1e-30]))
        self.assertEqual(r["reason"], "rank_deficient_or_ill_conditioned")

    def test_api_cli_and_suite_agree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a, b, w = [root / f"{stem}.npy" for stem in ("a", "b", "w")]
            np.save(a, [[1.0], [0.0]])
            np.save(b, [[1.0], [1e-4]])
            np.save(w, [1, 10**8])
            receipt = compare_subspace(a, b, max_sin=0.01, weights=w)
            self.assertEqual(receipt["weights"]["shape"], [2])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(
                    main(
                        [
                            "subspace",
                            str(a),
                            str(b),
                            "--weights",
                            str(w),
                            "--max-sin",
                            "0.01",
                        ]
                    ),
                    1,
                )
            self.assertEqual(json.loads(output.getvalue()), receipt)
            policy = root / "policy.json"
            case = {
                "name": "modes",
                "mode": "subspace",
                "reference": {"path": a.name},
                "candidate": {"path": b.name},
                "weights": {"path": w.name},
                "max_sin": 0.01,
            }
            policy.write_text(json.dumps({"version": 1, "cases": [case]}))
            self.assertEqual(audit_suite(policy)["cases"][0]["receipt"], receipt)
