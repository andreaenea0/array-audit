"""Recompute both thresholds independently from every original element."""

import contextlib
import io
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import numpy as np

from array_audit import compare, main, recheck
from array_audit.view import render


def exact(v):
    return Fraction(float(v)) if v.dtype.kind == "f" else Fraction(int(v))


def upward(v):
    if v is None or v > Fraction(float(np.finfo("f8").max)):
        return None
    f = float(v)
    return math.nextafter(f, math.inf) if Fraction(f) < v else f


class FrontierTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.a, self.b = self.root / "a.npy", self.root / "b.npy"

    def make(self, a, b, **kwargs):
        np.save(self.a, a)
        np.save(self.b, b)
        return compare(self.a, self.b, frontier=True, **kwargs)

    def verify(self, a, b):
        one = self.make(a, b, chunk_elements=1)
        self.assertEqual(one, compare(self.a, self.b, frontier=True, chunk_elements=17))
        self.assertEqual(
            one, compare(self.a, self.b, frontier=True, chunk_elements=1000)
        )
        receipt = json.loads(json.dumps(one, allow_nan=False))
        self.a.unlink()
        self.b.unlink()
        pairs = [
            (abs(exact(x)), abs(exact(y) - exact(x)))
            for x, y in zip(a.flat, b.flat, strict=True)
        ]
        for t in (0.0, math.ulp(0.0), 1e-12, 0.125, 0.5, 1.0, 1.5, 2.0, 9.0, 1e304):
            tol = Fraction(t)
            need = max([Fraction(0), *(d - tol * x for x, d in pairs)])
            relative = (
                None
                if any(x == 0 and d > tol for x, d in pairs)
                else max([Fraction(0), *((d - tol) / x for x, d in pairs if x)])
            )
            r = recheck(receipt, atol=t, rtol=t)
            self.assertEqual(r["passed"], need <= tol)
            self.assertEqual(r["minimum_atol"], upward(need))
            self.assertEqual(r["minimum_rtol"], upward(relative))
            if need > 0:
                idx = tuple(r["binding_witness"]["coordinate"])
                self.assertEqual(
                    abs(exact(a[idx]) - exact(b[idx])) - tol * abs(exact(a[idx])), need
                )
            if upward(need) is not None:
                self.assertTrue(recheck(receipt, atol=upward(need), rtol=t)["passed"])
                if need > 0:
                    self.assertFalse(
                        recheck(receipt, atol=math.nextafter(upward(need), 0), rtol=t)[
                            "passed"
                        ]
                    )

    def test_integer_limits_and_boolean(self):
        u = 2**64 - 1
        self.verify(
            np.array([u, 0, 9, 2**63 + 1], dtype=">u8"),
            np.array([0, u - 1, u, 1], dtype=">u8"),
        )
        self.verify(
            np.array([-(2**63), 2**63 - 1, 0]), np.array([2**63 - 1, -(2**63), 1])
        )
        self.verify(np.array([True, False]), np.array([False, True]))

    def test_random_profiles_and_binary_patterns(self):
        rng = np.random.default_rng(108)
        for dtype in ("f2", ">f4", "f8", "i8", "u8"):
            for _ in range(3):
                x, y = rng.integers(0, 500, size=(2, 7, 9)).astype(dtype)
                self.verify(np.asfortranarray(x), y)
        x, y = np.frombuffer(rng.bytes(16 * 113), dtype="f8").copy().reshape(2, 113)
        x[~np.isfinite(x)] = 0
        y[~np.isfinite(y)] = 0
        self.verify(x, y)

    def test_rounded_equal_errors_and_infinite_differences(self):
        huge = float(np.finfo("f8").max)
        self.verify(
            np.array([0.0, math.ulp(0.0), 1.0, 2.0]), np.array([1.0, -1.0, 2.0, 3.0])
        )
        self.verify(np.array([huge, huge / 2]), np.array([-huge, -huge]))
        self.verify(np.array([math.ulp(0.0)]), np.array([0.0]))
        self.verify(np.array(1.0), np.array(2.0))
        self.verify(np.empty((0, 3)), np.empty((0, 3)))

    def test_redundant_lines_ties_and_region(self):
        a = np.array([[10.0, 0.0, 1.0, 2.0, 2.0, 3.0, 5.0, 12.0]])
        b = a + np.array([[50.0, 2.0, 5.0, 8.0, 8.0, 9.0, 10.0, 0.0]])
        r = self.make(a, b, region=[[0, 1], [1, 7]], chunk_elements=2)
        self.assertEqual(
            [w["coordinate"] for w in r["frontier"]["witnesses"]],
            [[0, i] for i in [1, 3, 5, 6]],
        )
        # At a crossing choose the smaller |reference|, then first C-order.
        self.assertEqual(recheck(r, rtol=1.0)["binding_witness"]["coordinate"], [0, 3])
        self.assertEqual(recheck(r, rtol=3.0)["binding_witness"]["coordinate"], [0, 1])
        self.assertIsNone(recheck(r, atol=1.99)["minimum_rtol"])
        with (
            patch("array_audit.frontier.MAX_WITNESSES", 1),
            self.assertRaisesRegex(ValueError, "exceeds"),
        ):
            self.make(a, b, region=[[0, 1], [1, 7]])

    def test_fixed_nonfinite_policy_mixed_types_and_integrity(self):
        x = np.array([np.nan, 1.0, np.inf], dtype="f4")
        y = np.array([np.nan, 1.5, np.inf])
        r = self.make(x, y, allow_mixed_float=True)
        self.assertFalse(recheck(r, atol=1e300)["passed"])
        self.assertIsNone(recheck(r)["minimum_atol"])
        r = self.make(x, y, allow_mixed_float=True, equal_nan=True)
        self.assertTrue(recheck(r, atol=0.5)["passed"])
        r["frontier"]["witnesses"].clear()
        with self.assertRaises(ValueError):
            recheck(r)
        with self.assertRaises(ValueError):
            recheck(compare(self.a, self.b))

    def test_suite_recheck_by_name(self):
        np.save(self.a, [1.0, 2.0])
        np.save(self.b, [2.0, 3.0])
        path = self.root / "suite.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "cases": [
                        {
                            "name": "temperature",
                            "frontier": True,
                            "reference": {"path": "a.npy"},
                            "candidate": {"path": "b.npy"},
                        }
                    ],
                }
            )
        )
        out = self.root / "results.json"
        with out.open("w") as f, contextlib.redirect_stdout(f):
            self.assertEqual(main(["suite", str(path)]), 1)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(
                main(["recheck", str(out), "--case", "temperature", "--atol", "1"]), 0
            )
            self.assertEqual(main(["recheck", str(out), "--case", "missing"]), 2)

    def test_cli_with_deleted_sources_and_html(self):
        path = self.root / "audit.json"
        np.save(self.a, [2.0, 3.0])
        np.save(self.b, [3.0, 3.0])
        with path.open("w") as f, contextlib.redirect_stdout(f):
            self.assertEqual(main([str(self.a), str(self.b), "--frontier"]), 1)
        self.a.unlink()
        self.b.unlink()
        for fmt, expected, code in (
            ("text", "minimum atol", 1),
            ("html", "Tolerance frontier", 1),
            ("json", "minimum_atol", 1),
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["recheck", str(path), "--format", fmt]), code)
            self.assertIn(expected, output.getvalue())
            self.assertNotIn(str(self.root), output.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["recheck", str(path), "--rtol", "0.5"]), 0)

    @unittest.skipUnless(
        shutil.which("node"), "Node is optional for browser arithmetic tests"
    )
    def test_offline_javascript_matches_python(self):
        rng = np.random.default_rng(42)
        high = np.finfo("f8").max
        tiny = math.ulp(0.0)
        batches = []
        expected = []
        for a, b in (
            (np.array([high, -high]), np.array([-high, high])),
            (np.array([tiny, 2 * tiny]), np.array([2 * tiny, 0.0])),
            (np.array([1.0, 1e-24]), np.array([2.0, -3.0])),
            (np.array([2**64 - 1], dtype="u8"), np.array([0], dtype="u8")),
            (np.array([np.nan, 0.0]), np.array([np.nan, 0.0])),
            (np.array([0.0]), np.array([0.0])),
            (rng.normal(size=512), rng.normal(size=512)),
        ):
            receipt = self.make(a, b)
            html = render(receipt)
            self.assertNotIn("@@", html)
            data = json.loads(html.rsplit("mount(", 1)[-1].split(");", 1)[0])
            for t in (0.0, tiny, 0.5, 0.9999999999999999, 1.0, 2.0, high):
                r = recheck(receipt, atol=t, rtol=t)
                batches.append([data, t, t])
                expected.append([r["passed"], r["minimum_atol"], r["minimum_rtol"]])
        code = (
            files("array_audit.view")
            .joinpath("arithmetic.js")
            .read_text(encoding="utf-8")
        )
        code += """
const batches = JSON.parse(require("fs").readFileSync(0,"utf8"));
console.log(JSON.stringify(batches.map(args=>{
  const q = query(...args);
  return [q.passed, q.minimum_atol, q.minimum_rtol];
})));
"""
        out = subprocess.check_output(
            ["node", "-e", code], input=json.dumps(batches), text=True
        )
        # JSON.stringify emits an integer spelling for some large binary64 values.
        self.assertEqual(json.loads(out, parse_int=float), expected)
