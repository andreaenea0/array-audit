"""Check the linear sweep against all pairwise intersections of unreduced lines."""

import contextlib
import io
import itertools
import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_audit import compare, diff, main, recheck


def brute_force(reference, old, new):
    # No hull construction, line pruning, or floating arithmetic.
    def lines(candidate):
        result = [(Fraction(0), Fraction(0))]
        for a, b in zip(reference.tolist(), candidate.tolist(), strict=True):
            result.append((abs(Fraction(a)), abs(Fraction(b) - Fraction(a))))
        return result

    left, right = lines(old), lines(new)
    grid = {Fraction(0)}
    for (x, y), (u, v) in itertools.combinations(left + right, 2):
        if x != u and (r := (y - v) / (x - u)) >= 0:
            grid.add(r)

    def difference(r):
        return max(y - r * x for x, y in right) - max(y - r * x for x, y in left)

    gaps = [difference(r) for r in grid]
    return max(0, max(gaps)), max(0, -min(gaps))


class DominanceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([1.0, 3.0, 5.0])
        self.a = compare(self.x, np.array([3.0, 3.0, 9.0]), frontier=True)
        self.b = compare(self.x, np.array([3.0, 6.5, 9.0]), frontier=True)

    def test_equal_extrema_can_hide_a_regression(self):
        for k in ("max_absolute_error", "max_reference_relative_error"):
            self.assertEqual(self.a["statistics"][k], self.b["statistics"][k])
        result = diff(self.a, self.b)
        self.assertEqual(result["relation"], "regressed")
        self.assertFalse(result["passed"])
        self.assertIsNone(result["improvement"])
        loss = result["regression"]
        self.assertEqual(loss["rtol"], "1/2")
        self.assertEqual(loss["gap"], "1/2")
        self.assertEqual(loss["lower_atol"], "3/2")
        self.assertEqual(loss["higher_atol"], "2")
        self.assertEqual(loss["binding_witness"]["coordinate"], [1])
        self.assertEqual(loss["replay"], dict(atol=1.5, rtol=0.5))
        reverse = diff(self.b, self.a)
        self.assertTrue(reverse["passed"])
        self.assertEqual(reverse["relation"], "improved")
        self.assertEqual(reverse["improvement"], loss)

    def test_crossing_at_zero_reference_and_equal_empty_hulls(self):
        x = np.array([0, 5])
        a = compare(x, np.array([0, 9]), frontier=True)
        b = compare(x, np.array([1, 5]), frontier=True)
        report = diff(a, b)
        self.assertEqual(report["relation"], "crossed")
        self.assertFalse(report["passed"])
        self.assertEqual(report["regression"]["rtol"], "4/5")
        self.assertEqual(report["improvement"]["gap"], "3")
        empty = compare(x, x, frontier=True)
        self.assertEqual(diff(empty, a)["regression"]["gap"], "4")
        self.assertEqual(diff(b, empty)["improvement"]["gap"], "1")
        self.assertEqual(diff(empty, empty)["relation"], "equal")

    def test_real_loss_need_not_have_a_binary64_replay_at_the_peak(self):
        ref = np.array([1.0])
        a = compare(ref, np.array([-math.ulp(0.0)]), frontier=True)
        b = compare(ref, np.array([-2 * math.ulp(0.0)]), frontier=True)
        loss = diff(a, b)["regression"]
        self.assertEqual(Fraction(loss["gap"]), Fraction(math.ulp(0.0)))
        self.assertEqual(loss["rtol"], "0")
        self.assertIsNone(loss["replay"])

    def test_adversarial_magnitudes(self):
        hi, lo = np.finfo("f8").max, math.ulp(0.0)
        x = np.array([hi, lo, 0.0])
        for a, b in (
            (np.array([-hi, lo, 0.0]), np.array([hi, hi, 0.0])),
            (np.array([hi, hi, 0.0]), np.array([hi, lo, hi])),
        ):
            self.check_oracle(x, a, b)

    def check_oracle(self, x, a, b):
        left = compare(x, a, frontier=True, chunk_elements=1)
        right = compare(x, b, frontier=True, chunk_elements=5)
        report = diff(left, right)
        json.dumps(report, allow_nan=False)
        loss, gain = brute_force(x, a, b)
        self.assertEqual(report["passed"], loss == 0)
        for key, expected, lower, higher in (
            ("regression", loss, left, right),
            ("improvement", gain, right, left),
        ):
            change = report[key]
            if not expected:
                self.assertIsNone(change)
                continue
            self.assertEqual(Fraction(change["gap"]), expected)
            self.assertEqual(
                Fraction(change["higher_atol"]) - Fraction(change["lower_atol"]),
                expected,
            )
            w = change["binding_witness"]
            t = abs(Fraction(w["candidate"]) - Fraction(w["reference"])) - Fraction(
                change["rtol"]
            ) * abs(Fraction(w["reference"]))
            self.assertEqual(t, Fraction(change["higher_atol"]))
            if policy := change["replay"]:
                self.assertTrue(recheck(lower, **policy)["passed"])
                self.assertFalse(recheck(higher, **policy)["passed"])

    def test_all_intersections_of_original_constraints(self):
        rng = np.random.default_rng(77)
        for _ in range(32):
            xyz = rng.integers(-15, 16, size=(3, 6))
            self.check_oracle(*xyz)
            self.check_oracle(*(xyz * np.exp2(rng.integers(-70, 71, size=(3, 6)))))

    def test_mismatched_policy_reference_region_or_tampered_receipt(self):
        for receipt in (
            compare(self.x + 1, self.x, frontier=True),
            compare(self.x, self.x, frontier=True, equal_nan=True),
            compare(self.x, self.x, frontier=True, allow_mixed_float=True),
            compare(self.x, self.x, frontier=True, region=[[1, 3]]),
            compare(self.x, self.x * np.nan, frontier=True),
            compare(self.x, self.x),
            None,
        ):
            with self.assertRaises(ValueError):
                diff(self.a, receipt)
        self.b["frontier"]["witnesses"][0]["candidate"] = 0
        with self.assertRaisesRegex(ValueError, "modified"):
            diff(self.a, self.b)

    def test_storage_and_original_thresholds_do_not_change_domain(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "ref.npy"
            np.save(file, self.x)
            other = compare(file, np.array([3.0, 3.5, 9.0]), atol=10.0, frontier=True)
        self.assertEqual(diff(self.a, other)["relation"], "equal")

    def test_cli_and_junit(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = (Path(root) / k for k in ("a.json", "b.json"))
            for name, data in ((a, self.a), (b, self.b)):
                name.write_text(json.dumps(data))
            for left, right, fmt, expected in (
                (a, b, "junit", 1),
                (a, b, "text", 1),
                (b, a, "json", 0),
                (a, a, "text", 0),
            ):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = main(["diff", str(left), str(right), "--format", fmt])
                self.assertEqual(code, expected)
                if fmt == "junit":
                    self.assertEqual(ET.fromstring(out.getvalue()).get("failures"), "1")
                elif fmt == "json":
                    self.assertEqual(json.loads(out.getvalue())["relation"], "improved")
                elif expected:
                    self.assertIn("replay --atol 1.5 --rtol 0.5", out.getvalue())
            b.write_text("{}")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["diff", str(a), str(b)]), 2)

    def test_record_succeeds_for_different_values_and_diff_survives_file_removal(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            x, a, b = (folder / s for s in ("x.npy", "a.npy", "b.npy"))
            np.save(x, self.x)
            np.save(a, [3.0, 3.0, 9.0])
            np.save(b, [3.0, 6.5, 9.0])
            for file in (a, b):
                with (
                    file.with_suffix(".json").open("w") as out,
                    contextlib.redirect_stdout(out),
                ):
                    self.assertEqual(main(["record", str(x), str(file)]), 0)
                data = json.loads(file.with_suffix(".json").read_text())
                self.assertFalse(data["passed"])
                self.assertEqual(data["failure_samples"], 0)
                file.unlink()
            x.unlink()
            out, err = io.StringIO(), io.StringIO()
            args = [
                "diff",
                str(folder / "a.json"),
                str(folder / "b.json"),
                "--format",
                "html",
                "--summary",
            ]
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(main(args), 1)
            self.assertIn("regressed", err.getvalue())
            self.assertIn("Show regression", out.getvalue())
            self.assertNotIn(work, out.getvalue())
            payload = json.loads(
                out.getvalue().rsplit("mount(", 1)[-1].split(");", 1)[0]
            )
            self.assertEqual(payload["regression"], {"atol": 1.5, "rtol": 0.5})
            self.assertEqual(payload["relation"], "regressed")
            self.assertEqual(payload["other"]["points"][1]["coord"], "[1]")

    def test_record_rejects_unusable_inputs_without_partial_json(self):
        with tempfile.TemporaryDirectory() as work:
            a, b = (Path(work) / name for name in ("a.npy", "b.npy"))
            np.save(a, self.x)
            for values in ([2.0], [1, 3, 5], [np.inf, 3.0, 5.0]):
                np.save(b, values)
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    self.assertEqual(main(["record", str(a), str(b)]), 2)
                self.assertFalse(out.getvalue())
                self.assertIn("array-audit record", err.getvalue())
