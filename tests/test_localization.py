"""Independent geometry, certificates, source identity and streaming output."""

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
from unittest.mock import patch

import numpy as np

from array_audit import compare, diff, locate, main, snapshot_stamp


def oracle(a, b, c):
    """Enumerate all intersections of the original lines, without a hull."""

    def errors(candidate):
        return [
            (abs(Fraction(x)), abs(Fraction(x) - Fraction(y)))
            for x, y in zip(a.tolist(), candidate.tolist(), strict=True)
        ]

    lines = errors(b) + [(Fraction(0), Fraction(0))]
    slopes = {Fraction(0)}
    for (x, d), (y, e) in itertools.combinations(lines, 2):
        if x != y and (r := (d - e) / (x - y)) >= 0:
            slopes.add(r)
    policies = [(max(d - r * x for x, d in lines), r) for r in slopes]
    return [any(d > t + r * x for t, r in policies) for x, d in errors(c)]


class LocalizationTests(unittest.TestCase):
    def assert_geometry(self, a, b, c):
        expected = oracle(a, b, c)
        old = compare(a, b, frontier=True)
        result, mask = locate(old, a, c, return_mask=True, chunk_elements=2)
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(
            result["passed"], diff(old, compare(a, c, frontier=True))["passed"]
        )
        self.assertEqual(result["regressed_elements"], sum(expected))
        self.assertEqual(result, locate(old, a, c))
        json.dumps(result, allow_nan=False)
        for sample in result["diagnostics"]["first_failures"]:
            cert = sample["certificate"]
            t, r = Fraction(cert["atol"]), Fraction(cert["rtol"])
            self.assertGreaterEqual(min(t, r), 0)
            for x, y in zip(a.tolist(), b.tolist(), strict=True):
                self.assertLessEqual(
                    abs(Fraction(x) - Fraction(y)), t + r * abs(Fraction(x))
                )
            x, y = Fraction(sample["reference"]), Fraction(sample["candidate"])
            self.assertGreater(Fraction(cert["excess"]), 0)
            self.assertEqual(abs(y - x) - t - r * abs(x), Fraction(cert["excess"]))

    def test_intersections_and_certificates(self):
        rng = np.random.default_rng(625)
        for _ in range(35):
            abc = rng.integers(-20, 21, size=(3, 7))
            self.assert_geometry(*abc)
            self.assert_geometry(*(abc * np.exp2(rng.integers(-900, 901, size=(3, 7)))))

    def test_strict_on_interpolated_chord_and_horizontal_tail(self):
        a = np.array([1.0, 2.0, 2.0, 2.0, 3.0, 5.0, 6.0])
        b = np.array([2.0, 2.0, 2.0, 2.0, 5.0, 5.0, 6.0])
        c = np.array(
            [
                2.0,
                3.5,
                math.nextafter(3.5, 4),
                math.nextafter(3.5, 3),
                5.0,
                7.0,
                math.nextafter(8.0, 9),
            ]
        )
        self.assert_geometry(a, b, c)
        _, mask = locate(compare(a, b, frontier=True), a, c, return_mask=True)
        self.assertEqual(mask.tolist(), [False, False, True, False, False, False, True])

    def test_int64_limits_and_bool(self):
        x, y = np.iinfo("i8").min, np.iinfo("i8").max
        self.assert_geometry(
            *np.array([[x, y, 1, 0], [y, x + 1, 0, 8], [x, x, y, y]], dtype="i8")
        )
        z = 2**64 - 1
        self.assert_geometry(
            *np.array(
                [[z, z - 1, z - 2], [z - 1, z - 1, z - 2], [z - 1, z - 2, z]],
                dtype="u8",
            )
        )
        self.assert_geometry(*np.array([[False, True], [True, True], [True, False]]))

    def test_nonrepresentable_limits_and_overflow(self):
        h, t = float(np.finfo(float).max), math.ulp(0.0)
        self.assert_geometry(
            *np.array([[h, t, 0.0, 1.0], [-h, t, 0.0, 1.0], [h, h, t, 0.0]])
        )
        self.assert_geometry(*np.array([[0.0, t, h], [0.0, h, h], [t, -h, -h]]))
        self.assert_geometry(*np.array([[1.0], [-t], [-2 * t]]))
        self.assert_geometry(*np.array([[0.0, 1.0, t], [h, h, h], [h, -h, -h]]))
        self.assert_geometry(*np.array([[t, h], [0.0, h], [t, -h]]))

    def test_empty_scalar_and_perfect_baselines(self):
        for a in [
            np.ones(()),
            np.empty((0, 3)),
            np.arange(12.0).reshape(3, 4).T[:, ::-1],
        ]:
            old = compare(a, a, frontier=True)
            result, mask = locate(old, a, np.asarray(a + 1), return_mask=True)
            self.assertEqual(result["regressed_elements"], a.size)
            self.assertEqual(mask.shape, a.shape)
            self.assertEqual(mask.dtype, np.dtype(bool))
            self.assertTrue(mask.all())
            self.assertTrue(locate(old, a, a)["passed"])

    def test_inherited_region_mixed_dtype_and_nonfinite_policy(self):
        a = np.ones((5, 6), dtype=">f8")
        a[1, 2:4] = [np.nan, np.inf]
        old = compare(
            a,
            a,
            frontier=True,
            equal_nan=True,
            region=[[1, 4], [2, 5]],
            allow_mixed_float=True,
        )
        x = a.astype("<f8")
        x[0, 0] = 42
        c = x.astype("f4")
        c[2, 3] = 2
        report, mask = locate(old, x, c, return_mask=True, chunk_elements=1)
        self.assertEqual(np.argwhere(mask).tolist(), [[1, 1]])
        self.assertEqual(mask.shape, (3, 3))
        self.assertEqual(
            report["diagnostics"]["first_failures"][0]["coordinate"], [2, 3]
        )
        self.assertEqual(report, locate(old, x, c))
        c[1, 3] = -np.inf
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            locate(old, x, c)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            locate(compare(a, a, frontier=True), a, a)

    def test_trial_does_not_need_a_frontier(self):
        a = np.arange(1.0, 9.0)
        b = compare(a, a + 1, frontier=True)
        c = a + np.sqrt(a)
        with patch("array_audit.frontier.MAX_WITNESSES", 1):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                compare(a, c, frontier=True)
            self.assertEqual(locate(b, a, c)["regressed_elements"], 7)

    def test_incompatible_inputs_and_corruption(self):
        a = np.arange(4.0)
        base = compare(a, a, frontier=True)
        for source in [a.reshape(2, 2), a.astype("f4"), a + 1]:
            with self.assertRaises(ValueError):
                locate(base, source, source)
        with self.assertRaisesRegex(ValueError, "dtypes"):
            locate(base, a, a.astype("f4"))
        for kwargs in (
            {"return_mask": 1},
            {"failure_samples": 1001},
            {"chunk_elements": False},
        ):
            with self.assertRaises(ValueError):
                locate(base, a, a, **kwargs)
        base["equal_nan"] = True
        with self.assertRaisesRegex(ValueError, "modified"):
            locate(base, a, a)

    def test_mask_is_not_published_if_last_block_or_snapshot_fails(self):
        a = np.arange(20.0)
        old = compare(a, a, frontier=True)
        changed = a.copy()
        changed[-1] = 0
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            path = folder / "mask.npy"
            with self.assertRaisesRegex(ValueError, "logical reference"):
                locate(old, changed, a, chunk_elements=1, mask_path=path)
            self.assertEqual(list(folder.iterdir()), [])
            f = folder / "source.npy"
            np.save(f, a)
            original = snapshot_stamp(f)
            with patch(
                "array_audit.storage.snapshot_stamp",
                side_effect=[original, original, (*original, 1)],
            ):
                with self.assertRaisesRegex(ValueError, "changed"):
                    locate(old, f, a, mask_path=path)
            self.assertEqual(list(folder.iterdir()), [f])
            with self.assertRaises(FileExistsError):
                locate(old, f, a, mask_path=f)
            np.testing.assert_array_equal(np.load(f), a)

    def test_cli_streams_an_independent_npy_and_summary(self):
        def command(*args):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(list(map(str, args)))
            return code, out.getvalue(), err.getvalue()

        a = np.arange(24.0).reshape(2, 3, 4)
        c = a.copy()
        c[:, 1:, ::2] += 1
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            x, y, z, mask, old = (
                root / name
                for name in ["x.npy", "y.npy", "z.npy", "mask.npy", "old.json"]
            )
            for p, v in [(x, a), (y, a), (z, np.asfortranarray(c))]:
                np.save(p, v)
            code, body, err = command("record", x, y)
            self.assertEqual(code, 0, err)
            old.write_text(body)
            y.unlink()
            cmd = ["locate", old, x, z]
            code, body, err = command(
                *cmd, "--chunk-elements", 3, "--mask", mask, "--summary"
            )
            self.assertEqual(code, 1, err)
            self.assertIn("8/24", err)
            self.assertEqual(json.loads(body)["regressed_elements"], 8)
            np.testing.assert_array_equal(np.load(mask), a != c)
            self.assertEqual(command(*cmd, "--mask", mask)[0], 2)
            self.assertEqual(command(*cmd, "--mask", root / "wrong.txt")[0], 2)
            self.assertEqual(command("locate", old, x, x, "--format", "text")[0], 0)
            code, xml, _ = command(*cmd, "--format", "junit")
            self.assertEqual(code, 1)
            self.assertEqual(ET.fromstring(xml).attrib["failures"], "1")
