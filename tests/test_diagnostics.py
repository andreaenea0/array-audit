"""Independent numerical and partitioning oracles for the diagnostic layer."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from array_audit import compare
from array_audit.diagnostics import LogicalHash, ulp_distance


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.a = Path(self.temp.name) / "a.npy"
        self.b = Path(self.temp.name) / "b.npy"

    def tearDown(self):
        self.temp.cleanup()

    def save(self, a, b):
        np.save(self.a, a)
        np.save(self.b, b)

    def test_hash_canonical_endian_and_nan_payload(self):
        bits = np.array(
            [
                0,
                0x8000000000000000,
                0x7FF8000000000001,
                0xFFF8000000000002,
                0x7FF0000000000000,
            ],
            dtype="<u8",
        )
        x = bits.view("<f8")
        swapped = x.byteswap().view(">f8")
        a = LogicalHash(x.dtype, x.shape)
        a.update(x[:2])
        a.update(x[2:])
        b = LogicalHash(swapped.dtype, swapped.shape)
        b.update(swapped)
        self.assertEqual(a.hexdigest(), b.hexdigest())
        x2 = x.copy()
        x2.view("<u8")[1] = 0
        c = LogicalHash(x2.dtype, x2.shape)
        c.update(x2)
        self.assertNotEqual(a.hexdigest(), c.hexdigest())
        self.save(x, x2)
        r = compare(self.a, self.b, equal_nan=True)
        self.assertTrue(r["passed"])
        self.assertNotEqual(
            r["diagnostics"]["logical_bit_sha256"]["reference"],
            r["diagnostics"]["logical_bit_sha256"]["candidate"],
        )

    def test_hash_shape_and_dtype_binding(self):
        x = np.array([0, 1, 2, 3], dtype="u1")
        hs = []
        for a in (x, x.reshape(2, 2), x.view("i1")):
            h = LogicalHash(a.dtype, a.shape)
            h.update(a.ravel())
            hs.append(h.hexdigest())
        self.assertEqual(len(set(hs)), 3)

    def test_logical_order(self):
        a = np.arange(108, dtype=np.int32).reshape(3, 6, 6)
        self.save(a, np.asfortranarray(a))
        r = compare(self.a, self.b, chunk_elements=7)
        self.assertEqual(
            r["diagnostics"]["logical_bit_sha256"]["reference"],
            r["diagnostics"]["logical_bit_sha256"]["candidate"],
        )
        self.assertNotEqual(r["reference"]["sha256"], r["candidate"]["sha256"])
        self.assertEqual(r, compare(self.a, self.b, chunk_elements=29))

    def test_ulp_signed_zero_and_subnormal(self):
        for dt in (np.float16, np.float32, np.float64):
            tiny = np.nextafter(dt(0), dt(1), dtype=dt)
            x = np.array([-tiny, -0.0, 0.0, tiny, dt(1)], dtype=dt)
            y = np.array(
                [tiny, 0.0, tiny, -tiny, np.nextafter(dt(1), dt(2), dtype=dt)], dtype=dt
            )
            self.assertEqual(ulp_distance(x, y).tolist(), [2, 0, 1, 2, 1])
            self.assertEqual(ulp_distance(y, x).tolist(), [2, 0, 1, 2, 1])

    def test_ulp_integer_order_oracle_random(self):
        rng = np.random.default_rng(42)
        for dt in (np.float16, np.float32, np.float64):
            size = np.dtype(dt).itemsize
            u = np.dtype("u" + str(size))
            maxu = np.iinfo(u).max
            x = rng.integers(0, maxu, 4096, dtype=u).view(dt)
            y = rng.integers(0, maxu, 4096, dtype=u).view(dt)
            valid = np.isfinite(x) & np.isfinite(y)
            x, y = x[valid], y[valid]
            sign = 1 << (8 * size - 1)

            def key(n, sign=sign):
                return sign - (n & (sign - 1)) if n & sign else sign + (n & (sign - 1))

            oracle = [
                abs(key(int(i)) - key(int(j)))
                for i, j in zip(x.view(u), y.view(u), strict=True)
            ]
            self.assertEqual(ulp_distance(x, y).tolist(), oracle)
            self.assertEqual(
                ulp_distance(
                    x.byteswap().view(np.dtype(dt).newbyteorder(">")),
                    y.byteswap().view(np.dtype(dt).newbyteorder(">")),
                ).tolist(),
                oracle,
            )

    def test_ulp_max_through_receipt(self):
        v = np.finfo(np.float64).max
        self.save(np.array([0.0, -v, np.nan]), np.array([0.0, +v, np.nan]))
        r = compare(self.a, self.b, equal_nan=True, chunk_elements=1)["diagnostics"]
        self.assertEqual(r["max_finite_ulp_distance"], 2 * 0x7FEFFFFFFFFFFFFF)
        self.assertEqual(r["first_max_finite_ulp_coordinate"], [1])

    def test_failure_run_crosses_chunks(self):
        a = np.zeros((4, 5), dtype="f4")
        b = a.copy()
        b.flat[[0, 1, 4, 5, 6, 7, 10, 11, 12, 16, 19]] = 1
        self.save(a, b)
        r = compare(self.a, self.b, chunk_elements=1)["diagnostics"]
        self.assertEqual(r["c_order_failure_runs"], 5)
        self.assertEqual(r["longest_c_order_failure_run"], 4)
        self.assertEqual(r["longest_c_order_failure_run_start"], [0, 4])
        self.assertEqual(r["failure_bounds_inclusive"], {"min": [0, 0], "max": [3, 4]})
        for limit in (2, 3, 7, 20):
            self.assertEqual(
                r, compare(self.a, self.b, chunk_elements=limit)["diagnostics"]
            )

    def test_nonfinite_samples_valid_json(self):
        import json

        self.save(
            np.array([np.nan, np.inf, -np.inf, 0.0]), np.array([1.0, -np.inf, 3.0, 1.0])
        )
        r = compare(self.a, self.b, failure_samples=3)
        self.assertEqual(
            r["diagnostics"]["first_failures"],
            [
                {"coordinate": [0], "reference": "NaN", "candidate": 1.0},
                {"coordinate": [1], "reference": "+Infinity", "candidate": "-Infinity"},
                {"coordinate": [2], "reference": "-Infinity", "candidate": 3.0},
            ],
        )
        json.dumps(r, allow_nan=False)
        self.assertEqual(
            compare(self.a, self.b, failure_samples=0)["diagnostics"]["first_failures"],
            [],
        )

    def test_scalar_empty_diagnostics(self):
        for a, b in [
            (np.array(1.0), np.array(2.0)),
            (np.empty((0, 3)), np.empty((0, 3))),
        ]:
            self.save(a, b)
            r = compare(self.a, self.b)["diagnostics"]
            if a.size:
                self.assertEqual(r["failure_bounds_inclusive"], {"min": [], "max": []})
                self.assertEqual(r["longest_c_order_failure_run_start"], [])
            else:
                self.assertIsNone(r["failure_bounds_inclusive"])
                self.assertIsNone(r["max_finite_ulp_distance"])
                self.assertEqual(r["failed_elements"], 0)

    def test_spatial_random_independent_oracle(self):
        rng = np.random.default_rng(1974)
        for shape in ((3, 7), (4, 5, 9), (2, 3, 4, 5)):
            a = rng.integers(-10, 10, size=shape, dtype="i8")
            b = a.copy()
            for chance in (0.03, 0.3, 0.95):
                b = a + (rng.random(shape) < chance)
                self.save(a, b)
                f = np.flatnonzero(a.ravel() != b.ravel()).tolist()
                groups = []
                for idx in f:
                    if not groups or idx != groups[-1][-1] + 1:
                        groups.append([idx])
                    else:
                        groups[-1].append(idx)
                r = compare(self.a, self.b, chunk_elements=1, failure_samples=20)[
                    "diagnostics"
                ]
                self.assertEqual(r["c_order_failure_runs"], len(groups))
                self.assertEqual(r["failed_elements"], len(f))
                if groups:
                    longest = max(groups, key=len)
                    self.assertEqual(r["longest_c_order_failure_run"], len(longest))
                    self.assertEqual(
                        r["longest_c_order_failure_run_start"],
                        list(np.unravel_index(longest[0], shape)),
                    )
                    points = np.argwhere(a != b)
                    self.assertEqual(
                        r["failure_bounds_inclusive"],
                        {
                            "min": points.min(axis=0).tolist(),
                            "max": points.max(axis=0).tolist(),
                        },
                    )
                for n in (3, 17, 1000):
                    self.assertEqual(
                        r,
                        compare(self.a, self.b, chunk_elements=n, failure_samples=20)[
                            "diagnostics"
                        ],
                    )

    def test_cross_format_logical_fingerprint(self):
        try:
            import h5py
            import zarr
        except ImportError:
            self.skipTest("optional formats missing")
        x = np.arange(64, dtype="f4").reshape(4, 4, 4)
        x.flat[1] = np.float32(-0.0)
        x.view("u4").flat[7] = 0x7FC00007
        np.save(self.a, x)
        h5 = Path(self.temp.name) / "x.h5"
        zs = Path(self.temp.name) / "x.zarr"
        with h5py.File(h5, "w") as f:
            f.create_dataset("x", data=x, compression="gzip")
        zarr.create_array(store=str(zs), data=x, chunks=(3, 2, 4))
        for b, key in ((h5, "x"), (zs, None)):
            r = compare(
                self.a, b, candidate_dataset=key, equal_nan=True, chunk_elements=3
            )
            self.assertTrue(r["passed"])
            d = r["diagnostics"]["logical_bit_sha256"]
            self.assertEqual(d["reference"], d["candidate"])


if __name__ == "__main__":
    unittest.main()
