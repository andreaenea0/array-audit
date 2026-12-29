"""Cross-format and bounded-block checks; optional packages skip when absent."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from array_audit import compare, locate
from array_audit.storage import _c_order_slices

try:
    import h5py
except ImportError:
    h5py = None
try:
    import zarr
except ImportError:
    zarr = None


class Slices(unittest.TestCase):
    def test_partition_c_order_and_bound(self):
        for shape in [(), (0, 3), (2, 0), (1,), (2, 9), (3, 5, 7), (2, 2, 10, 4)]:
            x = np.arange(np.prod(shape, dtype=int)).reshape(shape)
            for limit in [1, 2, 3, 7, 17, 1000]:
                chunks = [
                    np.asarray(x[i]).ravel() for i in _c_order_slices(shape, limit)
                ]
                self.assertTrue(all(c.size <= limit for c in chunks))
                np.testing.assert_array_equal(
                    np.concatenate(chunks) if chunks else [], x.ravel()
                )


class Formats(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.x = np.arange(2 * 5 * 17, dtype=np.float64).reshape(2, 5, 17)
        self.y = self.x.copy()
        self.y[0, 2, 15] += 0.125
        self.y[1, 3, 16] -= 0.5
        self.a = self.root / "a.npy"
        self.b = self.root / "b.npy"
        np.save(self.a, self.x)
        np.save(self.b, self.y)

    def tearDown(self):
        self.temp.cleanup()

    def check(self, path, selector):
        baseline = compare(self.b, self.b, frontier=True)
        result, mask = locate(
            baseline,
            path,
            self.a,
            reference_dataset=selector,
            chunk_elements=7,
            return_mask=True,
        )
        self.assertEqual(result["regressed_elements"], 2)
        np.testing.assert_array_equal(mask, self.x != self.y)
        if path.is_dir():
            with self.assertRaisesRegex(ValueError, "outside"):
                locate(
                    baseline,
                    path,
                    self.a,
                    reference_dataset=selector,
                    mask_path=path / "mask.npy",
                )
        expected = compare(self.a, self.b, atol=0.25)
        actual = compare(
            self.a, path, candidate_dataset=selector, atol=0.25, chunk_elements=7
        )
        self.assertEqual(expected["statistics"], actual["statistics"])
        self.assertEqual(
            actual,
            compare(
                self.a, path, candidate_dataset=selector, atol=0.25, chunk_elements=29
            ),
        )
        self.assertFalse(actual["passed"])
        self.assertEqual(actual["statistics"]["first_tolerance_mismatch"], [1, 3, 16])

    @unittest.skipIf(h5py is None, "optional h5py absent")
    def test_hdf5_cross_format(self):
        path = self.root / "b.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset(
                "output/field", data=self.y, chunks=(1, 2, 6), compression="gzip"
            )
        self.check(path, "output/field")
        r = compare(path, self.b, reference_dataset="/output/field")
        self.assertTrue(r["passed"])
        self.assertEqual(
            r["reference"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
        )

    @unittest.skipIf(h5py is None, "optional h5py absent")
    def test_hdf5_scalar_empty_and_integer(self):
        path = self.root / "b.h5"
        with h5py.File(path, "w") as f:
            f["scalar"] = np.array(2, np.uint64)
            f["empty"] = np.empty((0, 4), dtype=np.float32)
            f["unsigned"] = np.array([2**64 - 1, 0], np.uint64)
        for key, x in [
            ("scalar", np.array(3, np.uint64)),
            ("empty", np.empty((0, 4), np.float32)),
            ("unsigned", np.array([2**64 - 2, 2**64 - 1], np.uint64)),
        ]:
            np.save(self.a, x)
            r = compare(self.a, path, candidate_dataset=key, chunk_elements=1)
            if key == "empty":
                self.assertTrue(r["passed"])
            elif key == "scalar":
                self.assertEqual(r["statistics"]["first_exact_mismatch"], [])
            else:
                self.assertEqual(r["statistics"]["max_absolute_error"], 2**64 - 1)

    @unittest.skipIf(h5py is None, "optional h5py absent")
    def test_hdf5_bad_selectors(self):
        path = self.root / "b.h5"
        with h5py.File(path, "w") as f:
            f["x"] = self.y
            f["soft"] = h5py.SoftLink("/x")
            f["external"] = h5py.ExternalLink("missing.h5", "/x")
            f.create_group("group")
        for selector in (None, "missing", "soft", "external", "group", "../x"):
            with self.subTest(selector=selector), self.assertRaises(ValueError):
                compare(self.a, path, candidate_dataset=selector)

    @unittest.skipIf(h5py is None, "optional h5py absent")
    def test_hdf5_external_storage_virtual(self):
        path = self.root / "b.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset(
                "ext",
                shape=(1,),
                dtype="f8",
                external=[(str(self.root / "raw.dat"), 0, 8)],
            )
            layout = h5py.VirtualLayout(shape=(1,), dtype="f8")
            layout[:] = h5py.VirtualSource("missing.h5", "/x", shape=(1,))
            f.create_virtual_dataset("virtual", layout)
        for key in ("ext", "virtual"):
            with self.assertRaises(ValueError):
                compare(self.a, path, candidate_dataset=key)

    @unittest.skipIf(zarr is None, "optional zarr absent")
    def test_zarr_cross_format_v2_v3(self):
        for version in (2, 3):
            path = self.root / f"b{version}.zarr"
            group = zarr.open_group(str(path), mode="w", zarr_format=version)
            group.create_array("output/field", data=self.y, chunks=(1, 2, 6))
            self.check(path, "output/field")
            r = compare(path, self.b, reference_dataset="/output/field")
            self.assertTrue(r["passed"])
            self.assertEqual(
                r["reference"]["sha256_scope"], "relative_names_and_file_sha256"
            )

    @unittest.skipIf(zarr is None, "optional zarr absent")
    def test_zarr_root_array_and_copies(self):
        path = self.root / "b.zarr"
        zarr.create_array(store=str(path), data=self.y, chunks=(1, 2, 6))
        self.check(path, None)
        import shutil

        other = self.root / "copy.zarr"
        shutil.copytree(path, other)
        r = compare(path, other)
        self.assertTrue(r["passed"])
        self.assertEqual(r["reference"]["sha256"], r["candidate"]["sha256"])
        (other / "extra.txt").write_text("extra container content")
        r = compare(path, other)
        self.assertTrue(r["passed"])
        self.assertNotEqual(r["reference"]["sha256"], r["candidate"]["sha256"])

    @unittest.skipIf(zarr is None, "optional zarr absent")
    def test_zarr_nested_symlink_rejected(self):
        path = self.root / "b.zarr"
        zarr.create_array(store=str(path), data=self.y, chunks=(1, 2, 6))
        try:
            (path / "external").symlink_to(self.a)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(ValueError):
            compare(self.a, path)

    @unittest.skipIf(h5py is None or zarr is None, "optional formats absent")
    def test_hdf5_zarr_nonfinite(self):
        x = np.array([np.nan, np.inf, -np.inf, 0, -0.0, 3.0])
        y = np.array([np.nan, np.inf, np.inf, -0.0, 0.0, 3.1])
        a, b = self.root / "a.h5", self.root / "b.zarr"
        with h5py.File(a, "w") as f:
            f["x"] = x
        zarr.create_array(store=str(b), data=y, chunks=(2,))
        np.save(self.a, x)
        np.save(self.b, y)
        r = compare(a, b, reference_dataset="x", equal_nan=True, chunk_elements=2)
        self.assertEqual(
            r["statistics"], compare(self.a, self.b, equal_nan=True)["statistics"]
        )

    @unittest.skipIf(h5py is None, "optional h5py absent")
    def test_cli_mixed_formats(self):
        path = self.root / "b.h5"
        with h5py.File(path, "w") as f:
            f["x"] = self.y
        args = [
            sys.executable,
            "-m",
            "array_audit",
            str(self.a),
            str(path),
            "--candidate-dataset",
            "x",
            "--atol",
            "1",
        ]
        r = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["passed"])
        r = subprocess.run(args[:5], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
