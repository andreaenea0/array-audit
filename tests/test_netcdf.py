"""Classic and HDF5-based NetCDF raw variable auditing (no CF decoding)."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from array_audit import compare

try:
    from scipy.io import netcdf_file
except ImportError:
    netcdf_file = None
try:
    import h5py
except ImportError:
    h5py = None


class NetCDFTests(unittest.TestCase):
    @unittest.skipIf(netcdf_file is None, "optional scipy absent")
    def test_classic_raw_roundtrip_and_region(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "a.nc"
            q = root / "b.npy"
            a = np.arange(48, dtype=">i2").reshape(3, 4, 4)
            b = a.copy()
            b[1, 2, 3] += 1
            np.save(q, b)
            with netcdf_file(p, "w", version=2) as f:
                for dim, n in zip(("z", "y", "x"), a.shape, strict=True):
                    f.createDimension(dim, n)
                v = f.createVariable("packed", "h", ("z", "y", "x"))
                v.scale_factor = 0.01
                v.add_offset = 200.0
                v[:] = a
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = compare(
                    p,
                    q,
                    reference_dataset="packed",
                    chunk_elements=3,
                    region=[[1, 3], [1, 4], [1, 4]],
                )
            self.assertFalse(any("mmap" in str(w.message) for w in caught))
            self.assertFalse(r["passed"])
            self.assertEqual(r["reference"]["format"], "netcdf_classic_raw")
            self.assertEqual(r["statistics"]["first_tolerance_mismatch"], [1, 2, 3])
            self.assertEqual(r["statistics"]["max_absolute_error"], 1)  # packed, not K

    @unittest.skipIf(h5py is None, "optional h5py absent")
    def test_nc_extension_hdf5(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.nc"
            q = Path(d) / "b.npy"
            x = np.arange(24, dtype="f4")
            with h5py.File(p, "w") as f:
                f["packed"] = x
            np.save(q, x)
            r = compare(p, q, reference_dataset="packed")
            self.assertTrue(r["passed"])
            self.assertEqual(r["reference"]["format"], "netcdf4_hdf5_raw")


if __name__ == "__main__":
    unittest.main()
