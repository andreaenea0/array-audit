"""Numerical checks for the bundled experiment and the standalone 2-D report."""

import contextlib
import io
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import numpy as np

from array_audit import compare, diff, locate, main, recheck
from array_audit.demo import decode_mixed, membrane_fields
from array_audit.view.location import render_location


def payload(document):
    return json.loads(document.rsplit("mountLocation(", 1)[1].split(");", 1)[0])


class MapTests(unittest.TestCase):
    def test_membrane_counts_and_checked_in_report(self):
        a, b, c = membrane_fields()
        old = compare(a, b, frontier=True)
        result, mask = locate(old, a, c, return_mask=True)
        self.assertEqual(result["regressed_elements"], 2060)
        self.assertEqual(np.count_nonzero(abs(b - a) < abs(c - a)), 10940)
        self.assertGreater(np.linalg.norm(b - a) / np.linalg.norm(c - a), 8)
        self.assertGreater(abs(b - a).max() / abs(c - a).max(), 16)
        policy = dict(atol=1e-7, rtol=0.0005)
        self.assertTrue(recheck(old, **policy)["passed"])
        self.assertEqual(
            compare(a, c, **policy)["diagnostics"]["failed_elements"], 1964
        )
        self.assertTrue(mask[64, 3])
        saved = Path(__file__).resolve().parents[1] / "docs" / "index.html"
        html = saved.read_text(encoding="utf-8")
        data = payload(html)
        self.assertTrue(data["membrane"])
        self.assertEqual(
            [[i, j] for i, j, _, _ in data["cells"]], np.argwhere(mask).tolist()
        )
        # libm can change last bits of the mode without changing the map.
        for filename in ["arithmetic.js", "location.js"]:
            self.assertIn(
                files("array_audit.view")
                .joinpath(filename)
                .read_text(encoding="utf-8"),
                html,
            )

    def test_demo_matches_rebuilt_report_and_cli(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "wave"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["demo", "--membrane", "--out", str(folder)]), 0)
            x, c = folder / "reference.npy", folder / "fixed.npy"
            old = folder / "fp16.json"
            (folder / "fp16.npy").unlink()
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(
                    main(["locate", str(old), str(x), str(c), "--format", "html"]), 1
                )
            rec = json.loads(old.read_bytes())
            words = np.load(folder / "words.npy")
            selector = np.load(folder / "selector.npy")
            mixed = decode_mixed(words, selector)
            self.assertEqual(8 * (words.nbytes + selector.nbytes), 17 * mixed.size)
            self.assertEqual(
                diff(rec, compare(x, mixed, frontier=True))["relation"], "improved"
            )
            self.assertTrue(locate(rec, x, mixed)["passed"])
            self.assertEqual(
                payload((folder / "map.html").read_text(encoding="utf-8"))["restored"],
                [str(float(w)) for w in mixed[np.load(folder / "loss.npy")]],
            )
            _, html = render_location(rec, x, c, membrane=True)
            self.assertEqual(
                html + "\n", (folder / "map.html").read_text(encoding="utf-8")
            )
            self.assertEqual(
                payload(html)["cells"], payload(stream.getvalue())["cells"]
            )
            self.assertEqual(np.count_nonzero(np.load(folder / "loss.npy")), 2060)

    def test_map_region_coordinates_and_limits(self):
        x = np.arange(80.0).reshape(8, 10)
        x[1, 2] = np.nan
        c = x.copy()
        c[2, 4:7] = 9
        old = compare(x, x, frontier=True, equal_nan=True, region=[[1, 4], [2, 8]])
        r, html = render_location(old, x, c, chunk_elements=1)
        self.assertEqual(render_location(old, x, c), (r, html))
        data = payload(html)
        self.assertEqual(data["offsets"], [1, 2])
        self.assertEqual(data["cells"][0], [1, 2, "24.0", "9.0"])
        self.assertEqual(data["context"][0][0], -2048)
        with patch("array_audit.view.location.MAX_CELLS", 2):
            with self.assertRaisesRegex(ValueError, "--mask"):
                render_location(old, x, c)
            self.assertEqual(locate(old, x, c)["regressed_elements"], 3)
        flat = np.ones(1)
        with self.assertRaisesRegex(ValueError, "2-D"):
            render_location(compare(flat, flat, frontier=True), flat, flat)

    @unittest.skipUnless(
        shutil.which("node"), "Node is optional for browser arithmetic tests"
    )
    def test_browser_uses_exact_bits_for_select_and_replay(self):
        t = math.ulp(0.0)
        batches = []
        for a, b, c in [
            (
                np.array([[2**64 - 2]], dtype="u8"),
                np.array([[2**64 - 1]], dtype="u8"),
                np.array([[2**64 - 4]], dtype="u8"),
            ),
            (np.array([[1.0]]), np.array([[-t]]), np.array([[-2 * t]])),
            (
                np.array([[-1.0, 3.0, 5.0]]),
                np.array([[-3.0, 3.0, 9.0]]),
                np.array([[-3.0, 6.5, 9.0]]),
            ),
            (np.zeros((2, 2)), np.zeros((2, 2)), np.eye(2)),
            membrane_fields(),
        ]:
            old = compare(a, b, frontier=True)
            _, doc = render_location(old, a, c)
            data = payload(doc)
            policies = []
            for r in [0.0, 0.00047, 0.0005, 0.001, 0.5, 1.0]:
                atol = recheck(old, rtol=r)["minimum_atol"]
                expected = compare(a, c, atol=atol, rtol=r)["diagnostics"][
                    "failed_elements"
                ]
                policies.append([atol, r, expected])
            batches.append([data, policies])
        root = files("array_audit.view")
        code = "".join(
            root.joinpath(name).read_text(encoding="utf-8")
            for name in ("arithmetic.js", "location.js")
        )
        code += """
const assert = require('node:assert/strict');
const batches = JSON.parse(require("fs").readFileSync(0,"utf8"));
for (const [i,[data,policies]] of batches.entries()) {
  const cells=readCells(data), v=data.points.map(p=>({x:BigInt(p.x),d:BigInt(p.d)}));
  if(!v.length || v[0].x) v.unshift({x:0n,d:0n});
  for (const [a,r,n] of policies) assert.equal(selectedCells(cells,a,r).length,n);
  for(const p of cells) {
    const [n,d]=allowance(v,p.x);
    assert.ok(p.d*d>n);
    const replay=replayCell(data,v,p);
    if(i===1) assert.equal(replay,null);
    else {
      assert.ok(replay);
      assert.ok(query(data,...replay).passed);
      assert.equal(selectedCells([p],...replay).length,1);
    }
  }
}
"""
        subprocess.run(
            ["node", "-e", code], input=json.dumps(batches), text=True, check=True
        )
