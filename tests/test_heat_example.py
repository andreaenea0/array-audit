"""Keep the front-page example executable without the simulation inputs."""

import json
import unittest
from pathlib import Path

from array_audit import diff, recheck
from array_audit.view import render

DOCS = Path(__file__).resolve().parents[1] / "docs"


class HeatExampleTests(unittest.TestCase):
    def setUp(self):
        self.base, self.changed = [
            json.loads((DOCS / name).read_text(encoding="utf-8"))
            for name in ("heat.json", "changed.json")
        ]

    def test_same_summary_loses_a_tolerance_policy(self):
        self.assertEqual(self.base["statistics"], self.changed["statistics"])
        self.assertEqual(self.base["statistics"]["elements"], 8_388_608)
        self.assertEqual(self.base["diagnostics"]["failed_elements"], 7106)
        self.assertEqual(len(self.base["frontier"]["witnesses"]), 15)
        result = diff(self.base, self.changed)
        self.assertEqual(result["relation"], "regressed")
        loss = result["regression"]
        self.assertEqual(loss["gap"], "3/134217728")
        self.assertEqual(loss["binding_witness"]["coordinate"], [121, 120, 147])
        for policy in (dict(atol=1.8e-7, rtol=3e-7), loss["replay"]):
            self.assertTrue(recheck(self.base, **policy)["passed"])
            self.assertFalse(recheck(self.changed, **policy)["passed"])

    def test_downloadable_report_matches_saved_inputs(self):
        report = (DOCS / "heat.html").read_text(encoding="utf-8")
        self.assertEqual(report, render(self.base, self.changed) + "\n")
