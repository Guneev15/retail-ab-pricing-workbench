"""Unit tests for Omnichannel A/B Pricing Experiment Workbench."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_generator import generate_ab_sessions
from src.experiment import (
    analyze_ab_metrics,
    check_srm,
    generate_decision,
    inject_simulated_srm,
    recompute_profit_with_shipping_cost,
    required_sample_size,
    segment_breakdown,
)


class TestRetailABWorkbench(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.df = generate_ab_sessions(
            output_dir=Path(cls._tmpdir.name), n_sessions=24000, seed=42
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_determinism_and_srm_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp2:
            df2 = generate_ab_sessions(output_dir=Path(tmp2), n_sessions=24000, seed=42)
            pd.testing.assert_frame_equal(self.df, df2)

        self.assertEqual(len(self.df), 24000)
        srm = check_srm(self.df)
        self.assertFalse(srm["srm_detected"])
        self.assertGreater(srm["p_value"], 0.10)

        # Simulated SRM bug must trigger SRM detection
        buggy = inject_simulated_srm(self.df)
        srm_bug = check_srm(buggy)
        self.assertTrue(srm_bug["srm_detected"])
        self.assertLess(srm_bug["p_value"], 0.01)

    def test_headline_and_heterogeneous_segment_effects(self) -> None:
        metrics = analyze_ab_metrics(self.df).set_index("Metric")
        # AOV should increase significantly
        self.assertGreater(metrics.loc["Average Order Value (AOV)", "Abs Lift"], 5.0)
        self.assertTrue(metrics.loc["Average Order Value (AOV)", "Significant"])

        seg = segment_breakdown(self.df).set_index("Segment")
        # Repeat segments profit significantly; New Mobile loses profit significantly
        self.assertGreater(seg.loc["Desktop | Repeat", "Profit/Sess Lift ($)"], 0.5)
        self.assertTrue(seg.loc["Desktop | Repeat", "Profit Significant"])
        self.assertGreater(seg.loc["Mobile | Repeat", "Profit/Sess Lift ($)"], 0.1)
        self.assertLess(seg.loc["Mobile | New", "Profit/Sess Lift ($)"], -0.05)

    def test_power_calculator_and_shipping_sensitivity(self) -> None:
        res_small_mde = required_sample_size(baseline_cr=0.05, mde_rel=0.05, alpha=0.05, power=0.80)
        res_large_mde = required_sample_size(baseline_cr=0.05, mde_rel=0.15, alpha=0.05, power=0.80)
        self.assertGreater(res_small_mde["n_per_variant"], res_large_mde["n_per_variant"])
        self.assertEqual(res_small_mde["total_sample_size"], res_small_mde["n_per_variant"] * 2)

        # Higher carrier shipping cost should lower average net profit per session
        high_ship = recompute_profit_with_shipping_cost(self.df, carrier_shipping_cost=11.0)
        low_ship = recompute_profit_with_shipping_cost(self.df, carrier_shipping_cost=5.5)
        self.assertLess(high_ship["net_profit"].mean(), low_ship["net_profit"].mean())

    def test_decision_engine(self) -> None:
        srm_ok = check_srm(self.df)
        metrics = analyze_ab_metrics(self.df)
        seg = segment_breakdown(self.df)
        dec = generate_decision(srm_ok, metrics, seg)
        self.assertEqual(dec["decision"], "TARGETED ROLLOUT")
        self.assertIn("Desktop | Repeat", dec["target_segments"])

        # SRM failure must block launch -> DO NOT SHIP
        srm_bad = check_srm(inject_simulated_srm(self.df))
        dec_bad = generate_decision(srm_bad, metrics, seg)
        self.assertEqual(dec_bad["decision"], "DO NOT SHIP")


if __name__ == "__main__":
    unittest.main()
