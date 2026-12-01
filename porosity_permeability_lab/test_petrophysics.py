"""Unit and smoke tests for petrophysics engine, visualizations, and Streamlit app."""

import math
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from petrophysics import (
    analyze_porosity,
    bulk_volume,
    classify_permeability,
    classify_porosity,
    darcy_expected_flow_rate,
    darcy_gas_permeability,
    darcy_liquid_permeability,
    generate_reference_core_dataset,
    kozeny_carman_permeability_md,
    simulate_klinkenberg_experiment,
    simulate_multipoint_darcy_test,
)
from visualizations import (
    render_3d_core_plug_plotly,
    render_darcy_core_flood_schematic_mpl,
    render_klinkenberg_plotly,
    render_multipoint_darcy_plotly,
    render_poroperm_crossplot_plotly,
    render_porosity_gauge_and_volumes_plotly,
    render_rock_microstructure_fig,
)


class TestPetrophysicsAndVisuals(unittest.TestCase):
    def test_porosity_equations(self):
        d, l = 4.0, 5.0
        vb = bulk_volume(d, l)
        expected_vb = math.pi * (d ** 2 / 4.0) * l
        self.assertAlmostEqual(vb, expected_vb, places=6)

        vp = 0.20 * vb
        res = analyze_porosity(d, l, vp, effective_pore_ratio=0.85)
        self.assertAlmostEqual(res.total_porosity_pct, 20.0, places=5)
        self.assertAlmostEqual(res.effective_porosity_pct, 17.0, places=5)
        self.assertAlmostEqual(res.grain_volume_cm3, vb - vp, places=5)
        self.assertTrue(res.is_physically_valid)
        self.assertEqual(res.classification.label, "Excellent")

    def test_porosity_classifications(self):
        self.assertEqual(classify_porosity(4.0).label, "Low")
        self.assertEqual(classify_porosity(8.0).label, "Low")
        self.assertEqual(classify_porosity(12.5).label, "Moderate")
        self.assertEqual(classify_porosity(17.5).label, "Good")
        self.assertEqual(classify_porosity(24.0).label, "Excellent")

    def test_darcy_liquid_and_multipoint_regression(self):
        d, l, mu, dp = 3.81, 5.08, 1.0, 2.0
        q = darcy_expected_flow_rate(250.0, mu, l, d, dp)
        liq = darcy_liquid_permeability(q, mu, l, d, p_inlet_atm=3.0, p_outlet_atm=1.0)
        self.assertAlmostEqual(liq.k_md, 250.0, places=4)
        self.assertAlmostEqual(liq.k_darcy, 0.25, places=6)
        self.assertEqual(classify_permeability(liq.k_md).label, "Good")

        mp = simulate_multipoint_darcy_test(
            true_k_md=250.0,
            viscosity_cp=mu,
            length_cm=l,
            diameter_cm=d,
            dp_points_atm=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            noise_pct=0.0,
        )
        self.assertAlmostEqual(mp.k_fitted_md, 250.0, places=3)
        self.assertAlmostEqual(mp.r_squared, 1.0, places=6)

    def test_gas_and_klinkenberg(self):
        d, l, mu_g = 3.81, 5.08, 0.0176
        klink = simulate_klinkenberg_experiment(
            k_inf_md=12.0,
            slip_factor_b_atm=1.5,
            p_mean_points_atm=np.array([1.2, 2.0, 4.0, 8.0]),
            viscosity_cp=mu_g,
            length_cm=l,
            diameter_cm=d,
            noise_pct=0.0,
        )
        self.assertAlmostEqual(klink.k_inf_md, 12.0, places=2)
        self.assertAlmostEqual(klink.slip_factor_b_atm, 1.5, places=2)
        self.assertAlmostEqual(klink.r_squared, 1.0, places=5)

        gas = darcy_gas_permeability(
            q_base_cm3_s=float(klink.df["Gas Flow Qb (cm³/s)"].iloc[0]),
            p_base_atm=1.0,
            viscosity_cp=mu_g,
            length_cm=l,
            diameter_cm=d,
            p1_atm=float(klink.df["P1 (atm)"].iloc[0]),
            p2_atm=float(klink.df["P2 (atm)"].iloc[0]),
        )
        self.assertGreater(gas.k_gas_md, 12.0)

    def test_kozeny_carman_and_visuals(self):
        k_kc = kozeny_carman_permeability_md(0.20, grain_diameter_um=120.0, tortuosity_factor=1.0)
        self.assertGreater(k_kc, 10.0)

        res = analyze_porosity(3.81, 5.08, 12.16, effective_pore_ratio=0.9)
        fig_thin = render_rock_microstructure_fig(res.total_porosity_pct, res.effective_porosity_pct, "Sandstone")
        self.assertIsNotNone(fig_thin)
        plt.close(fig_thin)

        fig_3d = render_3d_core_plug_plotly(3.81, 5.08, res.total_porosity_pct, res.effective_porosity_pct)
        self.assertGreaterEqual(len(fig_3d.data), 2)

        fig_gauge = render_porosity_gauge_and_volumes_plotly(res)
        self.assertEqual(len(fig_gauge.data), 4)

        fig_sch = render_darcy_core_flood_schematic_mpl(3.81, 5.08, 3.0, 1.0, 250.0, 0.5, "Liquid")
        self.assertIsNotNone(fig_sch)
        plt.close(fig_sch)

        mp = simulate_multipoint_darcy_test(250.0, 1.0, 5.08, 3.81, np.array([1.0, 2.0, 3.0]))
        fig_mp = render_multipoint_darcy_plotly(mp)
        self.assertEqual(len(fig_mp.data), 2)

        klink = simulate_klinkenberg_experiment(15.0, 1.0, np.array([1.5, 3.0, 6.0]), 0.0176, 5.08, 3.81)
        fig_kl = render_klinkenberg_plotly(klink)
        self.assertEqual(len(fig_kl.data), 3)

        df_ref = generate_reference_core_dataset()
        fig_pp = render_poroperm_crossplot_plotly(df_ref, 21.0, 250.0)
        self.assertGreater(len(fig_pp.data), 5)


if __name__ == "__main__":
    unittest.main()
