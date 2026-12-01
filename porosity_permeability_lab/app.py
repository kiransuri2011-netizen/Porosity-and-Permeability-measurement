"""
Applied Petroleum Engineering Interactive Laboratory
--------------------------------------------------
Topic: Porosity and Permeability Measurement in Porous Rocks Using Python
Tech Stack: Streamlit, NumPy, Pandas, Matplotlib, Plotly, SciPy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from petrophysics import (
    CORE_PRESETS,
    FLUID_PRESETS,
    analyze_porosity,
    classify_permeability,
    cross_sectional_area,
    darcy_expected_flow_rate,
    darcy_gas_permeability,
    darcy_liquid_permeability,
    fit_multipoint_darcy_df,
    flow_zone_indicator,
    generate_reference_core_dataset,
    kozeny_carman_permeability_md,
    reservoir_quality_index,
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

# ---------------------------------------------------------------------------
# Page Configuration & Custom Engineering UI Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Petrophysics Virtual Lab | Porosity & Permeability",
    page_icon="🪨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .lab-hero {
        background: linear-gradient(135deg, #0f172a 0%, #162447 55%, #0e3a53 100%);
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .lab-hero h1 {
        margin: 0;
        font-size: 1.68rem;
        color: #f8fafc;
        letter-spacing: -0.01em;
    }
    .lab-hero p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.86rem;
        color: #0f172a;
        margin-top: 0.25rem;
    }
    .formula-card {
        background-color: #131c31;
        border-left: 4px solid #06b6d4;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0 0.8rem 0;
    }
    div[data-testid="stMetric"] {
        background-color: #131c31;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "preset_name": "Berea Sandstone (Clean Reservoir)",
        "diameter_cm": 3.81,
        "length_cm": 5.08,
        "pore_volume_cm3": 12.16,
        "grain_volume_cm3": 45.75,
        "effective_ratio": 0.95,
        "porosity_input_mode": "Enter Pore Volume (Vg = Vb - Vp)",
        "k_active_md": 250.0,
        "ref_dataset": generate_reference_core_dataset(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(name: str) -> None:
    p = CORE_PRESETS[name]
    d = float(p["diameter_cm"])
    l = float(p["length_cm"])
    vp = float(p["pore_volume_cm3"])
    vb = np.pi * (d ** 2 / 4.0) * l
    vg = max(0.0, vb - vp)

    st.session_state["preset_name"] = name
    st.session_state["diameter_cm"] = round(d, 3)
    st.session_state["length_cm"] = round(l, 3)
    st.session_state["pore_volume_cm3"] = round(vp, 3)
    st.session_state["grain_volume_cm3"] = round(vg, 3)
    st.session_state["effective_ratio"] = float(p["effective_ratio"])
    st.session_state["k_active_md"] = float(p["ref_k_md"])


_init_state()


# ---------------------------------------------------------------------------
# Sidebar: Core Sample Library & Global Lab Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🧪 Core Plug Workbench")
    st.caption("Select a standard reservoir core plug or customize your own laboratory sample.")

    selected_preset = st.selectbox(
        "Core Sample Preset",
        options=list(CORE_PRESETS.keys()),
        index=list(CORE_PRESETS.keys()).index(st.session_state["preset_name"]),
    )
    if selected_preset != st.session_state["preset_name"]:
        _apply_preset(selected_preset)
        st.rerun()

    preset_info = CORE_PRESETS[selected_preset]
    st.info(f"**Lithology:** {preset_info['lithology']}\n\n{preset_info['description']}")

    if st.button("Reset to Preset Values", width="stretch"):
        _apply_preset(selected_preset)
        st.rerun()

    st.divider()
    st.markdown("### 📐 Quick Core Summary")
    quick_vb = np.pi * (st.session_state["diameter_cm"] ** 2 / 4.0) * st.session_state["length_cm"]
    quick_phi = (st.session_state["pore_volume_cm3"] / quick_vb) * 100.0 if quick_vb > 0 else 0.0
    st.write(f"- **Diameter (D):** `{st.session_state['diameter_cm']:.2f} cm`")
    st.write(f"- **Length (L):** `{st.session_state['length_cm']:.2f} cm`")
    st.write(f"- **Bulk Volume (Vb):** `{quick_vb:.2f} cm³`")
    st.write(f"- **Total Porosity (φ):** `{quick_phi:.2f} %`")
    st.write(f"- **Active Permeability (k):** `{st.session_state['k_active_md']:.2f} mD`")

    st.divider()
    st.caption("Applied Petroleum Engineering Practical • Python + Streamlit + SciPy + Plotly + Matplotlib")


# ---------------------------------------------------------------------------
# Main Header Banner
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="lab-hero">
        <h1>🪨 Porosity & Permeability Measurement in Porous Rocks</h1>
        <p>University-Level Applied Petroleum Engineering Virtual Core Laboratory — Core Sample Volumetrics, Darcy Core-Flooding, Klinkenberg Gas Slippage & Kozeny–Carman Synthesis</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_porosity, tab_perm, tab_synth, tab_report = st.tabs(
    [
        "1️⃣ Module 1: Porosity Lab (Core Sample)",
        "2️⃣ Module 2: Permeability Lab (Darcy's Law)",
        "3️⃣ Reservoir Synthesis (Poroperm & Kozeny–Carman)",
        "📋 Lab Report & Viva Guide",
    ]
)


# ===========================================================================
# MODULE 1: POROSITY MEASUREMENT (CORE SAMPLE METHOD)
# ===========================================================================

with tab_porosity:
    st.subheader("Module 1: Core Sample Porosity Measurement")
    st.markdown(
        "Measure **Bulk Volume ($V_b$)**, **Grain Volume ($V_g$)**, **Pore Volume ($V_p$)**, "
        "**Total Porosity ($\\phi_t$)**, and **Effective Porosity ($\\phi_e$)** for a cylindrical reservoir core plug."
    )

    col_in, col_res = st.columns([1.05, 1.35], gap="large")

    with col_in:
        st.markdown("#### 🎛️ Core Sample Parameters")

        input_mode = st.radio(
            "Volumetric Calculation Mode",
            options=[
                "Enter Pore Volume (Vg = Vb - Vp)",
                "Enter Both Grain & Pore Volume Independently",
            ],
            index=0 if st.session_state["porosity_input_mode"].startswith("Enter Pore") else 1,
            help="Choose whether Grain Volume is computed directly from Vg = Vb - Vp, or entered alongside Vp to check lab balance.",
        )
        st.session_state["porosity_input_mode"] = input_mode

        c1, c2 = st.columns(2)
        with c1:
            d_cm = st.number_input(
                "Core Diameter D (cm)",
                min_value=0.50,
                max_value=20.00,
                value=float(st.session_state["diameter_cm"]),
                step=0.05,
                format="%.2f",
            )
        with c2:
            l_cm = st.number_input(
                "Core Length L (cm)",
                min_value=0.50,
                max_value=40.00,
                value=float(st.session_state["length_cm"]),
                step=0.05,
                format="%.2f",
            )

        vb_live = np.pi * (d_cm ** 2 / 4.0) * l_cm

        if input_mode.startswith("Enter Pore"):
            vp_cm3 = st.number_input(
                "Pore Volume Vp (cm³)",
                min_value=0.0,
                max_value=float(max(vb_live * 1.1, 1.0)),
                value=float(min(st.session_state["pore_volume_cm3"], vb_live)),
                step=0.10,
                format="%.2f",
            )
            vg_cm3 = max(0.0, vb_live - vp_cm3)
            st.number_input(
                "Grain Volume Vg = Vb - Vp (cm³) [Auto-Calculated]",
                value=float(vg_cm3),
                format="%.2f",
                disabled=True,
            )
            enforce_vg = True
        else:
            c3, c4 = st.columns(2)
            with c3:
                vp_cm3 = st.number_input(
                    "Pore Volume Vp (cm³)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(st.session_state["pore_volume_cm3"]),
                    step=0.10,
                    format="%.2f",
                )
            with c4:
                vg_cm3 = st.number_input(
                    "Grain Volume Vg (cm³)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(st.session_state["grain_volume_cm3"]),
                    step=0.10,
                    format="%.2f",
                )
            enforce_vg = False

        eff_pct_slider = st.slider(
            "Interconnected (Effective) Pore Fraction (% of Total Vp)",
            min_value=10,
            max_value=100,
            value=int(round(st.session_state["effective_ratio"] * 100)),
            step=1,
            help="Fraction of total pore volume that is interconnected and contributes to fluid flow (φe = effective Vp / Vb).",
        )

        # Persist to session state
        st.session_state["diameter_cm"] = d_cm
        st.session_state["length_cm"] = l_cm
        st.session_state["pore_volume_cm3"] = vp_cm3
        st.session_state["grain_volume_cm3"] = vg_cm3
        st.session_state["effective_ratio"] = eff_pct_slider / 100.0

        por_res = analyze_porosity(
            diameter_cm=d_cm,
            length_cm=l_cm,
            pore_volume_cm3=vp_cm3,
            grain_volume_cm3=vg_cm3,
            effective_pore_ratio=eff_pct_slider / 100.0,
            enforce_vg_from_vb_minus_vp=enforce_vg,
        )

        # Governing Equations Card
        st.markdown(
            f"""
            <div class="formula-card">
            <b>Governing Core Equations:</b><br>
            • Bulk Volume: <code>Vb = π × (D² / 4) × L = {por_res.bulk_volume_cm3:.3f} cm³</code><br>
            • Total Porosity: <code>φ = (Vp / Vb) × 100 = {por_res.total_porosity_pct:.2f}%</code><br>
            • Grain Volume: <code>Vg = Vb - Vp = {por_res.grain_volume_cm3:.3f} cm³</code><br>
            • Effective Porosity: <code>φe = (Vp,eff / Vb) × 100 = {por_res.effective_porosity_pct:.2f}%</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not por_res.is_physically_valid:
            st.error(f"⚠️ Physical Validation Alert: {por_res.validation_message}")
        elif abs(por_res.volume_balance_residual_cm3) > 0.05:
            st.warning(f"ℹ️ Lab Balance Notice: {por_res.validation_message}")
        else:
            st.success(f"✅ {por_res.validation_message}")

    with col_res:
        st.markdown("#### 📊 Calculated Petrophysical Results")
        m1, m2, m3 = st.columns(3)
        m1.metric("Bulk Volume (Vb)", f"{por_res.bulk_volume_cm3:.2f} cm³", f"Area: {por_res.area_cm2:.2f} cm²")
        m2.metric("Grain Volume (Vg)", f"{por_res.grain_volume_cm3:.2f} cm³", f"{100.0 - por_res.total_porosity_pct:.1f}% matrix")
        m3.metric("Pore Volume (Vp)", f"{por_res.pore_volume_cm3:.2f} cm³", f"Eff: {por_res.effective_pore_volume_cm3:.2f} cm³")

        m4, m5, m6 = st.columns(3)
        m4.metric("Total Porosity (φt)", f"{por_res.total_porosity_pct:.2f} %")
        m5.metric(
            "Effective Porosity (φe)",
            f"{por_res.effective_porosity_pct:.2f} %",
            f"-{por_res.isolated_porosity_pct:.2f}% isolated",
            delta_color="off",
        )
        with m6:
            cls = por_res.classification
            st.markdown(
                f"""
                <div style="background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:0.65rem 0.9rem;">
                    <div style="font-size:0.82rem;color:#94a3b8;">Porosity Classification</div>
                    <span class="badge-pill" style="background:{cls.color_hex};">{cls.label}</span>
                    <div style="font-size:0.76rem;color:#cbd5e1;margin-top:0.3rem;">{cls.sub_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(f"**Engineering Interpretation:** {por_res.classification.reservoir_quality} (*Typical lithology: {por_res.classification.typical_lithology}*)")

        gauge_fig = render_porosity_gauge_and_volumes_plotly(por_res)
        st.plotly_chart(gauge_fig, width="stretch")

    st.divider()
    st.markdown("#### 🔬 Dynamic Rock Sample & Pore-Grain Visualization")
    st.caption(
        "Adjust **Diameter**, **Length**, **Pore Volume**, or **Effective Pore Fraction** above to watch both the "
        "2D rock thin-section microstructure and the 3D core plug update dynamically."
    )

    v1, v2 = st.columns([1.0, 1.15], gap="large")
    with v1:
        thin_fig = render_rock_microstructure_fig(
            total_porosity_pct=por_res.total_porosity_pct,
            effective_porosity_pct=por_res.effective_porosity_pct,
            lithology=str(preset_info["lithology"]),
        )
        st.pyplot(thin_fig, width="stretch")
    with v2:
        plug_3d = render_3d_core_plug_plotly(
            diameter_cm=por_res.diameter_cm,
            length_cm=por_res.length_cm,
            total_porosity_pct=por_res.total_porosity_pct,
            effective_porosity_pct=por_res.effective_porosity_pct,
        )
        st.plotly_chart(plug_3d, width="stretch")

    with st.expander("📖 Standard Reservoir Porosity Classification Scale"):
        scale_df = pd.DataFrame(
            [
                {"Total Porosity φ (%)": "< 5%", "Category": "Low (Negligible / Tight)", "Reservoir Potential": "Tight / non-commercial without fracturing"},
                {"Total Porosity φ (%)": "5% – 10%", "Category": "Low (Poor)", "Reservoir Potential": "Marginal storage; typical of tight gas / dense carbonates"},
                {"Total Porosity φ (%)": "10% – 15%", "Category": "Moderate (Fair)", "Reservoir Potential": "Moderate storage; commercial with sufficient permeability"},
                {"Total Porosity φ (%)": "15% – 20%", "Category": "Good", "Reservoir Potential": "Good conventional oil & gas reservoir quality"},
                {"Total Porosity φ (%)": "> 20%", "Category": "Excellent", "Reservoir Potential": "High-capacity conventional sandstone / chalk reservoir"},
            ]
        )
        st.dataframe(scale_df, width="stretch", hide_index=True)


# ===========================================================================
# MODULE 2: PERMEABILITY MEASUREMENT (DARCY'S LAW)
# ===========================================================================

with tab_perm:
    st.subheader("Module 2: Permeability Measurement via Darcy's Law")
    st.markdown(
        "Simulate steady-state **Liquid Core Flooding** and **Compressible Gas Permeametry (with Klinkenberg Slippage Correction)** "
        "using standard Darcy laboratory units ($\\text{cm}^3/\\text{s}$, $\\text{cP}$, $\\text{cm}$, $\\text{atm}$ $\\rightarrow$ $\\text{Darcy}$ & $\\text{mD}$)."
    )

    perm_submode = st.radio(
        "Select Laboratory Experiment Mode",
        options=[
            "Steady-State Liquid Permeameter (Darcy's Law)",
            "Gas Permeameter & Klinkenberg Slip Correction",
        ],
        horizontal=True,
    )

    # Core plug geometry sync option
    use_mod1_dims = st.checkbox(
        f"Sync Core Plug Dimensions with Module 1 (D = {st.session_state['diameter_cm']:.2f} cm, L = {st.session_state['length_cm']:.2f} cm)",
        value=True,
    )

    if use_mod1_dims:
        k_diam = st.session_state["diameter_cm"]
        k_len = st.session_state["length_cm"]
    else:
        dc1, dc2 = st.columns(2)
        k_diam = dc1.number_input("Core Diameter D (cm)", min_value=0.5, max_value=20.0, value=3.81, step=0.05, key="k_d")
        k_len = dc2.number_input("Core Length L (cm)", min_value=0.5, max_value=40.0, value=5.08, step=0.05, key="k_l")

    k_area = cross_sectional_area(k_diam)

    if perm_submode.startswith("Steady-State Liquid"):
        col_k_in, col_k_out = st.columns([1.0, 1.35], gap="large")

        with col_k_in:
            st.markdown("#### 💧 Liquid Core-Flood Controls")
            fluid_choice = st.selectbox(
                "Test Fluid",
                options=[
                    "Formation Brine (Water, 20 °C)",
                    "Light Crude Oil (35° API)",
                    "Medium Crude Oil (25° API)",
                    "Laboratory Kerosene / Mineral Oil",
                    "Custom Fluid",
                ],
            )
            default_mu = float(FLUID_PRESETS[fluid_choice]["viscosity_cp"])
            mu_cp = st.number_input(
                "Fluid Viscosity μ (cP)",
                min_value=0.05,
                max_value=500.0,
                value=default_mu,
                step=0.05,
                format="%.3f",
            )

            calc_direction = st.radio(
                "Experiment Calculation Direction",
                options=[
                    "Compute Permeability k from Measured Flow Rate Q",
                    "Simulate Flow Rate Q for Target Permeability k",
                ],
            )

            p_col1, p_col2 = st.columns(2)
            p1_atm = p_col1.number_input("Inlet Pressure P₁ (atm)", min_value=1.1, max_value=100.0, value=3.50, step=0.25)
            p2_atm = p_col2.number_input("Outlet Pressure P₂ (atm)", min_value=0.5, max_value=float(p1_atm - 0.1), value=1.00, step=0.25)
            dp_atm = p1_atm - p2_atm

            if calc_direction.startswith("Compute Permeability"):
                q_cm3_s = st.number_input(
                    "Measured Volumetric Flow Rate Q (cm³/s)",
                    min_value=0.0001,
                    max_value=200.0,
                    value=float(
                        round(
                            max(
                                0.001,
                                darcy_expected_flow_rate(st.session_state["k_active_md"], mu_cp, k_len, k_diam, dp_atm),
                            ),
                            4,
                        )
                    ),
                    step=0.05,
                    format="%.4f",
                )
            else:
                target_k = st.number_input(
                    "Target Core Permeability k (mD)",
                    min_value=0.01,
                    max_value=10000.0,
                    value=float(st.session_state["k_active_md"]),
                    step=5.0,
                    format="%.2f",
                )
                q_cm3_s = darcy_expected_flow_rate(target_k, mu_cp, k_len, k_diam, dp_atm)
                st.info(f"Simulated Steady-State Flow Rate: **Q = {q_cm3_s:.4f} cm³/s**")

            phi_eff_frac = max(0.01, (st.session_state["pore_volume_cm3"] * st.session_state["effective_ratio"]) / max(np.pi * (k_diam ** 2 / 4.0) * k_len, 1e-6))
            liq_res = darcy_liquid_permeability(
                flow_rate_cm3_s=q_cm3_s,
                viscosity_cp=mu_cp,
                length_cm=k_len,
                diameter_cm=k_diam,
                p_inlet_atm=p1_atm,
                p_outlet_atm=p2_atm,
                porosity_frac=phi_eff_frac,
            )
            st.session_state["k_active_md"] = liq_res.k_md

            st.markdown(
                f"""
                <div class="formula-card">
                <b>Darcy's Law (Linear Incompressible Flow):</b><br>
                <code>k (Darcy) = (Q × μ × L) / (A × ΔP)</code><br>
                <code>k = ({q_cm3_s:.4f} × {mu_cp:.3f} × {k_len:.2f}) / ({liq_res.area_cm2:.2f} × {dp_atm:.2f}) = {liq_res.k_darcy:.5f} D = {liq_res.k_md:.2f} mD</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_k_out:
            st.markdown("#### 📊 Darcy Permeability Output & Core-Flood Profile")
            km1, km2, km3 = st.columns(3)
            km1.metric("Permeability (mD)", f"{liq_res.k_md:.2f} mD", f"{liq_res.k_darcy:.4f} Darcy")
            km2.metric("Darcy Velocity (v = Q/A)", f"{liq_res.darcy_velocity_cm_s:.4f} cm/s", f"Pore vel: {liq_res.interstitial_velocity_cm_s:.4f} cm/s")
            with km3:
                kcls = liq_res.classification
                st.markdown(
                    f"""
                    <div style="background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:0.65rem 0.9rem;">
                        <div style="font-size:0.82rem;color:#94a3b8;">Permeability Class</div>
                        <span class="badge-pill" style="background:{kcls.color_hex};">{kcls.label}</span>
                        <div style="font-size:0.75rem;color:#cbd5e1;margin-top:0.3rem;">ΔP/L = {liq_res.pressure_gradient_atm_cm:.3f} atm/cm</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            sch_fig = render_darcy_core_flood_schematic_mpl(
                diameter_cm=k_diam,
                length_cm=k_len,
                p1_atm=p1_atm,
                p2_atm=p2_atm,
                k_md=liq_res.k_md,
                flow_rate_cm3_s=q_cm3_s,
                fluid_mode="Liquid",
            )
            st.pyplot(sch_fig, width="stretch")

        st.divider()
        st.markdown("#### 📈 Multi-Point Darcy Linearity Verification (SciPy Linear Regression)")
        st.caption(
            "In a real core-flooding lab, engineers measure flow rate $Q$ across multiple pressure drops $\\Delta P$ and fit "
            "the slope using linear regression to verify laminar Darcy flow ($R^2 \\approx 1$)."
        )

        mp_c1, mp_c2 = st.columns([0.95, 1.35], gap="large")
        with mp_c1:
            n_pts = st.slider("Number of Pressure Steps", min_value=4, max_value=12, value=6)
            dp_max = st.slider("Max Differential Pressure ΔP (atm)", min_value=1.0, max_value=15.0, value=5.0, step=0.5)
            noise_pct = st.slider("Simulated Lab Measurement Noise (%)", min_value=0.0, max_value=10.0, value=2.0, step=0.5)
            dp_grid = np.linspace(dp_max / n_pts, dp_max, n_pts)
            mp_fit = simulate_multipoint_darcy_test(
                true_k_md=liq_res.k_md,
                viscosity_cp=mu_cp,
                length_cm=k_len,
                diameter_cm=k_diam,
                dp_points_atm=dp_grid,
                noise_pct=noise_pct,
            )
            st.markdown("**Editable Lab Readings Table:** (edit values to test custom regression)")
            edited_mp = st.data_editor(
                mp_fit.df[["Run #", "Delta P (atm)", "Measured Flow Rate Q (cm³/s)"]],
                width="stretch",
                hide_index=True,
                key="mp_editor",
            )
            re_fit = fit_multipoint_darcy_df(edited_mp, mu_cp, k_len, k_diam)
            st.success(
                f"**Regression Permeability:** `{re_fit.k_fitted_md:.2f} mD` (`{re_fit.k_fitted_darcy:.4f} D`)  |  "
                f"**R² = `{re_fit.r_squared:.5f}`**"
            )

        with mp_c2:
            st.plotly_chart(render_multipoint_darcy_plotly(re_fit), width="stretch")

    else:
        # -------------------------------------------------------------------
        # Compressible Gas Permeability & Klinkenberg Effect
        # -------------------------------------------------------------------
        col_g_in, col_g_out = st.columns([1.0, 1.35], gap="large")

        with col_g_in:
            st.markdown("#### 💨 Gas Permeameter & Klinkenberg Controls")
            gas_choice = st.selectbox("Test Gas", options=["Nitrogen Gas (N₂, 20 °C)", "Helium Gas (He, 20 °C)"])
            mu_g = float(FLUID_PRESETS[gas_choice]["viscosity_cp"])
            mu_g = st.number_input("Gas Viscosity μg (cP)", min_value=0.005, max_value=0.1, value=mu_g, step=0.0005, format="%.4f")

            gp1, gp2 = st.columns(2)
            p1_g = gp1.number_input("Upstream Pressure P₁ (atm)", min_value=1.2, max_value=30.0, value=2.80, step=0.1)
            p2_g = gp2.number_input("Downstream Pressure P₂ (atm)", min_value=1.0, max_value=float(p1_g - 0.1), value=1.00, step=0.1)
            pb_atm = st.number_input("Reference Atmospheric Pressure Pb (atm)", min_value=0.8, max_value=1.2, value=1.00, step=0.01)

            k_true_inf = st.number_input(
                "True Absolute Permeability k∞ (mD) [for Gas Run Simulation]",
                min_value=0.05,
                max_value=2000.0,
                value=float(min(2000.0, max(0.05, st.session_state["k_active_md"]))),
                step=1.0,
                format="%.2f",
            )
            slip_b = st.slider(
                "Klinkenberg Slip Factor b (atm)",
                min_value=0.05,
                max_value=8.0,
                value=1.20 if k_true_inf < 20 else 0.35,
                step=0.05,
                help="Tighter rocks (smaller pore throats) exhibit stronger gas slippage and higher b.",
            )

            p_mean_single = 0.5 * (p1_g + p2_g)
            k_g_expected = k_true_inf * (1.0 + slip_b / p_mean_single)
            qb_sim = ((k_g_expected / 1000.0) * k_area * (p1_g ** 2 - p2_g ** 2)) / (2.0 * pb_atm * mu_g * k_len)

            qb_meas = st.number_input(
                "Measured Gas Flow Rate at Pb, Qb (cm³/s)",
                min_value=0.001,
                max_value=10000.0,
                value=float(round(qb_sim, 3)),
                step=0.5,
                format="%.3f",
            )

            gas_res = darcy_gas_permeability(
                q_base_cm3_s=qb_meas,
                p_base_atm=pb_atm,
                viscosity_cp=mu_g,
                length_cm=k_len,
                diameter_cm=k_diam,
                p1_atm=p1_g,
                p2_atm=p2_g,
            )

            st.markdown(
                f"""
                <div class="formula-card">
                <b>Compressible Gas Darcy & Klinkenberg Equations:</b><br>
                <code>kg (mD) = (2000 × Qb × Pb × μg × L) / (A × (P₁² - P₂²))</code><br>
                <code>kg = k∞ × (1 + b / P̄), where P̄ = (P₁ + P₂) / 2 = {gas_res.p_mean_atm:.2f} atm</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_g_out:
            gm1, gm2, gm3 = st.columns(3)
            gm1.metric("Apparent Gas Perm (kg)", f"{gas_res.k_gas_md:.2f} mD", f"At P̄ = {gas_res.p_mean_atm:.2f} atm")
            gm2.metric("Mean Pressure (P̄)", f"{gas_res.p_mean_atm:.2f} atm", f"1/P̄ = {gas_res.inv_p_mean_atm:.3f} atm⁻¹")
            gm3.metric("Gas Overestimation", f"+{((gas_res.k_gas_md / max(k_true_inf, 1e-6)) - 1.0) * 100:.1f}%", "Due to Klinkenberg slip")

            gas_sch = render_darcy_core_flood_schematic_mpl(
                diameter_cm=k_diam,
                length_cm=k_len,
                p1_atm=p1_g,
                p2_atm=p2_g,
                k_md=gas_res.k_gas_md,
                flow_rate_cm3_s=qb_meas,
                fluid_mode="Gas",
            )
            st.pyplot(gas_sch, width="stretch")

        st.divider()
        st.markdown("#### 📉 Multi-Pressure Klinkenberg Extrapolation ($k_g$ vs $1/\\bar{P}$)")
        p_means = np.array([1.25, 1.67, 2.20, 3.30, 5.00, 8.00])
        klink_fit = simulate_klinkenberg_experiment(
            k_inf_md=k_true_inf,
            slip_factor_b_atm=slip_b,
            p_mean_points_atm=p_means,
            viscosity_cp=mu_g,
            length_cm=k_len,
            diameter_cm=k_diam,
            p_base_atm=pb_atm,
        )
        st.session_state["k_active_md"] = klink_fit.k_inf_md

        kc1, kc2 = st.columns([0.95, 1.35], gap="large")
        with kc1:
            st.dataframe(klink_fit.df, width="stretch", hide_index=True)
            st.success(
                f"**Extrapolated Liquid Permeability ($k_\\infty$):** `{klink_fit.k_inf_md:.3f} mD`  \n"
                f"**Klinkenberg Slip Factor ($b$):** `{klink_fit.slip_factor_b_atm:.3f} atm`  |  **$R^2$:** `{klink_fit.r_squared:.4f}`"
            )
        with kc2:
            st.plotly_chart(render_klinkenberg_plotly(klink_fit), width="stretch")


# ===========================================================================
# MODULE 3: INTEGRATED RESERVOIR SYNTHESIS (POROPERM & KOZENY-CARMAN)
# ===========================================================================

with tab_synth:
    st.subheader("Module 3: Porosity–Permeability Synthesis & Kozeny–Carman Modeling")
    st.markdown(
        "Compare your active core plug against a multi-lithology reservoir core dataset using **SciPy semi-log regression**, "
        "the **Kozeny–Carman capillary-tube model**, **Reservoir Quality Index (RQI)**, and **Flow Zone Indicator (FZI)**."
    )

    active_phi_pct = (st.session_state["pore_volume_cm3"] / max(np.pi * (st.session_state["diameter_cm"] ** 2 / 4.0) * st.session_state["length_cm"], 1e-6)) * 100.0
    active_k_md = st.session_state["k_active_md"]
    active_phi_frac = max(1e-4, active_phi_pct / 100.0)
    active_rqi = float(reservoir_quality_index(active_k_md, active_phi_frac))
    active_fzi = float(flow_zone_indicator(active_rqi, active_phi_frac))

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Active Core Porosity (φ)", f"{active_phi_pct:.2f} %")
    sc2.metric("Active Core Permeability (k)", f"{active_k_md:.2f} mD")
    sc3.metric("Reservoir Quality Index (RQI)", f"{active_rqi:.4f} µm", "0.0314·√(k/φ)")
    sc4.metric("Flow Zone Indicator (FZI)", f"{active_fzi:.4f} µm", "Hydraulic flow unit metric")

    col_kc, col_plot = st.columns([0.85, 1.55], gap="large")

    with col_kc:
        st.markdown("#### ⚙️ Kozeny–Carman Model Controls")
        dg_um = st.slider("Mean Grain Diameter dg (µm)", min_value=15, max_value=500, value=120, step=5)
        tau_val = st.slider("Tortuosity Factor τ", min_value=0.5, max_value=5.0, value=1.2, step=0.1)
        kc_pred = float(kozeny_carman_permeability_md(active_phi_frac, dg_um, tau_val))
        st.info(
            f"**Kozeny–Carman Prediction at φ = {active_phi_pct:.2f}%:**\n\n"
            f"`k_KC = {kc_pred:.2f} mD`"
        )
        st.markdown(
            """
            <div class="formula-card">
            <b>Kozeny–Carman Equation:</b><br>
            <code>k = [dg² / (180 · τ)] · [φ³ / (1 - φ)²]</code><br>
            <b>Hydraulic Flow Units:</b><br>
            <code>RQI = 0.0314 · √(k / φ)</code><br>
            <code>FZI = RQI / [φ / (1 - φ)]</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_csv = st.file_uploader("Upload Custom Core Dataset (CSV)", type=["csv"])
        if uploaded_csv is not None:
            try:
                user_df = pd.read_csv(uploaded_csv)
                required_cols = {"Core ID", "Lithology", "Total Porosity (%)", "Permeability (mD)"}
                if required_cols.issubset(set(user_df.columns)):
                    if "RQI (µm)" not in user_df.columns:
                        phi_u = np.maximum(user_df["Total Porosity (%)"] / 100.0, 1e-4)
                        user_df["RQI (µm)"] = np.round(reservoir_quality_index(user_df["Permeability (mD)"], phi_u), 4)
                        user_df["FZI (µm)"] = np.round(flow_zone_indicator(user_df["RQI (µm)"], phi_u), 4)
                    st.session_state["ref_dataset"] = user_df
                    st.success("Loaded custom CSV core dataset!")
                else:
                    st.error(f"CSV must contain columns: {sorted(required_cols)}")
            except Exception as exc:
                st.error(f"Failed to read CSV: {exc}")

    with col_plot:
        fig_pp = render_poroperm_crossplot_plotly(
            df_cores=st.session_state["ref_dataset"],
            user_phi_pct=active_phi_pct,
            user_k_md=active_k_md,
            grain_diameter_um=float(dg_um),
            tortuosity_factor=float(tau_val),
        )
        st.plotly_chart(fig_pp, width="stretch")

    with st.expander("🗂️ Interactive Core Plug Dataset (Pandas DataFrame — Editable)"):
        edited_ref = st.data_editor(st.session_state["ref_dataset"], width="stretch", num_rows="dynamic")
        st.session_state["ref_dataset"] = edited_ref


# ===========================================================================
# TAB 4: LAB REPORT & UNIVERSITY VIVA NOTES
# ===========================================================================

with tab_report:
    st.subheader("📋 University Practical Lab Report & Viva Reference")

    final_por = analyze_porosity(
        diameter_cm=st.session_state["diameter_cm"],
        length_cm=st.session_state["length_cm"],
        pore_volume_cm3=st.session_state["pore_volume_cm3"],
        grain_volume_cm3=st.session_state["grain_volume_cm3"],
        effective_pore_ratio=st.session_state["effective_ratio"],
        enforce_vg_from_vb_minus_vp=st.session_state["porosity_input_mode"].startswith("Enter Pore"),
    )
    final_k_md = st.session_state["k_active_md"]
    final_k_cls = classify_permeability(final_k_md)

    report_df = pd.DataFrame(
        [
            {"Parameter": "Core Sample Preset / Label", "Value": st.session_state["preset_name"], "Unit": "—"},
            {"Parameter": "Core Diameter (D)", "Value": f"{final_por.diameter_cm:.3f}", "Unit": "cm"},
            {"Parameter": "Core Length (L)", "Value": f"{final_por.length_cm:.3f}", "Unit": "cm"},
            {"Parameter": "Cross-Sectional Area (A)", "Value": f"{final_por.area_cm2:.3f}", "Unit": "cm²"},
            {"Parameter": "Bulk Volume (Vb)", "Value": f"{final_por.bulk_volume_cm3:.3f}", "Unit": "cm³"},
            {"Parameter": "Grain Volume (Vg)", "Value": f"{final_por.grain_volume_cm3:.3f}", "Unit": "cm³"},
            {"Parameter": "Total Pore Volume (Vp)", "Value": f"{final_por.pore_volume_cm3:.3f}", "Unit": "cm³"},
            {"Parameter": "Effective Pore Volume (Vp,eff)", "Value": f"{final_por.effective_pore_volume_cm3:.3f}", "Unit": "cm³"},
            {"Parameter": "Total Porosity (φt)", "Value": f"{final_por.total_porosity_pct:.2f}", "Unit": "%"},
            {"Parameter": "Effective Porosity (φe)", "Value": f"{final_por.effective_porosity_pct:.2f}", "Unit": "%"},
            {"Parameter": "Porosity Classification", "Value": final_por.classification.sub_label, "Unit": "—"},
            {"Parameter": "Measured Permeability (k)", "Value": f"{final_k_md:.3f}", "Unit": "mD"},
            {"Parameter": "Permeability (Darcy)", "Value": f"{final_k_md / 1000.0:.5f}", "Unit": "D"},
            {"Parameter": "Permeability Classification", "Value": final_k_cls.label, "Unit": "—"},
        ]
    )

    st.dataframe(report_df, width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Lab Summary (CSV)",
            data=report_df.to_csv(index=False).encode("utf-8"),
            file_name="core_lab_summary.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        md_report = (
            f"# Applied Petroleum Engineering Lab Report\n"
            f"## Porosity & Permeability Core Analysis\n\n"
            f"- **Sample:** {st.session_state['preset_name']}\n"
            f"- **Dimensions:** D = {final_por.diameter_cm:.2f} cm, L = {final_por.length_cm:.2f} cm\n"
            f"- **Bulk Volume (Vb):** {final_por.bulk_volume_cm3:.3f} cm³\n"
            f"- **Grain Volume (Vg):** {final_por.grain_volume_cm3:.3f} cm³\n"
            f"- **Pore Volume (Vp):** {final_por.pore_volume_cm3:.3f} cm³\n"
            f"- **Total Porosity (φt):** {final_por.total_porosity_pct:.2f}% ({final_por.classification.sub_label})\n"
            f"- **Effective Porosity (φe):** {final_por.effective_porosity_pct:.2f}%\n"
            f"- **Absolute Permeability (k):** {final_k_md:.3f} mD ({final_k_cls.label})\n"
        )
        st.download_button(
            "⬇️ Download Lab Report (Markdown)",
            data=md_report.encode("utf-8"),
            file_name="core_lab_report.md",
            mime="text/markdown",
            width="stretch",
        )

    st.divider()
    st.markdown("#### 🎓 University Practical Viva Questions & Key Concepts")
    with st.expander("1. What is the difference between Total Porosity and Effective Porosity?"):
        st.write(
            "**Total porosity ($\\phi_t$)** includes *all* void space (interconnected + isolated/dead-end pores + clay-bound water), "
            "whereas **Effective porosity ($\\phi_e$)** accounts only for *interconnected* pores capable of transmitting reservoir fluids. "
            "In clean well-sorted sandstones, $\\phi_e \\approx \\phi_t$; in shaly sands or vuggy carbonates, $\\phi_e < \\phi_t$."
        )
    with st.expander("2. Why does gas permeability exceed liquid permeability in low-permeability cores?"):
        st.write(
            "Due to the **Klinkenberg (gas slippage) effect**: gas molecules have a mean free path comparable to small pore-throat radii, "
            "resulting in non-zero velocity at the pore wall. Plotting apparent gas permeability $k_g$ against $1/\\bar{P}$ and extrapolating "
            "to infinite mean pressure ($1/\\bar{P} \\to 0$) yields the true liquid-equivalent absolute permeability $k_\\infty$."
        )
    with st.expander("3. What are the assumptions and limitations of Darcy's Law?"):
        st.write(
            "Darcy's Law assumes steady-state, isothermal, single-phase, laminar flow ($Re < 1$), incompressible fluid (for the liquid form), "
            "and no rock–fluid chemical reaction. At high flow velocities, inertial turbulence causes **non-Darcy (Forchheimer)** deviations."
        )
    with st.expander("4. Can a rock have high porosity yet very low permeability?"):
        st.write(
            "Yes! **Shale, pumice, and chalk** can have high total porosity (20–40%) while having sub-milliDarcy permeability because the "
            "pores are either isolated or connected by nanometer-scale pore throats (high tortuosity and capillary resistance)."
        )
