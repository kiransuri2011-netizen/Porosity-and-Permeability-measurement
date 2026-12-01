"""
Visualization Builders (Matplotlib & Plotly)
--------------------------------------------
Dynamic rock pore-grain microstructure rendering, 3D core plug geometry,
Darcy core-flood schematic & pressure profile, Klinkenberg & Poroperm plots.
"""

from __future__ import annotations

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap
from plotly.subplots import make_subplots
from scipy import ndimage

from petrophysics import (
    KlinkenbergFit,
    MultiPointDarcyFit,
    PorosityResult,
    fit_poroperm_semilog,
    kozeny_carman_permeability_md,
    pressure_profile_across_core,
)


# ---------------------------------------------------------------------------
# Module 1 Visualizations
# ---------------------------------------------------------------------------

def render_rock_microstructure_fig(
    total_porosity_pct: float,
    effective_porosity_pct: float,
    lithology: str = "Sandstone",
    seed: int = 2026,
) -> plt.Figure:
    """
    Generate a dynamic 2D pore-grain thin-section visualization using a
    multi-scale Gaussian random field (SciPy ndimage) calibrated to the exact
    target total and effective porosity percentages.
    """
    n = 260
    rng = np.random.default_rng(seed)

    # Multi-scale random field creates realistic grain + pore throat morphology
    base_noise = rng.normal(0.0, 1.0, (n, n))
    coarse = ndimage.gaussian_filter(base_noise, sigma=7.5, mode="wrap")
    medium = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (n, n)), sigma=3.2, mode="wrap")
    fine = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (n, n)), sigma=1.2, mode="wrap")
    field = 0.62 * coarse + 0.28 * medium + 0.10 * fine

    phi_t = float(np.clip(total_porosity_pct, 0.0, 99.0)) / 100.0
    phi_e = float(np.clip(effective_porosity_pct, 0.0, total_porosity_pct)) / 100.0

    # Threshold field so exact fraction phi_t of pixels represent pore space
    if phi_t <= 0.001:
        pore_mask = np.zeros((n, n), dtype=bool)
    else:
        thresh = np.quantile(field, phi_t)
        pore_mask = field <= thresh

    # Separate pores into interconnected (1) vs isolated (2)
    # 0 = Solid rock grain, 1 = Connected effective pore, 2 = Isolated dead-end pore
    labeled, num_features = ndimage.label(pore_mask)
    state = np.zeros((n, n), dtype=np.int32)

    if num_features > 0 and phi_t > 0.001:
        # Sort pore clusters by size (largest clusters form connected flow backbone)
        sizes = np.bincount(labeled.ravel())[1:]
        order = np.argsort(sizes)[::-1] + 1
        target_eff_pixels = int(round(phi_e * n * n))

        eff_mask = np.zeros((n, n), dtype=bool)
        accum = 0
        for cid in order:
            c_mask = labeled == cid
            c_size = int(c_mask.sum())
            if accum < target_eff_pixels:
                if accum + c_size <= target_eff_pixels or accum == 0:
                    eff_mask |= c_mask
                    accum += c_size
                else:
                    # Partially trim smallest included cluster edge to match phi_e closely
                    needed = target_eff_pixels - accum
                    coords = np.argwhere(c_mask)
                    # Keep pixels closest to cluster centroid / largest field depth
                    vals = field[c_mask]
                    keep_idx = np.argsort(vals)[:needed]
                    sel = coords[keep_idx]
                    eff_mask[sel[:, 0], sel[:, 1]] = True
                    accum += needed
                    break

        if phi_e <= 0.001:
            eff_mask[:] = False

        iso_mask = pore_mask & (~eff_mask)
        state[eff_mask] = 1
        state[iso_mask] = 2

    # Add subtle grain texture variation on solid matrix (values 0.0..0.35 in float RGB)
    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    # Build crisp RGB image for realistic mineral grains + glowing pores
    rgb = np.zeros((n, n, 3), dtype=np.float32)

    # Grain shading from field gradient + lithology tint
    grain_shade = (field - field.min()) / (field.max() - field.min() + 1e-9)
    if "Limestone" in lithology or "Carbonate" in lithology:
        base_grain = np.array([0.52, 0.50, 0.45])
    elif "Shaly" in lithology:
        base_grain = np.array([0.42, 0.39, 0.35])
    else:
        base_grain = np.array([0.62, 0.50, 0.35])

    solid = state == 0
    for ch in range(3):
        rgb[:, :, ch] = np.where(solid, np.clip(base_grain[ch] * (0.72 + 0.45 * grain_shade), 0.15, 0.88), 0.0)

    # Grain boundaries (subtle dark rim around mineral grains)
    eroded_solid = ndimage.binary_erosion(solid, iterations=1)
    grain_edge = solid & (~eroded_solid)
    rgb[grain_edge] *= 0.65

    # Interconnected (Effective) Pores -> Cyan-Blue saturated channels
    eff = state == 1
    rgb[eff, 0] = 0.05
    rgb[eff, 1] = 0.72
    rgb[eff, 2] = 0.92

    # Isolated Pores -> Warm Amber trapped pockets
    iso = state == 2
    rgb[iso, 0] = 0.96
    rgb[iso, 1] = 0.62
    rgb[iso, 2] = 0.12

    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])

    # Scale bar (500 um)
    bar_len = int(n * 0.22)
    ax.plot([16, 16 + bar_len], [n - 16, n - 16], color="white", lw=3)
    ax.text(16 + bar_len / 2, n - 24, "500 µm", color="white", fontsize=8.5, ha="center", fontweight="bold")

    # Legend patches
    legend_handles = [
        patches.Patch(facecolor=tuple(base_grain), edgecolor="#94a3b8", label=f"Solid Grains ({100 - total_porosity_pct:.1f}%)"),
        patches.Patch(facecolor=(0.05, 0.72, 0.92), edgecolor="white", label=f"Effective Pores ({effective_porosity_pct:.1f}%)"),
        patches.Patch(facecolor=(0.96, 0.62, 0.12), edgecolor="white", label=f"Isolated Pores ({max(0.0, total_porosity_pct - effective_porosity_pct):.1f}%)"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=3,
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#334155",
        fontsize=8.2,
    )
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")

    ax.set_title(
        f"Simulated Core Thin-Section ({lithology})\n"
        f"Total φ = {total_porosity_pct:.2f}%  |  Effective φe = {effective_porosity_pct:.2f}%",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(1.5)

    fig.tight_layout()
    return fig


def render_3d_core_plug_plotly(
    diameter_cm: float,
    length_cm: float,
    total_porosity_pct: float,
    effective_porosity_pct: float,
    seed: int = 12,
) -> go.Figure:
    """
    Build an interactive 3D cylindrical core plug sized dynamically to D & L,
    filled with pore points proportional to Total and Effective porosity.
    """
    r = max(diameter_cm / 2.0, 0.1)
    L = max(length_cm, 0.2)

    theta = np.linspace(0, 2 * np.pi, 48)
    z_grid = np.linspace(0, L, 20)
    theta_m, z_m = np.meshgrid(theta, z_grid)
    x_cyl = r * np.cos(theta_m)
    y_cyl = r * np.sin(theta_m)

    fig = go.Figure()

    # Translucent outer core cylinder
    fig.add_trace(
        go.Surface(
            x=x_cyl,
            y=y_cyl,
            z=z_m,
            colorscale=[[0, "#94a3b8"], [1, "#cbd5e1"]],
            opacity=0.20,
            showscale=False,
            name="Core Bulk Matrix",
            hoverinfo="skip",
        )
    )

    # Top and bottom end rings
    for z_end in (0.0, L):
        fig.add_trace(
            go.Scatter3d(
                x=r * np.cos(theta),
                y=r * np.sin(theta),
                z=np.full_like(theta, z_end),
                mode="lines",
                line=dict(color="#38bdf8", width=3),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Volumetric pore nodes inside the cylinder scaled with porosity
    rng = np.random.default_rng(seed)
    n_pores = int(np.clip(round(total_porosity_pct * 18), 10, 650))
    n_eff = int(round(n_pores * (effective_porosity_pct / max(total_porosity_pct, 1e-6))))
    n_eff = min(n_eff, n_pores)

    u = rng.uniform(0, 1, n_pores)
    rad = r * 0.90 * np.sqrt(u)
    ang = rng.uniform(0, 2 * np.pi, n_pores)
    px = rad * np.cos(ang)
    py = rad * np.sin(ang)
    pz = rng.uniform(0.04 * L, 0.96 * L, n_pores)

    if n_eff > 0:
        fig.add_trace(
            go.Scatter3d(
                x=px[:n_eff],
                y=py[:n_eff],
                z=pz[:n_eff],
                mode="markers",
                marker=dict(size=4.2, color="#06b6d4", opacity=0.88),
                name=f"Effective Pores ({effective_porosity_pct:.1f}%)",
            )
        )
    if n_pores - n_eff > 0:
        fig.add_trace(
            go.Scatter3d(
                x=px[n_eff:],
                y=py[n_eff:],
                z=pz[n_eff:],
                mode="markers",
                marker=dict(size=3.8, color="#f59e0b", opacity=0.85),
                name=f"Isolated Pores ({max(0.0, total_porosity_pct - effective_porosity_pct):.1f}%)",
            )
        )

    max_dim = max(diameter_cm, length_cm)
    fig.update_layout(
        title=dict(
            text=f"3D Core Plug Geometry (D = {diameter_cm:.2f} cm, L = {length_cm:.2f} cm)",
            font=dict(size=14, color="#f8fafc"),
        ),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        height=430,
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, x=0.02, bgcolor="rgba(15,23,42,0.75)"),
        scene=dict(
            xaxis=dict(title="X (cm)", backgroundcolor="#0f172a", gridcolor="#1e293b", range=[-max_dim * 0.65, max_dim * 0.65]),
            yaxis=dict(title="Y (cm)", backgroundcolor="#0f172a", gridcolor="#1e293b", range=[-max_dim * 0.65, max_dim * 0.65]),
            zaxis=dict(title="Length Z (cm)", backgroundcolor="#0f172a", gridcolor="#1e293b", range=[0, max(L * 1.05, 1.0)]),
            aspectmode="data",
        ),
    )
    return fig


def render_porosity_gauge_and_volumes_plotly(res: PorosityResult) -> go.Figure:
    """Create a side-by-side Porosity Classification Gauge and Volume Partition Bar."""
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "indicator"}, {"type": "xy"}]],
        column_widths=[0.48, 0.52],
        subplot_titles=("Total Porosity Classification", "Core Bulk Volume Partition (cm³)"),
    )

    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=res.total_porosity_pct,
            number={"suffix": "%", "font": {"size": 30, "color": "#f8fafc"}},
            delta={
                "reference": res.effective_porosity_pct,
                "increasing": {"color": "#f59e0b"},
                "valueformat": ".2f",
                "suffix": "% Δ(φt - φe)",
            },
            gauge={
                "axis": {"range": [0, 40], "tickcolor": "#cbd5e1"},
                "bar": {"color": res.classification.color_hex, "thickness": 0.32},
                "bgcolor": "#1e293b",
                "steps": [
                    {"range": [0, 10], "color": "rgba(239, 68, 68, 0.25)"},
                    {"range": [10, 15], "color": "rgba(234, 179, 8, 0.25)"},
                    {"range": [15, 20], "color": "rgba(34, 197, 94, 0.25)"},
                    {"range": [20, 40], "color": "rgba(6, 182, 212, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#38bdf8", "width": 3},
                    "thickness": 0.8,
                    "value": res.effective_porosity_pct,
                },
            },
        ),
        row=1,
        col=1,
    )

    categories = ["Solid Grains (Vg)", "Effective Pores (Vp,eff)", "Isolated Pores (Vp,iso)"]
    values = [max(0.0, res.grain_volume_cm3), max(0.0, res.effective_pore_volume_cm3), max(0.0, res.isolated_pore_volume_cm3)]
    colors = ["#94a3b8", "#06b6d4", "#f59e0b"]

    for name, val, col in zip(categories, values, colors):
        fig.add_trace(
            go.Bar(
                name=name,
                x=["Core Volume"],
                y=[val],
                marker_color=col,
                text=[f"{val:.2f} cm³"],
                textposition="inside",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        barmode="stack",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0.48),
        yaxis=dict(title="Volume (cm³)", gridcolor="#1e293b"),
    )
    return fig


# ---------------------------------------------------------------------------
# Module 2 Visualizations (Darcy Permeameter & Pressure Profile)
# ---------------------------------------------------------------------------

def render_darcy_core_flood_schematic_mpl(
    diameter_cm: float,
    length_cm: float,
    p1_atm: float,
    p2_atm: float,
    k_md: float,
    flow_rate_cm3_s: float,
    fluid_mode: str = "Liquid",
) -> plt.Figure:
    """
    Draw a laboratory Hassler Core-Holder schematic (top) paired with the
    analytical axial pressure profile P(x) along the core plug (bottom).
    """
    fig, (ax_sch, ax_p) = plt.subplots(
        2, 1, figsize=(8.0, 5.8), dpi=135, gridspec_kw={"height_ratios": [1.05, 1.15]}
    )
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax_sch, ax_p):
        ax.set_facecolor("#0f172a")

    # --- Top Panel: Permeameter / Hassler Core Holder Schematic ---
    ax_sch.set_xlim(-1.8, length_cm + 1.8)
    ax_sch.set_ylim(-1.6, 1.6)
    ax_sch.axis("off")

    half_h = min(0.85, max(0.35, 0.2 * diameter_cm))
    # Confining sleeve
    sleeve = patches.FancyBboxPatch(
        (-0.15, -half_h - 0.18),
        length_cm + 0.30,
        2 * half_h + 0.36,
        boxstyle="round,pad=0.04",
        facecolor="#1e293b",
        edgecolor="#64748b",
        linewidth=1.6,
    )
    ax_sch.add_patch(sleeve)

    # Porous Rock Core Plug
    core = patches.Rectangle(
        (0.0, -half_h),
        length_cm,
        2 * half_h,
        facecolor="#786855",
        edgecolor="#cbd5e1",
        linewidth=1.5,
        hatch="..",
    )
    ax_sch.add_patch(core)

    # Inlet & outlet flow pipes
    ax_sch.plot([-1.4, 0.0], [0, 0], color="#38bdf8", lw=5)
    ax_sch.plot([length_cm, length_cm + 1.4], [0, 0], color="#22d3ee", lw=5)

    # Streamlines inside core
    for y_off in np.linspace(-half_h * 0.65, half_h * 0.65, 4):
        ax_sch.annotate(
            "",
            xy=(length_cm * 0.90, y_off),
            xytext=(length_cm * 0.10, y_off),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6, alpha=0.85),
        )

    # Pressure gauges P1 and P2
    ax_sch.text(
        -0.95,
        0.58,
        f"Inlet P₁\n{p1_atm:.2f} atm",
        color="#f8fafc",
        fontsize=9,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1d4ed8", edgecolor="#60a5fa"),
    )
    ax_sch.text(
        length_cm + 0.95,
        0.58,
        f"Outlet P₂\n{p2_atm:.2f} atm",
        color="#f8fafc",
        fontsize=9,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0e7490", edgecolor="#22d3ee"),
    )

    # Dimension & Output Callouts
    ax_sch.annotate(
        "",
        xy=(length_cm, -half_h - 0.38),
        xytext=(0.0, -half_h - 0.38),
        arrowprops=dict(arrowstyle="<->", color="#cbd5e1", lw=1.3),
    )
    ax_sch.text(
        length_cm / 2.0,
        -half_h - 0.62,
        f"Core Length L = {length_cm:.2f} cm  |  D = {diameter_cm:.2f} cm  |  Q = {flow_rate_cm3_s:.4f} cm³/s",
        color="#e2e8f0",
        fontsize=8.8,
        ha="center",
    )
    ax_sch.set_title(
        f"Darcy Core-Flood Permeameter Schematic ({fluid_mode}) — Calculated k = {k_md:.2f} mD",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=6,
    )

    # --- Bottom Panel: Axial Pressure Distribution P(x) ---
    x, p_liq, p_gas = pressure_profile_across_core(length_cm, p1_atm, p2_atm)
    if fluid_mode == "Liquid":
        ax_p.plot(x, p_liq, color="#38bdf8", lw=2.8, label="Liquid P(x): Linear Gradient")
        ax_p.plot(x, p_gas, color="#64748b", lw=1.4, ls="--", label="Isothermal Gas P(x) (Reference)")
        ax_p.fill_between(x, p2_atm, p_liq, color="#38bdf8", alpha=0.14)
    else:
        ax_p.plot(x, p_gas, color="#22d3ee", lw=2.8, label="Compressible Gas P(x): Parabolic √(P₁² - (P₁²-P₂²)·x/L)")
        ax_p.plot(x, p_liq, color="#64748b", lw=1.4, ls="--", label="Incompressible Liquid P(x) (Reference)")
        ax_p.fill_between(x, p2_atm, p_gas, color="#22d3ee", alpha=0.14)

    ax_p.set_xlabel("Axial Distance along Core Plug, x (cm)", color="#cbd5e1", fontsize=9.2)
    ax_p.set_ylabel("Pore Pressure P(x) (atm)", color="#cbd5e1", fontsize=9.2)
    ax_p.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_p.grid(True, color="#1e293b", linestyle="--", alpha=0.8)
    for spine in ax_p.spines.values():
        spine.set_edgecolor("#334155")
    leg = ax_p.legend(facecolor="#1e293b", edgecolor="#334155", fontsize=8.3, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")

    fig.tight_layout()
    return fig


def render_multipoint_darcy_plotly(fit: MultiPointDarcyFit) -> go.Figure:
    """Plot Multi-Point Darcy flow rate Q vs Pressure Drop Delta P with SciPy linear fit."""
    dp = fit.df["Delta P (atm)"].to_numpy(dtype=float)
    q = fit.df["Measured Flow Rate Q (cm³/s)"].to_numpy(dtype=float)

    dp_line = np.linspace(0.0, float(np.max(dp)) * 1.05, 50)
    q_line = fit.slope_q_per_dp * dp_line + fit.intercept_q

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dp,
            y=q,
            mode="markers",
            name="Lab Measurements",
            marker=dict(size=10, color="#38bdf8", line=dict(width=1.5, color="#f8fafc")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dp_line,
            y=q_line,
            mode="lines",
            name=f"SciPy Fit (k = {fit.k_fitted_md:.2f} mD, R² = {fit.r_squared:.4f})",
            line=dict(color="#22c55e", width=2.5, dash="dash"),
        )
    )
    fig.update_layout(
        title=dict(text="Multi-Point Darcy Linearity Verification (Q vs ΔP)", font=dict(color="#f8fafc", size=14)),
        xaxis=dict(title="Differential Pressure ΔP = P₁ - P₂ (atm)", gridcolor="#1e293b"),
        yaxis=dict(title="Flow Rate Q (cm³/s)", gridcolor="#1e293b"),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        height=390,
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(15,23,42,0.75)"),
    )
    return fig


def render_klinkenberg_plotly(klink: KlinkenbergFit) -> go.Figure:
    """Plot Apparent Gas Permeability kg vs 1/P_mean with Klinkenberg intercept k_inf."""
    inv_p = klink.df["1 / P̄ (1/atm)"].to_numpy(dtype=float)
    kg = klink.df["Apparent kg (mD)"].to_numpy(dtype=float)

    x_line = np.linspace(0.0, float(np.max(inv_p)) * 1.1, 50)
    y_line = klink.k_inf_md + klink.slope * x_line

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=inv_p,
            y=kg,
            mode="markers",
            name="Measured Gas Permeability (kg)",
            marker=dict(size=10, color="#f59e0b", line=dict(width=1.5, color="#f8fafc")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=f"Klinkenberg Fit (k∞ = {klink.k_inf_md:.3f} mD, b = {klink.slip_factor_b_atm:.2f} atm)",
            line=dict(color="#06b6d4", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[klink.k_inf_md],
            mode="markers+text",
            text=[f"k∞ = {klink.k_inf_md:.2f} mD"],
            textposition="middle right",
            marker=dict(size=13, symbol="star", color="#22c55e"),
            name="True Liquid Permeability (1/P̄ → 0)",
        )
    )

    fig.update_layout(
        title=dict(text="Klinkenberg Gas Slippage Correction (kg vs 1/P̄)", font=dict(color="#f8fafc", size=14)),
        xaxis=dict(title="Reciprocal Mean Pressure, 1 / P̄ (atm⁻¹)", gridcolor="#1e293b", rangemode="tozero"),
        yaxis=dict(title="Apparent Permeability kg (mD)", gridcolor="#1e293b", rangemode="tozero"),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        height=390,
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(15,23,42,0.75)"),
    )
    return fig


# ---------------------------------------------------------------------------
# Module 3 Visualization (Porosity-Permeability Cross-Plot & Kozeny-Carman)
# ---------------------------------------------------------------------------

def render_poroperm_crossplot_plotly(
    df_cores: pd.DataFrame,
    user_phi_pct: float,
    user_k_md: float,
    grain_diameter_um: float = 120.0,
    tortuosity_factor: float = 1.0,
) -> go.Figure:
    """
    Create semi-log Porosity (%) vs Permeability (mD) cross-plot with:
    - Reference multi-lithology core plugs
    - SciPy semi-log empirical regression line
    - Theoretical Kozeny-Carman model curve
    - Active student core plug highlighted as a star
    """
    fig = go.Figure()

    for lith, grp in df_cores.groupby("Lithology"):
        fig.add_trace(
            go.Scatter(
                x=grp["Total Porosity (%)"],
                y=grp["Permeability (mD)"],
                mode="markers",
                name=lith,
                marker=dict(size=9, opacity=0.82, line=dict(width=1, color="#0f172a")),
                customdata=np.stack([grp["Core ID"], grp["RQI (µm)"], grp["FZI (µm)"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + str(lith) + ")<br>"
                    "Porosity: %{x:.2f}%<br>"
                    "Permeability: %{y:.2f} mD<br>"
                    "RQI: %{customdata[1]:.3f} µm | FZI: %{customdata[2]:.3f} µm<extra></extra>"
                ),
            )
        )

    # Empirical SciPy semi-log fit
    phi_vals = df_cores["Total Porosity (%)"].to_numpy(dtype=float)
    k_vals = df_cores["Permeability (mD)"].to_numpy(dtype=float)
    slope, intercept, r2 = fit_poroperm_semilog(phi_vals, k_vals)

    phi_grid = np.linspace(max(1.0, float(phi_vals.min()) * 0.8), min(38.0, float(phi_vals.max()) * 1.05), 100)
    k_emp = 10.0 ** (slope * phi_grid + intercept)
    fig.add_trace(
        go.Scatter(
            x=phi_grid,
            y=k_emp,
            mode="lines",
            name=f"Empirical Fit (log₁₀k = {slope:.3f}φ + {intercept:.2f}, R²={r2:.2f})",
            line=dict(color="#eab308", width=2.2, dash="dash"),
        )
    )

    # Kozeny-Carman theoretical curve
    k_kc = kozeny_carman_permeability_md(phi_grid / 100.0, grain_diameter_um, tortuosity_factor)
    fig.add_trace(
        go.Scatter(
            x=phi_grid,
            y=k_kc,
            mode="lines",
            name=f"Kozeny–Carman (dg={grain_diameter_um:.0f} µm, τ={tortuosity_factor:.1f})",
            line=dict(color="#38bdf8", width=2.6),
        )
    )

    # User's active core plug
    fig.add_trace(
        go.Scatter(
            x=[user_phi_pct],
            y=[max(user_k_md, 1e-3)],
            mode="markers+text",
            text=["Active Core Sample"],
            textposition="top center",
            marker=dict(size=16, symbol="star", color="#22c55e", line=dict(width=1.5, color="#f8fafc")),
            name="Your Active Core Sample",
        )
    )

    fig.update_layout(
        title=dict(text="Reservoir Porosity–Permeability (Poroperm) Cross-Plot", font=dict(color="#f8fafc", size=15)),
        xaxis=dict(title="Total Porosity φ (%)", gridcolor="#1e293b", range=[0, 38]),
        yaxis=dict(title="Permeability k (mD) — Log Scale", type="log", gridcolor="#1e293b"),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        height=490,
        legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor="#334155", borderwidth=1),
    )
    return fig
