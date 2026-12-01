"""
Petroleum Engineering Core Calculations & Simulation Engine
-----------------------------------------------------------
Standard laboratory petrophysics equations for:
1. Core Sample Porosity Measurement (Total & Effective Porosity, Grain/Bulk/Pore Volume)
2. Darcy's Law Permeability Measurement (Steady-State Liquid & Compressible Gas + Klinkenberg)
3. Integrated Reservoir Characterization (Kozeny-Carman, RQI, FZI, Poroperm Regression)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Reference Lithology Presets (Realistic University Lab Core Plugs)
# ---------------------------------------------------------------------------

CORE_PRESETS: Dict[str, Dict[str, float | str]] = {
    "Custom Core Sample": {
        "lithology": "Custom",
        "diameter_cm": 3.81,   # Standard 1.5-inch core plug
        "length_cm": 5.08,     # Standard 2.0-inch core plug
        "pore_volume_cm3": 11.58,
        "effective_ratio": 0.92,
        "grain_density_g_cm3": 2.65,
        "ref_k_md": 180.0,
        "description": "User-defined cylindrical core plug parameters.",
    },
    "Berea Sandstone (Clean Reservoir)": {
        "lithology": "Sandstone",
        "diameter_cm": 3.81,
        "length_cm": 5.08,
        "pore_volume_cm3": 12.16,  # ~21.0% porosity
        "effective_ratio": 0.95,
        "grain_density_g_cm3": 2.65,
        "ref_k_md": 250.0,
        "description": "Well-sorted quartzose sandstone benchmark used in petroleum core labs.",
    },
    "Tight Gas Sandstone": {
        "lithology": "Tight Sandstone",
        "diameter_cm": 3.81,
        "length_cm": 5.08,
        "pore_volume_cm3": 4.05,   # ~7.0% porosity
        "effective_ratio": 0.78,
        "grain_density_g_cm3": 2.68,
        "ref_k_md": 0.35,
        "description": "Low-porosity, clay-cemented sandstone requiring Klinkenberg gas slip correction.",
    },
    "Indiana Limestone (Carbonate)": {
        "lithology": "Limestone",
        "diameter_cm": 3.81,
        "length_cm": 5.08,
        "pore_volume_cm3": 8.69,   # ~15.0% porosity
        "effective_ratio": 0.85,
        "grain_density_g_cm3": 2.71,
        "ref_k_md": 32.0,
        "description": "Bioclastic carbonate with moderate intergranular and vuggy porosity.",
    },
    "Shaly / Argillaceous Siltstone": {
        "lithology": "Shaly Sandstone",
        "diameter_cm": 2.54,   # 1.0-inch plug
        "length_cm": 4.00,
        "pore_volume_cm3": 2.43,   # ~12.0% porosity
        "effective_ratio": 0.68,
        "grain_density_g_cm3": 2.67,
        "ref_k_md": 4.5,
        "description": "Noticeable gap between total and effective porosity due to isolated micropores.",
    },
    "Unconsolidated Reservoir Sand": {
        "lithology": "Unconsolidated Sand",
        "diameter_cm": 3.81,
        "length_cm": 7.62,
        "pore_volume_cm3": 24.33,  # ~28.0% porosity
        "effective_ratio": 0.97,
        "grain_density_g_cm3": 2.65,
        "ref_k_md": 1150.0,
        "description": "High-porosity, high-permeability clean sand pack typical of shallow turbidites.",
    },
}

FLUID_PRESETS: Dict[str, Dict[str, float | str]] = {
    "Formation Brine (Water, 20 °C)": {"viscosity_cp": 1.05, "density_g_cm3": 1.04},
    "Light Crude Oil (35° API)": {"viscosity_cp": 3.20, "density_g_cm3": 0.85},
    "Medium Crude Oil (25° API)": {"viscosity_cp": 12.50, "density_g_cm3": 0.90},
    "Laboratory Kerosene / Mineral Oil": {"viscosity_cp": 1.64, "density_g_cm3": 0.80},
    "Nitrogen Gas (N₂, 20 °C)": {"viscosity_cp": 0.0176, "density_g_cm3": 0.00116},
    "Helium Gas (He, 20 °C)": {"viscosity_cp": 0.0196, "density_g_cm3": 0.000166},
    "Custom Fluid": {"viscosity_cp": 1.00, "density_g_cm3": 1.00},
}


# ---------------------------------------------------------------------------
# Module 1: Porosity Calculations
# ---------------------------------------------------------------------------

@dataclass
class PorosityClassification:
    label: str
    sub_label: str
    color_hex: str
    reservoir_quality: str
    typical_lithology: str


@dataclass
class PorosityResult:
    diameter_cm: float
    length_cm: float
    area_cm2: float
    bulk_volume_cm3: float
    pore_volume_cm3: float
    effective_pore_volume_cm3: float
    isolated_pore_volume_cm3: float
    grain_volume_cm3: float
    total_porosity_pct: float
    effective_porosity_pct: float
    isolated_porosity_pct: float
    classification: PorosityClassification
    volume_balance_residual_cm3: float
    is_physically_valid: bool
    validation_message: str


def cross_sectional_area(diameter_cm: float) -> float:
    """Compute circular core cross-sectional area A = pi * (D^2 / 4) in cm^2."""
    return float(np.pi * (diameter_cm ** 2) / 4.0)


def bulk_volume(diameter_cm: float, length_cm: float) -> float:
    """Compute cylindrical core bulk volume Vb = pi * (D^2 / 4) * L in cm^3."""
    return float(cross_sectional_area(diameter_cm) * length_cm)


def grain_volume_from_pore(bulk_vol_cm3: float, pore_vol_cm3: float) -> float:
    """Compute solid grain volume Vg = Vb - Vp in cm^3."""
    return float(bulk_vol_cm3 - pore_vol_cm3)


def total_porosity_pct(pore_vol_cm3: float, bulk_vol_cm3: float) -> float:
    """Compute total porosity phi = (Vp / Vb) * 100 in %."""
    if bulk_vol_cm3 <= 0:
        return 0.0
    return float((pore_vol_cm3 / bulk_vol_cm3) * 100.0)


def classify_porosity(phi_pct: float) -> PorosityClassification:
    """
    Classify reservoir rock porosity into standard petroleum engineering tiers:
    Low (< 10%), Moderate (10-15%), Good (15-20%), Excellent (>= 20%).
    """
    if phi_pct < 5.0:
        return PorosityClassification(
            label="Low",
            sub_label="Low (Negligible / Tight < 5%)",
            color_hex="#ef4444",
            reservoir_quality="Non-reservoir to tight unconventional; requires stimulation.",
            typical_lithology="Crystalline basement, tight shale, heavily cemented sandstone",
        )
    if phi_pct < 10.0:
        return PorosityClassification(
            label="Low",
            sub_label="Low (Poor 5–10%)",
            color_hex="#f97316",
            reservoir_quality="Marginal storage capacity; viable mainly for gas or fractured zones.",
            typical_lithology="Tight gas sandstone, dense dolostone",
        )
    if phi_pct < 15.0:
        return PorosityClassification(
            label="Moderate",
            sub_label="Moderate (Fair 10–15%)",
            color_hex="#eab308",
            reservoir_quality="Moderate hydrocarbon storage; commercial depending on permeability.",
            typical_lithology="Consolidated sandstone, oolitic limestone",
        )
    if phi_pct < 20.0:
        return PorosityClassification(
            label="Good",
            sub_label="Good (15–20%)",
            color_hex="#22c55e",
            reservoir_quality="Good reservoir quality with favorable hydrocarbon pore volume.",
            typical_lithology="Clean sandstone, porous carbonate",
        )
    return PorosityClassification(
        label="Excellent",
        sub_label="Excellent (> 20%)",
        color_hex="#06b6d4",
        reservoir_quality="High-quality conventional reservoir rock with large storage capacity.",
        typical_lithology="Berea sandstone, unconsolidated reservoir sand, chalk",
    )


def analyze_porosity(
    diameter_cm: float,
    length_cm: float,
    pore_volume_cm3: float,
    grain_volume_cm3: float | None = None,
    effective_pore_ratio: float = 1.0,
    enforce_vg_from_vb_minus_vp: bool = True,
) -> PorosityResult:
    """
    Perform full core-sample porosity analysis.

    If `enforce_vg_from_vb_minus_vp` is True, Vg = Vb - Vp is computed directly
    from the standard core identity. If False, the user-supplied `grain_volume_cm3`
    is preserved and checked for mass/volume balance against Vb = Vg + Vp.
    """
    area = cross_sectional_area(diameter_cm)
    vb = bulk_volume(diameter_cm, length_cm)

    if enforce_vg_from_vb_minus_vp or grain_volume_cm3 is None:
        vg = grain_volume_from_pore(vb, pore_volume_cm3)
    else:
        vg = float(grain_volume_cm3)

    residual = vb - (vg + pore_volume_cm3)
    eff_ratio = float(np.clip(effective_pore_ratio, 0.0, 1.0))
    vp_eff = float(pore_volume_cm3 * eff_ratio)
    vp_iso = float(max(0.0, pore_volume_cm3 - vp_eff))

    phi_total = total_porosity_pct(pore_volume_cm3, vb)
    phi_eff = total_porosity_pct(vp_eff, vb)
    phi_iso = max(0.0, phi_total - phi_eff)

    is_valid = True
    messages: List[str] = []

    if diameter_cm <= 0 or length_cm <= 0:
        is_valid = False
        messages.append("Core diameter and length must be positive.")
    if pore_volume_cm3 < 0:
        is_valid = False
        messages.append("Pore volume cannot be negative.")
    if pore_volume_cm3 > vb:
        is_valid = False
        messages.append(
            f"Pore volume ({pore_volume_cm3:.2f} cm³) exceeds bulk volume ({vb:.2f} cm³), giving φ > 100%."
        )
    if vg < 0:
        is_valid = False
        messages.append(f"Grain volume ({vg:.2f} cm³) is negative.")
    if abs(residual) > 0.05 and not enforce_vg_from_vb_minus_vp:
        messages.append(
            f"Volume discrepancy: Vg + Vp = {vg + pore_volume_cm3:.2f} cm³ vs Vb = {vb:.2f} cm³ "
            f"(Δ = {residual:+.2f} cm³)."
        )

    msg = " ".join(messages) if messages else "Core volume balance verified (Vb = Vg + Vp)."

    return PorosityResult(
        diameter_cm=float(diameter_cm),
        length_cm=float(length_cm),
        area_cm2=area,
        bulk_volume_cm3=vb,
        pore_volume_cm3=float(pore_volume_cm3),
        effective_pore_volume_cm3=vp_eff,
        isolated_pore_volume_cm3=vp_iso,
        grain_volume_cm3=vg,
        total_porosity_pct=phi_total,
        effective_porosity_pct=phi_eff,
        isolated_porosity_pct=phi_iso,
        classification=classify_porosity(phi_total),
        volume_balance_residual_cm3=float(residual),
        is_physically_valid=is_valid,
        validation_message=msg,
    )


# ---------------------------------------------------------------------------
# Module 2: Permeability Calculations (Darcy's Law)
# ---------------------------------------------------------------------------

@dataclass
class PermeabilityClassification:
    label: str
    color_hex: str
    description: str


@dataclass
class DarcyLiquidResult:
    k_darcy: float
    k_md: float
    area_cm2: float
    darcy_velocity_cm_s: float
    interstitial_velocity_cm_s: float
    pressure_gradient_atm_cm: float
    classification: PermeabilityClassification


@dataclass
class DarcyGasResult:
    k_gas_darcy: float
    k_gas_md: float
    p_mean_atm: float
    inv_p_mean_atm: float
    area_cm2: float
    classification: PermeabilityClassification


@dataclass
class MultiPointDarcyFit:
    df: pd.DataFrame
    slope_q_per_dp: float
    intercept_q: float
    r_squared: float
    p_value: float
    k_fitted_md: float
    k_fitted_darcy: float


@dataclass
class KlinkenbergFit:
    df: pd.DataFrame
    k_inf_md: float
    slip_factor_b_atm: float
    slope: float
    r_squared: float


def classify_permeability(k_md: float) -> PermeabilityClassification:
    """Classify absolute permeability (mD) for reservoir quality assessment."""
    if k_md < 1.0:
        return PermeabilityClassification(
            label="Tight / Very Low",
            color_hex="#ef4444",
            description="Tight reservoir (< 1 mD); hydraulic fracturing typically required.",
        )
    if k_md < 10.0:
        return PermeabilityClassification(
            label="Low (Fair)",
            color_hex="#f97316",
            description="Low permeability (1–10 mD); viable for gas or stimulated oil wells.",
        )
    if k_md < 100.0:
        return PermeabilityClassification(
            label="Moderate",
            color_hex="#eab308",
            description="Moderate permeability (10–100 mD); standard producing reservoir.",
        )
    if k_md < 500.0:
        return PermeabilityClassification(
            label="Good",
            color_hex="#22c55e",
            description="Good permeability (100–500 mD); strong natural deliverability.",
        )
    return PermeabilityClassification(
        label="Excellent",
        color_hex="#06b6d4",
        description="Excellent permeability (> 500 mD); prolific flow capacity.",
    )


def darcy_liquid_permeability(
    flow_rate_cm3_s: float,
    viscosity_cp: float,
    length_cm: float,
    diameter_cm: float,
    p_inlet_atm: float,
    p_outlet_atm: float,
    porosity_frac: float = 0.20,
) -> DarcyLiquidResult:
    """
    Calculate linear steady-state liquid permeability using Darcy's Law (Darcy units):
        k (Darcy) = (Q * mu * L) / (A * (P1 - P2))
        k (mD)    = 1000 * k (Darcy)
    """
    area = cross_sectional_area(diameter_cm)
    dp = p_inlet_atm - p_outlet_atm
    if area <= 0 or dp <= 0 or length_cm <= 0:
        raise ValueError("Area, length, and pressure drop (P1 - P2) must all be strictly positive.")

    k_d = (flow_rate_cm3_s * viscosity_cp * length_cm) / (area * dp)
    k_md = k_d * 1000.0
    v_darcy = flow_rate_cm3_s / area
    v_interstitial = v_darcy / max(porosity_frac, 1e-4)
    grad_p = dp / length_cm

    return DarcyLiquidResult(
        k_darcy=float(k_d),
        k_md=float(k_md),
        area_cm2=float(area),
        darcy_velocity_cm_s=float(v_darcy),
        interstitial_velocity_cm_s=float(v_interstitial),
        pressure_gradient_atm_cm=float(grad_p),
        classification=classify_permeability(k_md),
    )


def darcy_expected_flow_rate(
    k_md: float,
    viscosity_cp: float,
    length_cm: float,
    diameter_cm: float,
    delta_p_atm: float,
) -> float:
    """Forward Darcy's Law: compute flow rate Q (cm^3/s) for a given permeability k (mD)."""
    area = cross_sectional_area(diameter_cm)
    k_darcy = k_md / 1000.0
    return float((k_darcy * area * delta_p_atm) / (viscosity_cp * length_cm))


def darcy_gas_permeability(
    q_base_cm3_s: float,
    p_base_atm: float,
    viscosity_cp: float,
    length_cm: float,
    diameter_cm: float,
    p1_atm: float,
    p2_atm: float,
) -> DarcyGasResult:
    """
    Calculate apparent gas permeability using compressible steady-state Darcy's Law:
        k_g (Darcy) = (2 * Q_b * P_b * mu_g * L) / (A * (P1^2 - P2^2))
        k_g (mD)    = 1000 * k_g (Darcy)
    """
    area = cross_sectional_area(diameter_cm)
    p_sq_diff = p1_atm ** 2 - p2_atm ** 2
    if area <= 0 or length_cm <= 0 or p_sq_diff <= 0:
        raise ValueError("Area, length, and (P1^2 - P2^2) must be strictly positive.")

    k_g_d = (2.0 * q_base_cm3_s * p_base_atm * viscosity_cp * length_cm) / (area * p_sq_diff)
    k_g_md = k_g_d * 1000.0
    p_mean = 0.5 * (p1_atm + p2_atm)
    inv_p_mean = 1.0 / p_mean

    return DarcyGasResult(
        k_gas_darcy=float(k_g_d),
        k_gas_md=float(k_g_md),
        p_mean_atm=float(p_mean),
        inv_p_mean_atm=float(inv_p_mean),
        area_cm2=float(area),
        classification=classify_permeability(k_g_md),
    )


def pressure_profile_across_core(
    length_cm: float,
    p1_atm: float,
    p2_atm: float,
    n_points: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute axial pressure profiles P(x) along core length x in [0, L]:
    - Incompressible liquid: linear P(x) = P1 - (P1 - P2) * (x / L)
    - Ideal isothermal gas: parabolic P(x) = sqrt(P1^2 - (P1^2 - P2^2) * (x / L))
    """
    x = np.linspace(0.0, length_cm, n_points)
    frac = x / max(length_cm, 1e-9)
    p_liquid = p1_atm - (p1_atm - p2_atm) * frac
    p_gas = np.sqrt(np.maximum(0.0, (p1_atm ** 2) - ((p1_atm ** 2) - (p2_atm ** 2)) * frac))
    return x, p_liquid, p_gas


def simulate_multipoint_darcy_test(
    true_k_md: float,
    viscosity_cp: float,
    length_cm: float,
    diameter_cm: float,
    dp_points_atm: np.ndarray,
    noise_pct: float = 2.5,
    seed: int = 42,
) -> MultiPointDarcyFit:
    """
    Simulate a multi-pressure core flooding run and fit Q vs Delta P via SciPy linregress.
    """
    rng = np.random.default_rng(seed)
    area = cross_sectional_area(diameter_cm)
    q_ideal = np.array(
        [darcy_expected_flow_rate(true_k_md, viscosity_cp, length_cm, diameter_cm, dp) for dp in dp_points_atm]
    )
    noise = rng.normal(loc=0.0, scale=max(noise_pct, 0.0) / 100.0, size=len(dp_points_atm))
    q_measured = np.maximum(1e-6, q_ideal * (1.0 + noise))

    res = stats.linregress(dp_points_atm, q_measured)
    # slope = (k_D * A) / (mu * L) => k_mD = slope * (mu * L / A) * 1000
    k_fit_d = max(0.0, res.slope * (viscosity_cp * length_cm / area))
    k_fit_md = k_fit_d * 1000.0

    df = pd.DataFrame(
        {
            "Run #": np.arange(1, len(dp_points_atm) + 1),
            "Delta P (atm)": np.round(dp_points_atm, 3),
            "Ideal Flow Rate Q (cm³/s)": np.round(q_ideal, 4),
            "Measured Flow Rate Q (cm³/s)": np.round(q_measured, 4),
            "Darcy Velocity v (cm/s)": np.round(q_measured / area, 5),
            "Pointwise k (mD)": np.round((q_measured * viscosity_cp * length_cm / (area * dp_points_atm)) * 1000.0, 2),
        }
    )

    return MultiPointDarcyFit(
        df=df,
        slope_q_per_dp=float(res.slope),
        intercept_q=float(res.intercept),
        r_squared=float(res.rvalue ** 2),
        p_value=float(res.pvalue),
        k_fitted_md=float(k_fit_md),
        k_fitted_darcy=float(k_fit_d),
    )


def fit_multipoint_darcy_df(
    df_points: pd.DataFrame,
    viscosity_cp: float,
    length_cm: float,
    diameter_cm: float,
) -> MultiPointDarcyFit:
    """Fit user-supplied (Delta P, Flow Rate) measurements using SciPy linregress."""
    area = cross_sectional_area(diameter_cm)
    clean = df_points.dropna(subset=["Delta P (atm)", "Measured Flow Rate Q (cm³/s)"]).copy()
    clean = clean[clean["Delta P (atm)"] > 0]
    dp = clean["Delta P (atm)"].to_numpy(dtype=float)
    q = clean["Measured Flow Rate Q (cm³/s)"].to_numpy(dtype=float)

    res = stats.linregress(dp, q)
    k_fit_d = max(0.0, res.slope * (viscosity_cp * length_cm / area))
    k_fit_md = k_fit_d * 1000.0
    clean["Darcy Velocity v (cm/s)"] = np.round(q / area, 5)
    clean["Pointwise k (mD)"] = np.round((q * viscosity_cp * length_cm / (area * dp)) * 1000.0, 2)

    return MultiPointDarcyFit(
        df=clean,
        slope_q_per_dp=float(res.slope),
        intercept_q=float(res.intercept),
        r_squared=float(res.rvalue ** 2),
        p_value=float(res.pvalue),
        k_fitted_md=float(k_fit_md),
        k_fitted_darcy=float(k_fit_d),
    )


def simulate_klinkenberg_experiment(
    k_inf_md: float,
    slip_factor_b_atm: float,
    p_mean_points_atm: np.ndarray,
    viscosity_cp: float,
    length_cm: float,
    diameter_cm: float,
    p_base_atm: float = 1.0,
    delta_p_atm: float = 1.0,
    noise_pct: float = 1.5,
    seed: int = 7,
) -> KlinkenbergFit:
    """
    Simulate multi-pressure gas permeability runs and fit Klinkenberg slip equation:
        k_g = k_inf * (1 + b / P_mean) = k_inf + (k_inf * b) * (1 / P_mean)
    """
    rng = np.random.default_rng(seed)
    area = cross_sectional_area(diameter_cm)
    inv_p = 1.0 / p_mean_points_atm
    k_g_ideal = k_inf_md * (1.0 + slip_factor_b_atm * inv_p)
    noise = rng.normal(0.0, max(noise_pct, 0.0) / 100.0, size=len(p_mean_points_atm))
    k_g_meas = np.maximum(1e-4, k_g_ideal * (1.0 + noise))

    p1 = p_mean_points_atm + 0.5 * delta_p_atm
    p2 = np.maximum(0.5, p_mean_points_atm - 0.5 * delta_p_atm)
    q_base = ((k_g_meas / 1000.0) * area * (p1 ** 2 - p2 ** 2)) / (2.0 * p_base_atm * viscosity_cp * length_cm)

    res = stats.linregress(inv_p, k_g_meas)
    k_inf_fit = max(1e-5, float(res.intercept))
    b_fit = float(res.slope / k_inf_fit) if k_inf_fit > 0 else 0.0

    df = pd.DataFrame(
        {
            "Run #": np.arange(1, len(p_mean_points_atm) + 1),
            "P1 (atm)": np.round(p1, 3),
            "P2 (atm)": np.round(p2, 3),
            "Mean Pressure P̄ (atm)": np.round(p_mean_points_atm, 3),
            "1 / P̄ (1/atm)": np.round(inv_p, 4),
            "Gas Flow Qb (cm³/s)": np.round(q_base, 3),
            "Apparent kg (mD)": np.round(k_g_meas, 3),
        }
    )

    return KlinkenbergFit(
        df=df,
        k_inf_md=k_inf_fit,
        slip_factor_b_atm=b_fit,
        slope=float(res.slope),
        r_squared=float(res.rvalue ** 2),
    )


# ---------------------------------------------------------------------------
# Module 3: Integrated Reservoir Synthesis (Kozeny-Carman, RQI, FZI)
# ---------------------------------------------------------------------------

def kozeny_carman_permeability_md(
    phi_frac: np.ndarray | float,
    grain_diameter_um: float = 120.0,
    tortuosity_factor: float = 1.0,
) -> np.ndarray | float:
    """
    Kozeny-Carman permeability model:
        k (um^2) = [d_g^2 / (180 * tau)] * [phi^3 / (1 - phi)^2]
        k (mD)   = 1013.25 * k (um^2)
    """
    phi = np.clip(phi_frac, 1e-4, 0.95)
    k_um2 = ((grain_diameter_um ** 2) / (180.0 * max(tortuosity_factor, 0.1))) * (
        (phi ** 3) / ((1.0 - phi) ** 2)
    )
    return k_um2 * 1013.25


def reservoir_quality_index(k_md: np.ndarray | float, phi_frac: np.ndarray | float) -> np.ndarray | float:
    """RQI (um) = 0.0314 * sqrt(k / phi)."""
    phi = np.maximum(phi_frac, 1e-5)
    return 0.0314 * np.sqrt(np.maximum(k_md, 1e-6) / phi)


def flow_zone_indicator(rqi_um: np.ndarray | float, phi_frac: np.ndarray | float) -> np.ndarray | float:
    """FZI (um) = RQI / phi_z, where phi_z = phi / (1 - phi)."""
    phi = np.clip(phi_frac, 1e-5, 0.99)
    phi_z = phi / (1.0 - phi)
    return rqi_um / phi_z


def generate_reference_core_dataset(seed: int = 101) -> pd.DataFrame:
    """Generate a realistic multi-lithology core plug dataset for university lab cross-plotting."""
    rng = np.random.default_rng(seed)

    lithologies = [
        ("Clean Sandstone", 18, 25, 2.5, 160.0, 1.0),
        ("Shaly Sandstone", 10, 17, 2.0, 65.0, 1.8),
        ("Limestone / Carbonate", 8, 20, 3.2, 85.0, 2.2),
        ("Tight Gas Sandstone", 3, 9, 1.5, 22.0, 3.0),
        ("Unconsolidated Sand", 24, 32, 2.2, 220.0, 0.9),
    ]

    rows = []
    sample_idx = 1
    for lith, phi_min, phi_max, phi_std, dg_um, tau in lithologies:
        n_samples = 7
        phis = np.clip(rng.uniform(phi_min, phi_max, n_samples) + rng.normal(0, 0.6, n_samples), 2.0, 36.0)
        for phi_pct in phis:
            phi_f = phi_pct / 100.0
            k_base = kozeny_carman_permeability_md(phi_f, dg_um, tau)
            k_noisy = float(k_base * np.exp(rng.normal(0.0, 0.45)))
            rqi = float(reservoir_quality_index(k_noisy, phi_f))
            fzi = float(flow_zone_indicator(rqi, phi_f))
            rows.append(
                {
                    "Core ID": f"CORE-{sample_idx:02d}",
                    "Lithology": lith,
                    "Total Porosity (%)": round(float(phi_pct), 2),
                    "Effective Porosity (%)": round(float(phi_pct * rng.uniform(0.75, 0.97)), 2),
                    "Permeability (mD)": round(max(0.01, k_noisy), 3),
                    "RQI (µm)": round(rqi, 4),
                    "FZI (µm)": round(fzi, 4),
                }
            )
            sample_idx += 1

    return pd.DataFrame(rows)


def fit_poroperm_semilog(phi_pct: np.ndarray, k_md: np.ndarray) -> Tuple[float, float, float]:
    """Fit log10(k) = slope * phi_pct + intercept using SciPy linregress."""
    valid = (phi_pct > 0) & (k_md > 0)
    res = stats.linregress(phi_pct[valid], np.log10(k_md[valid]))
    return float(res.slope), float(res.intercept), float(res.rvalue ** 2)
