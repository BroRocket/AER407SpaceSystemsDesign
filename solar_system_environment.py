import numpy as np
import matplotlib.pyplot as plt

# Reference planetary magnetic parameters: (B_0 [Tesla], dipole_sign, default_R [m], default_max_alt_R)
PLANET_MAG_PARAMS = {
    "Earth":   {"B_0": 3.12e-5,  "polarity": -1.0, "R_default": 6371.0e3,  "max_R": 10.0},
    "Jupiter": {"B_0": 4.28e-4,  "polarity": +1.0, "R_default": 71492.0e3, "max_R": 30.0},
}

def plot_planetary_magnetic_environment(spacecraft, body, B_0=None, polarity=None, max_radii=None):
    """
    Plots |B| and |v_rel x B| vs. altitude (and planetary radii) for a propagated Spacecraft
    relative to any magnetized CelestialBody (e.g., Earth or Jupiter).
    """
    # 1. Load planetary magnetic parameters
    params = PLANET_MAG_PARAMS.get(body.name, {"B_0": 3.12e-5, "polarity": -1.0, "R_default": 6371.0e3, "max_R": 10.0})
    B_0 = B_0 if B_0 is not None else params["B_0"]
    polarity = polarity if polarity is not None else params["polarity"]
    R_body = float(body.R) if getattr(body, "R", None) is not None else params["R_default"]
    max_radii = max_radii if max_radii is not None else params["max_R"]

    # 2. Extract heliocentric states [m] and [m/s]
    t = np.asarray(spacecraft.t)
    r_sc = np.asarray(spacecraft.r).T
    v_sc = np.asarray(spacecraft.v).T

    r_body = np.column_stack([body.interpx(t), body.interpy(t), body.interpz(t)])
    v_body = np.column_stack([body.interpvx(t), body.interpvy(t), body.interpvz(t)])

    # 3. Planet-relative position [m] and velocity [m/s]
    r_rel = r_sc - r_body
    v_rel = v_sc - v_body
    r_mag = np.linalg.norm(r_rel, axis=1)
    v_mag = np.linalg.norm(v_rel, axis=1)
    r_in_radii = r_mag / R_body
    h_km = (r_mag - R_body) / 1e3

    # Filter to near-planet encounter window (1 < r/R <= max_radii)
    mask = (r_in_radii > 1.0) & (r_in_radii <= max_radii)
    if not np.any(mask):
        raise ValueError(f"No trajectory points found within {max_radii} radii of {body.name}.")

    h_km = h_km[mask]
    r_rel = r_rel[mask]
    v_rel = v_rel[mask]
    r_mag = r_mag[mask]
    v_mag = v_mag[mask]

    # 4. Dipole axis orientation
    if getattr(body, "pole", None) is not None:
        pole_hat = np.asarray(body.pole, dtype=float)
        pole_hat = pole_hat / np.linalg.norm(pole_hat)
    else:
        pole_hat = np.array([0.0, 0.0, 1.0])

    # Magnetic dipole moment vector M [T * m^3]
    m_vec = polarity * B_0 * (R_body**3) * pole_hat

    # 5. Coordinate-free 3D dipole equation: B(r) = (3 (M . r_hat) r_hat - M) / r^3
    r_hat = r_rel / r_mag[:, np.newaxis]
    m_dot_r = np.dot(r_hat, m_vec)[:, np.newaxis]
    B_vec = (3.0 * m_dot_r * r_hat - m_vec) / (r_mag[:, np.newaxis]**3)

    B_exact_uT = np.linalg.norm(B_vec, axis=1) * 1e6
    E_exact_Vm = np.linalg.norm(np.cross(v_rel, B_vec), axis=1)

    # Worst-case polar envelopes
    B_env_uT = (2.0 * B_0 / (r_mag / R_body)**3) * 1e6
    E_env_Vm = v_mag * (B_env_uT * 1e-6)

    # Sort by altitude for clean log-log plotting
    sort_idx = np.argsort(h_km)
    h_plot = h_km[sort_idx]
    B_exact_plot, B_env_plot = B_exact_uT[sort_idx], B_env_uT[sort_idx]
    E_exact_plot, E_env_plot = E_exact_Vm[sort_idx], E_env_Vm[sort_idx]

    idx_max_B = np.argmax(B_exact_uT)
    idx_max_E = np.argmax(E_exact_Vm)

    # 6. Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 7.5), sharex=True, dpi=150)
    plt.subplots_adjust(hspace=0.14)

    ax1.loglog(h_plot, B_env_plot, color="#1f77b4", lw=1.8, alpha=0.65,
               label=r"Worst-Case Polar Envelope ($|\mathbf{B}|_{\max}$)")
    ax1.loglog(h_plot, B_exact_plot, color="#1f77b4", lw=2.2,
               label=f"{spacecraft.name} Trajectory $|\\mathbf{{B}}(\\mathbf{{r}}_{{\\mathrm{{rel}}}})|$")

    ax1.scatter([h_km[idx_max_B]], [B_exact_uT[idx_max_B]], color="#d62728", zorder=5)
    ax1.annotate(f"Peak |B|: {B_exact_uT[idx_max_B]:.2f} µT\n(h = {h_km[idx_max_B]:,.0f} km | {r_mag[idx_max_B]/R_body:.2f} R)",
                 xy=(h_km[idx_max_B], B_exact_uT[idx_max_B]),
                 xytext=(h_km[idx_max_B] * 1.5, B_exact_uT[idx_max_B] * 0.5),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
                 fontsize=9, fontweight="bold", color="#d62728")

    ax1.set_ylabel(r"Magnetic Field $|\mathbf{B}|$ [$\mu$T]", fontsize=11)
    ax1.set_title(f"{spacecraft.name} @ {body.name}: Magnetic & Motional E-Field Environment",
                  fontsize=12, fontweight="bold", pad=10)
    ax1.grid(True, which="both", ls="-", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    ax2.loglog(h_plot, E_env_plot, color="#d95f02", lw=1.8, alpha=0.65,
               label=r"Worst-Case Envelope ($|\mathbf{v}_{\mathrm{rel}}| \cdot |\mathbf{B}|_{\max}$)")
    ax2.loglog(h_plot, E_exact_plot, color="#d95f02", lw=2.2,
               label=f"{spacecraft.name} Trajectory $|\\mathbf{{v}}_{{\\mathrm{{rel}}}} \\times \\mathbf{{B}}|$")

    ax2.scatter([h_km[idx_max_E]], [E_exact_Vm[idx_max_E]], color="#d62728", zorder=5)
    ax2.annotate(f"Peak |v × B|: {E_exact_Vm[idx_max_E]:.3f} V/m\n(h = {h_km[idx_max_E]:,.0f} km, v = {v_mag[idx_max_E]/1e3:.2f} km/s)",
                 xy=(h_km[idx_max_E], E_exact_Vm[idx_max_E]),
                 xytext=(h_km[idx_max_E] * 1.5, E_exact_Vm[idx_max_E] * 0.45),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
                 fontsize=9, fontweight="bold", color="#d62728")

    ax2.set_xlabel(f"Altitude above {body.name} $h$ [km]", fontsize=11)
    ax2.set_ylabel(r"Motional E-Field $|\mathbf{v}_{\mathrm{rel}} \times \mathbf{B}|$ [V/m]", fontsize=11)
    ax2.grid(True, which="both", ls="-", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{spacecraft.name.replace('/', '_')}_{body.name}_magnetic_env.png", dpi=300)
    plt.show()

# Run for both encounters:
# plot_planetary_magnetic_environment(sc, earth)
# plot_planetary_magnetic_environment(sc, jupiter)
def compute_eclipse_mask(t, r_sc, body, default_R_m):
    """
    Computes a boolean mask (True = in planetary umbra) using a cylindrical shadow model
    for any CelestialBody in heliocentric coordinates [m].
    """
    R_body = float(body.R) if getattr(body, "R", None) is not None else default_R_m
    r_body = np.column_stack([body.interpx(t), body.interpy(t), body.interpz(t)])

    r_rel = r_sc - r_body
    sun_hat = r_body / np.linalg.norm(r_body, axis=1, keepdims=True)

    proj = np.sum(r_rel * sun_hat, axis=1)
    perp_dist = np.linalg.norm(r_rel - proj[:, np.newaxis] * sun_hat, axis=1)

    return (proj > 0) & (perp_dist < R_body)

def plot_solar_irradiance(
    spacecraft,
    earth=None,
    jupiter=None,
    comet=None,
    intercept_threshold_km=100.0,
    S_0=1361.0,
    check_eclipses=True,
):
    """
    Plots Total Solar Irradiance [W/m^2] and Heliocentric Distance [AU] over a
    multi-decade mission, marking Earth/Jupiter eclipses and comet intercept (~100 km).
    """
    AU = 1.495978707e11
    SEC_PER_YEAR = 365.25 * 86400.0

    # 1. Extract mission time [years] and heliocentric distance [m, AU]
    t = np.asarray(spacecraft.t)
    t_years = (t - t[0]) / SEC_PER_YEAR
    r_sc = np.asarray(spacecraft.r).T
    r_sun_m = np.linalg.norm(r_sc, axis=1)
    r_sun_au = r_sun_m / AU

    # 2. Unmasked inverse-square irradiance & eclipse-masked irradiance
    irradiance_unmasked = S_0 * (AU / r_sun_m)**2
    irradiance = irradiance_unmasked.copy()

    in_earth_umbra = np.zeros(len(t), dtype=bool)
    in_jup_umbra = np.zeros(len(t), dtype=bool)
    jup_eclipse_mins = 0.0

    if check_eclipses:
        if earth is not None:
            in_earth_umbra = compute_eclipse_mask(t, r_sc, earth, default_R_m=6371.0e3)
        if jupiter is not None:
            in_jup_umbra = compute_eclipse_mask(t, r_sc, jupiter, default_R_m=71492.0e3)
            if np.any(in_jup_umbra):
                jup_eclipse_mins = np.ptp(t[in_jup_umbra]) / 60.0

        irradiance = np.where(in_earth_umbra | in_jup_umbra, 0.0, irradiance)

    # 3. Create 2-Panel Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, dpi=150, constrained_layout=True)

    # --- Top Panel: Solar Irradiance (Log Scale) ---
    irr_log_plot = np.where(irradiance > 0, irradiance, np.nan)
    ax1.semilogy(t_years, irr_log_plot, color="#e66101", lw=2.0, label="Incident Solar Irradiance")

    ax1.axhline(S_0, color="goldenrod", ls="--", lw=1.1, alpha=0.8)
    ax1.text(t_years[-1] * 0.99, S_0 * 1.15, f"1 AU (Earth): {S_0:.0f} W/m²",
             ha="right", fontsize=8.5, color="#b38600")

    S_jup = S_0 / (5.204**2)
    ax1.axhline(S_jup, color="#5e3c99", ls="--", lw=1.1, alpha=0.8)
    ax1.text(t_years[-1] * 0.99, S_jup * 1.2, f"5.2 AU (Jupiter): ~{S_jup:.1f} W/m²",
             ha="right", fontsize=8.5, color="#5e3c99")

    ax1.set_ylabel(r"Solar Irradiance [W/m$^2$]", fontsize=11)
    ax1.set_title(f"{spacecraft.name}: Mission Solar Irradiance & Heliocentric Distance",
                  fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_ylim(max(np.nanmin(irr_log_plot) * 0.4, 0.02), S_0 * 2.8)
    ax1.grid(True, which="both", ls="-", alpha=0.25)

    # --- Bottom Panel: Heliocentric Distance [AU] ---
    ax2.plot(t_years, r_sun_au, color="#1f78b4", lw=2.2, label="Spacecraft Heliocentric Distance")
    ax2.set_xlabel("Mission Elapsed Time [years]", fontsize=11, labelpad=6)
    ax2.set_ylabel("Heliocentric Distance [AU]", fontsize=11)
    ax2.grid(True, which="both", ls="-", alpha=0.25)

    # --- Jupiter Flyby & Eclipse Annotation ---
    if jupiter is not None:
        r_jup = np.column_stack([jupiter.interpx(t), jupiter.interpy(t), jupiter.interpz(t)])
        idx_jup = np.argmin(np.linalg.norm(r_sc - r_jup, axis=1))
        t_jup_yr = t_years[idx_jup]
        irr_jup_val = irradiance_unmasked[idx_jup]

        for ax in (ax1, ax2):
            ax.axvline(t_jup_yr, color="#5e3c99", ls=":", lw=1.4)

        eclipse_label = f" + {jup_eclipse_mins:.0f}-min Eclipse (0 W/m²)" if np.any(in_jup_umbra) else ""
        ax1.scatter([t_jup_yr], [irr_jup_val], color="#5e3c99", marker="D", s=55, zorder=6,
                    label=f"Jupiter Flyby{eclipse_label}")
        ax1.annotate(
            f"Jupiter Flyby ({irr_jup_val:.1f} W/m²)\n"
            f"{'Eclipse: ' + f'{jup_eclipse_mins:.1f} min (0 W/m²)' if np.any(in_jup_umbra) else 'No Eclipse'}",
            xy=(t_jup_yr, irr_jup_val),
            xytext=(t_jup_yr + t_years[-1] * 0.03, irr_jup_val * 2.6),
            arrowprops=dict(arrowstyle="->", color="#5e3c99", lw=1.2),
            fontsize=9, fontweight="bold", color="#5e3c99",
        )

    # --- Comet Intercept Marker (~100 km) ---
    if comet is not None:
        r_comet = np.column_stack([comet.interpx(t), comet.interpy(t), comet.interpz(t)])
        dist_comet_km = np.linalg.norm(r_sc - r_comet, axis=1) / 1e3

        within_thresh = np.where(dist_comet_km <= intercept_threshold_km)[0]
        idx_int = within_thresh[0] if len(within_thresh) > 0 else np.argmin(dist_comet_km)

        t_int_yr = t_years[idx_int]
        irr_int = irradiance[idx_int]
        miss_km = dist_comet_km[idx_int]

        for ax in (ax1, ax2):
            ax.axvline(t_int_yr, color="#d62728", ls="--", lw=1.4)

        ax1.scatter([t_int_yr], [irr_int], color="#d62728", marker="*", s=160, zorder=6,
                    label=f"{comet.name} Intercept (d = {miss_km:.1f} km)")
        ax1.annotate(
            f"{comet.name} Intercept\n"
            f"{irr_int:.3f} W/m²\n"
            f"t = {t_int_yr:.1f} yr ({r_sun_au[idx_int]:.1f} AU)",
            xy=(t_int_yr, irr_int),
            xytext=(max(t_int_yr - t_years[-1] * 0.28, 0.0), irr_int * 3.5),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
            fontsize=9, fontweight="bold", color="#d62728",
        )
        ax2.scatter([t_int_yr], [r_sun_au[idx_int]], color="#d62728", marker="*", s=160, zorder=6,
                    label=f"{comet.name} Intercept ({r_sun_au[idx_int]:.1f} AU)")

    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    ax2.legend(loc="upper left", frameon=True, fontsize=9)

    plt.savefig(f"{spacecraft.name.replace('/', '_')}_solar_irradiance.png", dpi=300, bbox_inches="tight")
    plt.show()
# Example usage:
# plot_solar_irradiance(sc, earth=earth, jupiter=jupiter)


def analyze_jupiter_radiation_exposure(
    spacecraft,
    jupiter,
    belt_boundary_RJ=15.0,
    inner_core_RJ=6.0,
    shielding_mm_al=2.54,
    plot=True,
):
    """
    Computes exposure duration and integrated radiation exposure (fluence & TID)
    for a propagated Spacecraft flying past a Jupiter CelestialBody object.

    Parameters:
    -----------
    spacecraft : Spacecraft
        Propagated spacecraft instance with .t [s] and .r (3, N) [m] in heliocentric coordinates.
    jupiter : CelestialBody
        Jupiter CelestialBody instance with spline interpolators in heliocentric coordinates [m].
    belt_boundary_RJ : float
        Outer boundary of Jupiter's trapped radiation belts in Jovian radii (default 15.0 R_J).
    inner_core_RJ : float
        Severe inner radiation belt boundary in Jovian radii (default 6.0 R_J, Io orbit).
    shielding_mm_al : float
        Nominal spacecraft aluminum shielding thickness [mm] (default 2.54 mm = 100 mils).
        Used to scale the baseline dose-rate curve.
    plot : bool
        If True, plots jovicentric distance, dose rate, and cumulative TID across the flyby.

    Returns:
    --------
    results : dict
        Dictionary containing dwell times, closest approach, peak dose rate, total fluence, and TID.
    """
    R_J = float(jupiter.R) if getattr(jupiter, "R", None) is not None else 71492.0e3  # [m]

    # 1. Extract heliocentric states [m] and compute jovicentric relative distance
    t = np.asarray(spacecraft.t)
    r_sc = np.asarray(spacecraft.r).T
    r_jup = np.column_stack([jupiter.interpx(t), jupiter.interpy(t), jupiter.interpz(t)])

    r_rel = r_sc - r_jup
    r_mag = np.linalg.norm(r_rel, axis=1)
    r_RJ = r_mag / R_J  # Jovicentric distance in Jovian radii

    # 2. Identify closest approach (perijove) and belt entry/exit windows
    idx_peri = np.argmin(r_RJ)
    min_RJ = r_RJ[idx_peri]
    min_alt_km = (r_mag[idx_peri] - R_J) / 1e3

    in_outer_belt = r_RJ <= belt_boundary_RJ
    in_inner_core = r_RJ <= inner_core_RJ

    if not np.any(in_outer_belt):
        print(f"Spacecraft stays outside {belt_boundary_RJ} R_J (min distance: {min_RJ:.2f} R_J).")
        return {"min_RJ": min_RJ, "outer_dwell_hours": 0.0, "inner_dwell_hours": 0.0, "total_tid_krad": 0.0}

    # Dwell durations (integrating indicator mask over time handles any non-uniform t_eval step)
    outer_dwell_sec = np.trapezoid(in_outer_belt.astype(float), t)
    inner_dwell_sec = np.trapezoid(in_inner_core.astype(float), t)

    # 3. Analytical Jovian Trapped Electron Flux & Dose-Rate Profile (GIRE/Juno-benchmarked)
    #    Valid for ~1.1 R_J <= r <= 30 R_J; set to 0 outside magnetosphere (~45 R_J)
    in_magnetosphere = r_RJ <= 45.0

    # Omnidirectional relativistic electron flux (>1 MeV) [electrons / cm^2 / s]
    # Peaks ~3e8 e-/cm^2/s around 1.5-2.0 R_J and decays steeply as ~(r/R_J)^-4.5 * exp(-r/12)
    flux_e = np.where(
        in_magnetosphere,
        1.8e9 * (r_RJ ** -4.2) * np.exp(-r_RJ / 14.0),
        0.0,
    )

    # Ionizing dose rate behind nominal 2.54 mm (100 mil) Al shielding [rad(Si)/s]
    # Peak dose rate at ~1.5 R_J is ~25-40 rad(Si)/s (~90-140 krad/hr)
    # Approximate shielding attenuation factor relative to 2.54 mm Al
    shield_factor = (2.54 / max(shielding_mm_al, 0.5)) ** 1.35
    dose_rate_rad_s = np.where(
        in_magnetosphere,
        180.0 * (r_RJ ** -4.6) * np.exp(-r_RJ / 12.0) * shield_factor,
        0.0,
    )

    # 4. Integrate over trajectory time to get Total Exposure (Fluence & TID)
    total_fluence_cm2 = np.trapezoid(flux_e, t)              # [electrons / cm^2]
    total_tid_rad = np.trapezoid(dose_rate_rad_s, t)         # [rad(Si)]
    total_tid_krad = total_tid_rad / 1e3                     # [krad(Si)]

    # Cumulative TID curve over time
    dt = np.diff(t, prepend=t[0])
    cum_tid_krad = np.cumsum(dose_rate_rad_s * dt) / 1e3

    # 5. Print Summary Report
    print("=" * 62)
    print(f"JUPITER RADIATION EXPOSURE SUMMARY: {spacecraft.name}")
    print("=" * 62)
    print(f"Closest Approach (Perijove) : {min_RJ:.2f} R_J ({min_alt_km:,.0f} km altitude)")
    print(f"Outer Belt Dwell (<= {belt_boundary_RJ:.0f} R_J): {outer_dwell_sec/3600.0:.2f} hours ({outer_dwell_sec/60.0:.1f} min)")
    print(f"Inner Core Dwell (<= {inner_core_RJ:.0f} R_J) : {inner_dwell_sec/3600.0:.2f} hours ({inner_dwell_sec/60.0:.1f} min)")
    print(f"Peak >1 MeV Electron Flux   : {np.max(flux_e):.2e} e-/cm²/s")
    print(f"Total >1 MeV Electron Fluence: {total_fluence_cm2:.2e} e-/cm²")
    print(f"Peak Ionizing Dose Rate     : {np.max(dose_rate_rad_s)*3600.0/1e3:.2f} krad(Si)/hr")
    print(f"Total Ionizing Dose (TID)   : {total_tid_krad:.2f} krad(Si) (behind {shielding_mm_al:.2f} mm Al)")
    print("=" * 62)

    # 6. Plot Flyby Radiation Profile & Cumulative Exposure
    if plot:
        dt_hours = (t - t[idx_peri]) / 3600.0
        # Zoom window covering entry/exit of outer radiation belt
        belt_indices = np.where(in_outer_belt)[0]
        pad = max(int(0.25 * len(belt_indices)), 5)
        i_start = max(belt_indices[0] - pad, 0)
        i_end = min(belt_indices[-1] + pad, len(t) - 1)
        sl = slice(i_start, i_end + 1)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, dpi=150, constrained_layout=True)

        # Top Panel: Jovicentric Distance & Belt Thresholds
        ax1.plot(dt_hours[sl], r_RJ[sl], color="#1f78b4", lw=2.2, label="Jovicentric Distance ($r / R_J$)")
        ax1.axhline(belt_boundary_RJ, color="#ff7f00", ls="--", lw=1.2, label=f"Outer Belt Boundary ({belt_boundary_RJ:.0f} $R_J$)")
        ax1.axhline(inner_core_RJ, color="#d62728", ls=":", lw=1.3, label=f"Severe Inner Core ({inner_core_RJ:.0f} $R_J$)")
        ax1.scatter([0.0], [min_RJ], color="#d62728", zorder=5)
        ax1.annotate(f"Perijove: {min_RJ:.2f} $R_J$", xy=(0.0, min_RJ), xytext=(0.8, min_RJ + 1.5),
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
                     fontsize=9.5, fontweight="bold", color="#d62728")
        ax1.set_ylabel("Distance [$R_J$]", fontsize=11)
        ax1.set_title(f"{spacecraft.name}: Jupiter Radiation Belt Dwell & Cumulative Dose",
                      fontsize=12, fontweight="bold", pad=10)
        ax1.grid(True, ls="-", alpha=0.25)
        ax1.legend(loc="upper right", frameon=True, fontsize=9)

        # Bottom Panel: Dose Rate (Left Axis) & Cumulative TID (Right Axis)
        ax2_twin = ax2.twinx()
        p1, = ax2.plot(dt_hours[sl], dose_rate_rad_s[sl] * 3600.0 / 1e3, color="#d95f02", lw=2.2,
                       label="Dose Rate [krad(Si)/hr]")
        p2, = ax2_twin.plot(dt_hours[sl], cum_tid_krad[sl], color="#5e3c99", lw=2.2, ls="--",
                            label="Cumulative TID [krad(Si)]")

        ax2.set_xlabel("Time Relative to Perijove [hours]", fontsize=11)
        ax2.set_ylabel("Dose Rate [krad(Si)/hr]", fontsize=11, color="#d95f02")
        ax2_twin.set_ylabel("Cumulative TID [krad(Si)]", fontsize=11, color="#5e3c99")
        ax2.grid(True, ls="-", alpha=0.25)

        # Combined legend
        ax2.legend([p1, p2], [p1.get_label(), p2.get_label()], loc="upper left", frameon=True, fontsize=9)

        plt.savefig(f"{spacecraft.name.replace('/', '_')}_jupiter_radiation.png", dpi=300, bbox_inches="tight")
        plt.show()

    return {
        "min_RJ": min_RJ,
        "min_alt_km": min_alt_km,
        "outer_dwell_hours": outer_dwell_sec / 3600.0,
        "inner_dwell_hours": inner_dwell_sec / 3600.0,
        "peak_flux_e_cm2_s": np.max(flux_e),
        "total_fluence_e_cm2": total_fluence_cm2,
        "peak_dose_rate_krad_hr": np.max(dose_rate_rad_s) * 3600.0 / 1e3,
        "total_tid_krad": total_tid_krad,
    }

# Example usage:
# rad_results = analyze_jupiter_radiation_exposure(sc, jupiter, shielding_mm_al=2.54)

def analyze_earth_van_allen_exposure(
    spacecraft,
    earth,
    belt_outer_L=7.0,
    shielding_mm_al=2.54,
    plot=True,
):
    """
    Computes Van Allen radiation belt dwell duration and cumulative ionizing exposure (TID & fluence)
    for a propagated Spacecraft during its 400 km parking orbit and outward escape from Earth.

    Parameters:
    -----------
    spacecraft : Spacecraft
        Propagated spacecraft instance with .t [s] and .r (3, N) [m] in heliocentric coordinates.
    earth : CelestialBody
        Earth CelestialBody instance with spline interpolators in heliocentric coordinates [m].
    belt_outer_L : float
        Outer McIlwain L-shell boundary of the outer Van Allen belt (default 7.0 R_E).
    shielding_mm_al : float
        Nominal spacecraft aluminum shielding thickness [mm] (default 2.54 mm = 100 mils).
    plot : bool
        If True, plots geocentric altitude / L-shell, dose rate, and cumulative TID during Earth departure.

    Returns:
    --------
    results : dict
        Summary dictionary of dwell times, peak flux/dose rates, and total TID/fluence.
    """
    R_E = float(earth.R) if getattr(earth, "R", None) is not None else 6371.0e3  # [m]

    # 1. Extract heliocentric states [m] and compute geocentric relative position
    t = np.asarray(spacecraft.t)
    r_sc = np.asarray(spacecraft.r).T
    r_earth = np.column_stack([earth.interpx(t), earth.interpy(t), earth.interpz(t)])

    r_rel = r_sc - r_earth
    r_mag = np.linalg.norm(r_rel, axis=1)
    r_RE = r_mag / R_E
    h_km = (r_mag - R_E) / 1e3

    # Filter to near-Earth phase (r <= 15 R_E) so multi-decade cruise points don't clutter plots
    near_earth = r_RE <= 15.0
    if not np.any(near_earth):
        raise ValueError("No trajectory points found within 15 R_E of Earth.")

    t_ne = t[near_earth]
    r_rel_ne = r_rel[near_earth]
    r_RE_ne = r_RE[near_earth]
    h_km_ne = h_km[near_earth]

    # 2. Compute Geomagnetic Latitude (lambda_m) & McIlwain L-shell Parameter
    if getattr(earth, "pole", None) is not None:
        pole_hat = np.asarray(earth.pole, dtype=float)
        pole_hat = pole_hat / np.linalg.norm(pole_hat)
    else:
        pole_hat = np.array([0.0, 0.0, 1.0])

    r_hat = r_rel_ne / np.linalg.norm(r_rel_ne, axis=1, keepdims=True)
    sin_lat = np.clip(np.dot(r_hat, pole_hat), -0.999, 0.999)
    cos2_lat = np.maximum(1.0 - sin_lat**2, 1e-3)

    # Dipole McIlwain L-shell: L = (r / R_E) / cos^2(lambda_m)
    L_shell = r_RE_ne / cos2_lat

    # 3. Define Dwell Regions (Parking Orbit vs. Inner & Outer Van Allen Belts)
    in_parking = h_km_ne <= 600.0
    in_inner_belt = (h_km_ne > 600.0) & (L_shell <= 2.5)
    in_outer_belt = (L_shell > 2.5) & (L_shell <= belt_outer_L)
    in_any_belt = (h_km_ne > 600.0) & (L_shell <= belt_outer_L)

    parking_dwell_hr = np.trapezoid(in_parking.astype(float), t_ne) / 3600.0
    inner_dwell_min = np.trapezoid(in_inner_belt.astype(float), t_ne) / 60.0
    outer_dwell_min = np.trapezoid(in_outer_belt.astype(float), t_ne) / 60.0
    total_transit_min = np.trapezoid(in_any_belt.astype(float), t_ne) / 60.0

    # 4. Two-Zone Analytical Van Allen Flux & Dose-Rate Model (AP8/AE8-benchmarked, 2.54 mm Al)
    #    Valid inside magnetosphere (r <= 11 R_E)
    in_mag = r_RE_ne <= 11.0

    # Trapped Proton Flux (>10 MeV) [protons / cm^2 / s]: peaks at L ~ 1.55 R_E (~2e5 p+/cm^2/s)
    flux_p = np.where(
        in_mag & (L_shell >= 1.05),
        2.2e5 * np.exp(-0.5 * ((L_shell - 1.55) / 0.28) ** 2),
        0.0,
    )

    # Trapped Relativistic Electron Flux (>1 MeV) [electrons / cm^2 / s]:
    # Inner peak at L ~ 1.6 R_E (~1e6 e-/cm^2/s) + Outer peak at L ~ 4.5 R_E (~3e6 e-/cm^2/s)
    flux_e_inner = 1.0e6 * np.exp(-0.5 * ((L_shell - 1.60) / 0.30) ** 2)
    flux_e_outer = 3.2e6 * np.exp(-0.5 * ((L_shell - 4.50) / 0.95) ** 2)
    flux_e = np.where(in_mag & (L_shell >= 1.05), flux_e_inner + flux_e_outer, 0.0)

    # Ionizing Dose Rate behind 2.54 mm (100 mil) Al shielding [rad(Si)/s]:
    # Inner belt proton+electron peak ~ 0.025 rad(Si)/s (~90 rad/hr)
    # Outer belt electron+bremsstrahlung peak ~ 0.012 rad(Si)/s (~43 rad/hr)
    # Low-altitude SAA/LEO baseline (~1e-5 rad/s ~ 0.8 rad/day at 400 km)
    shield_factor = (2.54 / max(shielding_mm_al, 0.5)) ** 1.4
    dose_inner = 0.025 * np.exp(-0.5 * ((L_shell - 1.55) / 0.28) ** 2)
    dose_outer = 0.012 * np.exp(-0.5 * ((L_shell - 4.50) / 0.95) ** 2)
    dose_leo = np.where(h_km_ne <= 600.0, 1.0e-5, 0.0)

    dose_rate_rad_s = np.where(in_mag, (dose_inner + dose_outer + dose_leo) * shield_factor, 0.0)

    # 5. Integrate Total Exposure (Fluence & TID) over Near-Earth Departure
    total_proton_fluence = np.trapezoid(flux_p, t_ne)       # [protons / cm^2]
    total_electron_fluence = np.trapezoid(flux_e, t_ne)     # [electrons / cm^2]
    total_tid_rad = np.trapezoid(dose_rate_rad_s, t_ne)     # [rad(Si)]
    total_tid_krad = total_tid_rad / 1e3                    # [krad(Si)]

    dt = np.diff(t_ne, prepend=t_ne[0])
    cum_tid_rad = np.cumsum(dose_rate_rad_s * dt)

    # 6. Print Summary Report
    print("=" * 64)
    print(f"EARTH VAN ALLEN BELT EXPOSURE SUMMARY: {spacecraft.name}")
    print("=" * 64)
    print(f"400 km Parking Orbit Dwell  : {parking_dwell_hr:.2f} hours")
    print(f"Inner Belt Transit (L<=2.5) : {inner_dwell_min:.1f} minutes")
    print(f"Outer Belt Transit (2.5-7 L): {outer_dwell_min:.1f} minutes")
    print(f"Total Belt Crossing Time    : {total_transit_min:.1f} minutes ({total_transit_min/60.0:.2f} hours)")
    print(f"Total >10 MeV Proton Fluence: {total_proton_fluence:.2e} p+/cm²")
    print(f"Total >1 MeV Electron Fluence: {total_electron_fluence:.2e} e-/cm²")
    print(f"Peak Ionizing Dose Rate     : {np.max(dose_rate_rad_s)*3600.0:.1f} rad(Si)/hr")
    print(f"Total Earth Departure TID   : {total_tid_rad:.1f} rad(Si) ({total_tid_krad:.3f} krad(Si))")
    print("=" * 64)

    # 7. Plot Earth Departure Radiation Profile
    if plot:
        # Anchor time axis to injection burn / belt entry (first crossing above 600 km)
        escape_indices = np.where(h_km_ne > 600.0)[0]
        t_ref = t_ne[escape_indices[0]] if len(escape_indices) > 0 else t_ne[0]
        dt_hours = (t_ne - t_ref) / 3600.0

        # Show from 1 orbit before escape (-1.5 hr) out to 15 R_E
        vis_mask = dt_hours >= -1.5

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, dpi=150, constrained_layout=True)

        # Top Panel: Geocentric Distance [R_E] & McIlwain L-Shell
        ax1.plot(dt_hours[vis_mask], r_RE_ne[vis_mask], color="#1f78b4", lw=2.2, label="Geocentric Distance ($r / R_E$)")
        ax1.plot(dt_hours[vis_mask], np.minimum(L_shell[vis_mask], 15.0), color="#33a02c", lw=1.6, ls="--",
                 label="McIlwain $L$-Shell [$R_E$]")
        ax1.axhspan(1.2, 2.5, color="#d62728", alpha=0.10, label="Inner Belt Peak Zone ($L \\approx 1.2–2.5$)")
        ax1.axhspan(3.0, belt_outer_L, color="#ff7f00", alpha=0.10, label=f"Outer Belt Peak Zone ($L \\approx 3.0–{belt_outer_L:.0f}$)")

        ax1.set_ylabel("Distance / $L$-Shell [$R_E$]", fontsize=11)
        ax1.set_title(f"{spacecraft.name}: Earth Van Allen Belt Transit & Cumulative Dose",
                      fontsize=12, fontweight="bold", pad=10)
        ax1.set_ylim(0.9, 12.0)
        ax1.grid(True, ls="-", alpha=0.25)
        ax1.legend(loc="upper left", frameon=True, fontsize=8.5, ncol=2)

        # Bottom Panel: Dose Rate [rad(Si)/hr] & Cumulative TID [rad(Si)]
        ax2_twin = ax2.twinx()
        p1, = ax2.plot(dt_hours[vis_mask], dose_rate_rad_s[vis_mask] * 3600.0, color="#d95f02", lw=2.2,
                       label="Dose Rate [rad(Si)/hr]")
        p2, = ax2_twin.plot(dt_hours[vis_mask], cum_tid_rad[vis_mask], color="#5e3c99", lw=2.2, ls="--",
                            label="Cumulative TID [rad(Si)]")

        ax2.set_xlabel("Time Relative to Earth Escape Climb [hours]", fontsize=11)
        ax2.set_ylabel("Dose Rate [rad(Si)/hr]", fontsize=11, color="#d95f02")
        ax2_twin.set_ylabel("Cumulative TID [rad(Si)]", fontsize=11, color="#5e3c99")
        ax2.grid(True, ls="-", alpha=0.25)
        ax2.legend([p1, p2], [p1.get_label(), p2.get_label()], loc="upper left", frameon=True, fontsize=9)

        plt.savefig(f"{spacecraft.name.replace('/', '_')}_earth_van_allen.png", dpi=300, bbox_inches="tight")
        plt.show()

    return {
        "parking_dwell_hr": parking_dwell_hr,
        "inner_dwell_min": inner_dwell_min,
        "outer_dwell_min": outer_dwell_min,
        "total_transit_min": total_transit_min,
        "total_proton_fluence_cm2": total_proton_fluence,
        "total_electron_fluence_cm2": total_electron_fluence,
        "peak_dose_rate_rad_hr": np.max(dose_rate_rad_s) * 3600.0,
        "total_tid_rad": total_tid_rad,
        "total_tid_krad": total_tid_krad,
    }

# Example usage:
# earth_rad = analyze_earth_van_allen_exposure(sc, earth, shielding_mm_al=2.54)