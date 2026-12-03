import numpy as np
import matplotlib.pyplot as plt

####Data Sources####
# Hubble Space Telescope Observations of the Interstellar Interloper 3I/ATLAS
# David Jewitt, Man-To Hui, Max Mutchler, Yoonyoung Kim, and Jessica Agarwal

# Published 2025 August 21 • © 2025. The Author(s). Published by the American Astronomical Society.
# The Astrophysical Journal Letters, Volume 990, Number 1

#Upper Limit on the Non-Gravitational Acceleration and Lower Limits on the Nucleus Mass and Diameter of 3I/ATLAS Richard Cloete ,1 Abraham Loeb ,1 and Peter Vereˇ s 2

G = 6.67430e-11

r_comet_lower = 0.22 * 1000
r_comet_upper = 2.8 *1000 

m_comet_lower = 4.4e10
m_comet_upper = 3.3e13 * 1.1 # could exceed

orbit_radius_lower = 500
orbit_radius_upper = 100000

N_RADIUS = 60
N_ORBIT = 100

r_comet = np.linspace(
    r_comet_lower,
    r_comet_upper,
    N_RADIUS
)

orbit_radius = np.geomspace(
    orbit_radius_lower,
    orbit_radius_upper,
    N_ORBIT
)

# Create 2D mesh
R_COMET, R_ORBIT = np.meshgrid(
    r_comet,
    orbit_radius
)

mass_values = np.geomspace(
    m_comet_lower,
    m_comet_upper,
    2
)

fig = plt.figure(figsize=(18, 12))

for i, m_comet in enumerate(mass_values):

    ax = fig.add_subplot(
        1, 2, i + 1,
        projection="3d"
    )

    # Circular orbital velocity [m/s]
    V_ORBIT = np.sqrt(
        G * m_comet / R_ORBIT
    )

    # Exclude trajectories passing through the comet
    V_ORBIT[R_ORBIT <= R_COMET] = np.nan

    surface = ax.plot_surface(
        R_COMET / 1000,       # Comet radius [km]
        R_ORBIT / 1000,       # Orbit radius [km]
        V_ORBIT,              # Velocity [m/s]
        cmap="viridis",
        edgecolor="none",
        antialiased=True
    )

    ax.set_title(
        f"Comet mass = {m_comet:.2e} kg"
    )

    ax.set_xlabel("Comet Radius [km]")
    ax.set_ylabel("Orbit Radius [km]")
    ax.set_zlabel("Circular Velocity [m/s]")

    fig.colorbar(
        surface,
        ax=ax,
        shrink=0.6,
        pad=0.1,
        label="Velocity [m/s]"
    )

plt.tight_layout()
plt.show()


# ============================================================
# Delta-v calculations for maximum comet mass
# ============================================================

# Maximum gravitational parameter
m_comet_max = m_comet_upper
mu = G * m_comet_max

# Orbital radii measured from the comet centre [m]
r1 = 3_000.0 + r_comet_lower      # 3 km orbit
r2 = 50_000.0 + r_comet_lower     # 50 km orbit

# Circular orbital velocities [m/s]
v1 = np.sqrt(mu / r1)
v2 = np.sqrt(mu / r2)

# ------------------------------------------------------------
# 1. Hohmann transfer: 3 km -> 50 km
# ------------------------------------------------------------

# Transfer ellipse semi-major axis
a_transfer = (r1 + r2) / 2

# Velocities on the transfer ellipse at each orbit
v_transfer_1 = np.sqrt(mu * (2 / r1 - 1 / a_transfer))
v_transfer_2 = np.sqrt(mu * (2 / r2 - 1 / a_transfer))

# Magnitudes of the two burns
dv_burn_1 = abs(v_transfer_1 - v1)
dv_burn_2 = abs(v2 - v_transfer_2)

dv_hohmann = dv_burn_1 + dv_burn_2

# ------------------------------------------------------------
# 2. 90-degree inclination change at each altitude
# ------------------------------------------------------------

inclination_change = np.radians(90)

dv_plane_3km = (2 * v1 * np.sin(inclination_change / 2))

dv_plane_50km = (2 * v2 * np.sin(inclination_change / 2))

# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------

print(f"Comet mass: {m_comet_max:.3e} kg")
print(f"Gravitational parameter: {mu:.3f} m^3/s^2")

print("\nCircular orbital velocities:")
print(f"  3 km orbit:  {v1:.4f} m/s")
print(f" 50 km orbit:  {v2:.4f} m/s")

print("\nHohmann transfer (3 km -> 50 km):")
print(f"  First burn:  {dv_burn_1:.4f} m/s")
print(f"  Second burn: {dv_burn_2:.4f} m/s")
print(f"  Total:       {dv_hohmann:.4f} m/s")

print("\n90-degree inclination changes:")
print(f"  At 3 km:     {dv_plane_3km:.4f} m/s")
print(f"  At 50 km:    {dv_plane_50km:.4f} m/s")

# ============================================================
# Delta-v calculations for comet orbital manoeuvres
# ============================================================

# Maximum gravitational parameter
mu = G * m_comet_upper
print(f"Max mu: {mu}")

# Orbital altitudes [km]
altitudes_km = np.arange(3, 1001, 1)

# Orbital radii measured from comet centre [m]
radii = altitudes_km * 1000 + r_comet_lower

# Initial orbit: 3 km
r1 = 3_000 + r_comet_lower

# Circular orbital velocities
v1 = np.sqrt(mu / r1)
v_circular = np.sqrt(mu / radii)

# ------------------------------------------------------------
# 1. Hohmann transfer: 3 km -> 4-100 km
# ------------------------------------------------------------

a_transfer = (r1 + radii) / 2

v_transfer_1 = np.sqrt(mu * (2 / r1 - 1 / a_transfer))
v_transfer_2 = np.sqrt(mu * (2 / radii - 1 / a_transfer))

dv_hohmann = (
    np.abs(v_transfer_1 - v1) +
    np.abs(v_circular - v_transfer_2)
)

# ------------------------------------------------------------
# 2. Inclination change at each altitude
# ------------------------------------------------------------

inclination_change = np.radians(90)

dv_inclination = (
    2 * v_circular * np.sin(inclination_change / 2)
)

# ------------------------------------------------------------
# 3. Plot results
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Hohmann transfer
axes[0].plot(altitudes_km, dv_hohmann, "b-", linewidth=2)
axes[0].set_title("Hohmann Transfer: 3 km to Target Orbit")
axes[0].set_xlabel("Target orbital altitude [km]")
axes[0].set_ylabel("Total Δv [m/s]")
axes[0].grid(True, alpha=0.3)

# Inclination change
axes[1].plot(altitudes_km, dv_inclination, "r-", linewidth=2)
axes[1].set_title("90° Inclination Change")
axes[1].set_xlabel("Orbital altitude [km]")
axes[1].set_ylabel("Δv [m/s]")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================
# Landing delta-v and impact velocity calculations
# ============================================================

def calculate_landing_dv(altitude_km):

    r0 = r_comet_lower + altitude_km * 1000
    rp = r_comet_lower

    # Initial circular orbit
    v0 = np.sqrt(mu / r0)

    # Transfer ellipse
    a = (r0 + rp) / 2

    # Velocities at apoapsis and periapsis
    va = np.sqrt(mu * (2 / r0 - 1 / a))
    vp = np.sqrt(mu * (2 / rp - 1 / a))

    # Required de-orbit burn
    dv_deorbit = v0 - va

    # Impact velocity (assuming no landing burn)
    v_impact = vp

    v_escape = np.sqrt(2 * mu / r0)

    # Total delta-v for landing with zero touchdown velocity
    dv_total = dv_deorbit + v_impact

    return dv_deorbit, v_impact, dv_total, v_escape


# Calculate across orbital altitudes
altitudes_km = np.arange(0, 101, 0.1)

results = np.array([
    calculate_landing_dv(h)
    for h in altitudes_km
])

dv_deorbit = results[:, 0]
v_impact = results[:, 1]
dv_total = results[:, 2]
v_escape = results[:, 3]


# ============================================================
# Plot results
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(17, 5))

# # 1. Delta-v requirements
# axes[0].plot(altitudes_km, dv_deorbit, label="De-orbit Δv")
# axes[0].plot(altitudes_km, dv_total, label="Total Δv (zero touchdown velocity)")
# axes[0].set_xlabel("Initial orbital altitude [km]")
# axes[0].set_ylabel("Δv [m/s]")
# axes[0].set_title("Landing Propulsion Requirements")
# axes[0].legend()

# 2. Impact velocity
axes[0].plot(altitudes_km, v_impact, "r-", linewidth=2)
axes[0].set_xlabel("Initial orbital altitude [km]")
axes[0].set_ylabel("Impact velocity [m/s]")
axes[0].set_title("Ballistic Landing Impact Velocity")

# 3. Escape velocity
axes[1].plot(altitudes_km, v_escape, "g-", linewidth=2)
axes[1].set_xlabel("Altitude above comet [km]")
axes[1].set_ylabel("Escape velocity [m/s]")
axes[1].set_title("Comet Escape Velocity")

for ax in axes:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================
# Print example results
# ============================================================

for altitude in [3, 5, 10, 25, 50, 100]:

    orbital_period = (2.0 * np.pi * np.sqrt((r_comet_upper + altitude*1000)**3 / (m_comet_upper * G)))
    speed = np.sqrt((m_comet_upper * G) / (r_comet_upper + altitude*1000))

    dv_deorbit, v_impact, dv_total, escpae_v = calculate_landing_dv(altitude)

    print(
        f"{altitude:3d} km | "
        f"Orbit Speed: {speed:.3f} m/s"
        f"Orbit Period: {(orbital_period / 60 / 60):.3f} h |"
        f"De-orbit: {dv_deorbit:.3f} m/s | "
        f"Impact: {v_impact:.3f} m/s | "
        f"Total: {dv_total:.3f} m/s | "
        f"Escape V: {escpae_v:.3f} m/s"
    )

