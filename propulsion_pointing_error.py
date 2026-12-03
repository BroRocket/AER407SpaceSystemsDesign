from datetime import datetime, timedelta
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from ProbeOrbit.Orbit_Mission_Simulation.orbiting_bodies import CelestialBody, Spacecraft
from ProbeOrbit.Orbital_Mission_Planning.ephemeris import Ephemeris
from targeting import NBody, leo_departure_state, correct_velocity, jupiter_approach_target


# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
AU, DAY = 149597870700, 86400.0
MU_SUN = 1.32712440041279419e20

RESULTS_CSV = os.path.join("Jupiter Gravity Assist Data", "jupiter_assist_results.csv")
LEG1_CSV = os.path.join("Jupiter Gravity Assist Data", "leg1_earth_jupiter.csv")
LEG2_CSV = os.path.join("Jupiter Gravity Assist Data", "leg2_jupiter_comet.csv")
CASE_INDEX = 0
DAYS_AFTER_RENDEZVOUS = 365
STANDOFF = 50*1000 # desired 50km orbit
CORRECTION_BURN_AT = 1                 # "periapsis" or days after Jupiter
RENDEZVOUS_MODE = "orbit"              # "orbit" or "follow"

# Pointing-error sweeps
JUPITER_ERRORS = np.linspace(0, 1, 20)   # degrees
COMET_ERRORS = np.linspace(0, 0.05, 1000)    # degrees
ERROR_AZIMUTHS = np.arange(0, 360, 18)     # degrees
JUPITER_RECOVERY_DAYS = 30                 # later TCM opportunity

# Replace these illustrative limits with mission requirements.
MIN_PERIAPSIS = 5*1000    # min 5km from comet centre
MAX_APOAPSIS = 200*1000     # max 200km from comet centre


def case_vector(case, prefix):
    return np.array([case[f"{prefix}_{axis}"] for axis in "xyz"], dtype=float)


def jupiter_vinf_vectors(case):
    if "vinf_jupiter_in_x" in case.index:
        return case_vector(case, "vinf_jupiter_in"), case_vector(case, "vinf_jupiter_out")
    leg1, leg2 = pd.read_csv(LEG1_CSV), pd.read_csv(LEG2_CSV)
    row1 = leg1[(leg1.start_date == case.departure_date) & (leg1.end_date == case.jupiter_date)].iloc[0]
    row2 = leg2[(leg2.start_date == case.jupiter_date) & (leg2.end_date == case.arrival_date)].iloc[0]
    return case_vector(row1, "vinf_end"), case_vector(row2, "vinf_start")


def perturb_burn(dv, angle_deg, azimuth_deg):
    """Rotate a 3-D burn by angle_deg; preserve its magnitude."""
    mag = np.linalg.norm(dv)
    if mag == 0 or angle_deg == 0:
        return dv.copy()
    d = dv / mag
    ref = np.array([0., 0., 1.])
    if abs(np.dot(d, ref)) > 0.95:
        ref = np.array([0., 1., 0.])
    e1 = np.cross(d, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    theta, phi = np.radians([angle_deg, azimuth_deg])
    direction = np.cos(theta)*d + np.sin(theta)*(np.cos(phi)*e1 + np.sin(phi)*e2)
    return mag * direction


def comet_orbit(r, v, mu):
    """Two-body osculating orbit relative to the comet."""
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    energy = 0.5*vn**2 - mu/rn
    h = np.linalg.norm(np.cross(r, v))
    e = np.sqrt(max(0.0, 1 + 2*energy*h**2/mu**2))
    if energy >= 0:
        return energy, e, np.nan, np.inf
    rp = h**2 / (mu*(1 + e))
    ra = np.inf if e >= 1 else h**2 / (mu*(1 - e))
    return energy, e, rp, ra


def run_pointing_sweep(dv, errors, azimuths, evaluator, description):
    """Evaluate all error magnitudes and azimuths with a live ETA progress bar."""
    rows = []
    total_evaluations = len(errors) * len(azimuths)

    with tqdm(total=total_evaluations, desc=description, unit="case",
              dynamic_ncols=True, smoothing=0.1) as progress:
        for angle in errors:
            cases = []
            for az in azimuths:
                cases.append(evaluator(perturb_burn(dv, angle, az), angle, az))
                progress.update(1)

            rows.append({"Pointing Error (deg)": angle, **{
                key: min(c[key] for c in cases) if key in ("periapsis_m", "captured", "orbit_acceptable")
                     else max(c[key] for c in cases)
                for key in cases[0]
            }})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LOAD CASE AND EPHEMERIDES
# ---------------------------------------------------------------------------
orbits = Ephemeris()
case = pd.read_csv(RESULTS_CSV).iloc[CASE_INDEX]
departure_date = datetime.strptime(case.departure_date, "%Y-%m-%d")
jupiter_date = datetime.strptime(case.jupiter_date, "%Y-%m-%d")
rendezvous_date = datetime.strptime(case.arrival_date, "%Y-%m-%d")
end_date = rendezvous_date + timedelta(days=DAYS_AFTER_RENDEZVOUS)

print(f"Case {CASE_INDEX}: launch {case.departure_date}, Jupiter {case.jupiter_date}, "
      f"comet rendezvous {case.arrival_date}")

comet = CelestialBody("3I/ATLAS", 2202.52, departure_date, end_date, csv_file="Ephemeris/3IATLAS.csv")
print("Loaded COmet")
mercury = CelestialBody("Mercury", 2.2031870799e13, departure_date, end_date, csv_file="Ephemeris/MERCURY.csv")
print("Loaded Mercury")
venus = CelestialBody("Venus", 3.24858592e14, departure_date, end_date, csv_file="Ephemeris/VENUS.csv")
print("Loaded Venus")
earth = CelestialBody("Earth", 3.986004418e14, departure_date, end_date, csv_file="Ephemeris/EARTH.csv")
print("Loaded Earth")
mars = CelestialBody("Mars", 4.282837e13, departure_date, end_date, csv_file="Ephemeris/MARS.csv")
print("Loaded Mars")
jupiter = CelestialBody("Jupiter", 1.26686534e17, departure_date, end_date, csv_file="Ephemeris/JUPITER.csv")
print("Loaded Jupiter")
saturn = CelestialBody("Saturn", 3.7931187e16, departure_date, end_date, csv_file="Ephemeris/SATURN.csv")
print("Loaded Saturn")
uranus = CelestialBody("Uranus", 5.793939e15, departure_date, end_date, csv_file="Ephemeris/URANUS.csv")
print("Loaded Uranus")
neptune = CelestialBody("Neptune", 6.836529e15, departure_date, end_date, csv_file="Ephemeris/NEPTUNE.csv")
print("Loaded Neptune")
bodies = [comet, mercury, venus, earth, mars, jupiter, saturn, uranus, neptune]
nbody = NBody(bodies, MU_SUN)

t_launch = 0.0
t_jupiter = (jupiter_date - departure_date).total_seconds()
t_arrival = (rendezvous_date - departure_date).total_seconds()
t_end = (end_date - departure_date).total_seconds()
v_inf_departure = case_vector(case, "vinf_departure") * 1000
vinf_in, vinf_out = jupiter_vinf_vectors(case)
v_jupiter = jupiter.get_velocity(t_jupiter)
v_into_jupiter, v_out_jupiter = v_jupiter + vinf_in*1000, v_jupiter + vinf_out*1000
rp_jupiter = case.periapsis_radius_km * 1000


# ---------------------------------------------------------------------------
# EARTH DEPARTURE AND JUPITER APPROACH
# ---------------------------------------------------------------------------
r0, v0, leo_burn = leo_departure_state(
    earth.get_state(t_launch), earth.get_velocity(t_launch), v_inf_departure,
    altitude_m=400e3, inclination_deg=28.5
)
t_aim = t_jupiter - 0.5*DAY
aim_point = jupiter_approach_target(
    jupiter.get_state(t_aim), v_into_jupiter, v_out_jupiter,
    jupiter.get_velocity(t_jupiter), rp_jupiter, jupiter.mu, 0.5*DAY
)
print("Correcting launch state for Jupiter flyby...")
y_launch, _ = correct_velocity(nbody, np.r_[r0, v0], t_launch, t_aim, aim_point, tol_m=100.)

r_earth = earth.get_state(t_launch)
v_earth = earth.get_velocity(t_launch)
r_parking = np.linalg.norm(r0 - r_earth)
flight_dir = (v0 - v_earth) / np.linalg.norm(v0 - v_earth)
v_parking = v_earth + np.sqrt(earth.mu/r_parking)*flight_dir
injection_dv = y_launch[3:] - v_parking
print(f"LEO injection burn: {np.linalg.norm(injection_dv):.1f} m/s")

# Find Jupiter periapsis time for the optional periapsis burn.
y_aim = nbody.propagate(y_launch, t_launch, t_aim)
approach = nbody.propagate(y_aim, t_aim, t_aim + DAY, dense=True)
periapsis = nbody.closest_approach(approach, jupiter.name, t_aim, t_aim + DAY)
if CORRECTION_BURN_AT == "periapsis":
    t_tcm = periapsis["t"]
else:
    t_tcm = t_jupiter + float(CORRECTION_BURN_AT)*DAY

print(f"Jupiter periapsis: {periapsis['distance_m']/1e3:,.0f} km from centre; "
      f"burn epoch {t_tcm/DAY:.3f} days")

grid = np.asarray(earth.times_in_seconds)
leg1 = Spacecraft("Hitchhiker 1", y_launch[:3], y_launch[3:])
leg1.propogate_orbit(t_launch, t_tcm, MU_SUN, celestial_bodies=bodies,
                     t_eval=np.r_[grid[(grid >= t_launch) & (grid < t_tcm)], t_tcm])
y_tcm = np.r_[leg1.r[:, -1], leg1.v[:, -1]]

# Nominal Jupiter correction burn targets the comet's 50 km sunward standoff point.
r_comet_arr = comet.get_state(t_arrival)
target_pos = r_comet_arr - STANDOFF*r_comet_arr/np.linalg.norm(r_comet_arr)
y_after, _ = correct_velocity(nbody, y_tcm, t_tcm, t_arrival, target_pos, tol_m=100.)
tcm = y_after[3:] - y_tcm[3:]
print(f"Jupiter correction burn: {np.linalg.norm(tcm):.3f} m/s")


# ---------------------------------------------------------------------------
# JUPITER BURN POINTING SENSITIVITY
# Perturbed trajectory is propagated to a later recovery opportunity. The
# corrector then estimates the extra impulsive TCM needed to recover the
# original comet standoff target by the rendezvous date.
# ---------------------------------------------------------------------------
# t_recovery = min(t_tcm + JUPITER_RECOVERY_DAYS*DAY, t_arrival - DAY)
# if t_recovery <= t_tcm:
#     raise ValueError("Jupiter recovery epoch must be after the correction burn and before arrival.")


# def evaluate_jupiter(dv_actual, angle, azimuth):
#     y_perturbed = y_tcm.copy()
#     y_perturbed[3:] += dv_actual
#     state_recovery = nbody.propagate(y_perturbed, t_tcm, t_recovery)
#     state_corrected, _ = correct_velocity(
#         nbody, state_recovery, t_recovery, t_arrival, target_pos, tol_m=100.
#     )
#     extra_dv = np.linalg.norm(state_corrected[3:] - state_recovery[3:])
#     state_arrival = nbody.propagate(y_perturbed, t_tcm, t_arrival)
#     miss = np.linalg.norm(state_arrival[:3] - target_pos)
#     return {"miss_m": miss, "recovery_dv": extra_dv}


# print("Running Jupiter pointing sweep...")
# jupiter_results = run_pointing_sweep(tcm, JUPITER_ERRORS, ERROR_AZIMUTHS, evaluate_jupiter, "Jupiter sweep")
# jupiter_results.to_csv("Jupiter Pointing Sensitivity.csv", index=False)
# jupiter_limit = jupiter_results.loc[
#     jupiter_results.recovery_dv <= 1.0, "Pointing Error (deg)"
# ]
# if len(jupiter_limit):
#     print(f"Jupiter pointing limit for <= 1 m/s recovery TCM: {jupiter_limit.max():.3f} deg")
# else:
#     print("Jupiter sweep: even zero-error case exceeds the 1 m/s recovery allowance.")

# plt.figure()
# plt.plot(jupiter_results["Pointing Error (deg)"], jupiter_results["recovery_dv"])
# plt.xlabel("Jupiter correction burn pointing error (deg)")
# plt.ylabel("Worst-case recovery TCM (m/s)")
# plt.title("Jupiter Correction Burn Pointing Sensitivity")
# plt.grid()
# plt.tight_layout()
# plt.savefig("Jupiter Pointing Sensitivity.png", dpi=200)


# ---------------------------------------------------------------------------
# COAST TO COMET AND CALCULATE NOMINAL RENDEZVOUS BURN
# ---------------------------------------------------------------------------
leg2 = Spacecraft("Hitchhiker 1", y_after[:3], y_after[3:])
leg2.propogate_orbit(t_tcm, t_arrival, MU_SUN, celestial_bodies=bodies,
                     t_eval=np.r_[t_tcm, grid[(grid > t_tcm) & (grid < t_arrival)], t_arrival])

v_before_rv = leg2.v[:, -1]
r_rel = leg2.r[:, -1] - comet.get_state(t_arrival)
v_comet = comet.get_velocity(t_arrival)
v_target = v_comet.copy()
if RENDEZVOUS_MODE == "orbit":
    n_hat = np.cross(comet.get_state(t_arrival), v_comet)
    n_hat /= np.linalg.norm(n_hat)
    t_hat = np.cross(n_hat, r_rel)
    t_hat /= np.linalg.norm(t_hat)
    v_target += np.sqrt(comet.mu/np.linalg.norm(r_rel))*t_hat
dv_rv = v_target - v_before_rv

r_now = np.linalg.norm(r_rel)
v_circular = np.sqrt(comet.mu/r_now)
v_escape = np.sqrt(2*comet.mu/r_now)
print(f"Comet rendezvous range: {r_now/1000:.2f} km")
print(f"Nominal rendezvous burn: {np.linalg.norm(dv_rv):.3f} m/s")
print(f"Circular speed: {v_circular:.4f} m/s; escape speed: {v_escape:.4f} m/s")


# ---------------------------------------------------------------------------
# COMET BURN POINTING SENSITIVITY
# Evaluate the immediate two-body osculating orbit for every pointing
# direction. This is a capture/orbit screening test, not a long-term stability
# proof (solar tides and comet outgassing are not included here).
# ---------------------------------------------------------------------------
def evaluate_comet(dv_actual, angle, azimuth):
    v_actual_rel = v_before_rv + dv_actual - v_comet
    energy, ecc, rp, ra = comet_orbit(r_rel, v_actual_rel, comet.mu)
    return {
        "energy": energy,
        "eccentricity": ecc,
        "periapsis_m": rp,
        "apoapsis_m": ra,
        "captured": float(energy < 0),
        "orbit_acceptable": float(energy < 0 and rp >= MIN_PERIAPSIS and ra <= MAX_APOAPSIS)
    }


print("Running comet pointing sweep...")
comet_results = run_pointing_sweep(dv_rv, COMET_ERRORS, ERROR_AZIMUTHS, evaluate_comet, "Comet sweep")
comet_results["Capture"] = comet_results["captured"] == 1.0
comet_results["Orbit Acceptable"] = comet_results["orbit_acceptable"] == 1.0
comet_results.to_csv("Comet Pointing Sensitivity.csv", index=False)

capture_ok = comet_results[comet_results["Capture"]]
orbit_ok = comet_results[comet_results["Orbit Acceptable"]]
if len(capture_ok):
    print(f"Worst-case capture limit: {capture_ok['Pointing Error (deg)'].max():.3f} deg")
else:
    print("No pointing error in the sweep satisfies the capture condition.")
if len(orbit_ok):
    print(f"Worst-case orbit-envelope limit: {orbit_ok['Pointing Error (deg)'].max():.3f} deg")
else:
    print("No pointing error in the sweep satisfies the selected orbit envelope.")

plt.figure()
plt.plot(comet_results["Pointing Error (deg)"], comet_results["energy"])
plt.axhline(0, color="red", linestyle="--", label="Escape boundary")
plt.xlabel("Comet braking burn pointing error (deg)")
plt.ylabel("Worst-case specific orbital energy (J/kg)")
plt.title("Comet Capture Sensitivity")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("Comet Capture Sensitivity.png", dpi=200)

plt.figure()
plt.plot(comet_results["Pointing Error (deg)"], comet_results["periapsis_m"]/1000,
         label="Worst-case minimum periapsis")
plt.plot(comet_results["Pointing Error (deg)"], comet_results["apoapsis_m"]/1000,
         label="Worst-case maximum apoapsis")
plt.axhline(MIN_PERIAPSIS/1000, color="red", linestyle="--", label="Minimum periapsis limit")
plt.axhline(MAX_APOAPSIS/1000, color="green", linestyle="--", label="Maximum apoapsis limit")
plt.xlabel("Comet braking burn pointing error (deg)")
plt.ylabel("Osculating orbital radius (km)")
plt.title("Comet Orbit Envelope vs Pointing Error")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("Comet Orbit Envelope.png", dpi=200)

print("Pointing analysis complete. CSV results and plots saved in the working directory.")
