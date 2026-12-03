import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from datetime import timedelta, datetime

from ProbeOrbit.Orbit_Mission_Simulation.orbiting_bodies import CelestialBody
from ProbeOrbit.Orbital_Mission_Planning.ephemeris import Ephemeris

# ============================================================
# Constants
# ============================================================

MU_COMET = 2202.52                    # m^3/s^2
MU_SUN = 1.32712440041279419e20       # m^3/s^2

YEAR = 365.25 * 86400.0               # seconds

START_DATE = datetime(2028, 3, 21)


# ============================================================
# Utility functions
# ============================================================

def norm(x):
    return np.linalg.norm(x)


def get_comet_state(comet: CelestialBody, date):
    """
    Adapt this function if your CelestialBody.get_state()
    returns its data in a different format.

    Expected:
        position [m]
        velocity [m/s]
    """
    t = (date - START_DATE).total_seconds()

    r = comet.get_state(t)
    v = comet.get_velocity(t)

    return r, v


# ============================================================
# Solar differential acceleration
# ============================================================

def solar_differential_acceleration(r_comet, r_rel):
    """
    Acceleration of spacecraft relative to comet due to the Sun.

    a_rel_sun =
        a_sun(spacecraft) - a_sun(comet)

    where

        r_spacecraft = r_comet + r_rel
    """

    r_sc = r_comet + r_rel

    a_sc = -MU_SUN * r_sc / norm(r_sc)**3
    a_comet = -MU_SUN * r_comet / norm(r_comet)**3

    return a_sc - a_comet


# ============================================================
# Relative spacecraft dynamics
# ============================================================

def make_dynamics(comet, epoch):
    """
    Creates the ODE function for the spacecraft relative
    to the comet.

    State:
        y = [x, y, z, vx, vy, vz]

    All relative to the comet.
    """

    def dynamics(t, y):

        r_rel = y[:3]
        v_rel = y[3:]

        date = START_DATE + timedelta(seconds=float(t))

        r_comet, v_comet = get_comet_state(comet, date)

        # Gravity from comet
        a_comet = -MU_COMET * r_rel / norm(r_rel)**3

        # Differential gravity from Sun
        a_sun = solar_differential_acceleration(
            r_comet,
            r_rel
        )

        a_total = a_comet + a_sun

        return np.hstack((v_rel, a_total))

    return dynamics


# ============================================================
# Initial circular orbit
# ============================================================

def circular_orbit_initial_state(
    comet,
    epoch,
    altitude,
    plane_normal=np.array([0.0, 0.0, 1.0])
):
    """
    Creates an initial circular orbit around the comet.

    altitude:
        altitude above comet center [m]

    plane_normal:
        normal vector defining orbital plane.
    """

    r0_mag = altitude

    # Start on +x axis
    r_hat = np.array([1.0, 0.0, 0.0])

    # Make sure r_hat lies in orbital plane
    plane_normal = plane_normal / norm(plane_normal)

    r_hat -= np.dot(r_hat, plane_normal) * plane_normal
    r_hat /= norm(r_hat)

    # Tangential direction
    t_hat = np.cross(plane_normal, r_hat)
    t_hat /= norm(t_hat)

    r_rel = r0_mag * r_hat

    # Two-body circular velocity
    v_circular = np.sqrt(MU_COMET / r0_mag)

    v_rel = v_circular * t_hat

    return np.hstack((r_rel, v_rel))


# ============================================================
# Station keeping simulation
# ============================================================

def simulate_station_keeping(
    comet,
    epoch,
    altitude_km,
    simulation_days=365.25,
    correction_fraction_of_orbit=0.25,
    rtol=1e-9,
    atol=1e-6
):
    """
    Simulates station keeping around the comet.

    A correction is performed every fraction of an orbit.

    Returns:
        total_dv [m/s]
        number_of_burns
        history
    """

    altitude = altitude_km * 1000.0

    # --------------------------------------------------------
    # Initial circular orbit
    # --------------------------------------------------------

    y = circular_orbit_initial_state(
        comet,
        epoch,
        altitude
    )

    # Circular orbit characteristics
    v_circular = np.sqrt(MU_COMET / altitude)

    orbital_period = (
        2.0 * np.pi *
        np.sqrt(altitude**3 / MU_COMET)
    )

    correction_interval = (
        correction_fraction_of_orbit *
        orbital_period
    )

    total_time = simulation_days * 86400.0

    dynamics = make_dynamics(comet, epoch)

    # --------------------------------------------------------
    # Simulation variables
    # --------------------------------------------------------

    current_time = 0.0
    total_dv = 0.0
    burn_count = 0

    history = []

    # --------------------------------------------------------
    # Propagate between station keeping burns
    # --------------------------------------------------------

    while current_time < total_time:

        next_time = min(
            current_time + correction_interval,
            total_time
        )

        sol = solve_ivp(
            dynamics,
            (current_time, next_time),
            y,
            method="DOP853",
            rtol=rtol,
            atol=atol
        )

        y = sol.y[:, -1]
        current_time = next_time

        # ----------------------------------------------------
        # Current relative state
        # ----------------------------------------------------

        r = y[:3]
        v = y[3:]

        r_mag = norm(r)

        # ----------------------------------------------------
        # Desired circular velocity at CURRENT position
        # ----------------------------------------------------

        r_hat = r / r_mag

        # Angular momentum direction
        h = np.cross(r, v)

        if norm(h) < 1e-12:
            break

        h_hat = h / norm(h)

        # Tangential direction
        t_hat = np.cross(h_hat, r_hat)
        t_hat /= norm(t_hat)

        # Desired circular velocity
        v_required = np.sqrt(MU_COMET / r_mag)

        v_desired = v_required * t_hat

        # ----------------------------------------------------
        # Required impulsive correction
        # ----------------------------------------------------

        delta_v_vector = v_desired - v

        delta_v = norm(delta_v_vector)

        total_dv += delta_v
        burn_count += 1

        # ----------------------------------------------------
        # Apply burn
        # ----------------------------------------------------

        y[3:] = v_desired

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        history.append({
            "time_days": current_time / 86400.0,

            "radius_km": r_mag / 1000.0,

            "velocity_mps": norm(v),

            "desired_velocity_mps": v_required,

            "delta_v_mps": delta_v,

            "total_dv_mps": total_dv
        })

    return total_dv, burn_count, history



def simulate_threshold_station_keeping(
    comet,
    epoch,
    altitude_km,
    dv_threshold=1.0,
    simulation_days=365.25,
    rtol=1e-9,
    atol=1e-6,
    max_step_fraction=1.0/50.0
):
    """
    Propagates a spacecraft orbit around a comet and performs
    a circularisation burn whenever the required correction
    reaches a specified delta-v threshold.

    Parameters
    ----------
    comet : CelestialBody
        Comet object used for ephemeris calculations.

    epoch : datetime
        Initial simulation epoch.

    altitude_km : float
        Initial orbital radius in km (as in the original model).

    dv_threshold : float
        Delta-v threshold triggering a correction burn [m/s].

    simulation_days : float
        Total propagation duration [days].

    rtol, atol : float
        Numerical integration tolerances.

    max_step_fraction : float
        Maximum integration step as a fraction of the nominal
        orbital period. Helps ensure threshold crossings are
        detected reliably.

    Returns
    -------
    intervals_days : ndarray
        Time between successive burns, including the time
        from initial orbit insertion to the first burn [days].

    history : list
        Information recorded at each correction burn.
    """

    # --------------------------------------------------------
    # Initial circular orbit
    # --------------------------------------------------------

    altitude = altitude_km * 1000.0

    y = circular_orbit_initial_state(
        comet,
        epoch,
        altitude
    )

    orbital_period = (
        2.0 * np.pi *
        np.sqrt(altitude**3 / MU_COMET)
    )

    max_step = max_step_fraction * orbital_period

    total_time = simulation_days * 86400.0

    dynamics = make_dynamics(comet, epoch)

    # --------------------------------------------------------
    # Simulation variables
    # --------------------------------------------------------

    current_time = 0.0
    last_burn_time = 0.0

    burn_count = 0
    total_dv = 0.0

    intervals_days = []
    history = []

    # --------------------------------------------------------
    # Function to calculate required circularisation delta-v
    # --------------------------------------------------------

    def calculate_circularisation_dv(state):

        r = state[:3]
        v = state[3:]

        r_mag = norm(r)

        r_hat = r / r_mag

        h = np.cross(r, v)

        if norm(h) < 1e-12:
            return np.inf, np.zeros(3)

        h_hat = h / norm(h)

        t_hat = np.cross(h_hat, r_hat)
        t_hat /= norm(t_hat)

        v_required = np.sqrt(MU_COMET / r_mag)

        v_desired = v_required * t_hat

        dv_vector = v_desired - v

        return norm(dv_vector), v_desired

    # --------------------------------------------------------
    # Propagate until the delta-v threshold is reached
    # --------------------------------------------------------

    while current_time < total_time:

        # Time at which the current propagation segment begins.
        segment_start = current_time

        # Event function: triggers when required delta-v reaches
        # the specified threshold.
        #
        # The small initial-time exclusion prevents solve_ivp
        # from detecting the previous burn as a new event.

        def burn_event(t, state):

            if t <= segment_start + 1e-6:
                return -dv_threshold

            required_dv, _ = calculate_circularisation_dv(state)

            return required_dv - dv_threshold

        burn_event.terminal = True
        burn_event.direction = 1

        # ----------------------------------------------------
        # Integrate until the next burn or end of simulation
        # ----------------------------------------------------

        sol = solve_ivp(
            dynamics,
            (current_time, total_time),
            y,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            events=burn_event
        )

        if not sol.success:
            raise RuntimeError(
                f"Orbit propagation failed: {sol.message}"
            )

        y = sol.y[:, -1]

        # ----------------------------------------------------
        # Check whether a burn event occurred
        # ----------------------------------------------------

        if len(sol.t_events[0]) == 0:

            # No additional burn required during the remaining
            # simulation period.

            current_time = total_time
            break

        # Event time
        current_time = sol.t_events[0][0]

        # ----------------------------------------------------
        # Calculate required correction
        # ----------------------------------------------------

        required_dv, v_desired = calculate_circularisation_dv(y)

        delta_v = required_dv
        total_dv += delta_v

        r_mag = norm(y[:3])

        # ----------------------------------------------------
        # Calculate time since previous burn
        # ----------------------------------------------------

        interval = current_time - last_burn_time

        interval_days = interval / 86400.0

        intervals_days.append(interval_days)

        burn_count += 1

        # ----------------------------------------------------
        # Apply impulsive circularisation burn
        # ----------------------------------------------------

        y[3:] = v_desired

        # Update previous burn time
        last_burn_time = current_time

        # ----------------------------------------------------
        # Store burn information
        # ----------------------------------------------------

        history.append({

            "burn_number": burn_count,

            "time_days": current_time / 86400.0,

            "interval_days": interval_days,

            "radius_km": r_mag / 1000.0,

            "delta_v_mps": delta_v,

            "total_dv_mps": total_dv

        })

    return np.array(intervals_days), history

# ============================================================
# Run sweeps
# ============================================================

if __name__ == "__main__":

    # # --------------------------------------------------------
    # # Load comet
    # # --------------------------------------------------------

    # departure_date = START_DATE
    # arrival_date = datetime(2035, 3, 21)

    # comet = CelestialBody(
    #     "3I/ATLAS",
    #     2202.52,
    #     departure_date,
    #     arrival_date,
    #     csv_file="Ephemeris/3IATLAS.csv"
    # )

    # print("Loaded comet")

    # epoch = departure_date

    # # --------------------------------------------------------
    # # Orbital altitudes to investigate
    # # --------------------------------------------------------

    # altitudes_km = np.array([
    #     3,
    #     5,
    #     10,
    #     50,
    #     100
    # ])

    # # --------------------------------------------------------
    # # Simulation parameters
    # # --------------------------------------------------------

    # simulation_days = 1000

    # dv_threshold = 1.0  # m/s

    # # Dictionary to store results
    # results = {}

    # # --------------------------------------------------------
    # # Run altitude sweep
    # # --------------------------------------------------------

    # for altitude in altitudes_km:

    #     print("\n" + "=" * 60)

    #     print(f"Simulating altitude = {altitude:.2f} km")

    #     print("=" * 60)

    #     # Nominal orbital period
    #     r = altitude * 1000.0

    #     period = (
    #         2.0 * np.pi *
    #         np.sqrt(r**3 / MU_COMET)
    #     )

    #     print(
    #         f"  Orbital period = {period / 3600:.2f} hours"
    #     )

    #     # Run threshold-based station keeping
    #     intervals, history = simulate_threshold_station_keeping(
    #         comet=comet,
    #         epoch=epoch,
    #         altitude_km=altitude,
    #         dv_threshold=dv_threshold,
    #         simulation_days=simulation_days,
    #         rtol=1e-9,
    #         atol=1e-6
    #     )

    #     results[altitude] = {
    #         "intervals": intervals,
    #         "history": history
    #     }

    #     # ----------------------------------------------------
    #     # Print results
    #     # ----------------------------------------------------

    #     print(f"  Number of burns = {len(intervals)}")

    #     if len(intervals) > 0:

    #         print(
    #             f"  Mean time between burns = "
    #             f"{np.mean(intervals):.2f} days"
    #         )

    #         print(
    #             f"  Median time between burns = "
    #             f"{np.median(intervals):.2f} days"
    #         )

    #         print(
    #             f"  Minimum time between burns = "
    #             f"{np.min(intervals):.2f} days"
    #         )

    #         print(
    #             f"  Maximum time between burns = "
    #             f"{np.max(intervals):.2f} days"
    #         )

    #     else:

    #         print(
    #             f"  No burns required within "
    #             f"{simulation_days:.1f} days."
    #         )

    # # ========================================================
    # # Plot time between burns vs altitude
    # # ========================================================

    # plt.figure(figsize=(10, 7))

    # median_intervals = []

    # for altitude in altitudes_km:

    #     intervals = results[altitude]["intervals"]

    #     if len(intervals) > 0:

    #         # Individual burn intervals
    #         plt.scatter(
    #             np.full(len(intervals), altitude),
    #             intervals,
    #             alpha=0.5,
    #             s=35
    #         )

    #         median_intervals.append(np.median(intervals))

    #     else:

    #         median_intervals.append(np.nan)

    # median_intervals = np.array(median_intervals)

    # # Median interval trend
    # plt.plot(
    #     altitudes_km,
    #     median_intervals,
    #     "ko-",
    #     linewidth=2,
    #     markersize=7,
    #     label="Median time between burns"
    # )

    # plt.xlabel("Orbital altitude [km]")

    # plt.ylabel("Time between burns [days]")

    # plt.title(
    #     "3I/ATLAS Station Keeping: "
    #     "Time Between 1 m/s Correction Burns"
    # )

    # plt.xscale("log")
    # plt.yscale("log")

    # plt.grid(
    #     True,
    #     which="both",
    #     alpha=0.4
    # )

    # plt.legend()

    # plt.tight_layout()

    # plt.show()

    # exit()
    # --------------------------------------------------------
    # Next analysis of minimum dv per year
    # --------------------------------------------------------

    orbits = Ephemeris()

    departurte_date = START_DATE
    arrival_date = datetime(2030, 3, 21)

    # comet = CelestialBody(
    #     "3I/ATLAS",
    #     2202.52,
    #     orbits,
    #     "'DES=1004083'",
    #     departurte_date,
    #     arrival_date,
    #     vec_type=2
    # )
    comet = CelestialBody("3I/ATLAS", 2202.52, departurte_date, arrival_date, csv_file="Ephemeris/3IATLAS.csv")
    print("Loaded comet")

    epoch = departurte_date

    # --------------------------------------------------------
    # Altitudes to investigate
    # --------------------------------------------------------

    altitudes_km = np.array([
        3.0,
        5.0,
        10.0,
        50.0,
        100.0,
    ])
    altitudes_km += 0.22 #lower comet radius km

    # --------------------------------------------------------
    # Correction frequencies to investigate
    #
    # 0.25 = correction every 1/4 orbit
    # 0.5  = correction every 1/2 orbit
    # 1.0  = correction every orbit
    # 2.0  = correction every 2 orbits
    # 5.0  = correction every 5 orbits
    # --------------------------------------------------------

    correction_fractions = [
        1.0,
        2.0,
        5.0,
        10.0,
    ]

    # Dictionary to store results
    results = {}

    # --------------------------------------------------------
    # Run simulations
    # --------------------------------------------------------

    for correction_fraction in correction_fractions:

        print(
            "\n"
            + "=" * 60
        )

        print(
            f"Correction interval = "
            f"{correction_fraction} orbit(s)"
        )

        print(
            "=" * 60
        )

        station_keeping_dv = []
        burn_counts = []
        orbital_periods = []

        for altitude in altitudes_km:

            print(
                f"\nSimulating altitude = "
                f"{altitude:.2f} km"
            )

            # ------------------------------------------------
            # Nominal orbital period
            # ------------------------------------------------

            r = altitude * 1000.0

            period = (
                2 * np.pi *
                np.sqrt(
                    r**3 /
                    MU_COMET
                )
            )

            print(
                f"  Orbital period = "
                f"{period / 3600:.2f} hours"
            )

            # ------------------------------------------------
            # Station keeping simulation
            # ------------------------------------------------

            dv, burns, history = simulate_station_keeping(
                comet=comet,
                epoch=epoch,
                altitude_km=altitude,
                simulation_days=365.25,

                correction_fraction_of_orbit=
                    correction_fraction,

                rtol=1e-9,
                atol=1e-6
            )

            station_keeping_dv.append(dv)
            burn_counts.append(burns)
            orbital_periods.append(period)

            print(
                f"  Station keeping Δv = "
                f"{dv:.8f} m/s/year"
            )

            print(
                f"  Number of burns = "
                f"{burns}"
            )

        # ----------------------------------------------------
        # Save this correction frequency's results
        # ----------------------------------------------------

        results[correction_fraction] = {
            "dv": np.array(station_keeping_dv),
            "burns": np.array(burn_counts),
            "periods": np.array(orbital_periods)
        }

    # ========================================================
    # Plot Δv/year
    # ========================================================

    plt.figure(figsize=(10, 7))

    for correction_fraction in correction_fractions:

        dv = results[correction_fraction]["dv"]

        plt.loglog(
            altitudes_km,
            dv,
            "o-",
            label=(
                f"Every "
                f"{correction_fraction:g} orbit"
            )
        )

    plt.xlabel(
        "Altitude above comet [km]"
    )

    plt.ylabel(
        "Station Keeping Δv [m/s/year]"
    )

    plt.title(
        "3I/ATLAS Station Keeping Δv "
        "vs Altitude"
    )

    plt.grid(
        True,
        which="both"
    )

    plt.legend()

    plt.tight_layout()

    plt.show()