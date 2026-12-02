Thermal Control/thermal.py


import math
import matplotlib.pyplot as plt

# chassis dims
length = 1.65
width = 1.72
height = 1.57

# operating temperatures
temp_min = 0
temp_max = 50
margin = 11

T_hot = temp_max - margin + 273.15
T_cold = temp_min + margin + 273.15

A_total = 2 * (length*width + length*height + width*height)
A_face = max(length*width, length*height, width*height)

# properties
sigma = 5.67e-8
q_sol = 1353

alpha_s = 0.85
epsilon_outer = 0.85
epsilon_MLI = 0.02
epsilon_rad = 0.85

# RTG
power_launch = 100
decay = 0.017
design_life = 25

# power losses through comms and heaters
# comms
P_RF = 15+1
# heaters
P_heaters_out = 3.04 + 4.50 + 7.94 + 7.78 + 0.58 + 0.10
P_thermal_out = P_RF + P_heaters_out

# heat pipes
pipe_capacity = 5080
distance_rtg = 1
L_cm = 100 * distance_rtg
Q_pipe = pipe_capacity/L_cm


## HOT CASE
# sunlit temperature
T_outer = (alpha_s * q_sol / (epsilon_outer * sigma))**0.25
# heat entering the bus
Q_sun = epsilon_MLI * sigma * A_face * (T_outer**4 - T_hot**4)
# max heat load
Q_hot = power_launch + Q_sun
# radiator area
A_rad = Q_hot / (epsilon_rad * sigma * T_hot**4)
A_MLI = A_total - A_rad

print("HOT CASE")
print(f"Maximum design temperature: {T_hot - 273.15:.0f} C")
print(f"Total bus area: {A_total:.2f} m^2")
print(f"Sunlit MLI temperature: {T_outer - 273.15:.1f} C")
print(f"Solar heat entering bus: {Q_sun:.1f} W")
print(f"Total heat load: {Q_hot:.1f} W")
print(f"Radiator area: {A_rad:.3f} m^2")
print(f"MLI area: {A_MLI:.2f} m^2\n")


## COLD CASE
# heat losses through MLI and radiator
Q_MLI = epsilon_MLI * A_MLI * sigma * T_cold**4
Q_rad = epsilon_rad * A_rad * sigma * T_cold**4
Q_out = Q_MLI + Q_rad

# effective radiating area
A_eff = epsilon_MLI * A_MLI + epsilon_rad * A_rad

def electrical_power(t):
    return power_launch * (1 - decay)**t

def internal_heat(t):
    return electrical_power(t) - P_thermal_out

def bus_temp(Q):
    return (Q / (sigma * A_eff))**0.25 - 273.15

# end of life
Q_in = internal_heat(design_life)

# additional heat required from the RTG
Q_RTG = Q_out - Q_in

print("COLD CASE")
print(f"Minimum design temperature: {T_cold - 273.15:.0f} C")
print(f"MLI heat loss: {Q_MLI:.1f} W")
print(f"Radiator heat loss: {Q_rad:.1f} W")
print(f"Total heat loss: {Q_out:.1f} W")
print(f"End-of-life electrical power: {electrical_power(design_life):.1f} W")
print(f"Internal heat generation: {Q_in:.1f} W")
print(f"Required RTG heating: {Q_RTG:.1f} W")
print(f"Bus temperature without RTG heating: {bus_temp(Q_in):.1f} C\n")

# heat pipe sizing
capacity_margin = 0.25

N_pipes = math.ceil((1+capacity_margin)*Q_RTG/Q_pipe)
total_capacity = N_pipes * Q_pipe

print("HEAT PIPE SIZING")
print(f"Heat transport capacity per pipe: {Q_pipe:.1f} W")
print(f"Required number of heat pipes: {N_pipes}")
print(f"Total heat transport capacity: {total_capacity:.1f} W")



def regulated_heat(Q):
    Q_required = max(0, Q_out - Q)
    Q_recovered = min(capacity, Q_required)
    return Q + Q_recovered

years = [0.5*i for i in range(101)]

plt.plot(years,
         [bus_temp(internal_heat(t)) for t in years],
         label="Passive only")

plt.plot(years,
         [bus_temp(regulated_heat(internal_heat(t))) for t in years],
         label=f"With {N_pipes} heat pipes")

plt.axhspan(temp_min, temp_max, color="green", alpha=0.08,
            label="Allowable operating range")

plt.axhline(T_cold - 273.15, color="grey", linestyle="--",
            label="Cold design limit (11 °C)")

plt.xlabel("Year")
plt.ylabel("Bus temperature [°C]")
plt.title("Hitchhiker1 Thermal Control")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
