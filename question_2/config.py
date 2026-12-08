# Q2 : every number and assumption

import os

# ============================================================================
# PART 1 - MEASUREMENT SETTINGS
# ============================================================================

N_LOOPS = 100
COUNTRY = "BEL"
MEASURE_POWER_SECS = 0.05
PREDICTIONS_PER_UNIT = 1000

ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
ADULT_PATH = os.environ.get("ADULT_PATH", ADULT_URL)

OUTPUT_DIR = "q2_outputs"

SECONDS_PER_YEAR = 365.25 * 24 * 3600


# ============================================================================
# PART 2 - DATA AND ASSUMPTIONS (I, M, PUE)
# ============================================================================

# ---- Hardware profiles, used to compute the embodied emissions M ----------
# te_kg    = total embodied emissions without the use phase (kg CO2e)
# el_years = expected lifespan
# rr/tor = resources reserved / total
# pue = data-center overhead
HARDWARE = {
    # Lenovo ThinkPad X1 Carbon Gen 12 (21KC/21KD), Lenovo PCF report of 26/03/2024 (PAIA 1.4.0):
    # 191 kg CO2e on average (EU use, std 31 kg), product lifetime assumed by Lenovo = 4 years.
    # The use phase must be removed (it is already in E * I). Our estimate of the use phase:
    # ~17.5 kWh/year * 4 years * 138 g/kWh ~= 10 kg
    # -> TE ~= 181 kg
    "x1_carbon_gen12": {"label": "Lenovo ThinkPad X1 Carbon Gen 12",
                        "te_kg": 181.0, "el_years": 6.0, "rr": 1, "tor": 1, "pue": 1.0},

    # Lab notebook machine: Apple 14" MacBook Pro M1 Pro, 271 kg * 78 % (non-use phases)
    "macbook_pro_m1_pro": {"label": "MacBook Pro 14 M1 Pro",
                           "te_kg": 211.0, "el_years": 6.0, "rr": 1, "tor": 1, "pue": 1.0},

    # Shared cloud CPU server (Boavizta order of magnitude, lab notebook):
    # we reserve 4 vCPUs out of 32, the server is replaced after 4 years, PUE 1.2 is our assumption
    "cloud_vm": {"label": "Cloud VM (4/32 vCPU)",
                 "te_kg": 1300.0, "el_years": 4.0, "rr": 4, "tor": 32, "pue": 1.2},
}

MY_MACHINE = "x1_carbon_gen12"

# Lifespans tested in the sensitivity analysis
LIFESPANS_TO_TEST = [4, 6, 8, 10]

# ---- Grid carbon intensity I: recorded 24 h profiles (gCO2eq/kWh) ----------
# 15/05/2025, hours 00..23 UTC, copied from the lab notebook.
# Source: Fraunhofer ISE Energy-Charts production * IPCC 2014 factors (UK: NESO API).
GRID_PROFILES_24H = {
    "Poland": [624.8, 631.6, 612.3, 598.1, 594.1, 567.4, 550.5, 506.8, 455.9, 415.3, 373.9, 369.9,
               357.1, 333.3, 329.0, 349.1, 385.0, 458.4, 524.0, 561.7, 578.4, 561.9, 532.2, 511.3],
    "Germany": [301.1, 307.2, 328.2, 329.3, 326.6, 327.9, 304.8, 280.4, 240.6, 169.8, 142.6, 138.4,
                136.3, 135.1, 133.1, 132.8, 137.0, 147.1, 202.2, 273.6, 309.7, 326.7, 339.6, 347.2],
    "Belgium": [121.4, 125.6, 131.2, 134.4, 133.5, 137.1, 139.5, 137.0, 129.1, 130.0, 120.9, 110.6,
                95.7, 88.6, 86.6, 88.5, 85.7, 94.1, 103.7, 122.5, 129.8, 131.7, 129.4, 127.6],
    "United Kingdom": [63.0, 65.0, 60.0, 62.0, 77.0, 96.0, 110.0, 111.0, 105.0, 98.0, 86.0, 81.5,
                       81.5, 81.5, 83.0, 98.0, 122.0, 146.0, 156.5, 161.0, 156.5, 142.0, 122.0, 114.0],
    "Sweden": [24.9, 25.0, 24.8, 24.5, 24.4, 24.5, 25.2, 26.3, 27.2, 28.4, 30.0, 30.9,
               32.5, 33.6, 33.5, 32.4, 30.5, 28.1, 27.7, 27.1, 26.5, 25.9, 24.9, 25.0],
    "France": [19.7, 20.0, 20.3, 20.4, 20.3, 20.4, 20.5, 20.8, 22.0, 23.8, 25.5, 26.5,
               26.1, 26.5, 26.7, 26.5, 26.2, 25.2, 24.9, 22.6, 21.1, 20.7, 20.6, 20.3],
}

# ---- Carbon-aware scenarios ----------------------------------------------
TIME_SHIFT_REGIONS = list(GRID_PROFILES_24H)
PLOT_REGIONS = {"Belgium": "#1b9e77", "Germany": "#d95f02"}
CLOUD_REGIONS = ["Belgium", "Sweden", "France"]
SUBMIT_HOUR = 6