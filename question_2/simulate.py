# Step E - carbon-aware simulation: we keep E and TiR measured on our machine
# and only change I (hour, country) or the hardware (cloud VM).

import pandas as pd

import config
from sci import sci_score


def time_shift(energy, tir, hw, profiles):
    rows = []
    for region in config.TIME_SHIFT_REGIONS:
        for hour, grid_i in enumerate(profiles[region]):
            score = sci_score(energy, tir, grid_i, hw)
            rows.append({"region": region, "hour_utc": hour, "I": grid_i,
                         "O_mg": score["O_g"] * 1000, "M_mg": score["M_g"] * 1000,
                         "SCI_mg": score["SCI_g"] * 1000})
    return pd.DataFrame(rows)


def location_shift(energy, tir, hw, profiles):
    rows = []
    # 1) our laptop plugged on each grid (daily average intensity)
    for region, curve in profiles.items():
        grid_i = sum(curve) / len(curve)
        score = sci_score(energy, tir, grid_i, hw)
        rows.append({"scenario": f"Laptop @ {region}", "I": grid_i,
                     "O_mg": score["O_g"] * 1000, "M_mg": score["M_g"] * 1000,
                     "SCI_mg": score["SCI_g"] * 1000, "M_share_pct": score["M_share_pct"]})

    # 2) a cloud VM in a cleaner region: other hardware (TE, EL, RR/ToR) and a PUE
    #    assumption: the VM needs the same E as our laptop (same code)
    cloud = config.HARDWARE["cloud_vm"]
    for region in config.CLOUD_REGIONS:
        curve = profiles[region]
        grid_i = sum(curve) / len(curve)
        score = sci_score(energy, tir, grid_i, cloud)
        rows.append({"scenario": f"Cloud VM @ {region}", "I": grid_i,
                     "O_mg": score["O_g"] * 1000, "M_mg": score["M_g"] * 1000,
                     "SCI_mg": score["SCI_g"] * 1000, "M_share_pct": score["M_share_pct"]})

    return pd.DataFrame(rows).sort_values("SCI_mg", ascending=False)


def deadline_scheduler(energy, tir, hw, profiles):
    # the job arrives at SUBMIT_HOUR; if we accept to wait up to D hours,
    # we run it at the cleanest hour of the window -> how much do we save?
    rows = []
    start = config.SUBMIT_HOUR
    for region in config.TIME_SHIFT_REGIONS:
        curve = profiles[region]
        now = sci_score(energy, tir, curve[start], hw)["SCI_g"]
        for max_delay in range(0, 24 - start):
            window = list(range(start, start + max_delay + 1))
            best_hour = window[0]
            for hour in window:
                if curve[hour] < curve[best_hour]:
                    best_hour = hour
            best = sci_score(energy, tir, curve[best_hour], hw)["SCI_g"]
            rows.append({"region": region, "max_delay_h": max_delay, "chosen_hour": best_hour,
                         "SCI_reduction_pct": 100 * (now - best) / now})
    return pd.DataFrame(rows)


def lifespan_sensitivity(energy, tir, hw, grid_i):
    # same job, same grid, only the expected lifespan EL of the laptop changes
    rows = []
    for years in config.LIFESPANS_TO_TEST:
        hw_years = dict(hw, el_years=years)
        score = sci_score(energy, tir, grid_i, hw_years)
        rows.append({"lifespan_years": years, "M_mg": score["M_g"] * 1000,
                     "SCI_mg": score["SCI_g"] * 1000, "M_share_pct": score["M_share_pct"]})
    return pd.DataFrame(rows)
