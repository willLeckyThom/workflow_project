import platform
import sys
from pathlib import Path

# common.py lives in the parent folder, next to question_1.py ... question_6.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
import report
import simulate
from common import build_classifier, load_data, performance, split_data
from measure import measure_stage
from sci import consumer_units, crossover, sci_score

pd.set_option("display.width", 140)

# ============================================================================
# B. the baseline classifier of Q1
# ============================================================================
X, y = load_data()
splits = split_data(X, y)
(X_train, y_train), (X_val, y_val), (X_test, y_test) = (
    splits["train"], splits["val"], splits["test"])
hw = config.HARDWARE[config.MY_MACHINE]

# ============================================================================
# C. measure E and TiR (100 loops per stage)
# ============================================================================
print("Measuring training (Provider)...")
train = measure_stage(lambda: build_classifier().fit(X_train, y_train))
model = train["result"]

print("Measuring inference on the test set (Consumer)...")
infer = measure_stage(lambda: model.predict(X_test))

print("Measuring the validation evaluation (also part of the Provider boundary)...")
evaluation = measure_stage(lambda: model.predict(X_val))

grid_i = train["grid_i"]
r_consumer = consumer_units(len(X_test))        # N predictions -> R = N / 1000

# ============================================================================
# D. SCI scores
# ============================================================================
provider = sci_score(train["energy_kwh"], train["tir_s"], grid_i, hw, 1)
provider_eval = sci_score(train["energy_kwh"] + evaluation["energy_kwh"],
                          train["tir_s"] + evaluation["tir_s"], grid_i, hw, 1)
consumer = sci_score(infer["energy_kwh"], infer["tir_s"], grid_i, hw, r_consumer)

def table_row(name, unit, energy, tir, score):
    # one line of the results table, in readable units (mWh, ms, mg)
    return {"boundary": name, "R": unit, "E_mWh": energy * 1e6, "TiR_ms": tir * 1e3,
            "O_mg": score["O_g"] * 1e3, "M_mg": score["M_g"] * 1e3,
            "SCI_mg": score["SCI_g"] * 1e3, "M_share_pct": score["M_share_pct"]}


scores = pd.DataFrame([
    table_row("Provider (training)", "1 training run",
              train["energy_kwh"], train["tir_s"], provider),
    table_row("Provider (training + validation)", "1 training run",
              train["energy_kwh"] + evaluation["energy_kwh"], train["tir_s"] + evaluation["tir_s"], provider_eval),
    table_row("Consumer (inference)", "1,000 predictions",
              infer["energy_kwh"], infer["tir_s"], consumer),
])

print("\n================ CONTEXT ================")
print(f"Machine        : {platform.system()} {platform.machine()} - M computed for {hw['label']}")
print(f"Assumptions M  : TE = {hw['te_kg']} kg, EL = {hw['el_years']} years, RR/ToR = {hw['rr']}/{hw['tor']}")
print(f"Grid I         : {grid_i:.2f} gCO2eq/kWh ({config.COUNTRY}, annual average)")
print(f"Test accuracy  : {100 * performance(model, X_test, y_test)['accuracy']:.2f} %")
print(f"Average power  : {train['power_w']:.1f} W (training), {infer['power_w']:.1f} W (inference)")

print("\n================ SCI SCORES ================")
print(scores.round(5).to_string(index=False))
print(f"\nInference emits as much as one training run after "
      f"{crossover(provider['SCI_g'], consumer['SCI_g']):,.0f} predictions")
print(f"Check: CodeCarbon gives {train['codecarbon_g'] * 1e3:.5f} mg for one training run (= our O)")

# ============================================================================
# E. carbon-aware simulation (training only)
# ============================================================================
print("\nGrid profiles: recorded lab values (15/05/2025)")
profiles = config.GRID_PROFILES_24H
E, TiR = train["energy_kwh"], train["tir_s"]

time_table = simulate.time_shift(E, TiR, hw, profiles)
location_table = simulate.location_shift(E, TiR, hw, profiles)
deadline_table = simulate.deadline_scheduler(E, TiR, hw, profiles)
lifespan_table = simulate.lifespan_sensitivity(E, TiR, hw, grid_i)

print("\n================ A. TIME-SHIFTING ================")
for region in config.TIME_SHIFT_REGIONS:
    rows = time_table[time_table["region"] == region]
    worst = rows.loc[rows["SCI_mg"].idxmax()]
    best = rows.loc[rows["SCI_mg"].idxmin()]
    o_gain = 100 * (worst["O_mg"] - best["O_mg"]) / worst["O_mg"]
    sci_gain = 100 * (worst["SCI_mg"] - best["SCI_mg"]) / worst["SCI_mg"]
    print(f"{region}: {int(worst['hour_utc']):02d}:00 -> {int(best['hour_utc']):02d}:00 | "
          f"O -{o_gain:.1f} %, SCI only -{sci_gain:.1f} %")

print("\n================ B. LOCATION-SHIFTING ================")
print(location_table.round(4).to_string(index=False))

print(f"\n================ C. DEADLINE SCHEDULER (job at {config.SUBMIT_HOUR:02d}:00) ================")
summary = deadline_table[deadline_table["max_delay_h"].isin([0, 2, 4, 6, 8, 10, 12])]
print(summary.pivot(index="max_delay_h", columns="region", values="SCI_reduction_pct").round(1).to_string())

print("\n================ D. LIFESPAN SENSITIVITY ================")
print(lifespan_table.round(4).to_string(index=False))

# ============================================================================
# F. report files
# ============================================================================
report.save_tables({"q2_sci_scores": scores, "q2_time_shift": time_table,
                    "q2_location_shift": location_table, "q2_deadline_scheduler": deadline_table,
                    "q2_lifespan_sensitivity": lifespan_table})

scenarios = {
    "provider-training-annual": report.manifest_inputs(E, TiR, grid_i, hw, 1, "provider, 1 training run"),
    "consumer-inference-annual": report.manifest_inputs(infer["energy_kwh"], infer["tir_s"], grid_i, hw,
                                                        r_consumer, "consumer, 1000 predictions"),
}
for region in config.TIME_SHIFT_REGIONS:
    key = region.lower()
    scenarios[f"provider-{key}-dirtiest-hour"] = report.manifest_inputs(
        E, TiR, max(profiles[region]), hw, 1, f"{region} dirtiest hour")
    scenarios[f"provider-{key}-cleanest-hour"] = report.manifest_inputs(
        E, TiR, min(profiles[region]), hw, 1, f"{region} cleanest hour")
for region, curve in profiles.items():
    key = region.lower().replace(" ", "-")
    scenarios[f"provider-laptop-{key}"] = report.manifest_inputs(
        E, TiR, sum(curve) / len(curve), hw, 1, f"laptop, {region} grid")
for region in config.CLOUD_REGIONS:
    curve = profiles[region]
    scenarios[f"provider-cloud-{region.lower()}"] = report.manifest_inputs(
        E, TiR, sum(curve) / len(curve), config.HARDWARE["cloud_vm"], 1, f"cloud VM, {region}")

print(f"\nManifest: {report.save_manifest(scenarios)}")
print(f"Figures : {report.save_figures(time_table, location_table, deadline_table)}")
print(f"Tables  : {config.OUTPUT_DIR}/*.csv")
