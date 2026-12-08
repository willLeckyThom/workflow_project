# Step F - write the results: CSV tables, the Impact Framework manifest and the figures.

import os

import config


def save_tables(tables):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(os.path.join(config.OUTPUT_DIR, f"{name}.csv"), index=False)


# ---------------------------------------------------------------------------
# Impact Framework manifest: one "child" per scenario, the same SCI formula
# rebuilt with the builtin plugins Multiply / Divide / Sum / Sci.
# Run it with:  if-run -m q2_outputs/q2_sci_manifest.yml -o q2_outputs/q2_sci_manifest_out
# ---------------------------------------------------------------------------

def manifest_inputs(energy, tir, grid_i, hw, functional_units, label):
    return {"inputs": [{
        "timestamp": "2025-05-15T00:00:00Z",
        "duration": 1,
        "energy": float(energy * hw["pue"]),
        "grid/carbon-intensity": float(grid_i),
        "device/emissions-embodied": float(hw["te_kg"] * 1000),
        "time-reserved": float(tir),
        "device/expected-lifespan": float(hw["el_years"] * config.SECONDS_PER_YEAR),
        "resources-reserved": float(hw["rr"]),
        "resources-total": float(hw["tor"]),
        "functional-units": float(functional_units),
        "scenario": label,
    }]}


def save_manifest(scenarios):
    import yaml

    plugins = {
        "operational-carbon": {"method": "Multiply", "path": "builtin", "config": {
            "input-parameters": ["energy", "grid/carbon-intensity"],
            "output-parameter": "carbon-operational"}},
        "embodied-numerator": {"method": "Multiply", "path": "builtin", "config": {
            "input-parameters": ["device/emissions-embodied", "time-reserved", "resources-reserved"],
            "output-parameter": "embodied-numerator"}},
        "embodied-denominator": {"method": "Multiply", "path": "builtin", "config": {
            "input-parameters": ["device/expected-lifespan", "resources-total"],
            "output-parameter": "embodied-denominator"}},
        "embodied-carbon": {"method": "Divide", "path": "builtin", "config": {
            "numerator": "embodied-numerator", "denominator": "embodied-denominator",
            "output": "carbon-embodied"}},
        "total-carbon": {"method": "Sum", "path": "builtin", "config": {
            "input-parameters": ["carbon-operational", "carbon-embodied"],
            "output-parameter": "carbon"}},
        "sci": {"method": "Sci", "path": "builtin", "config": {
            "functional-unit": "functional-units"}},
    }

    manifest = {
        "name": "INFO-H420 Q2 - SCI for AI of the Adult baseline classifier",
        "description": "SCI for training and inference, plus carbon-aware time and location scenarios",
        "initialize": {"plugins": plugins},
        "tree": {
            "pipeline": {"compute": list(plugins)},
            "children": scenarios,
        },
    }

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, "q2_sci_manifest.yml")
    with open(path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return path


def save_figures(time_table, location_table, deadline_table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

    # A. SCI hour by hour, with the embodied floor M as a dotted line
    colors = config.PLOT_REGIONS
    for region, color in colors.items():
        rows = time_table[time_table["region"] == region]
        ax[0].plot(rows["hour_utc"], rows["SCI_mg"], "o-", ms=3, color=color, label=f"{region}: SCI")
    ax[0].plot(rows["hour_utc"], rows["M_mg"], ":", color="grey", label="embodied floor M")
    ax[0].set(title="A. Time-shifting (training)", xlabel="Hour (UTC)", ylabel="SCI (mg CO2e / training run)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    # B. stacked bars: operational part O + embodied part M
    positions = range(len(location_table))
    ax[1].barh(positions, location_table["O_mg"], color="#5b9bd5", label="Operational O = E x I")
    ax[1].barh(positions, location_table["M_mg"], left=location_table["O_mg"], color="#a5a5a5", label="Embodied M")
    ax[1].set_yticks(list(positions), location_table["scenario"], fontsize=8)
    ax[1].set(title="B. Location-shifting", xlabel="SCI (mg CO2e / training run)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis="x")

    # C. how much we save depending on the accepted delay
    for region, color in colors.items():
        rows = deadline_table[deadline_table["region"] == region]
        ax[2].step(rows["max_delay_h"], rows["SCI_reduction_pct"], where="post", color=color, label=region)
    ax[2].set(title=f"C. Flexibility vs savings (job at {config.SUBMIT_HOUR:02d}:00 UTC)",
              xlabel="Maximum accepted delay (h)", ylabel="SCI reduction (%)")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.OUTPUT_DIR, "q2_figures.png")
    plt.savefig(path, dpi=150)
    return path