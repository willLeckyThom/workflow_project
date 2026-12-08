# Step C - measure the energy E and the duration TiR of one run with CodeCarbon.

import platform

from codecarbon import OfflineEmissionsTracker

import config


def make_tracker():
    options = {}
    # CodeCarbon does not know the Apple M1 Pro and would use 85 W: the lab forces 30 W.
    # On Windows/Linux we leave CodeCarbon in automatic mode.
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        options = {"force_mode_cpu_load": True, "force_cpu_power": 30}

    return OfflineEmissionsTracker(
        country_iso_code=config.COUNTRY,
        measure_power_secs=config.MEASURE_POWER_SECS,
        save_to_file=False,
        log_level="error",
        allow_multiple_runs=True,
        **options,
    )


def measure_stage(task, n_loops=config.N_LOOPS):
    # one run before measuring, so the first-call cost (imports, caches) is not counted
    task()

    tracker = make_tracker()
    tracker.start()
    for _ in range(n_loops):
        result = task()
    tracker.stop()

    data = tracker.final_emissions_data
    duration = max(data.duration, 1e-9)

    return {
        "energy_kwh": data.energy_consumed / n_loops,         # E of one run
        "tir_s": duration / n_loops,                          # TiR of one run
        "power_w": data.energy_consumed * 3_600_000 / duration,
        "grid_i": data.emissions * 1000 / data.energy_consumed,  # I read from CodeCarbon (g/kWh)
        "codecarbon_g": data.emissions * 1000 / n_loops,      # CodeCarbon's own E * I, to cross-check
        "result": result,                                     # last fitted model / predictions
    }
