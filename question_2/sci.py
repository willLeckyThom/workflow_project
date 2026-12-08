# Step D - the SCI formulas, one small function per term.
# SCI = ((E * I) + M) / R

import config


def years_to_seconds(years):
    return years * config.SECONDS_PER_YEAR


def operational(energy_kwh, grid_i, pue=1.0):
    # O = E * PUE * I   (kWh * g/kWh = g)
    return energy_kwh * pue * grid_i


def embodied(tir_s, te_kg, el_years, rr=1, tor=1):
    # M = TE * (TiR / EL) * (RR / ToR)
    # share of the lifetime used by the job * share of the machine reserved
    time_share = tir_s / years_to_seconds(el_years)
    resource_share = rr / tor
    return te_kg * 1000 * time_share * resource_share


def sci_score(energy_kwh, tir_s, grid_i, hw, functional_units=1.0):
    o = operational(energy_kwh, grid_i, hw["pue"])
    m = embodied(tir_s, hw["te_kg"], hw["el_years"], hw["rr"], hw["tor"])
    c = o + m
    return {
        "O_g": o,
        "M_g": m,
        "C_g": c,
        "R": functional_units,
        "SCI_g": c / functional_units,
        "M_share_pct": 100 * m / c,
    }


def consumer_units(n_predictions):
    # R for inference: number of packs of 1,000 predictions (6,513 predictions -> 6.513)
    return n_predictions / config.PREDICTIONS_PER_UNIT


def crossover(sci_provider_g, sci_consumer_g):
    return sci_provider_g / sci_consumer_g * config.PREDICTIONS_PER_UNIT
