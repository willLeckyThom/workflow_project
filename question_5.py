import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (
    SEED,
    FairClassifier,
    build_classifier,
    estimate_counts,
    fairness_report,
    joint_counts,
    load_data,
    performance,
    prediction_metrics,
    privatize,
    sensitive_bits,
    split_data,
)

EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]
N_REPS = 10
N_JOBS = -1          # -1 = use all CPU cores for the (epsilon, rep) runs

X, y = load_data()
splits = split_data(X, y)
(X_train, y_train), (X_val, y_val), (X_test, y_test) = (
    splits["train"], splits["val"], splits["test"])

baseline = build_classifier().fit(X_train, y_train)
baseline_perf = performance(baseline, X_test, y_test)

print("========== BASELINE CLASSIFIER (original data) ==========")
for name, value in baseline_perf.items():
    print("Test {:9s}: {:.4f}".format(name, value))

original_counts = joint_counts(*sensitive_bits(X))

print("\n========== CROSS-TABULATION (original data) ==========")
print(pd.DataFrame(original_counts.reshape(2, 2),
                   index=["Age < 30", "Age >= 30"],
                   columns=["Male", "Female"]))


def evaluate(X_real, y_true, y_pred):
    """Performance + fairness metrics, audited with the TRUE Age/Sex values in X_real."""
    return {**prediction_metrics(y_true, y_pred), **fairness_report(y_true, y_pred, X_real)}


fair_classifier = FairClassifier(eps=0.01).fit(X_train, y_train)
fair_test_metrics = evaluate(X_test, y_test, fair_classifier.predict(X_test, SEED))

print("\n========== FAIR CLASSIFIER (original data, test set) ==========")
for metric, value in fair_test_metrics.items():
    if metric != "selection_rates":
        print("{}: {:.4f}".format(metric, value))
print("Selection rates by Age x Sex:")
print(fair_test_metrics["selection_rates"].round(4).to_string())


def run_one(epsilon, rep, seed):
    """One complete private + fair experiment for a given epsilon.
    Independent from the other runs, so they can execute in parallel.

    The liblinear solver is ~4x faster than the default lbfgs here, with
    equivalent accuracy / fairness."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)

    X_private, p_age, p_sex = privatize(X, epsilon, rng)

    private_counts = joint_counts(*sensitive_bits(X_private))
    estimated = estimate_counts(private_counts, p_age, p_sex)

    abs_err_private = np.abs(private_counts - original_counts)
    abs_err_est = np.abs(estimated - original_counts)
    rel_err_est = 100 * abs_err_est / original_counts

    X_priv_train = X_private.loc[X_train.index]
    X_priv_val = X_private.loc[X_val.index]
    X_priv_test = X_private.loc[X_test.index]

    # The private+fair classifier only ever sees the noisy Age/Sex values...
    private_fair_classifier = FairClassifier(eps=epsilon, solver="liblinear").fit(X_priv_train, y_train)

    y_pred_private_val = private_fair_classifier.predict(X_priv_val, seed)
    y_pred_private_test = private_fair_classifier.predict(X_priv_test, seed)

    # ...but it is audited with the TRUE Age/Sex values (X_val / X_test).
    validation_metrics = evaluate(X_val, y_val, y_pred_private_val)
    test_metrics = evaluate(X_test, y_test, y_pred_private_test)

    # Same model, but fed the real (un-noised) test features
    clean_test_accuracy = prediction_metrics(
        y_test, private_fair_classifier.predict(X_test, seed))["accuracy"]

    return {
        "epsilon": epsilon,
        "rep": rep,
        "seconds": time.perf_counter() - start,
        "MAE noisy counts": abs_err_private.mean(),
        "MAE estimated counts": abs_err_est.mean(),
        "Mean rel. error est. (%)": rel_err_est.mean(),
        "Validation accuracy": validation_metrics["accuracy"],
        "Validation demographic parity difference (Age x Sex)": validation_metrics["dpd_age_x_sex"],
        "Test accuracy": test_metrics["accuracy"],
        "Test precision": test_metrics["precision"],
        "Test recall": test_metrics["recall"],
        "Test F1": test_metrics["f1"],
        "Test demographic parity difference (Age x Sex)": test_metrics["dpd_age_x_sex"],
        "Test demographic parity difference (Sex)": test_metrics["dpd_sex"],
        "Test demographic parity difference (Age)": test_metrics["dpd_age"],
        "Test equalized odds difference (Age x Sex)": test_metrics["eod_age_x_sex"],
        "Accuracy (original test features)": clean_test_accuracy,
    }


# One independent, reproducible seed per (epsilon, rep) run
tasks = [(epsilon, rep) for epsilon in EPSILONS for rep in range(N_REPS)]
seeds = [int(s.generate_state(1)[0])
         for s in np.random.SeedSequence(SEED).spawn(len(tasks))]

print("\nRunning {} private + fair experiments in parallel...".format(len(tasks)))
t0 = time.perf_counter()
records = []
# return_as="generator_unordered" yields each result as soon as it is done,
# so we can print progress while the other runs keep going
for i, record in enumerate(
    Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(run_one)(epsilon, rep, seed)
        for (epsilon, rep), seed in zip(tasks, seeds)
    ),
    start=1,
):
    records.append(record)
    print("[{:2d}/{}] epsilon={:<4} rep={} done in {:5.1f}s  (total {:6.1f}s)".format(
        i, len(tasks), record["epsilon"], record["rep"],
        record["seconds"], time.perf_counter() - t0))

results = pd.DataFrame(records).sort_values(["epsilon", "rep"])
summary = (results.drop(columns=["rep", "seconds"])
           .groupby("epsilon").mean(numeric_only=True))
print("\n========== PRIVATE + FAIR RESULTS (mean over {} repetitions) ==========".format(N_REPS))
print(summary.round(4).to_string())
