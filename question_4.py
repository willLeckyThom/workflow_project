"""
Question 4: Privacy

- Assume Age and Sex are sensitive attributes.
- Count how many individuals belong to each Age/Sex combination.
- Apply Local Differential Privacy (LDP) to Age and Sex.
- Create a private dataset containing the perturbed values.
- Estimate the original number of individuals in each Age/Sex combination.
- Measure how inaccurate those estimates are.
- Train a classifier using the private dataset.
- Compare its performance with the original classifier.
"""
import numpy as np
import pandas as pd

from common import (
    CELLS,
    build_classifier,
    estimate_counts,
    joint_counts,
    load_data,
    performance,
    privatize,
    sensitive_bits,
    split_data,
)

EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]   # total epsilon, split equally between Age and Sex
N_REPS = 10
rng = np.random.default_rng(42)

X, y = load_data()
splits = split_data(X, y)
(X_train, y_train), (X_test, y_test) = splits["train"], splits["test"]

baseline = build_classifier().fit(X_train, y_train)
baseline_perf = performance(baseline, X_test, y_test)
print("========== BASELINE CLASSIFIER (original data) ==========")
for name, value in baseline_perf.items():
    print(f"Test {name:9s}: {value:.4f}")

original_counts = joint_counts(*sensitive_bits(X))
print("\n========== CROSS-TABULATION (original data) ==========")
print(pd.DataFrame(original_counts.reshape(2, 2),
                   index=["Age < 30", "Age >= 30"], columns=["Male", "Female"]))

records, example_tables = [], {}
for epsilon in EPSILONS:
    for rep in range(N_REPS):
        X_private, p_age, p_sex = privatize(X, epsilon, rng)

        private_counts = joint_counts(*sensitive_bits(X_private))
        estimated = estimate_counts(private_counts, p_age, p_sex)
        abs_err_private = np.abs(private_counts - original_counts)
        abs_err_est = np.abs(estimated - original_counts)
        rel_err_est = 100 * abs_err_est / original_counts

        if rep == 0:
            example_tables[epsilon] = pd.DataFrame({
                "Original": original_counts,
                "Private (noisy)": private_counts,
                "Estimated": estimated.round(1),
                "Abs. error": abs_err_est.round(1),
                "Rel. error (%)": rel_err_est.round(2),
            }, index=CELLS)

        private_model = build_classifier().fit(X_private.loc[X_train.index], y_train)
        perf_private = performance(private_model, X_private.loc[X_test.index], y_test)
        perf_clean = performance(private_model, X_test, y_test)

        records.append({
            "epsilon": epsilon,
            "MAE noisy counts": abs_err_private.mean(),
            "MAE estimated counts": abs_err_est.mean(),
            "Mean rel. error est. (%)": rel_err_est.mean(),
            "Accuracy (private test)": perf_private["accuracy"],
            "Precision (private test)": perf_private["precision"],
            "Recall (private test)": perf_private["recall"],
            "F1 (private test)": perf_private["f1"],
            "Accuracy (original test)": perf_clean["accuracy"],
        })

print("\n========== COUNT ESTIMATION (first repetition per epsilon) ==========")
for epsilon, table in example_tables.items():
    print(f"\nEpsilon = {epsilon}  (epsilon per attribute = {epsilon / 2})")
    print(table.to_string())

results = pd.DataFrame(records)
mean, std = results.groupby("epsilon").mean(), results.groupby("epsilon").std()

print(f"\n========== ESTIMATION ERRORS (mean over {N_REPS} repetitions) ==========")
print(mean[["MAE noisy counts", "MAE estimated counts", "Mean rel. error est. (%)"]].round(2).to_string())
print("\nStd of the mean absolute error of the estimated counts:")
print(std[["MAE estimated counts"]].round(2).to_string())

print(f"\n========== PRIVATE CLASSIFIER (mean over {N_REPS} repetitions) ==========")
print(mean[["Accuracy (private test)", "Precision (private test)", "Recall (private test)",
            "F1 (private test)", "Accuracy (original test)"]].round(4).to_string())
print("\nStd of the accuracy (private test):")
print(std[["Accuracy (private test)"]].round(4).to_string())

print("\n========== COMPARISON WITH THE BASELINE CLASSIFIER ==========")
print("Baseline test accuracy: {:.2f}%".format(100 * baseline_perf["accuracy"]))
for epsilon, row in mean.iterrows():
    diff = 100 * (row["Accuracy (private test)"] - baseline_perf["accuracy"])
    print("epsilon = {:>4}: private accuracy {:.2f}%  (difference {:+.2f} points)".format(
        epsilon, 100 * row["Accuracy (private test)"], diff))
