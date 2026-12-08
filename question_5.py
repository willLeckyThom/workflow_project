import math
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
)

EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]
N_REPS = 10
SEED = 42
N_JOBS = -1          # -1 = use all CPU cores for the (epsilon, rep) runs


url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

df = pd.read_csv(url, names=columns, skipinitialspace=True)
df["age"] = (df["age"] >= 30).astype(int)          # 1 if age >= 30

y = (df["income"].str.strip() == ">50K").astype(int)
X = df.drop("income", axis=1)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

numeric_features = ["age", "fnlwgt", "education_num",
                    "capital_gain", "capital_loss", "hours_per_week"]
categorical_features = ["workclass", "education", "marital_status",
                        "occupation", "relationship", "race", "sex",
                        "native_country"]


def build_classifier():
    """Same pipeline as Question 1."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ])

def age_label(data):
    return data["age"].map({1: "age>=30", 0: "age<30"})

def intersectional_groups(data):
    """One label per Age x Sex combination, e.g. 'age>=30_Male'."""
    return (age_label(data) + "_" + data["sex"]).to_numpy()

def performance(model, X_eval, y_eval):
    pred = model.predict(X_eval)
    return {
        "accuracy": accuracy_score(y_eval, pred),
        "precision": precision_score(y_eval, pred, zero_division=0),
        "recall": recall_score(y_eval, pred, zero_division=0),
        "f1": f1_score(y_eval, pred, zero_division=0),
    }


baseline = build_classifier().fit(X_train, y_train)
baseline_perf = performance(baseline, X_test, y_test)

print("========== BASELINE CLASSIFIER (original data) ==========")
for name, value in baseline_perf.items():
    print("Test {:9s}: {:.4f}".format(name, value))


age_bits = df["age"].to_numpy()                          # 0: <30, 1: >=30
sex_bits = (df["sex"] == "Female").astype(int).to_numpy()  # 0: Male, 1: Female

def joint_counts(age, sex):
    """Counts of the 4 (age, sex) combinations, in the order of CELLS."""
    return np.bincount(age * 2 + sex, minlength=4)


original_counts = joint_counts(age_bits, sex_bits)

print("\n========== CROSS-TABULATION (original data) ==========")
print(pd.DataFrame(original_counts.reshape(2, 2),
                   index=["Age < 30", "Age >= 30"],
                   columns=["Male", "Female"]))

def randomized_response(bits, epsilon_attr, rng):
    """Each person reports their true bit with probability p and the
    flipped bit with probability 1 - p, where p = e^eps / (1 + e^eps).
    This satisfies epsilon_attr-local differential privacy.
    `rng` is passed explicitly so that every parallel run has its own
    reproducible random stream."""
    p = math.exp(epsilon_attr) / (1 + math.exp(epsilon_attr))
    keep = rng.random(len(bits)) < p
    return np.where(keep, bits, 1 - bits), p


def perturbation_matrix(p):
    """M[true][reported] = probability of reporting 'reported' given 'true'."""
    return np.array([[p, 1 - p],
                     [1 - p, p]])


def estimate_counts(private_counts, p_age, p_sex):
    """Estimate the true counts from the noisy ones by inverting the
    randomization:   private = M_joint^T . true   =>   true = solve(...)."""
    M_joint = np.kron(perturbation_matrix(p_age), perturbation_matrix(p_sex))
    return np.linalg.solve(M_joint.T, private_counts)

def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)

G = {
    name: intersectional_groups(data)
    for name, data in [("train", X_train), ("val", X_val), ("test", X_test)]
}

original_preprocessor = baseline.named_steps["preprocessor"]

Xtr_t = to_dense(original_preprocessor.transform(X_train))
Xva_t = to_dense(original_preprocessor.transform(X_val))
Xte_t = to_dense(original_preprocessor.transform(X_test))

def build_fair_classifier():
    """ExponentiatedGradient + Demographic Parity (same as Question 3).
    The liblinear solver is ~4x faster than the default lbfgs here, with
    equivalent accuracy / fairness."""
    return ExponentiatedGradient(
        estimator=LogisticRegression(max_iter=1000, solver="liblinear"),
        constraints=DemographicParity(),   # which fairness rule to enforce
        eps=0.01,                          # allowed fairness violation
    )


fair_classifier = build_fair_classifier()
fair_classifier.fit(Xtr_t, y_train.to_numpy(), sensitive_features=G["train"])


def evaluate(data, y_true, y_pred, full=True):
    """Performance + fairness metrics, audited with the TRUE Age/Sex groups.
    full=False only computes what the validation set needs
    (accuracy + DPD Age x Sex), which saves time inside the loop."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = intersectional_groups(data)

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "dpd_age_sex": demographic_parity_difference(
            y_true, y_pred, sensitive_features=groups),
    }
    if not full:
        return results

    results.update({
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "dpd_sex": demographic_parity_difference(
            y_true, y_pred, sensitive_features=data["sex"].to_numpy()),
        "dpd_age": demographic_parity_difference(
            y_true, y_pred, sensitive_features=age_label(data).to_numpy()),
        "eod_age_sex": equalized_odds_difference(
            y_true, y_pred, sensitive_features=groups),
        "selection_rates": MetricFrame(
            metrics=selection_rate,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
        ).by_group,
    })
    return results


fair_test_metrics = evaluate(
    X_test,
    y_test,
    fair_classifier.predict(Xte_t, random_state=SEED),
)

print("\n========== FAIR CLASSIFIER (original data, test set) ==========")
for metric, value in fair_test_metrics.items():
    if metric != "selection_rates":
        print("{}: {:.4f}".format(metric, value))
print("Selection rates by Age x Sex:")
print(fair_test_metrics["selection_rates"].round(4).to_string())


def run_one(epsilon, rep, seed):
    """One complete private + fair experiment for a given epsilon.
    Independent from the other runs, so they can execute in parallel."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    eps_attr = epsilon / 2   

    age_priv, p_age = randomized_response(age_bits, eps_attr, rng)
    sex_priv, p_sex = randomized_response(sex_bits, eps_attr, rng)

    X_private = X.copy()
    X_private["age"] = age_priv
    X_private["sex"] = np.where(sex_priv == 1, "Female", "Male")

    private_counts = joint_counts(age_priv, sex_priv)
    estimated = estimate_counts(private_counts, p_age, p_sex)

    abs_err_private = np.abs(private_counts - original_counts)
    abs_err_est = np.abs(estimated - original_counts)
    rel_err_est = 100 * abs_err_est / original_counts

    X_priv_train = X_private.loc[X_train.index]
    X_priv_val = X_private.loc[X_val.index]
    X_priv_test = X_private.loc[X_test.index]

    private_preprocessor = build_classifier().named_steps["preprocessor"]
    X_priv_train_t = to_dense(private_preprocessor.fit_transform(X_priv_train))
    X_priv_val_t = to_dense(private_preprocessor.transform(X_priv_val))
    X_priv_test_t = to_dense(private_preprocessor.transform(X_priv_test))

    private_fair_classifier = build_fair_classifier()
    private_fair_classifier.fit(
        X_priv_train_t,
        y_train.to_numpy(),
        sensitive_features=intersectional_groups(X_priv_train),
    )

    y_pred_private_val = private_fair_classifier.predict(X_priv_val_t, random_state=seed)
    y_pred_private_test = private_fair_classifier.predict(X_priv_test_t, random_state=seed)

    validation_metrics = evaluate(X_val, y_val, y_pred_private_val, full=False)
    test_metrics = evaluate(X_test, y_test, y_pred_private_test)

    X_test_clean_t = to_dense(private_preprocessor.transform(X_test))
    clean_test_accuracy = accuracy_score(
        y_test, private_fair_classifier.predict(X_test_clean_t, random_state=seed))

    return {
        "epsilon": epsilon,
        "rep": rep,
        "seconds": time.perf_counter() - start,
        "MAE noisy counts": abs_err_private.mean(),
        "MAE estimated counts": abs_err_est.mean(),
        "Mean rel. error est. (%)": rel_err_est.mean(),
        "Validation accuracy": validation_metrics["accuracy"],
        "Validation demographic parity difference (Age x Sex)": validation_metrics["dpd_age_sex"],
        "Test accuracy": test_metrics["accuracy"],
        "Test precision": test_metrics["precision"],
        "Test recall": test_metrics["recall"],
        "Test F1": test_metrics["f1"],
        "Test demographic parity difference (Age x Sex)": test_metrics["dpd_age_sex"],
        "Test demographic parity difference (Sex)": test_metrics["dpd_sex"],
        "Test demographic parity difference (Age)": test_metrics["dpd_age"],
        "Test equalized odds difference (Age x Sex)": test_metrics["eod_age_sex"],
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
