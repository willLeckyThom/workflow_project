import math

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]  
N_REPS = 10                            
rng = np.random.default_rng(42)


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


def performance(model, X_eval, y_eval):
    pred = model.predict(X_eval)
    return {
        "accuracy": accuracy_score(y_eval, pred),
        "precision": precision_score(y_eval, pred),
        "recall": recall_score(y_eval, pred),
        "f1": f1_score(y_eval, pred),
    }


baseline = build_classifier().fit(X_train, y_train)
baseline_perf = performance(baseline, X_test, y_test)

print("========== BASELINE CLASSIFIER (original data) ==========")
for name, value in baseline_perf.items():
    print("Test {:9s}: {:.4f}".format(name, value))



age_bits = df["age"].to_numpy()                          # 0: <30, 1: >=30
sex_bits = (df["sex"] == "Female").astype(int).to_numpy()  # 0: Male, 1: Female

CELLS = ["Age<30, Male", "Age<30, Female", "Age>=30, Male", "Age>=30, Female"]


def joint_counts(age, sex):
    """Counts of the 4 (age, sex) combinations, in the order of CELLS."""
    return np.bincount(age * 2 + sex, minlength=4)


original_counts = joint_counts(age_bits, sex_bits)

print("\n========== CROSS-TABULATION (original data) ==========")
print(pd.DataFrame(original_counts.reshape(2, 2),
                   index=["Age < 30", "Age >= 30"],
                   columns=["Male", "Female"]))


def randomized_response(bits, epsilon_attr):
    """Each person reports their true bit with probability p and the
    flipped bit with probability 1 - p, where p = e^eps / (1 + e^eps).
    This satisfies epsilon_attr-local differential privacy."""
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



records = []
example_tables = {}

for epsilon in EPSILONS:
    eps_attr = epsilon / 2 

    for rep in range(N_REPS):
        # --- private data set ---
        age_priv, p_age = randomized_response(age_bits, eps_attr)
        sex_priv, p_sex = randomized_response(sex_bits, eps_attr)

        X_private = X.copy()
        X_private["age"] = age_priv
        X_private["sex"] = np.where(sex_priv == 1, "Female", "Male")

        private_counts = joint_counts(age_priv, sex_priv)
        estimated = estimate_counts(private_counts, p_age, p_sex)

        abs_err_private = np.abs(private_counts - original_counts)
        abs_err_est = np.abs(estimated - original_counts)
        rel_err_est = 100 * abs_err_est / original_counts

        if rep == 0:   # keep one example table per epsilon for printing
            example_tables[epsilon] = pd.DataFrame({
                "Original": original_counts,
                "Private (noisy)": private_counts,
                "Estimated": estimated.round(1),
                "Abs. error": abs_err_est.round(1),
                "Rel. error (%)": rel_err_est.round(2),
            }, index=CELLS)

        X_priv_train = X_private.loc[X_train.index]
        X_priv_test = X_private.loc[X_test.index]

        private_model = build_classifier().fit(X_priv_train, y_train)
        perf_private_test = performance(private_model, X_priv_test, y_test)
        perf_clean_test = performance(private_model, X_test, y_test)

        records.append({
            "epsilon": epsilon,
            "MAE noisy counts": abs_err_private.mean(),
            "MAE estimated counts": abs_err_est.mean(),
            "Mean rel. error est. (%)": rel_err_est.mean(),
            "Accuracy (private test)": perf_private_test["accuracy"],
            "Precision (private test)": perf_private_test["precision"],
            "Recall (private test)": perf_private_test["recall"],
            "F1 (private test)": perf_private_test["f1"],
            "Accuracy (original test)": perf_clean_test["accuracy"],
        })


print("\n========== COUNT ESTIMATION (first repetition per epsilon) ==========")
for epsilon, table in example_tables.items():
    print("\nEpsilon = {}  (epsilon per attribute = {})".format(epsilon, epsilon / 2))
    print(table.to_string())

results = pd.DataFrame(records)
summary_mean = results.groupby("epsilon").mean()
summary_std = results.groupby("epsilon").std()

print("\n========== ESTIMATION ERRORS (mean over {} repetitions) ==========".format(N_REPS))
print(summary_mean[["MAE noisy counts", "MAE estimated counts",
                    "Mean rel. error est. (%)"]].round(2).to_string())
print("\nStd of the mean absolute error of the estimated counts:")
print(summary_std[["MAE estimated counts"]].round(2).to_string())

print("\n========== PRIVATE CLASSIFIER (mean over {} repetitions) ==========".format(N_REPS))
print(summary_mean[["Accuracy (private test)", "Precision (private test)",
                    "Recall (private test)", "F1 (private test)",
                    "Accuracy (original test)"]].round(4).to_string())
print("\nStd of the accuracy (private test):")
print(summary_std[["Accuracy (private test)"]].round(4).to_string())

print("\n========== COMPARISON WITH THE BASELINE CLASSIFIER ==========")
print("Baseline test accuracy: {:.2f}%".format(100 * baseline_perf["accuracy"]))
for epsilon, row in summary_mean.iterrows():
    diff = 100 * (row["Accuracy (private test)"] - baseline_perf["accuracy"])
    print("epsilon = {:>4}: private accuracy {:.2f}%  (difference {:+.2f} points)".format(
        epsilon, 100 * row["Accuracy (private test)"], diff))