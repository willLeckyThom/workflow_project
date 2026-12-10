import math

import numpy as np
import pandas as pd
from pandas.core.frame import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configuration
# ---------------------------------------------------------------------------
SEED = 42
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
AGE_THRESHOLD = 30

COLUMNS = [
    "age",              # 0 keep
    "workclass",        # 1 keep
    "fnlwgt",           # 2 remove
    "education",        # 3 keep
    "education_num",    # 4 redundant with education
    "marital_status",   # 5 redundant with relationship
    "occupation",       # 6 keep
    "relationship",     # 7 keep & normalize
    "race",             # 8 keep
    "sex",              # 9 keep
    "capital_gain",     # 10 keep
    "capital_loss",     # 11 keep
    "hours_per_week",   # 12 keep
    "native_country",   # 13 keep
    "label",            # 14 keep (label)
]

NUMERIC = [
    "age",
    # "fnlwgt",
    # "education_num",
    "capital_gain",
    "capital_loss",
    # "hours_per_week",
]

CATEGORICAL = [
    # "age",
    "workclass",
    "education",
    # "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "hours_per_week",
    "native_country",
]

FEATURE_COLS = [
    "age", "workclass", "education", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country"
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def clean_dataset(df: DataFrame):
    """
    Cleans the dataset by:
    1. Removing missing values
    2. Discretizing hours per week
    3. Standardizing relationship column
    4. Binarizing income and age
    """
    # remove missing values denoted as '?'
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)

    for col in ["age", "capital_gain", "capital_loss", "hours_per_week"]:
        df[col] = df[col].astype(int)

    # Discretize Hours per week into interpretable bins
    df["hours_per_week"] = pd.cut(
        x=df["hours_per_week"],
        bins=[0.9, 25, 39, 40, 55, 100],
        labels=["PartTime", "MidTime", "FullTime", "OverTime", "Excessive"]
    ).astype(str)

    # Replace "Husband" and "Wife" values with the unisex "Married"
    df["relationship"] = df["relationship"].replace({"Husband": "Married", "Wife": "Married"})

    # Binarize age: 1 for age > threshold,  0 otherwise
    df["age"] = (df["age"] >= 30).astype(int)

    # Binary target: 1 for >50K, 0 for <=50K
    df["label"] = (df["label"] == ">50K").astype(int)

    return df

def load_data():
    """Return (X, y). Age is binarized (1 if age >= AGE_THRESHOLD), y = income > 50K."""
    dataset = pd.read_csv(URL, names=COLUMNS, skipinitialspace=True, usecols=(0, 1, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14))
    dataset = clean_dataset(dataset)
    print("================ Loading Adult Dataset ================")
    print("First five rows of the dataset:")
    print(dataset.head())
    print("\nDataset dimensions:")
    print(dataset.shape)
    print("\nDataset information:")
    dataset.info()
    print()

    # dataset["age"] = (dataset["age"] >= 30).astype(int)
    X = dataset[FEATURE_COLS]
    y = dataset["label"]
    return X, y

def split_data(X, y):
    """60/20/20 stratified split. Returns {"train"|"val"|"test": (X, y)}.

    The original row index is preserved, so a private copy of X can be
    split identically with `X_private.loc[X_split.index]`.
    """
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, random_state=SEED, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp)
    return {"train": (X_tr, y_tr), "val": (X_val, y_val), "test": (X_te, y_te)}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_preprocessor():
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def build_classifier():
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def prediction_metrics(y, pred):
    """Accuracy / precision / recall / F1 from labels and predictions."""
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def performance(model, X, y):
    return prediction_metrics(y, model.predict(X))


# ---------------------------------------------------------------------------
# Fairness (protected attributes: Age x Sex)
# ---------------------------------------------------------------------------
def age_label(X):
    return X["age"].map({1: "age>=30", 0: "age<30"})


def group_labels(X):
    """One label per Age x Sex combination, e.g. 'age>=30_Male' (numpy array)."""
    return (age_label(X) + "_" + X["sex"]).to_numpy()


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


class FairClassifier:
    """Logistic regression made fair with Fairlearn's ExponentiatedGradient
    under a Demographic Parity constraint on the Age x Sex groups.

    Takes raw feature frames (preprocessing is handled internally), so it can be
    used exactly like `build_classifier()`: fit(X, y) / predict(X).
    """

    def __init__(self, eps=0.01, solver="lbfgs"):
        self.eps = eps
        self.solver = solver

    def fit(self, X, y):
        from fairlearn.reductions import DemographicParity, ExponentiatedGradient
        self.preprocessor_ = build_preprocessor().fit(X)
        self.mitigator_ = ExponentiatedGradient(
            estimator=LogisticRegression(max_iter=1000, solver=self.solver),
            constraints=DemographicParity(),
            eps=self.eps,
        )
        self.mitigator_.fit(to_dense(self.preprocessor_.transform(X)),
                            np.asarray(y), sensitive_features=group_labels(X))
        return self

    def predict(self, X, seed=42):
        return self.mitigator_.predict(to_dense(self.preprocessor_.transform(X)), random_state=seed)


def fairness_report(y_true, y_pred, X):
    """Fairness metrics computed with the Age/Sex values found in X.

    Pass the *real* sensitive values to audit a model (needed for Q5).
    """
    from fairlearn.metrics import (
        MetricFrame,
        demographic_parity_difference,
        equalized_odds_difference,
        selection_rate,
    )
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    groups = group_labels(X)
    return {
        "dpd_age_x_sex": demographic_parity_difference(y_true, y_pred, sensitive_features=groups),
        "dpd_sex": demographic_parity_difference(y_true, y_pred, sensitive_features=X["sex"].to_numpy()),
        "dpd_age": demographic_parity_difference(y_true, y_pred, sensitive_features=age_label(X).to_numpy()),
        "eod_age_x_sex": equalized_odds_difference(y_true, y_pred, sensitive_features=groups),
        "selection_rates": MetricFrame(metrics=selection_rate, y_true=y_true, y_pred=y_pred,
                                       sensitive_features=groups).by_group,
    }


# ---------------------------------------------------------------------------
# Privacy (local differential privacy via randomized response)
# ---------------------------------------------------------------------------
CELLS = ["Age<30, Male", "Age<30, Female", "Age>=30, Male", "Age>=30, Female"]


def sensitive_bits(X):
    """(age_bits, sex_bits): age 1 if >=30; sex 1 if Female."""
    return X["age"].to_numpy(), (X["sex"] == "Female").astype(int).to_numpy()


def joint_counts(age_bits, sex_bits):
    """Counts of the 4 (age, sex) combinations, in the order of CELLS."""
    return np.bincount(age_bits * 2 + sex_bits, minlength=4)


def randomized_response(bits, epsilon, rng):
    """Report the true bit with probability p = e^eps / (1 + e^eps), else flip it.
    Satisfies epsilon-local differential privacy. Returns (noisy_bits, p)."""
    p = math.exp(epsilon) / (1 + math.exp(epsilon))
    keep = rng.random(len(bits)) < p
    return np.where(keep, bits, 1 - bits), p


def privatize(X, epsilon, rng):
    """Apply randomized response to Age and Sex of every individual.

    `epsilon` is the total budget, split equally between the two attributes
    (sequential composition). Returns (X_private, p_age, p_sex); X is untouched,
    so the caller still holds the real values for auditing.
    """
    age_bits, sex_bits = sensitive_bits(X)
    age_priv, p_age = randomized_response(age_bits, epsilon / 2, rng)
    sex_priv, p_sex = randomized_response(sex_bits, epsilon / 2, rng)
    X_private = X.copy()
    X_private["age"] = age_priv
    X_private["sex"] = np.where(sex_priv == 1, "Female", "Male")
    return X_private, p_age, p_sex


def perturbation_matrix(p):
    """M[true][reported] = probability of reporting 'reported' given 'true'."""
    return np.array([[p, 1 - p], [1 - p, p]])


def estimate_counts(private_counts, p_age, p_sex):
    """Invert the randomization to estimate the true joint counts."""
    M_joint = np.kron(perturbation_matrix(p_age), perturbation_matrix(p_sex))
    return np.linalg.solve(M_joint.T, private_counts)
