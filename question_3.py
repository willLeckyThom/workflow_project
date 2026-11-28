import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.reductions import DemographicParity, ExponentiatedGradient

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

df = pd.read_csv(url, names=columns, skipinitialspace=True)
df["age"] = (df["age"] >= 30).astype(int)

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

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

classifier = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000)),
])
classifier.fit(X_train, y_train)


def age_label(data):
    return data["age"].map({1: "age>=30", 0: "age<30"})


def intersectional_groups(data):
    """One label per Age x Sex combination, e.g. 'age>=30_Male'."""
    return (age_label(data) + "_" + data["sex"]).to_numpy()


G = {name: intersectional_groups(d)
     for name, d in [("train", X_train), ("val", X_val), ("test", X_test)]}


prep = classifier.named_steps["preprocessor"]


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


Xtr_t = to_dense(prep.transform(X_train))
Xva_t = to_dense(prep.transform(X_val))
Xte_t = to_dense(prep.transform(X_test))

fair_classifier = ExponentiatedGradient(
    estimator=LogisticRegression(max_iter=1000),
    constraints=DemographicParity(),   # which fairness rule to enforce
    eps=0.01,                          # allowed fairness violation
)
fair_classifier.fit(Xtr_t, y_train.to_numpy(), sensitive_features=G["train"])

np.random.seed(42)
pred = {
    "Classifier": {
        "val": classifier.predict(X_val),
        "test": classifier.predict(X_test),
    },
    "Fair classifier": {
        "val": fair_classifier.predict(Xva_t),
        "test": fair_classifier.predict(Xte_t),
    },
}

def evaluate(name, split, data, y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = intersectional_groups(data)

    dpd_both = demographic_parity_difference(y_true, y_pred, sensitive_features=groups)
    dpd_sex = demographic_parity_difference(y_true, y_pred, sensitive_features=data["sex"].to_numpy())
    dpd_age = demographic_parity_difference(y_true, y_pred, sensitive_features=age_label(data).to_numpy())
    eod_both = equalized_odds_difference(y_true, y_pred, sensitive_features=groups)

    print("\n--- {} ({} set) ---".format(name, split))
    print("Accuracy : {:.4f}".format(accuracy_score(y_true, y_pred)))
    print("Precision: {:.4f}".format(precision_score(y_true, y_pred)))
    print("Recall   : {:.4f}".format(recall_score(y_true, y_pred)))
    print("F1-score : {:.4f}".format(f1_score(y_true, y_pred)))
    print("Demographic parity difference (Age x Sex): {:.4f}".format(dpd_both))
    print("Demographic parity difference (Sex only) : {:.4f}".format(dpd_sex))
    print("Demographic parity difference (Age only) : {:.4f}".format(dpd_age))
    print("Equalized odds difference (Age x Sex)    : {:.4f}".format(eod_both))

    rates = MetricFrame(metrics=selection_rate, y_true=y_true, y_pred=y_pred,
                        sensitive_features=groups).by_group
    print("Selection rate P(pred = >50K) per group:")
    print(rates.round(4).to_string())


print("\n========== FAIRNESS RESULTS ==========")
for split, data, y_true in [("validation", X_val, y_val), ("test", X_test, y_test)]:
    key = "val" if split == "validation" else "test"
    for name in ["Classifier", "Fair classifier"]:
        evaluate(name, split, data, y_true, pred[name][key])