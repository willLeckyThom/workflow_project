
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income"
]

df = pd.read_csv(
    url,
    names=columns,
    skipinitialspace=True
)

print("First five rows of the dataset:")
print(df.head())

print("\nDataset dimensions:")
print(df.shape)

print("\nDataset information:")
df.info()

df["age"] = (df["age"] >= 30).astype(int)

y = (df["income"].str.strip() == ">50K").astype(int)

X = df.drop("income", axis=1)

print("\nIncome class distribution:")
print(y.value_counts())

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split:")
print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Test set:", X_test.shape)

numeric_features = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week"
]

categorical_features = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country"
]

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

classifier = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

classifier.fit(X_train, y_train)

print("\nClassifier successfully trained!")

y_val_pred = classifier.predict(X_val)

val_accuracy = accuracy_score(y_val, y_val_pred)

print("\n========== VALIDATION RESULTS ==========")

print("Validation accuracy:", val_accuracy)

print("\nClassification report:")
print(classification_report(y_val, y_val_pred))

print("Confusion matrix:")
print(confusion_matrix(y_val, y_val_pred))

y_test_pred = classifier.predict(X_test)

test_accuracy = accuracy_score(y_test, y_test_pred)

print("\n========== TEST RESULTS ==========")

print("Test accuracy:", test_accuracy)

print("\nClassification report:")
print(classification_report(y_test, y_test_pred))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\n========== FINAL SUMMARY ==========")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

print("Validation accuracy: {:.2f}%".format(val_accuracy * 100))
print("Final test accuracy: {:.2f}%".format(test_accuracy * 100))
