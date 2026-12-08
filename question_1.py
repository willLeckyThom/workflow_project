from sklearn.metrics import classification_report, confusion_matrix

from common import build_classifier, load_data, performance, split_data

X, y = load_data()

print("\nIncome class distribution:")
print(y.value_counts())

splits = split_data(X, y)
(X_train, y_train), (X_val, y_val), (X_test, y_test) = (
    splits["train"], splits["val"], splits["test"])

print("\nDataset split:")
for name, (X_s, _) in splits.items():
    print(f"{name:5s} set: {X_s.shape}")

classifier = build_classifier().fit(X_train, y_train)
print("\nClassifier successfully trained!")

for title, X_s, y_s in [("VALIDATION", X_val, y_val), ("TEST", X_test, y_test)]:
    y_pred = classifier.predict(X_s)
    print(f"\n========== {title} RESULTS ==========")
    print("Accuracy: {:.4f}".format(performance(classifier, X_s, y_s)["accuracy"]))
    print("\nClassification report:")
    print(classification_report(y_s, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_s, y_pred))

print("\n========== FINAL SUMMARY ==========")
print("Training / validation / test samples:", len(X_train), len(X_val), len(X_test))
print("Validation accuracy: {:.2f}%".format(100 * performance(classifier, X_val, y_val)["accuracy"]))
print("Final test accuracy: {:.2f}%".format(100 * performance(classifier, X_test, y_test)["accuracy"]))
