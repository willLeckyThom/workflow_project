import numpy as np

from common import (FairClassifier, build_classifier, fairness_report,
                    load_data, prediction_metrics, split_data)

X, y = load_data()
splits = split_data(X, y)
X_train, y_train = splits["train"]

classifier = build_classifier().fit(X_train, y_train)
fair_classifier = FairClassifier(eps=0.01).fit(X_train, y_train)
models = {"Classifier": classifier, "Fair classifier": fair_classifier}

# ExponentiatedGradient predicts with a randomized mixture: seed once and
# predict exactly once per (model, split) so all metrics use the same predictions.
np.random.seed(42)
preds = {(name, split): model.predict(splits[split][0])
         for split in ["val", "test"] for name, model in models.items()}


def report(name, split, X_s, y_s, y_pred):
    perf = prediction_metrics(y_s, y_pred)
    fair = fairness_report(y_s, y_pred, X_s)
    print("\n--- {} ({} set) ---".format(name, split))
    print("Accuracy : {:.4f}".format(perf["accuracy"]))
    print("Precision: {:.4f}".format(perf["precision"]))
    print("Recall   : {:.4f}".format(perf["recall"]))
    print("F1-score : {:.4f}".format(perf["f1"]))
    print("Demographic parity difference (Age x Sex): {:.4f}".format(fair["dpd_age_x_sex"]))
    print("Demographic parity difference (Sex only) : {:.4f}".format(fair["dpd_sex"]))
    print("Demographic parity difference (Age only) : {:.4f}".format(fair["dpd_age"]))
    print("Equalized odds difference (Age x Sex)    : {:.4f}".format(fair["eod_age_x_sex"]))
    print("Selection rate P(pred = >50K) per group:")
    print(fair["selection_rates"].round(4).to_string())


print("\n========== FAIRNESS RESULTS ==========")
for split in ["val", "test"]:
    X_s, y_s = splits[split]
    for name in models:
        report(name, "validation" if split == "val" else "test", X_s, y_s, preds[(name, split)])