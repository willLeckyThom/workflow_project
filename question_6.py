import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import dice_ml
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import chi2_contingency
import re
from common import (
    FEATURE_COLS,
    build_classifier,
    load_data,
    privatize,
    split_data,
    to_dense,
)

warnings.filterwarnings("ignore")

EPSILON = 1.0
SEED = 42
CONFIDENCE_THRESHOLD = 0.90
N_FALSE_NEGATIVES = 3
N_FALSE_POSITIVES = 3
N_DICE = 3
ROBUST_EPSILONS = [0.5, 1.0, 2.0, 5.0]
ROBUST_SEEDS = [42, 43, 44, 45, 46]

CONTINUOUS = ["capital_gain", "capital_loss"]
SENSITIVE = ["age", "sex"]
CLASS_NAMES = ["<=50K", ">50K"]
OUT_DIR = "q6_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# ACT 0 — EXPERIMENTAL SETUP: private classifier and held-out test set
# ---------------------------------------------------------------------
X, y = load_data()
splits = split_data(X, y)

X_train, y_train = splits["train"]
X_test, y_test = splits["test"]

rng = np.random.default_rng(SEED)
X_private, p_age, p_sex = privatize(X, EPSILON, rng)

X_private_train = X_private.loc[X_train.index]
X_private_test = X_private.loc[X_test.index]

model = build_classifier()
model.fit(X_private_train, y_train)

print("\n========== PRIVATE CLASSIFIER ==========")
print("Epsilon:", EPSILON)
print("Epsilon per attribute:", EPSILON / 2)
print("Age keep probability:", round(p_age, 4))
print("Sex keep probability:", round(p_sex, 4))
print("Expected share of individuals with at least one noisy attribute:",
      round(100 * (1 - p_age * p_sex), 1), "%")
print("Test accuracy:", round(model.score(X_private_test, y_test), 4))

# ---------------------------------------------------------------------
# ACT 1 — FIND THE CASES TO EXPLAIN: wrong AND confidence >= threshold
# ---------------------------------------------------------------------
predictions = model.predict(X_private_test)
probabilities = model.predict_proba(X_private_test)
confidence = probabilities.max(axis=1)
y_true = y_test.to_numpy()

errors = predictions != y_true
wrong_mask = errors & (confidence >= CONFIDENCE_THRESHOLD)

wrong = X_private_test.loc[wrong_mask].copy()
wrong["label"] = y_test.loc[wrong.index]
wrong["prediction"] = predictions[wrong_mask]
wrong["confidence"] = confidence[wrong_mask]

print("\n========== CONFIDENTLY WRONG PREDICTIONS ==========")
print("Test individuals:", len(y_test))
print("Wrong and confident:", len(wrong))
print("Percentage:", round(100 * len(wrong) / len(y_test), 2), "%")
print("False positives (predicted >50K, true <=50K):", int((wrong["prediction"] == 1).sum()))
print("False negatives (predicted <=50K, true >50K):", int((wrong["prediction"] == 0).sum()))
print(wrong.head(10).to_string())

# ---------------------------------------------------------------------
# ACT 2 — TEST THE PRIVACY-NOISE HYPOTHESIS
# Compare corruption prevalence, a real-value reference model, and a
# restoration intervention on the complete test set.
# ---------------------------------------------------------------------

# --- 2a. Which confident errors have noisy Age / Sex? ---
comparison = pd.DataFrame(index=wrong.index)

for attribute in ["age", "sex"]:
    comparison[f"{attribute}_real"] = X_test.loc[wrong.index, attribute]
    comparison[f"{attribute}_private"] = X_private_test.loc[wrong.index, attribute]
    comparison[f"{attribute}_changed"] = (
        comparison[f"{attribute}_real"]
        != comparison[f"{attribute}_private"]
    )

comparison["any_changed"] = (
    comparison["age_changed"] | comparison["sex_changed"]
)

print("\n========== ATTRIBUTE CHANGES (CONFIDENT ERRORS) ==========")
print("Age changed:", comparison["age_changed"].sum())
print("Sex changed:", comparison["sex_changed"].sum())
print("At least one changed:", comparison["any_changed"].sum())
print("Neither changed:", (~comparison["any_changed"]).sum())
print("Percentage with a change:",
      round(100 * comparison["any_changed"].mean(), 2), "%")

# --- 2b. Baseline: is noise over-represented among the confident errors? ---
# Without this, "most errors have a noisy value" proves nothing: at this epsilon a large
# share of ALL individuals have at least one noisy value.
noisy_test = np.zeros(len(X_test), dtype=bool)
for attribute in SENSITIVE:
    noisy_test |= X_private_test[attribute].to_numpy() != X_test[attribute].to_numpy()

table = [
    [(wrong_mask & noisy_test).sum(), (wrong_mask & ~noisy_test).sum()],
    [(~wrong_mask & noisy_test).sum(), (~wrong_mask & ~noisy_test).sum()],
]
# This tests association, not causation; the restoration experiment below
# provides a more direct intervention-style check.
p_value = chi2_contingency(table)[1]

print("\n========== BASELINE: IS NOISE OVER-REPRESENTED AMONG CONFIDENT ERRORS? ==========")
print("Noisy individuals in the whole test set (%):", round(100 * noisy_test.mean(), 1))
print("Noisy individuals among confident errors (%):", round(100 * noisy_test[wrong_mask].mean(), 1))
print("Chi-square p-value:", round(p_value, 4))
print("Confident-error rate, noisy individuals (%):", round(100 * wrong_mask[noisy_test].mean(), 2))
print("Confident-error rate, clean individuals (%):", round(100 * wrong_mask[~noisy_test].mean(), 2))

# --- 2c. Reference: the classifier trained and evaluated on the REAL Age and Sex ---
reference_model = build_classifier()
reference_model.fit(X_train, y_train)

reference_predictions = reference_model.predict(X_test)
reference_confidence = reference_model.predict_proba(X_test).max(axis=1)
reference_errors = reference_predictions != y_true
reference_wrong_mask = reference_errors & (reference_confidence >= CONFIDENCE_THRESHOLD)

both = wrong_mask & reference_wrong_mask
only_private = wrong_mask & ~reference_wrong_mask
only_reference = ~wrong_mask & reference_wrong_mask

print("\n========== REFERENCE MODEL (REAL AGE AND SEX, NO PRIVACY) ==========")
print("Test accuracy: private", round(100 * (~errors).mean(), 2), "% | reference",
      round(100 * (~reference_errors).mean(), 2), "%")
print("Confident errors: private", int(wrong_mask.sum()), "| reference", int(reference_wrong_mask.sum()))
print("Reference false positives:", int((reference_wrong_mask & (reference_predictions == 1)).sum()),
      "| false negatives:", int((reference_wrong_mask & (reference_predictions == 0)).sum()))
print("Confident errors in both models:", int(both.sum()))
print("Only in the private model:", int(only_private.sum()))
print("Only in the reference model:", int(only_reference.sum()))
print("Share of the private confident errors that are also confident errors in the reference (%):",
      round(100 * both.sum() / wrong_mask.sum(), 1))
print("Of the private-only errors, still wrong in the reference (%):",
      round(100 * reference_errors[only_private].mean(), 1) if only_private.any() else "n/a")
print("Noisy individuals among errors in both models (%):",
      round(100 * noisy_test[both].mean(), 1) if both.any() else "n/a")
print("Noisy individuals among private-only errors (%):",
      round(100 * noisy_test[only_private].mean(), 1) if only_private.any() else "n/a")

# --- 2d. Replace noisy Age and Sex by the real values, for EVERYONE in the test set ---
# Restricting this to the wrong set would be selection bias (it can only get better).
real_attribute_test = X_private_test.copy()
for attribute in SENSITIVE:
    real_attribute_test[attribute] = X_test[attribute]

real_predictions_all = model.predict(real_attribute_test)
real_probabilities_all = model.predict_proba(real_attribute_test)
real_confidence_all = real_probabilities_all.max(axis=1)
errors_real = real_predictions_all != y_true
wrong_real_mask = errors_real & (real_confidence_all >= CONFIDENCE_THRESHOLD)

flipped = predictions != real_predictions_all

print("\n========== EFFECT OF REPLACING AGE AND SEX (WHOLE TEST SET) ==========")
print("Noisy individuals:", int(noisy_test.sum()))
print("Predictions changed:", int(flipped.sum()),
      f"({round(100 * flipped[noisy_test].mean(), 1)}% of the noisy individuals)")
print("Errors fixed (wrong -> right):", int((errors & ~errors_real).sum()))
print("New errors created (right -> wrong):", int((~errors & errors_real).sum()))
print("Accuracy with private values:", round(100 * (~errors).mean(), 2), "%")
print("Accuracy with real values:", round(100 * (~errors_real).mean(), 2), "%")
print("Confident errors:", int(wrong_mask.sum()), "->", int(wrong_real_mask.sum()))

# --- 2e. What happens to the confident errors specifically ---
real_predictions = real_predictions_all[wrong_mask]
real_confidence = real_confidence_all[wrong_mask]
prediction_changed = predictions[wrong_mask] != real_predictions
correct_after = real_predictions == y_test.loc[wrong.index].to_numpy()
still_wrong_less_conf = (~correct_after) & (real_confidence < CONFIDENCE_THRESHOLD)
still_wrong_confident = (~correct_after) & (real_confidence >= CONFIDENCE_THRESHOLD)
noisy_wrong = comparison["any_changed"].to_numpy()

# Probability the model gave to its (wrong) predicted class, before and after
wrong_class = predictions[wrong_mask]
prob_wrong_before = confidence[wrong_mask]
prob_wrong_after = real_probabilities_all[wrong_mask][np.arange(len(wrong)), wrong_class]

print("\n========== FATE OF THE CONFIDENT ERRORS ==========")
print("Previously wrong predictions corrected:", correct_after.sum(),
      f"({round(100 * correct_after.mean(), 1)}%)")
print("Corrected, only among those with a noisy attribute:",
      f"{round(100 * correct_after[noisy_wrong].mean(), 1) if noisy_wrong.any() else 'n/a'}%")
print("Still wrong but below the threshold:", still_wrong_less_conf.sum())
print("Still confidently wrong:", still_wrong_confident.sum())
print("Average probability of the wrong class: before", round(prob_wrong_before.mean(), 4),
      "| after", round(prob_wrong_after.mean(), 4))

# ---------------------------------------------------------------------
# ACT 3 — EXPLAIN WHY THE PRIVATE MODEL MADE THESE PREDICTIONS (SHAP)
# Global importance is followed by local explanations of selected errors.
# ---------------------------------------------------------------------

# --- 3a. Setup and grouped feature importance ---
preprocessor = model.named_steps["preprocessor"]
logistic_model = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()

# Map every encoded column to its original feature ("cat__occupation_Sales" -> "occupation")
owner = []
for encoded in feature_names:
    name = encoded.split("__", 1)[1]
    owner.append(next(f for f in sorted(FEATURE_COLS, key=len, reverse=True)
                      if name == f or name.startswith(f + "_")))
owner = np.array(owner)


def group_shap(values):
    """Sum the SHAP values of the one-hot columns of each original feature."""
    return np.column_stack([values[:, owner == f].sum(axis=1) for f in FEATURE_COLS])


def encode(frame):
    return pd.DataFrame(to_dense(preprocessor.transform(frame)),
                        columns=feature_names, index=frame.index)


background = encode(X_private_train)
masker = shap.maskers.Independent(background, max_samples=len(background))  # exact feature means
explainer = shap.LinearExplainer(logistic_model, masker)

shap_all = explainer(encode(X_private_test))
shap_values = explainer(encode(X_private_test.loc[wrong.index]))

grouped_all = group_shap(shap_all.values)
grouped_wrong = group_shap(shap_values.values)

importance = pd.DataFrame({
    "feature": FEATURE_COLS,
    "mean_abs_shap_all_test": np.abs(grouped_all).mean(axis=0),
    "mean_abs_shap_conf_errors": np.abs(grouped_wrong).mean(axis=0),
})
importance["ratio_errors_vs_all"] = (
    importance["mean_abs_shap_conf_errors"] / importance["mean_abs_shap_all_test"]
)
importance = importance.sort_values("mean_abs_shap_conf_errors", ascending=False)

print("\n========== SHAP IMPORTANCE (ONE-HOT COLUMNS GROUPED PER FEATURE) ==========")
print(importance.round(3).to_string(index=False))
importance.round(4).to_csv(f"{OUT_DIR}/q6_shap_importance.csv", index=False)

# --- 3b. Plots ---
# Grouped bar plot: confident errors vs the whole test set
order = importance["feature"].tolist()[::-1]
positions = np.arange(len(order))
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(positions + 0.2, importance.set_index("feature").loc[order, "mean_abs_shap_conf_errors"],
        0.4, label="confident errors")
ax.barh(positions - 0.2, importance.set_index("feature").loc[order, "mean_abs_shap_all_test"],
        0.4, label="whole test set")
ax.set_yticks(positions)
ax.set_yticklabels(order)
ax.set_xlabel("mean |SHAP| (log-odds)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q6_shap_grouped_bar.png", dpi=300, bbox_inches="tight")
plt.close()

# Beeswarm on the encoded columns of the confident errors
shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q6_shap_beeswarm.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nSHAP plots saved in", OUT_DIR)

# --- 3c. Age and Sex: SHAP with the noisy values vs the real values ---
shap_real = explainer(encode(real_attribute_test.loc[wrong.index]))
grouped_real = group_shap(shap_real.values)
wrong_sign = np.where(wrong["prediction"].to_numpy() == 1, 1.0, -1.0)

sensitive_rows = []
for attribute in SENSITIVE:
    j = FEATURE_COLS.index(attribute)
    sensitive_rows.append({
        "feature": attribute,
        "mean_abs_shap_noisy": np.abs(grouped_wrong[:, j]).mean(),
        "mean_abs_shap_real": np.abs(grouped_real[:, j]).mean(),
        "mean_push_to_wrong_class_noisy": (wrong_sign * grouped_wrong[:, j]).mean(),
        "mean_push_to_wrong_class_real": (wrong_sign * grouped_real[:, j]).mean(),
        "share_of_total_abs_shap_%": 100 * np.abs(grouped_wrong[:, j]).sum() / np.abs(grouped_wrong).sum(),
    })
sensitive = pd.DataFrame(sensitive_rows)

print("\n========== AGE AND SEX SHAP (NOISY VS REAL VALUES, CONFIDENT ERRORS) ==========")
print(sensitive.round(3).to_string(index=False))
sensitive.round(4).to_csv(f"{OUT_DIR}/q6_shap_age_sex.csv", index=False)

# --- 3d. Effect of Age and Sex in the private model vs the reference model ---
# Effect on the log-odds of >50K of going from age<30 to age>=30, and of Male to Female.
def age_sex_effects(fitted):
    pre, lr = fitted.named_steps["preprocessor"], fitted.named_steps["model"]
    names = list(pre.get_feature_names_out())
    coef = dict(zip(names, lr.coef_[0]))
    numeric_cols = list(pre.transformers_[0][2])
    scale = pre.named_transformers_["num"].scale_[numeric_cols.index("age")]
    return coef["num__age"] / scale, coef["cat__sex_Female"] - coef["cat__sex_Male"]


print("\n========== AGE AND SEX EFFECT ON THE LOG-ODDS OF >50K ==========")
for name, fitted in [("private model", model), ("reference model (real values)", reference_model)]:
    age_effect, sex_effect = age_sex_effects(fitted)
    print(f"{name}: age>=30 vs <30: {age_effect:+.3f} | Female vs Male: {sex_effect:+.3f}")

# --- 3e. Explain the N most confidently wrong predictions ---
# Top confident errors of each kind, so the examples reflect the actual mix of errors
# (mostly false negatives) instead of being dominated by extreme capital gains.
top_false_negatives = wrong[wrong["prediction"] == 0].nlargest(N_FALSE_NEGATIVES, "confidence").index
top_false_positives = wrong[wrong["prediction"] == 1].nlargest(N_FALSE_POSITIVES, "confidence").index
top_indices = list(top_false_negatives) + list(top_false_positives)

for index in top_indices:
    position = wrong.index.get_loc(index)
    test_position = X_test.index.get_loc(index)
    predicted = int(wrong.loc[index, "prediction"])
    actual = int(wrong.loc[index, "label"])
    row_private = X_private_test.loc[index, FEATURE_COLS]
    row_real = X_test.loc[index, FEATURE_COLS]

    individual = pd.DataFrame({
        "feature": FEATURE_COLS,
        "shap_value": grouped_wrong[position],
        "feature_value": row_private.values,
    })
    individual["absolute_shap"] = individual["shap_value"].abs()
    individual = individual.sort_values("absolute_shap", ascending=False)

    error_type = "false negative" if predicted == 0 else "false positive"
    print(f"\n========== INDIVIDUAL {index} ({error_type}) ==========")
    print("Actual:", actual, "| Predicted:", predicted,
          "| Confidence:", round(wrong.loc[index, "confidence"], 4))
    print(individual.head(10).to_string(index=False))

    # Short written reading: contributions signed towards the (wrong) predicted class
    toward = pd.Series((1 if predicted == 1 else -1) * grouped_wrong[position],
                       index=FEATURE_COLS).sort_values(ascending=False)
    print("Pushes towards the wrong prediction:",
          ", ".join(f"{f}={row_private[f]} ({toward[f]:+.2f})" for f in toward.index[:3]))
    print("Pushes against it:",
          ", ".join(f"{f}={row_private[f]} ({toward[f]:+.2f})" for f in toward.index[::-1][:2]))
    for attribute in SENSITIVE:
        state = "NOISY" if row_private[attribute] != row_real[attribute] else "unchanged"
        print(f"{attribute}: private={row_private[attribute]}, real={row_real[attribute]} "
              f"({state}), contribution towards the prediction {toward[attribute]:+.2f}")
    print("Reference model (real values): predicted", int(reference_predictions[test_position]),
          "with confidence", round(reference_confidence[test_position], 4))

    # Waterfall plot, with the real Age/Sex shown in the labels
    labels = [
        f"{f} [private={row_private[f]}, real={row_real[f]}]"
        if f in SENSITIVE else f
        for f in FEATURE_COLS
    ]
    explanation = shap.Explanation(
        values=grouped_wrong[position],
        base_values=float(np.ravel(shap_values.base_values)[position]),
        data=row_private.to_numpy(dtype=object),
        feature_names=labels,
    )
    shap.plots.waterfall(explanation, max_display=11, show=False)
    plt.title(f"Individual {index}: predicted {CLASS_NAMES[predicted]}, true {CLASS_NAMES[actual]}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/q6_waterfall_{index}.png", dpi=300, bbox_inches="tight")
    plt.close()

# ACT 3B — INDEPENDENT LOCAL EXPLANATION CHECK (LIME)
# LIME needs integer-encoded categorical columns, as in the practical session.
categorical_cols = [c for c in FEATURE_COLS if c not in CONTINUOUS]
categories = {
    c: sorted(pd.concat([X_private_train[c], X_private_test[c]]).unique())
    for c in categorical_cols
}


def to_lime(frame):
    encoded = frame[FEATURE_COLS].copy()
    for c in categorical_cols:
        encoded[c] = encoded[c].map({v: i for i, v in enumerate(categories[c])})
    return encoded.astype(float)


def lime_predict_proba(array):
    decoded = pd.DataFrame(array, columns=FEATURE_COLS)
    for c in categorical_cols:
        decoded[c] = [categories[c][int(np.clip(round(v), 0, len(categories[c]) - 1))]
                      for v in decoded[c]]
    for c in CONTINUOUS:
        decoded[c] = decoded[c].astype(float)
    return model.predict_proba(decoded)


def lime_feature(condition):
    """'relationship=Married' -> 'relationship', '0.00 < capital_gain <= 7298' -> 'capital_gain'."""
    for token in re.findall(r"[A-Za-z_]+", condition.split("=")[0]):
        if token in FEATURE_COLS:
            return token


lime_explainer = LimeTabularExplainer(
    training_data=to_lime(X_private_train).values,
    feature_names=FEATURE_COLS,
    categorical_features=[FEATURE_COLS.index(c) for c in categorical_cols],
    categorical_names={FEATURE_COLS.index(c): [str(v) for v in categories[c]]
                       for c in categorical_cols},
    class_names=CLASS_NAMES,
    random_state=SEED,
)

print("\n========== LIME CROSS-CHECK ==========")
for index in top_indices:
    position = wrong.index.get_loc(index)
    predicted = int(wrong.loc[index, "prediction"])
    lime_explanation = lime_explainer.explain_instance(
        to_lime(X_private_test.loc[[index]]).values[0],
        lime_predict_proba,
        num_features=8,
        labels=(predicted,),
    )
    items = lime_explanation.as_list(label=predicted)

    lime_weights = pd.Series({lime_feature(c): w for c, w in items})
    shap_toward = pd.Series((1 if predicted == 1 else -1) * grouped_wrong[position],
                            index=FEATURE_COLS)

    print(f"\nIndividual {index} (predicted {CLASS_NAMES[predicted]}):")
    for condition, weight in items:
        print(f"  {condition:45s} {weight:+.3f}")

    top_shap = list(shap_toward.abs().nlargest(3).index)
    top_lime = list(lime_weights.abs().nlargest(3).index)
    same_sign = (np.sign(lime_weights) == np.sign(shap_toward[lime_weights.index])).sum()
    print("  SHAP top 3:", top_shap)
    print("  LIME top 3:", top_lime)
    print("  Overlap of the top 3:", len(set(top_shap) & set(top_lime)), "of 3")
    print("  LIME weights with the same sign as SHAP:", int(same_sign), "of", len(lime_weights))
    in_top = [c for c, _ in items if lime_feature(c) in SENSITIVE]
    print("  Age/Sex conditions in the LIME top 8:", in_top if in_top else "none")
        # LIME bar plot: teal = pushes towards the predicted (wrong) class, red = pushes against it
    actual = int(wrong.loc[index, "label"])
    items_sorted = sorted(items, key=lambda kv: abs(kv[1]))   # largest bar ends up on top
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh([c for c, _ in items_sorted], [w for _, w in items_sorted],
            color=["#008B8B" if w >= 0 else "#DC143C" for _, w in items_sorted])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel(f"LIME contribution towards {CLASS_NAMES[predicted]}")
    ax.set_title(f"LIME, individual {index}: predicted {CLASS_NAMES[predicted]}, "
                 f"true {CLASS_NAMES[actual]}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/q6_lime_{index}.png", dpi=300, bbox_inches="tight")
    plt.close()


# ACT 3C — COUNTERFACTUAL TEST: CAN AGE/SEX ALONE FLIP THE PREDICTION? (DiCE)
# The practical session freezes Sex and Race. Here we do the opposite: if changing only
# Age and Sex flips the prediction, and the flipped values are the real ones, the noise
# alone explains the error.
dice_data = dice_ml.Data(
    dataframe=pd.concat([X_private_train, y_train.rename("label")], axis=1),
    continuous_features=CONTINUOUS,
    outcome_name="label",
)
dice_model = dice_ml.Model(model=model, backend="sklearn")
dice_explainer = dice_ml.Dice(dice_data, dice_model, method="random")
 
print("\n========== DiCE: CAN CHANGING ONLY AGE AND SEX FIX THE PREDICTION? ==========")
for index in top_indices[:N_DICE]:
    query = X_private_test.loc[[index]]
    real_age, real_sex = X_test.loc[index, "age"], X_test.loc[index, "sex"]
    try:
        result = dice_explainer.generate_counterfactuals(
            query, total_CFs=3, desired_class="opposite",
            features_to_vary=SENSITIVE, random_seed=SEED,
        )
        counterfactuals = result.cf_examples_list[0].final_cfs_df
    except Exception:  # DiCE raises when it finds no counterfactual
        counterfactuals = None
 
    if counterfactuals is None or len(counterfactuals) == 0:
        print(f"\nIndividual {index}: no counterfactual exists by changing only Age and Sex, "
              f"so the noise alone does not explain this error.")
        continue
 
    print(f"\nIndividual {index}: private (age, sex) = ({query['age'].iloc[0]}, {query['sex'].iloc[0]}), "
          f"real = ({real_age}, {real_sex})")
    for _, cf in counterfactuals.iterrows():
        same = cf["age"] == real_age and cf["sex"] == real_sex
        print(f"  CF: age={cf['age']}, sex={cf['sex']} -> equals the real values: {same}")
 
# ---------------------------------------------------------------------
# ACT 4 — CHECK WHETHER THE FINDINGS ARE ROBUST
# Repeat the privacy experiment across epsilon values and random seeds.
# ---------------------------------------------------------------------
# One noise draw can be misleading, so we repeat Steps 1-2 for several seeds and epsilons.
print("\n========== ROBUSTNESS: SEEDS x EPSILON ==========")
robust_rows = []
for r_eps in ROBUST_EPSILONS:
    for r_seed in ROBUST_SEEDS:
        r_private, r_p_age, r_p_sex = privatize(X, r_eps, np.random.default_rng(r_seed))
        r_model = build_classifier().fit(r_private.loc[X_train.index], y_train)
        r_test = r_private.loc[X_test.index]
 
        r_real = r_test.copy()
        for attribute in SENSITIVE:
            r_real[attribute] = X_test[attribute]
 
        r_proba, r_proba_real = r_model.predict_proba(r_test), r_model.predict_proba(r_real)
        r_pred, r_pred_real = r_proba.argmax(axis=1), r_proba_real.argmax(axis=1)
        r_err, r_err_real = r_pred != y_true, r_pred_real != y_true
        r_wrong = r_err & (r_proba.max(axis=1) >= CONFIDENCE_THRESHOLD)
        r_noisy = np.zeros(len(y_true), dtype=bool)
        for attribute in SENSITIVE:
            r_noisy |= r_test[attribute].to_numpy() != X_test[attribute].to_numpy()
 
        robust_rows.append({
            "epsilon": r_eps,
            "seed": r_seed,
            "conf_errors": int(r_wrong.sum()),
            "pct_noisy_all": 100 * r_noisy.mean(),
            "pct_noisy_in_errors": 100 * r_noisy[r_wrong].mean() if r_wrong.any() else np.nan,
            "pct_conf_errors_fixed": 100 * (~r_err_real[r_wrong]).mean() if r_wrong.any() else np.nan,
            "errors_fixed_all": int((r_err & ~r_err_real).sum()),
            "errors_created_all": int((~r_err & r_err_real).sum()),
            "accuracy_private_inputs": 100 * (~r_err).mean(),
            "accuracy_real_inputs": 100 * (~r_err_real).mean(),
        })
 
robust = pd.DataFrame(robust_rows)
robust.to_csv(f"{OUT_DIR}/q6_robustness_raw.csv", index=False)
robust_summary = robust.drop(columns="seed").groupby("epsilon").agg(["mean", "std"]).round(2)
print(robust_summary.to_string())
robust_summary.to_csv(f"{OUT_DIR}/q6_robustness_summary.csv")
 
grouped_robust = robust.groupby("epsilon")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
x_pos = np.arange(len(ROBUST_EPSILONS))
for k, (column, label) in enumerate([("pct_noisy_all", "whole test set"),
                                     ("pct_noisy_in_errors", "confident errors")]):
    axes[0].bar(x_pos + (k - 0.5) * 0.38, grouped_robust[column].mean(), 0.38,
                yerr=grouped_robust[column].std(), label=label, capsize=3)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(ROBUST_EPSILONS)
axes[0].set_xlabel("epsilon")
axes[0].set_ylabel("% with at least one noisy attribute")
axes[0].legend()
 
axes[1].errorbar(ROBUST_EPSILONS, grouped_robust["pct_conf_errors_fixed"].mean(),
                 yerr=grouped_robust["pct_conf_errors_fixed"].std(), marker="o", capsize=3)
axes[1].set_xscale("log")
axes[1].set_xlabel("epsilon (log scale)")
axes[1].set_ylabel("% of confident errors fixed by restoring real Age/Sex")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/q6_noise_vs_baseline.png", dpi=300, bbox_inches="tight")
plt.close()
 
print("\n========== ANALYSIS COMPLETE ==========")
print("Tables and figures saved in:", OUT_DIR)
print("Interpretation: combine the error examples, restoration results, and")
print("robustness summary; noise association alone does not establish causation.")