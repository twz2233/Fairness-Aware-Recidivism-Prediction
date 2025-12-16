import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from preprocessing import load_and_filter
from evaluation import overall_metrics, group_fpr_fnr, print_group_report, gaps
from fairness_reweight import compute_reweighing_weights

def build_preprocessor():
    numeric = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
    categorical = ["c_charge_degree", "sex"]
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )

def run_one(model_name, model, X_train, y_train, race_train, X_test, y_test, race_test, sample_weight=None):
    pipe = Pipeline(steps=[
        ("prep", build_preprocessor()),
        ("model", model),
    ])

    fit_kwargs = {}
    if sample_weight is not None:
        # sample_weight must be passed to the final estimator inside the pipeline
        fit_kwargs["model__sample_weight"] = sample_weight

    pipe.fit(X_train, y_train, **fit_kwargs)

    y_prob = pipe.predict_proba(X_test)[:, 1]

    print("\n" + "-"*60)
    print(f"{model_name}")
    print("Overall:", overall_metrics(y_test, y_prob, threshold=0.5))

    gs = group_fpr_fnr(y_test, y_prob, race_test, threshold=0.5)
    print("By race (threshold=0.5):")
    print_group_report(gs)

    g = gaps(gs, "African-American", "Caucasian")
    print("Gaps (African-American - Caucasian):", {k: round(v, 3) for k, v in g.items()})

    return g

def main():
    X, y, race = load_and_filter()

    # Keep the SAME split for fair comparison
    X_train, X_test, y_train, y_test, race_train, race_test = train_test_split(
        X, y, race, test_size=0.2, random_state=42, stratify=y
    )

    # Compute reweighing weights on TRAIN ONLY
    w = compute_reweighing_weights(y_train, race_train)

    print("="*60)
    print("Baseline vs Reweighting (same split)")
    print("="*60)

    # Logistic Regression
    lr = LogisticRegression(max_iter=2000, solver="liblinear")
    run_one("LR (baseline)", lr, X_train, y_train, race_train, X_test, y_test, race_test, sample_weight=None)

    lr_rw = LogisticRegression(max_iter=2000, solver="liblinear")
    run_one("LR (reweighting)", lr_rw, X_train, y_train, race_train, X_test, y_test, race_test, sample_weight=w)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    run_one("RF (baseline)", rf, X_train, y_train, race_train, X_test, y_test, race_test, sample_weight=None)

    rf_rw = RandomForestClassifier(n_estimators=300, random_state=42)
    run_one("RF (reweighting)", rf_rw, X_train, y_train, race_train, X_test, y_test, race_test, sample_weight=w)

if __name__ == "__main__":
    main()
