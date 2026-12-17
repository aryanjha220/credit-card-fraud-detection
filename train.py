"""
train.py - trains and compares 3 fraud-detection models.

Pipeline (each step is explained where it happens):
  1. Load data (generate it first if the CSV does not exist)
  2. Train/test split          -> keep a "hidden exam" set for honest evaluation
  3. Scale features            -> StandardScaler
  4. SMOTE on TRAINING data    -> fix the class imbalance
  5. Train 3 models            -> Logistic Regression, Random Forest, XGBoost
  6. Evaluate on the test set  -> Precision, Recall, F1, ROC-AUC + plots
  7. Save the best model, the scaler and all results

Run:  python train.py
"""
import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots to files without needing a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import (BEST_MODEL_PATH, DATA_PATH, FEATURES, MODEL_NAMES,
                    MODELS_DIR, OUTPUTS_DIR, RESULTS_PATH, SCALER_PATH, TARGET,
                    model_path)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42  # makes results reproducible


def load_data() -> pd.DataFrame:
    """Load the CSV; create it with the generator if it is missing."""
    if not DATA_PATH.exists():
        print("transactions.csv not found - generating synthetic data...")
        from data.generate_data import generate_transactions
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_transactions().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def get_models() -> dict:
    """The three models we compare, from simplest to most powerful."""
    return {
        # Simple, fast, easy to explain. A good baseline.
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        # Many decision trees voting together; handles non-linear patterns.
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE),
        # Gradient boosting: trees built one after another, each fixing the
        # previous trees' mistakes. Often the best on tabular data.
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
    }


def evaluate(model, X_test, y_test) -> dict:
    """Score one model on the untouched test set."""
    y_pred = model.predict(X_test)               # hard 0/1 decision (threshold 0.5)
    y_prob = model.predict_proba(X_test)[:, 1]   # probability of fraud

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    # Keep only ~200 points of the ROC curve so the results file stays small
    grid = np.linspace(0, 1, 200)
    tpr_small = np.interp(grid, fpr, tpr)

    return {
        # zero_division=0 avoids a crash if a model never predicts fraud
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),  # [[TN, FP], [FN, TP]]
        "fpr": grid.tolist(),
        "tpr": tpr_small.tolist(),
    }


def save_plots(results: dict) -> None:
    """Save confusion-matrix and ROC-curve images into outputs/."""
    # ----- Confusion matrices (one panel per model) -----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, MODEL_NAMES):
        sns.heatmap(results[name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    cbar=False, ax=ax,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrices.png", dpi=120)
    plt.close()

    # ----- ROC curves (all models on one chart) -----
    plt.figure(figsize=(6, 5))
    for name in MODEL_NAMES:
        r = results[name]
        plt.plot(r["fpr"], r["tpr"], label=f"{name} (AUC = {r['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guessing")  # the "useless model" line
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "roc_curves.png", dpi=120)
    plt.close()


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # ---- 1. Load data ----
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]
    print(f"Loaded {len(df):,} transactions, fraud rate = {y.mean():.2%}")

    # ---- 2. Train/test split ----
    # stratify=y keeps the same tiny fraud percentage in both halves.
    # Without it, the test set could end up with almost no fraud at all.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # ---- 3. Scale features ----
    # Amount can be 5000 while 'is_online' is 0/1. Scaling puts every feature on a
    # similar range, which Logistic Regression needs. We FIT on training data only
    # and just TRANSFORM the test data, so no test information leaks into training.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---- 4. SMOTE (only on the training set!) ----
    # SMOTE creates NEW synthetic fraud examples by interpolating between real ones,
    # so the model sees a balanced 50/50 dataset. We never apply it to the test set:
    # the test set must look like the real world (very few frauds).
    counts_before = {"legitimate": int((y_train == 0).sum()), "fraud": int((y_train == 1).sum())}
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    counts_after = {"legitimate": int((y_train_res == 0).sum()), "fraud": int((y_train_res == 1).sum())}
    print(f"Training classes before SMOTE: {counts_before}")
    print(f"Training classes after  SMOTE: {counts_after}")

    # ---- 5 & 6. Train and evaluate every model ----
    results = {}
    trained = {}
    for name, model in get_models().items():
        print(f"\nTraining {name}...")
        model.fit(X_train_res, y_train_res)
        results[name] = evaluate(model, X_test_scaled, y_test)
        trained[name] = model
        r = results[name]
        print(f"  Precision={r['precision']:.3f}  Recall={r['recall']:.3f}  "
              f"F1={r['f1']:.3f}  ROC-AUC={r['roc_auc']:.3f}")

    # ---- 7. Pick the best model ----
    # We choose by F1-score because it balances catching fraud (recall) with not
    # raising false alarms (precision). ROC-AUC is used as a tie-breaker.
    best_name = max(results, key=lambda n: (round(results[n]["f1"], 4), results[n]["roc_auc"]))
    print(f"\nBest model: {best_name}")

    # ---- Save everything ----
    save_plots(results)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(trained[best_name], BEST_MODEL_PATH)
    for name, model in trained.items():       # also keep each model so the app can switch
        joblib.dump(model, model_path(name))

    summary = {
        "best_model": best_name,
        "test_set_size": int(len(y_test)),
        "test_set_fraud": int(y_test.sum()),
        "class_counts": {"before_smote": counts_before, "after_smote": counts_after},
        "models": results,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved models to {MODELS_DIR}/ and metrics + plots to {OUTPUTS_DIR}/")
    print("Next step:  streamlit run app.py")


if __name__ == "__main__":
    main()
