import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import clean, download_data, load_raw

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
RESULTS_DIR = Path("results")
SEED = 42

def build_models():
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], remainder="passthrough")

    return {
        "Logistic regression": Pipeline([
            ("prep", preprocess),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Random forest": Pipeline([
            ("prep", preprocess),
            ("model", RandomForestClassifier(n_estimators=500, random_state=SEED)),
        ]),
    }

def main():
    df = clean(load_raw(download_data()))
    X = df.drop(columns="target")
    y = df["target"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, model in build_models().items():
        auroc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        CalibrationDisplay.from_predictions(y, prob, n_bins=10, name=name, ax=ax)
        rows.append({
            "model": name,
            "auroc_mean": round(auroc.mean(), 3),
            "auroc_sd": round(auroc.std(), 3),
            "auroc_min": round(auroc.min(), 3),
            "auroc_max": round(auroc.max(), 3),
            "brier": round(brier_score_loss(y, prob), 3),
        })

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "results.csv", index=False)
    ax.set_title("Calibration (out-of-fold, 5-fold CV)")
    fig.savefig(RESULTS_DIR / "calibration.png", dpi=150, bbox_inches="tight")
    print(results.to_string(index=False))

if __name__ == "__main__":
    main()