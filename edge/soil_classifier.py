"""Train the soil-status classifier (KNN) and compare it with Random Forest and Decision Tree.

Inputs: soil moisture (%) and air temperature (deg C).
Output classes: dry, little dry, little wet, wet.

Usage:  python -m edge.soil_classifier
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from edge import config

FEATURES = ["soil_moisture", "temperature"]


def load_training_data(path: Path = config.TRAINING_DATA) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found - run: python -m edge.generate_training_data")
    return pd.read_csv(path)


def train(data_path: Path = config.TRAINING_DATA, model_path: Path = config.SOIL_MODEL,
          metrics_path: Path | None = config.SOIL_METRICS, verbose: bool = True) -> dict:
    df = load_training_data(data_path)
    X, y = df[FEATURES], df["status"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    knn = GridSearchCV(
        Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())]),
        {"knn__n_neighbors": list(range(3, 26, 2)), "knn__weights": ["uniform", "distance"]},
        cv=cv, scoring="accuracy", n_jobs=-1,
    ).fit(X_tr, y_tr)

    candidates = {
        "KNN": knn.best_estimator_,
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr),
        "Decision Tree": DecisionTreeClassifier(random_state=42).fit(X_tr, y_tr),
    }

    results = {}
    for name, model in candidates.items():
        pred = model.predict(X_te)
        results[name] = {"accuracy": round(accuracy_score(y_te, pred), 4),
                         "macro_f1": round(f1_score(y_te, pred, average="macro"), 4)}

    knn_pred = knn.best_estimator_.predict(X_te)
    metrics = {
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "knn_best_params": knn.best_params_,
        "knn_cv_accuracy": round(knn.best_score_, 4),
        "test_results": results,
        "knn_confusion_matrix": {"labels": config.SOIL_CLASSES,
                                 "matrix": confusion_matrix(y_te, knn_pred,
                                                            labels=config.SOIL_CLASSES).tolist()},
    }

    field = evaluate_field_samples(knn.best_estimator_)
    if field is not None:
        metrics["field_samples_dec2023"] = field

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": knn.best_estimator_, "features": FEATURES, "classes": config.SOIL_CLASSES},
                model_path)
    if metrics_path:
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_path).write_text(json.dumps(metrics, indent=2))

    if verbose:
        print(f"KNN best params {knn.best_params_}  (5-fold CV accuracy {knn.best_score_:.4f})\n")
        print(f"{'Model':<15}{'Test accuracy':>15}{'Macro F1':>10}")
        for name, r in results.items():
            print(f"{name:<15}{r['accuracy']:>15.2%}{r['macro_f1']:>10.4f}")
        print("\nKNN classification report:")
        print(classification_report(y_te, knn_pred, labels=config.SOIL_CLASSES, zero_division=0))
        if field is not None:
            print(f"Real field log (Dec 2023): {field['matches']}/{field['n']} readings match")
        print(f"Model saved to {model_path}")
    return metrics


def evaluate_field_samples(model, path: Path = config.FIELD_SAMPLES) -> dict | None:
    """Check the model against the real prototype log. Temperature was not logged,
    so the reference temperature is used for those readings."""
    if not Path(path).exists():
        return None
    df = pd.read_csv(path)
    temp = df["temperature"] if "temperature" in df else pd.Series(np.nan, index=df.index)
    X = pd.DataFrame({"soil_moisture": df["soil_moisture"],
                      "temperature": temp.fillna(config.REFERENCE_TEMP)})
    pred = model.predict(X)
    return {"n": int(len(df)), "matches": int((pred == df["status"]).sum()),
            "predictions": pred.tolist()}


class SoilClassifier:
    """Loads the trained model for use by the irrigation controller."""

    def __init__(self, model_path: Path = config.SOIL_MODEL):
        bundle = joblib.load(model_path)
        self.model, self.features = bundle["model"], bundle["features"]

    def predict(self, soil_moisture: float, temperature: float | None) -> str:
        if temperature is None:
            temperature = config.REFERENCE_TEMP
        X = pd.DataFrame([[soil_moisture, temperature]], columns=self.features)
        return str(self.model.predict(X)[0])


if __name__ == "__main__":
    train()
