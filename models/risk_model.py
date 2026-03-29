"""
models/risk_model.py
Trains a 30-day readmission risk classifier using XGBoost.
Logs to MLflow. Saves the trained model to disk.
"""
import pickle
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, classification_report,
                             confusion_matrix, average_precision_score)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).parent
sys_path    = str(Path(__file__).parent.parent)

import sys
sys.path.insert(0, sys_path)
from pipelines.ingest import build_feature_matrix
from pipelines.nlp    import extract_all_notes
from models.evaluate  import evaluate_fairness


# ── Build feature matrix including NLP features ───────────────────────────────
def get_full_features():
    X, y, pids = build_feature_matrix()

    patients_df = pd.read_csv(
        Path(__file__).parent.parent / "data" / "patients.csv"
    )
    nlp_feats = extract_all_notes(patients_df)
    nlp_feats = nlp_feats.set_index("patient_id")

    pids_df = pids.reset_index(drop=True)
    nlp_aligned = nlp_feats.reindex(pids_df.values).reset_index(drop=True)

    X_full = pd.concat([X.reset_index(drop=True), nlp_aligned], axis=1)
    X_full.fillna(0, inplace=True)
    return X_full, y, pids


# ── Train ────────────────────────────────────────────────────────────────────
def train():
    mlflow.set_experiment("clinicalmind-readmission-risk")

    with mlflow.start_run(run_name="xgb-baseline"):
        X, y, pids = get_full_features()

        X_train, X_test, y_train, y_test, pid_train, pid_test = train_test_split(
            X, y, pids, test_size=0.2, random_state=42, stratify=y
        )

        params = {
            "n_estimators":   300,
            "max_depth":      5,
            "learning_rate":  0.05,
            "subsample":      0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": (y == 0).sum() / (y == 1).sum(),
            "random_state":   42,
            "eval_metric":    "auc",
        }
        mlflow.log_params(params)

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    XGBClassifier(**params)),
        ])

        # Cross-validation
        cv_auc = cross_val_score(
            model, X_train, y_train,
            cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring="roc_auc",
        )
        print(f"CV AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")
        mlflow.log_metric("cv_auc_mean", cv_auc.mean())
        mlflow.log_metric("cv_auc_std",  cv_auc.std())

        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc  = roc_auc_score(y_test, y_prob)
        ap   = average_precision_score(y_test, y_prob)
        print(f"Test AUC: {auc:.3f}  |  Avg Precision: {ap:.3f}")
        print(classification_report(y_test, y_pred, target_names=["Not readmitted", "Readmitted"]))

        mlflow.log_metric("test_auc", auc)
        mlflow.log_metric("test_avg_precision", ap)

        # Fairness evaluation (requires 'gender' column in patients)
        patients_df = pd.read_csv(
            Path(__file__).parent.parent / "data" / "patients.csv"
        )
        fairness = evaluate_fairness(y_test, y_prob, pid_test, patients_df)
        for k, v in fairness.items():
            mlflow.log_metric(f"fairness_{k}", round(v, 4))

        mlflow.sklearn.log_model(model, "model")

        # Save locally
        model_path = MODELS_DIR / "risk_model.pkl"
        pickle.dump(model, open(model_path, "wb"))
        feature_names = list(X.columns)
        pickle.dump(feature_names, open(MODELS_DIR / "feature_names.pkl", "wb"))

        print(f"\nModel saved to {model_path}")
        return model, feature_names


# ── Inference ────────────────────────────────────────────────────────────────
def load_model():
    return pickle.load(open(MODELS_DIR / "risk_model.pkl", "rb"))


def predict_risk(patient_features: dict) -> dict:
    """Single-patient inference. Returns risk score + risk tier."""
    model = load_model()
    feature_names = pickle.load(open(MODELS_DIR / "feature_names.pkl", "rb"))

    row = pd.DataFrame([patient_features]).reindex(columns=feature_names, fill_value=0)
    prob = float(model.predict_proba(row)[0][1])

    tier = "HIGH" if prob >= 0.6 else ("MEDIUM" if prob >= 0.35 else "LOW")
    return {"risk_score": round(prob, 4), "risk_tier": tier}


if __name__ == "__main__":
    train()
