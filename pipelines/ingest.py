"""
pipelines/ingest.py
Loads raw CSVs, cleans and merges data, engineers features for the ML model.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder

DATA_DIR = Path(__file__).parent.parent / "data"


# ── Loaders ──────────────────────────────────────────────────────────────────
def load_patients() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "patients.csv", parse_dates=["admission_date"])
    df["gender_enc"] = LabelEncoder().fit_transform(df["gender"])
    return df


def load_labs() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "labs.csv")


def load_vitals() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "vitals.csv", parse_dates=["timestamp"])


# ── Lab feature aggregation ───────────────────────────────────────────────────
def aggregate_labs(labs: pd.DataFrame) -> pd.DataFrame:
    """Pivot labs to one row per patient with mean, min, max, flag_count."""
    pivoted = labs.pivot_table(
        index="patient_id",
        columns="test_name",
        values="value",
        aggfunc=["mean", "min", "max"],
    )
    pivoted.columns = ["_".join(col).strip() for col in pivoted.columns]
    pivoted.reset_index(inplace=True)

    # Count abnormal flags per patient
    flag_counts = (
        labs[labs["flag"] != "N"]
        .groupby("patient_id")
        .size()
        .reset_index(name="abnormal_lab_count")
    )
    return pivoted.merge(flag_counts, on="patient_id", how="left").fillna(0)


# ── Vitals feature aggregation ────────────────────────────────────────────────
def aggregate_vitals(vitals: pd.DataFrame) -> pd.DataFrame:
    """Statistical summary of vitals per patient."""
    numeric_cols = ["heart_rate", "systolic_bp", "diastolic_bp",
                    "temperature", "spo2", "respiratory_rate"]

    agg = vitals.groupby("patient_id")[numeric_cols].agg(["mean", "std", "min", "max"])
    agg.columns = ["_".join(col) for col in agg.columns]
    agg.reset_index(inplace=True)
    agg.fillna(0, inplace=True)

    # Early warning score: times spo2 < 94 or HR > 120
    ews = vitals.groupby("patient_id").apply(
        lambda g: ((g["spo2"] < 94) | (g["heart_rate"] > 120)).sum()
    ).reset_index(name="ews_events")
    return agg.merge(ews, on="patient_id", how="left")


# ── Merge & clean ─────────────────────────────────────────────────────────────
def build_feature_matrix() -> tuple[pd.DataFrame, pd.Series]:
    """Returns (X_features, y_target)."""
    patients = load_patients()
    labs     = load_labs()
    vitals   = load_vitals()

    lab_feats    = aggregate_labs(labs)
    vitals_feats = aggregate_vitals(vitals)

    df = (
        patients[["patient_id", "age", "gender_enc", "length_of_stay", "readmitted_30d"]]
        .merge(lab_feats,    on="patient_id", how="left")
        .merge(vitals_feats, on="patient_id", how="left")
    )
    df.fillna(df.median(numeric_only=True), inplace=True)

    feature_cols = [c for c in df.columns
                    if c not in ("patient_id", "readmitted_30d")]
    X = df[feature_cols]
    y = df["readmitted_30d"]

    print(f"Feature matrix: {X.shape[0]} patients × {X.shape[1]} features")
    return X, y, df["patient_id"]


if __name__ == "__main__":
    X, y, pids = build_feature_matrix()
    print(X.describe().T[["mean", "std", "min", "max"]].head(10))
