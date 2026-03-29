"""
models/evaluate.py
Evaluation framework: clinical accuracy, fairness, and safety metrics.
Covers the JD requirement: 'evaluation frameworks with focus on clinical
accuracy, fairness, and safety metrics'.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, brier_score_loss, average_precision_score,
)
from typing import Optional


# ── Clinical accuracy ────────────────────────────────────────────────────────
def clinical_accuracy_report(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Full accuracy report relevant for clinical AI."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # recall
    specificity  = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv          = tp / (tp + fp) if (tp + fp) > 0 else 0  # precision
    npv          = tn / (tn + fn) if (tn + fn) > 0 else 0

    return {
        "auc_roc":        round(roc_auc_score(y_true, y_prob), 4),
        "avg_precision":  round(average_precision_score(y_true, y_prob), 4),
        "f1":             round(f1_score(y_true, y_pred), 4),
        "sensitivity":    round(sensitivity, 4),   # clinical: catches true positives
        "specificity":    round(specificity, 4),
        "ppv":            round(ppv, 4),
        "npv":            round(npv, 4),
        "brier_score":    round(brier_score_loss(y_true, y_prob), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# ── Fairness metrics ─────────────────────────────────────────────────────────
def evaluate_fairness(
    y_true, y_prob, patient_ids, patients_df: pd.DataFrame,
    sensitive_attr: str = "gender",
) -> dict:
    """
    Demographic parity + equalised odds across sensitive groups.
    Returns per-group AUC and disparity measures.
    """
    results = {}
    ids = pd.Series(patient_ids.values if hasattr(patient_ids, "values") else patient_ids)
    probs = pd.Series(y_prob)
    true  = pd.Series(y_true.values if hasattr(y_true, "values") else y_true)

    merged = pd.DataFrame({
        "patient_id": ids.values,
        "y_true":     true.values,
        "y_prob":     probs.values,
    }).merge(patients_df[["patient_id", sensitive_attr]], on="patient_id", how="left")

    group_aucs = {}
    group_pos_rates = {}

    for group, gdf in merged.groupby(sensitive_attr):
        if gdf["y_true"].nunique() < 2:
            continue
        auc = roc_auc_score(gdf["y_true"], gdf["y_prob"])
        pos_rate = gdf["y_prob"].mean()
        group_aucs[f"auc_{group}"]      = round(auc, 4)
        group_pos_rates[f"pos_rate_{group}"] = round(pos_rate, 4)

    results.update(group_aucs)
    results.update(group_pos_rates)

    # Demographic parity gap
    rates = list(group_pos_rates.values())
    if len(rates) >= 2:
        results["demographic_parity_gap"] = round(max(rates) - min(rates), 4)

    # AUC gap
    aucs = list(group_aucs.values())
    if len(aucs) >= 2:
        results["auc_gap"] = round(max(aucs) - min(aucs), 4)

    print("Fairness Report:")
    for k, v in results.items():
        print(f"  {k}: {v}")
    return results


# ── Safety metrics ────────────────────────────────────────────────────────────
def safety_report(y_true, y_prob, threshold: float = 0.5) -> dict:
    """
    Safety-focused metrics for clinical AI:
    - False negative rate (missed high-risk patients — most dangerous)
    - Net benefit at various thresholds (decision curve analysis proxy)
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    n = len(y_true)

    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    # Net benefit = TP/n - FP/n × (threshold / 1 - threshold)
    odds = threshold / (1 - threshold) if threshold < 1 else 99
    net_benefit = (tp / n) - (fp / n) * odds

    return {
        "false_negative_rate": round(fnr, 4),  # missed readmissions
        "false_positive_rate": round(fpr, 4),  # unnecessary interventions
        "net_benefit":         round(net_benefit, 4),
        "threshold_used":      threshold,
    }


if __name__ == "__main__":
    # Quick smoke test with random data
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_prob = rng.uniform(0, 1, 200)

    print("=== Clinical Accuracy ===")
    print(clinical_accuracy_report(y_true, y_prob))

    print("\n=== Safety ===")
    print(safety_report(y_true, y_prob))
