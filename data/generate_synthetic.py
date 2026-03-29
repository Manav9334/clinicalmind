"""
data/generate_synthetic.py
Generates realistic synthetic clinical data — patients, labs, vitals, clinical notes.
No PHI. Safe for development and demo.
"""
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

DATA_DIR = Path(__file__).parent

# ── Clinical note templates ─────────────────────────────────────────────────
NOTE_TEMPLATES = [
    "Patient presents with {complaint}. History of {history}. "
    "Vitals stable. Labs show {lab_finding}. Assessment: {diagnosis}. "
    "Plan: {plan}.",
    "Chief complaint: {complaint}. PMH: {history}. "
    "Physical exam notable for {exam}. "
    "Impression: {diagnosis}. Management: {plan}.",
    "{complaint} for {duration}. Background of {history}. "
    "Labs: {lab_finding}. Diagnosis: {diagnosis}. "
    "Recommended {plan}.",
]
COMPLAINTS   = ["chest pain", "shortness of breath", "fever and chills",
                "abdominal pain", "dizziness", "fatigue", "palpitations"]
HISTORIES    = ["hypertension", "type 2 diabetes", "COPD", "heart failure",
                "CKD stage 3", "atrial fibrillation", "obesity"]
DIAGNOSES    = ["acute exacerbation of COPD", "decompensated heart failure",
                "pneumonia", "diabetic ketoacidosis", "sepsis",
                "pulmonary embolism", "ACS"]
LAB_FINDINGS = ["elevated BNP", "raised troponin", "leukocytosis",
                 "elevated creatinine", "hyperglycaemia", "raised CRP",
                 "low haemoglobin"]
EXAMS        = ["bilateral crackles", "peripheral oedema", "tachycardia",
                "hypoxia on room air", "distended abdomen"]
PLANS        = ["IV diuretics", "broad-spectrum antibiotics", "insulin drip",
                "anticoagulation", "supplemental oxygen", "cardiology consult"]
DURATIONS    = ["2 days", "1 week", "3 hours", "overnight", "4 days"]


def random_note() -> str:
    tmpl = random.choice(NOTE_TEMPLATES)
    return tmpl.format(
        complaint=random.choice(COMPLAINTS),
        history=random.choice(HISTORIES),
        diagnosis=random.choice(DIAGNOSES),
        lab_finding=random.choice(LAB_FINDINGS),
        exam=random.choice(EXAMS),
        plan=random.choice(PLANS),
        duration=random.choice(DURATIONS),
    )


# ── Patient generator ───────────────────────────────────────────────────────
def generate_patients(n: int = 500) -> pd.DataFrame:
    ages = np.random.randint(18, 90, n)
    genders = np.random.choice(["M", "F"], n)
    admission_dates = [
        datetime(2023, 1, 1) + timedelta(days=int(d))
        for d in np.random.randint(0, 365, n)
    ]
    los = np.random.exponential(scale=5, size=n).clip(1, 30).astype(int)

    # Readmission risk influenced by age, comorbidities (rough simulation)
    base_risk = 0.15 + (ages - 18) / 72 * 0.25
    readmitted = np.random.binomial(1, base_risk.clip(0.05, 0.55))

    patients = pd.DataFrame({
        "patient_id":     [f"P{str(i).zfill(4)}" for i in range(n)],
        "age":            ages,
        "gender":         genders,
        "admission_date": admission_dates,
        "length_of_stay": los,
        "readmitted_30d": readmitted,
        "primary_diagnosis": np.random.choice(DIAGNOSES, n),
        "clinical_note":  [random_note() for _ in range(n)],
    })
    return patients


# ── Lab results ─────────────────────────────────────────────────────────────
def generate_labs(patients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid in patients["patient_id"]:
        for test, (mean, sd, lo, hi, unit) in {
            "haemoglobin":  (12.5, 2.0, 7.0, 17.0, "g/dL"),
            "creatinine":   (1.1,  0.5, 0.5, 8.0,  "mg/dL"),
            "glucose":      (110,  40,  60,  500,   "mg/dL"),
            "sodium":       (139,  4,   125, 155,   "mEq/L"),
            "potassium":    (4.0,  0.6, 2.5, 6.5,  "mEq/L"),
            "BNP":          (300,  200, 10,  5000,  "pg/mL"),
            "troponin":     (0.05, 0.08, 0.0, 5.0,  "ng/mL"),
            "WBC":          (8.5,  3.5, 2.0, 30.0,  "10^3/uL"),
            "CRP":          (15,   20,  0.1, 200,   "mg/L"),
        }.items():
            val = float(np.clip(np.random.normal(mean, sd), lo, hi))
            rows.append({
                "patient_id": pid,
                "test_name":  test,
                "value":      round(val, 2),
                "unit":       unit,
                "flag":       "H" if val > mean + sd else ("L" if val < mean - sd else "N"),
            })
    return pd.DataFrame(rows)


# ── Vitals time-series ───────────────────────────────────────────────────────
def generate_vitals(patients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in patients.iterrows():
        pid = row["patient_id"]
        adm = row["admission_date"]
        for h in range(0, row["length_of_stay"] * 24, 4):   # every 4 hours
            ts = adm + timedelta(hours=h)
            rows.append({
                "patient_id":    pid,
                "timestamp":     ts,
                "heart_rate":    int(np.clip(np.random.normal(80, 12), 40, 180)),
                "systolic_bp":   int(np.clip(np.random.normal(125, 18), 70, 220)),
                "diastolic_bp":  int(np.clip(np.random.normal(80, 12), 40, 130)),
                "temperature":   round(float(np.clip(np.random.normal(37.1, 0.6), 35.0, 41.0)), 1),
                "spo2":          int(np.clip(np.random.normal(97, 2), 80, 100)),
                "respiratory_rate": int(np.clip(np.random.normal(16, 4), 8, 40)),
            })
    return pd.DataFrame(rows)


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    print("Generating synthetic clinical data...")
    patients = generate_patients(500)
    labs     = generate_labs(patients)
    vitals   = generate_vitals(patients)

    patients.to_csv(DATA_DIR / "patients.csv",  index=False)
    labs.to_csv(    DATA_DIR / "labs.csv",       index=False)
    vitals.to_csv(  DATA_DIR / "vitals.csv",     index=False)

    # Also save a small JSON sample for the API
    sample = patients.head(10).to_dict(orient="records")
    for s in sample:
        s["admission_date"] = str(s["admission_date"])
    (DATA_DIR / "sample_patients.json").write_text(json.dumps(sample, indent=2))

    print(f"  patients.csv  → {len(patients):,} rows")
    print(f"  labs.csv      → {len(labs):,} rows")
    print(f"  vitals.csv    → {len(vitals):,} rows")
    print("Done.")


if __name__ == "__main__":
    main()
