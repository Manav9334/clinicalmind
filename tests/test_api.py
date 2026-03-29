"""
tests/test_api.py
Unit and integration tests for the ClinicalMind API.
Run: pytest tests/ -v
"""
import sys
import json
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


# ── Health ──────────────────────────────────────────────────────────────────
def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert "timestamp" in r.json()


# ── Risk prediction ──────────────────────────────────────────────────────────
SAMPLE_PATIENT = {
    "age": 65,
    "gender": "M",
    "length_of_stay": 7,
    "heart_rate_mean": 88,
    "systolic_bp_mean": 145,
    "spo2_mean": 93,
    "temperature_mean": 37.8,
    "creatinine_mean": 1.8,
    "glucose_mean": 180,
    "WBC_mean": 12.0,
    "BNP_mean": 650,
    "abnormal_lab_count": 4,
    "ews_events": 3,
    "nlp_high_risk_terms": 2,
    "nlp_comorbidities": 3,
}


def test_risk_prediction_valid():
    """If model is trained, should return risk score."""
    model_path = Path(__file__).parent.parent / "models" / "risk_model.pkl"
    if not model_path.exists():
        pytest.skip("Model not trained yet")

    r = client.post("/predict/risk", json=SAMPLE_PATIENT)
    assert r.status_code == 200
    data = r.json()
    assert "risk_score" in data
    assert "risk_tier" in data
    assert data["risk_tier"] in ("LOW", "MEDIUM", "HIGH")
    assert 0.0 <= data["risk_score"] <= 1.0


def test_risk_prediction_invalid_gender():
    payload = {**SAMPLE_PATIENT, "gender": "X"}
    r = client.post("/predict/risk", json=payload)
    assert r.status_code == 422


def test_risk_prediction_invalid_age():
    payload = {**SAMPLE_PATIENT, "age": -5}
    r = client.post("/predict/risk", json=payload)
    assert r.status_code == 422


# ── Patients endpoint ────────────────────────────────────────────────────────
def test_list_patients():
    data_path = Path(__file__).parent.parent / "data" / "patients.csv"
    if not data_path.exists():
        pytest.skip("Data not generated yet")

    r = client.get("/patients?limit=5")
    assert r.status_code == 200
    data = r.json()
    assert "patients" in data
    assert len(data["patients"]) <= 5


def test_get_patient_not_found():
    r = client.get("/patients/NONEXISTENT123")
    assert r.status_code == 404


# ── Agent endpoint ───────────────────────────────────────────────────────────
def test_agent_query():
    r = client.post("/agent/query", json={"question": "What is the treatment for sepsis?"})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert "disclaimer" in data
    assert len(data["answer"]) > 0


def test_agent_query_with_context():
    r = client.post("/agent/query", json={
        "question": "What antibiotics should I use?",
        "patient_context": "65M with fever, WBC 15, suspected CAP",
    })
    assert r.status_code == 200
    assert "answer" in r.json()


# ── Evaluate module ──────────────────────────────────────────────────────────
def test_clinical_accuracy_report():
    from models.evaluate import clinical_accuracy_report
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, 100)
    y_prob = rng.uniform(0, 1, 100)
    report = clinical_accuracy_report(y_true, y_prob)
    assert "auc_roc" in report
    assert "sensitivity" in report
    assert "specificity" in report
    assert 0.0 <= report["auc_roc"] <= 1.0


def test_safety_report():
    from models.evaluate import safety_report
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, 100)
    y_prob = rng.uniform(0, 1, 100)
    report = safety_report(y_true, y_prob)
    assert "false_negative_rate" in report
    assert "net_benefit" in report


# ── NLP pipeline ─────────────────────────────────────────────────────────────
def test_nlp_feature_extraction():
    from pipelines.nlp import extract_nlp_features
    note = "Patient presents with chest pain. History of heart failure and diabetes. Sepsis suspected."
    feats = extract_nlp_features(note)
    assert "nlp_high_risk_terms" in feats
    assert feats["nlp_high_risk_terms"] >= 1
    assert feats["nlp_comorbidities"] >= 1
