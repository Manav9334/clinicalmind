"""
api/main.py
FastAPI backend exposing risk prediction, vitals forecast, and clinical agent endpoints.
"""
import os
import sys
import json
import pickle
from pathlib import Path
from typing import Optional
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from agent.agent import get_agent
from models.evaluate import clinical_accuracy_report, safety_report

DATA_DIR   = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent.parent / "models"

app = FastAPI(
    title="ClinicalMind API",
    description="Clinical AI Platform — risk prediction, vitals forecast, clinical agent Q&A.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ────────────────────────────────────────────────────────
class RiskRequest(BaseModel):
    patient_id: Optional[str] = None
    age: float = Field(..., ge=0, le=120)
    gender: str = Field(..., pattern="^[MF]$")
    length_of_stay: float = Field(..., ge=0)
    heart_rate_mean: float = 80.0
    systolic_bp_mean: float = 125.0
    spo2_mean: float = 97.0
    temperature_mean: float = 37.1
    creatinine_mean: float = 1.1
    glucose_mean: float = 110.0
    WBC_mean: float = 8.5
    BNP_mean: float = 300.0
    abnormal_lab_count: int = 0
    ews_events: int = 0
    nlp_high_risk_terms: int = 0
    nlp_comorbidities: int = 0


class RiskResponse(BaseModel):
    patient_id: Optional[str]
    risk_score: float
    risk_tier: str
    interpretation: str
    timestamp: str


class VitalsRequest(BaseModel):
    patient_id: str
    vital: str = "heart_rate"
    hours_ahead: int = Field(24, ge=1, le=72)


class AgentRequest(BaseModel):
    question: str
    patient_context: Optional[str] = None


class AgentResponse(BaseModel):
    answer: str
    sources: list[str]
    disclaimer: str


# ── Helpers ────────────────────────────────────────────────────────────────
def load_model():
    model_path = MODELS_DIR / "risk_model.pkl"
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run: python models/risk_model.py"
        )
    return pickle.load(open(model_path, "rb"))


def load_feature_names():
    path = MODELS_DIR / "feature_names.pkl"
    if not path.exists():
        return None
    return pickle.load(open(path, "rb"))


def get_tier_interpretation(tier: str, score: float) -> str:
    if tier == "HIGH":
        return (f"High readmission risk ({score:.0%}). "
                "Consider intensive discharge planning, early follow-up, "
                "and care coordination.")
    elif tier == "MEDIUM":
        return (f"Moderate readmission risk ({score:.0%}). "
                "Standard discharge planning with scheduled follow-up recommended.")
    return (f"Low readmission risk ({score:.0%}). "
            "Routine discharge. Ensure patient education and primary care follow-up.")


# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": "ClinicalMind API", "version": "1.0.0"}


@app.get("/health", tags=["health"])
def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.post("/predict/risk", response_model=RiskResponse, tags=["prediction"])
def predict_risk(req: RiskRequest):
    """Predicts 30-day hospital readmission risk from patient features."""
    try:
        model = load_model()
        feature_names = load_feature_names()

        # Build feature dict from request
        features = req.dict(exclude={"patient_id"})
        features["gender_enc"] = 1 if req.gender == "M" else 0
        features.pop("gender", None)

        row = pd.DataFrame([features])
        if feature_names:
            row = row.reindex(columns=feature_names, fill_value=0)

        prob = float(model.predict_proba(row)[0][1])
        tier = "HIGH" if prob >= 0.6 else ("MEDIUM" if prob >= 0.35 else "LOW")

        return RiskResponse(
            patient_id=req.patient_id,
            risk_score=round(prob, 4),
            risk_tier=tier,
            interpretation=get_tier_interpretation(tier, prob),
            timestamp=datetime.utcnow().isoformat(),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/vitals", tags=["prediction"])
def predict_vitals(req: VitalsRequest):
    """Forecasts patient vitals for the next N hours."""
    try:
        from models.vitals_forecast import forecast_vitals
        vitals_df = pd.read_csv(DATA_DIR / "vitals.csv", parse_dates=["timestamp"])
        result = forecast_vitals(req.patient_id, vitals_df, req.vital, req.hours_ahead)
        # Convert timestamps to strings for JSON
        for row in result["forecast"]:
            row["ds"] = str(row["ds"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent/query", response_model=AgentResponse, tags=["agent"])
def agent_query(req: AgentRequest):
    """Clinical AI agent: answers clinical questions grounded in guidelines."""
    question = req.question
    if req.patient_context:
        question = f"Patient context: {req.patient_context}\n\nQuestion: {question}"

    agent = get_agent()
    result = agent.query(question)

    return AgentResponse(
        answer=result.get("answer", ""),
        sources=result.get("sources", []),
        disclaimer=(
            "⚠️ ClinicalMind is an AI assistant. Output must be reviewed by a qualified "
            "clinician before clinical decisions are made."
        ),
    )


@app.get("/patients", tags=["data"])
def list_patients(limit: int = 20, offset: int = 0):
    """Returns paginated patient list."""
    try:
        df = pd.read_csv(DATA_DIR / "patients.csv")
        total = len(df)
        subset = df.iloc[offset:offset + limit][
            ["patient_id", "age", "gender", "admission_date",
             "length_of_stay", "readmitted_30d", "primary_diagnosis"]
        ]
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "patients": subset.to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/patients/{patient_id}", tags=["data"])
def get_patient(patient_id: str):
    """Returns full patient record with labs and recent vitals."""
    try:
        patients = pd.read_csv(DATA_DIR / "patients.csv")
        pat = patients[patients["patient_id"] == patient_id]
        if pat.empty:
            raise HTTPException(status_code=404, detail="Patient not found")

        labs = pd.read_csv(DATA_DIR / "labs.csv")
        pat_labs = labs[labs["patient_id"] == patient_id].to_dict(orient="records")

        vitals = pd.read_csv(DATA_DIR / "vitals.csv", parse_dates=["timestamp"])
        pat_vitals = (
            vitals[vitals["patient_id"] == patient_id]
            .sort_values("timestamp")
            .tail(12)
        )
        pat_vitals["timestamp"] = pat_vitals["timestamp"].astype(str)

        return {
            "patient": pat.to_dict(orient="records")[0],
            "labs": pat_labs,
            "recent_vitals": pat_vitals.to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/model", tags=["mlops"])
def model_metrics():
    """Returns latest model evaluation metrics."""
    try:
        import mlflow
        client = mlflow.tracking.MlflowClient()
        exp = client.get_experiment_by_name("clinicalmind-readmission-risk")
        if not exp:
            return {"message": "No MLflow experiments found. Train the model first."}
        runs = client.search_runs(exp.experiment_id, order_by=["metrics.test_auc DESC"])
        if not runs:
            return {"message": "No runs found."}
        run = runs[0]
        return {"run_id": run.info.run_id, "metrics": run.data.metrics}
    except Exception as e:
        return {"message": str(e)}


@app.get("/metrics/drift", tags=["mlops"])
def drift_report():
    """Returns basic data drift report."""
    try:
        from mlops.monitor import generate_drift_report
        report = generate_drift_report()
        return report
    except Exception as e:
        return {"message": f"Drift monitoring: {str(e)}"}
