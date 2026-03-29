# ClinicalMind — Clinical AI Platform

End-to-end healthcare AI: patient risk prediction + clinical AI agent + MLOps + dashboard.

## Tech Stack
- **ML**: scikit-learn, XGBoost, pandas, numpy, Prophet
- **NLP**: spaCy, HuggingFace Transformers
- **AI Agent**: LangChain, FAISS (RAG over clinical guidelines)
- **API**: FastAPI + Uvicorn
- **MLOps**: MLflow, Evidently AI
- **Dashboard**: React + Recharts
- **Deploy**: Docker + Docker Compose

---

## Setup

### 1. Clone & Environment

```bash
git clone https://github.com/yourname/clinicalmind.git
cd clinicalmind

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Environment Variables

```bash
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY or use local Ollama
```

### 3. Generate Synthetic Data

```bash
python data/generate_synthetic.py
```

### 4. Train Models

```bash
python models/risk_model.py          # Trains readmission risk classifier
python models/vitals_forecast.py     # Trains vitals forecasting model
```

### 5. Build Knowledge Base (RAG)

```bash
python agent/knowledge_base.py       # Indexes clinical guidelines into FAISS
```

### 6. Run API

```bash
uvicorn api.main:app --reload --port 8000
# Docs at http://localhost:8000/docs
```

### 7. Run Dashboard

```bash
cd dashboard
npm install

# Opens at http://localhost:3000
```

### 8. Docker (Full Stack)

```bash
docker-compose up --build
```

---

## Project Structure

```
clinicalmind/
├── data/                    # Synthetic patient data generation
├── pipelines/               # Ingestion, feature engineering, NLP
├── models/                  # Risk model, vitals forecasting, evaluation
├── agent/                   # LangChain agent + RAG knowledge base
├── api/                     # FastAPI backend
├── dashboard/               # React frontend
├── mlops/                   # MLflow tracking + drift monitoring
├── tests/                   # Unit tests
├── docker/                  # Dockerfiles
└── docker-compose.yml
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict/risk` | Readmission risk score for a patient |
| POST | `/predict/vitals` | Vitals forecast (next 24h) |
| POST | `/agent/query` | Clinical AI agent Q&A |
| GET  | `/patients` | List all patients |
| GET  | `/patients/{id}` | Single patient record |
| GET  | `/metrics/drift` | Data drift report |

---
