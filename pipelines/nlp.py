"""
pipelines/nlp.py
Extracts clinical entities from free-text notes using spaCy.
Returns per-patient NLP features for the risk model.
"""
import re
import pandas as pd
import spacy
from pathlib import Path

# Load spaCy — run: python -m spacy download en_core_web_sm
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

DATA_DIR = Path(__file__).parent.parent / "data"

# ── Keyword lists for simple rule-based NER ───────────────────────────────────
HIGH_RISK_KEYWORDS = [
    "sepsis", "heart failure", "pulmonary embolism", "DKA",
    "diabetic ketoacidosis", "ACS", "acute coronary", "respiratory failure",
]
COMORBIDITY_KEYWORDS = [
    "hypertension", "diabetes", "COPD", "CKD", "atrial fibrillation",
    "obesity", "heart failure", "stroke",
]
MEDICATION_PATTERNS = [
    r"\b(metformin|insulin|lisinopril|amlodipine|furosemide|"
    r"warfarin|heparin|aspirin|atorvastatin|metoprolol)\b"
]


def extract_nlp_features(note: str) -> dict:
    """Rule-based + spaCy features from one clinical note."""
    note_lower = note.lower()
    doc = nlp(note)

    high_risk_count  = sum(kw in note_lower for kw in HIGH_RISK_KEYWORDS)
    comorbidity_count = sum(kw in note_lower for kw in COMORBIDITY_KEYWORDS)

    med_count = 0
    for pattern in MEDICATION_PATTERNS:
        med_count += len(re.findall(pattern, note_lower))

    # spaCy: count medical-ish entities (ORG often catches drug names)
    ent_count = len([e for e in doc.ents if e.label_ in ("ORG", "PRODUCT", "GPE")])
    word_count = len([t for t in doc if not t.is_stop and not t.is_punct])

    # Sentiment proxy: negation words → "no chest pain" is different from "chest pain"
    negation_count = sum(1 for t in doc if t.dep_ == "neg")

    return {
        "nlp_high_risk_terms":   high_risk_count,
        "nlp_comorbidities":     comorbidity_count,
        "nlp_medications":       med_count,
        "nlp_entity_count":      ent_count,
        "nlp_word_count":        word_count,
        "nlp_negation_count":    negation_count,
        "nlp_risk_density":      high_risk_count / max(word_count, 1),
    }


def extract_all_notes(patients_df: pd.DataFrame = None) -> pd.DataFrame:
    """Runs NLP on all patient clinical notes, returns feature DataFrame."""
    if patients_df is None:
        patients_df = pd.read_csv(DATA_DIR / "patients.csv")

    records = []
    for _, row in patients_df.iterrows():
        feats = extract_nlp_features(str(row.get("clinical_note", "")))
        feats["patient_id"] = row["patient_id"]
        records.append(feats)

    df = pd.DataFrame(records)
    print(f"NLP features extracted for {len(df)} patients.")
    return df


if __name__ == "__main__":
    df = extract_all_notes()
    print(df.head())
