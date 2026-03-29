"""
agent/knowledge_base.py
Builds and queries a FAISS vector store over clinical guidelines.
Uses HuggingFace embeddings (free, no API key needed).
"""
import json
import pickle
from pathlib import Path

AGENT_DIR = Path(__file__).parent
INDEX_PATH = AGENT_DIR / "faiss_index"

# ── Synthetic clinical guideline chunks (replace with real PDFs in production) ─
GUIDELINE_CHUNKS = [
    # Sepsis
    {"id": "sep_1", "source": "Surviving Sepsis Campaign 2021",
     "text": "Sepsis Hour-1 Bundle: Measure lactate. Obtain blood cultures before antibiotics. "
             "Administer broad-spectrum antibiotics. Begin 30 mL/kg crystalloid for hypotension "
             "or lactate ≥4 mmol/L. Apply vasopressors for MAP < 65 mmHg."},
    {"id": "sep_2", "source": "Surviving Sepsis Campaign 2021",
     "text": "In adults with sepsis-induced hypoperfusion, we recommend at least 30 mL/kg of "
             "IV crystalloid fluid within the first 3 hours. After initial resuscitation, "
             "reassess hemodynamic status frequently."},

    # Heart failure
    {"id": "hf_1", "source": "ESC Heart Failure Guidelines 2021",
     "text": "For acute decompensated heart failure: IV loop diuretics are the cornerstone of therapy. "
             "Furosemide 40-80 mg IV bolus or continuous infusion. Target urine output 0.5-1 mL/kg/hr. "
             "Monitor electrolytes, renal function daily."},
    {"id": "hf_2", "source": "ESC Heart Failure Guidelines 2021",
     "text": "Non-invasive ventilation (CPAP or BiPAP) recommended for acute pulmonary oedema with "
             "respiratory distress (SpO2 < 90%). Reduces intubation rates. BNP or NT-proBNP to guide "
             "response to therapy. Echo within 48 hours of admission."},

    # Diabetes
    {"id": "dm_1", "source": "ADA Standards of Care 2024",
     "text": "Inpatient glycaemic targets: 140-180 mg/dL for most critically ill and non-critically ill patients. "
             "Basal-bolus insulin regimen preferred over sliding scale only. "
             "Avoid hypoglycaemia (<70 mg/dL) — associated with increased mortality."},
    {"id": "dm_2", "source": "ADA Standards of Care 2024",
     "text": "Diabetic ketoacidosis management: IV regular insulin infusion 0.1 units/kg/hr after initial bolus. "
             "Replace potassium before starting insulin if K+ < 3.5 mEq/L. "
             "Anion gap closure determines end of DKA protocol."},

    # Pneumonia
    {"id": "pneu_1", "source": "IDSA/ATS Community Acquired Pneumonia Guidelines",
     "text": "CAP severity: PSI/PORT score or CURB-65 to guide admission decision. CURB-65 score ≥2 warrants "
             "hospital admission. CURB-65 ≥3 consider ICU. Empiric therapy: beta-lactam + macrolide, or "
             "respiratory fluoroquinolone monotherapy."},

    # Anticoagulation
    {"id": "ac_1", "source": "ACCP Antithrombotic Guidelines",
     "text": "Pulmonary embolism: anticoagulate immediately unless contraindicated. "
             "Low-molecular-weight heparin preferred. Direct oral anticoagulants (DOACs) preferred for "
             "long-term treatment. Systemic thrombolysis for massive PE with haemodynamic instability."},

    # Readmission
    {"id": "ra_1", "source": "CMS Hospital Readmission Reduction Programme",
     "text": "30-day readmission reduction: Structured discharge planning, medication reconciliation, "
             "post-discharge follow-up call within 48 hours, clear written discharge instructions, "
             "primary care appointment within 7 days."},
]


class ClinicalKnowledgeBase:
    def __init__(self, use_embeddings: bool = True):
        self.chunks = GUIDELINE_CHUNKS
        self.index = None
        self.use_embeddings = use_embeddings

        if use_embeddings:
            self._build_or_load_index()

    def _build_or_load_index(self):
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            if INDEX_PATH.exists():
                print("Loading existing FAISS index...")
                self.index = faiss.read_index(str(INDEX_PATH / "index.faiss"))
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            else:
                print("Building FAISS index from clinical guidelines...")
                INDEX_PATH.mkdir(parents=True, exist_ok=True)
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                texts = [c["text"] for c in self.chunks]
                embeddings = self.model.encode(texts, show_progress_bar=True)

                dim = embeddings.shape[1]
                self.index = faiss.IndexFlatL2(dim)
                self.index.add(embeddings.astype("float32"))
                faiss.write_index(self.index, str(INDEX_PATH / "index.faiss"))
                print(f"FAISS index built: {len(texts)} chunks indexed.")

        except ImportError:
            print("FAISS/SentenceTransformers not available — using keyword search fallback.")
            self.use_embeddings = False

    def query(self, question: str, top_k: int = 3) -> str:
        if self.use_embeddings and self.index is not None:
            return self._semantic_search(question, top_k)
        return self._keyword_search(question, top_k)

    def _semantic_search(self, question: str, top_k: int) -> str:
        q_emb = self.model.encode([question]).astype("float32")
        _, indices = self.index.search(q_emb, top_k)
        results = [self.chunks[i] for i in indices[0] if i < len(self.chunks)]
        return self._format_results(results)

    def _keyword_search(self, question: str, top_k: int) -> str:
        """Simple keyword overlap scoring."""
        q_words = set(question.lower().split())
        scored = []
        for chunk in self.chunks:
            c_words = set(chunk["text"].lower().split())
            score = len(q_words & c_words)
            scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = [c for _, c in scored[:top_k] if _ > 0]
        if not results:
            results = self.chunks[:2]
        return self._format_results(results)

    def _format_results(self, results: list) -> str:
        parts = []
        for r in results:
            parts.append(f"[Source: {r['source']}]\n{r['text']}")
        return "\n\n".join(parts)


if __name__ == "__main__":
    kb = ClinicalKnowledgeBase(use_embeddings=False)
    print(kb.query("sepsis antibiotic treatment"))
    print("\n---\n")
    print(kb.query("heart failure diuretics"))
