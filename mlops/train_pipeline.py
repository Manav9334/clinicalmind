"""
mlops/train_pipeline.py
End-to-end training pipeline: data → features → NLP → train → evaluate → register.
Run this to retrain everything from scratch.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def run_pipeline():
    print("=" * 60)
    print("  ClinicalMind — Training Pipeline")
    print("=" * 60)

    # Step 1: Generate data (if missing)
    data_path = Path(__file__).parent.parent / "data" / "patients.csv"
    if not data_path.exists():
        print("\n[1/4] Generating synthetic data...")
        from data.generate_synthetic import main as gen_data
        gen_data()
    else:
        print(f"\n[1/4] Data found ({data_path}). Skipping generation.")

    # Step 2: Feature engineering smoke test
    print("\n[2/4] Building feature matrix...")
    t0 = time.time()
    from pipelines.ingest import build_feature_matrix
    X, y, pids = build_feature_matrix()
    print(f"      Features: {X.shape[1]}  |  Samples: {X.shape[0]}  |  "
          f"Positive rate: {y.mean():.1%}  ({time.time()-t0:.1f}s)")

    # Step 3: Train model
    print("\n[3/4] Training readmission risk model (XGBoost + MLflow)...")
    t0 = time.time()
    from models.risk_model import train
    model, feature_names = train()
    print(f"      Done in {time.time()-t0:.1f}s. Model saved.")

    # Step 4: Build knowledge base
    print("\n[4/4] Initialising knowledge base (keyword mode)...")
    from agent.knowledge_base import ClinicalKnowledgeBase
    kb = ClinicalKnowledgeBase(use_embeddings=False)
    test = kb.query("sepsis treatment")
    print(f"      KB ready. Sample query returned {len(test)} chars.")

    print("\n" + "=" * 60)
    print("  Pipeline complete! Ready to serve.")
    print("  Run:  uvicorn api.main:app --reload --port 8000")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
