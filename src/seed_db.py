"""
CAUSE2CURE (DiaCDSS) — Idempotent Database Seed Script
Populates the 4,200 original patients, sets the frozen holdout split (seed=42),
and registers the initial 'v1' champion model version.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from database import (
    AppSetting, AuditLog, Base, ModelVersion, Outcome, Patient,
    SessionLocal, engine, get_setting, init_db, set_setting
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "diabetes_drug_effectiveness.csv"
MODELS_DIR = BASE_DIR / "models"
V1_DIR = MODELS_DIR / "v1"

BASELINE_FEATURES = [
    "age", "gender", "bmi",
    "hba1c_v1", "glucose_v1", "bp_v1",
    "metformin_v1", "sulfonylurea_v1", "dpp4_v1", "sglt2_v1", "insulin_v1",
    "adherence", "diet", "exercise"
]


def seed_database():
    print("=" * 60)
    print("DiaCDSS — Seeding Continuous Learning Database…")
    init_db()
    db = SessionLocal()

    try:
        # 1. Initialize Default App Settings
        defaults = {
            "retrain_threshold": 50,
            "min_total_samples": 4250,
            "roc_auc_drop_tolerance": 0.015,
            "precision_drop_tolerance": 0.05,
            "recall_drop_tolerance": 0.05,
            "auto_retrain_enabled": True,
            "champion_version": "v1",
            "labeled_count_at_last_retrain": 4200,
        }
        for key, val in defaults.items():
            if get_setting(db, key) is None:
                set_setting(db, key, val)
                print(f"  Initialized setting: {key} = {val}")

        # 2. Check if Patients are already seeded
        existing_count = db.query(Patient).filter(Patient.source == "original_dataset").count()
        if existing_count >= 4200:
            print(f"  Dataset already seeded: {existing_count} original records present.")
        else:
            print(f"  Reading original dataset from {DATA_PATH}…")
            df = pd.read_csv(DATA_PATH)
            total_rows = len(df)
            print(f"  Read {total_rows} rows.")

            # Carve the FROZEN HOLDOUT (840 rows, 20% stratified by treatment_effectiveness, seed=42)
            indices = np.arange(total_rows)
            train_idx, test_idx = train_test_split(
                indices, test_size=0.2, random_state=42, stratify=df["treatment_effectiveness"]
            )
            holdout_set = set(test_idx)
            print(f"  Carved frozen holdout: {len(holdout_set)} test rows (seed=42, 20% stratified).")

            # Batch insert patients and their outcomes
            patients_to_add = []
            outcomes_to_add = []
            holdout_patient_ids = []

            for idx, row in df.iterrows():
                p_id = str(uuid.uuid4())
                is_holdout = idx in holdout_set
                if is_holdout:
                    holdout_patient_ids.append(p_id)

                patient = Patient(
                    id=p_id,
                    age=float(row["age"]),
                    gender=int(row["gender"]),
                    bmi=float(row["bmi"]),
                    hba1c_v1=float(row["hba1c_v1"]),
                    glucose_v1=float(row["glucose_v1"]),
                    bp_v1=float(row["bp_v1"]),
                    metformin_v1=int(row["metformin_v1"]),
                    sulfonylurea_v1=int(row["sulfonylurea_v1"]),
                    dpp4_v1=int(row["dpp4_v1"]),
                    sglt2_v1=int(row["sglt2_v1"]),
                    insulin_v1=int(row["insulin_v1"]),
                    adherence=int(row["adherence"]),
                    diet=int(row["diet"]),
                    exercise=int(row["exercise"]),
                    entered_by="Clinical Study Archive",
                    source="original_dataset",
                    is_holdout=is_holdout,
                )
                patients_to_add.append(patient)

                # Each original patient has a recorded outcome
                followup_a1c = float(row["hba1c_v3"]) if "hba1c_v3" in row and pd.notnull(row["hba1c_v3"]) else None
                outcome = Outcome(
                    id=str(uuid.uuid4()),
                    patient_id=p_id,
                    followup_hba1c=followup_a1c,
                    outcome_label=int(row["treatment_effectiveness"]),
                    recorded_by="Clinical Study Protocol",
                    notes="Baseline to Visit 3 study trial outcome",
                )
                outcomes_to_add.append(outcome)

            db.bulk_save_objects(patients_to_add)
            db.bulk_save_objects(outcomes_to_add)
            db.commit()

            # Persist holdout patient IDs in settings
            set_setting(db, "frozen_holdout_patient_ids", holdout_patient_ids)
            print(f"  Successfully inserted 4,200 patients and outcomes. Frozen holdout saved ({len(holdout_patient_ids)} IDs).")

        # 3. Create initial v1 Model Artifact Bundle and DB record
        V1_DIR.mkdir(parents=True, exist_ok=True)
        # Copy current root model artifacts into models/v1/
        artifacts_to_copy = [
            "best_model.pkl", "RandomForest.pkl", "GradientBoosting.pkl",
            "kmeans.pkl", "cluster_scaler.pkl", "scaler.pkl", "metadata.json"
        ]
        for art in artifacts_to_copy:
            src = MODELS_DIR / art
            dst = V1_DIR / art
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
        print("  Models/v1 directory bundle established.")

        # Register v1 in model_versions if not present
        v1_record = db.query(ModelVersion).filter(ModelVersion.version_tag == "v1").first()
        if not v1_record:
            meta_path = MODELS_DIR / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            best_model_name = meta.get("best_model", "RandomForest")
            metrics = meta.get("results", {}).get(best_model_name, {
                "accuracy": 0.6988, "precision": 0.5286, "recall": 0.5502,
                "f1": 0.5392, "roc_auc": 0.7341, "confusion_matrix": [[439, 132], [121, 148]]
            })

            v1_record = ModelVersion(
                version_tag="v1",
                artifact_path=str(V1_DIR),
                status="champion",
                metrics=json.dumps(metrics),
                feature_importance=json.dumps(meta.get("feature_importance", {})),
                cluster_profiles=json.dumps(meta.get("cluster_summary", {})),
                promoted_at=datetime.now(timezone.utc),
            )
            db.add(v1_record)

            db.add(AuditLog(
                event_type="MODEL_CHAMPION_INITIALIZED",
                description="Model version v1 initialized as primary champion model from original baseline training.",
                actor="seed_script"
            ))
            db.commit()
            print("  Registered model version v1 as active CHAMPION.")
        else:
            print("  Model version v1 already registered.")

        print("DiaCDSS Database Seeding Complete!")
        print("=" * 60)

    except Exception as e:
        db.rollback()
        print(f"Error during seeding: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    seed_database()
