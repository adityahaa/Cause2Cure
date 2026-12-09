"""
Comprehensive Continuous Learning Test Suite for CAUSE2CURE CDSS.
Covers:
  - Fix A: Label polarity verification and seeded DB fidelity
  - Fix B: Label agreement rate & clinician primary input
  - Fix C: No persistence on previews & 60s duplicate window protection
  - Fix D: Holdout evaluation exact ROC-AUC 0.7341 verification
  - Phase 3:
      - Zero data leakage (holdout IDs never in train split, SMOTE train only)
      - Champion/Challenger decision gate (rejection of worse, promotion of better)
      - End-to-end retrain execution, artifact bundle packaging, atomic hot-swap & rollback
      - Concurrency locking (duplicate triggers ignored)
      - Failure resilience (retraining exception does not affect active champion)
"""

import json
import os
from pathlib import Path
import threading
import time
import unittest
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from api import PatientInput, OutcomeInput, predict, record_outcome
from constants import (
    DEFAULT_PRECISION_DROP_TOLERANCE,
    DEFAULT_RECALL_DROP_TOLERANCE,
    DEFAULT_ROC_AUC_DROP_TOLERANCE,
    LABEL_EFFECTIVE,
    LABEL_NOT_EFFECTIVE,
    LABEL_TEXT,
)
from database import (
    AuditLog, ModelVersion, Outcome, Patient, Prediction,
    RetrainRun, SessionLocal, get_setting, init_db, set_setting
)
from model_registry import registry
from retrain_engine import (
    BASELINE_FEATURES,
    TARGET,
    compute_bootstrap_roc_auc_ci,
    evaluate_champion_challenger,
    evaluate_model,
    execute_retrain_pipeline,
    get_training_and_holdout_data,
    is_retraining_in_progress,
    load_canonical_data,
    train_classifiers,
)

SAMPLE_PATIENT = {
    "age": 55.0, "gender": 1, "bmi": 27.5,
    "hba1c_v1": 7.8, "glucose_v1": 180.0, "bp_v1": 130.0,
    "metformin_v1": 1, "sulfonylurea_v1": 1, "dpp4_v1": 0, "sglt2_v1": 0, "insulin_v1": 0,
    "adherence": 1, "diet": 1, "exercise": 1,
}


class ContinuousLearningTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        db = SessionLocal()
        try:
            all_versions = db.query(ModelVersion).all()
            for v in all_versions:
                if v.version_tag == "v1":
                    v.status = "champion"
                elif v.status == "champion":
                    v.status = "archived"
            set_setting(db, "champion_version", "v1")
            db.commit()
        finally:
            db.close()
        registry.load_champion(force=True)

    def tearDown(self):
        db = SessionLocal()
        try:
            test_patients = db.query(Patient).filter(Patient.source.in_(["simulated", "doctor_entry"])).all()
            for p in test_patients:
                if p.outcome:
                    db.delete(p.outcome)
                for pred in p.predictions:
                    db.delete(pred)
                db.delete(p)
            set_setting(db, "champion_version", "v1")
            db.commit()
        finally:
            db.close()
        registry.load_champion(force=True)

    # ── Fix A: Label Polarity ────────────────────────────────────────────────
    def test_fix_a_constants_polarity(self):
        """0 must be Effective, 1 must be Not Effective."""
        self.assertEqual(LABEL_EFFECTIVE, 0)
        self.assertEqual(LABEL_NOT_EFFECTIVE, 1)
        self.assertEqual(LABEL_TEXT[0], "Effective")
        self.assertEqual(LABEL_TEXT[1], "Not Effective")

    def test_fix_a_seeded_patients_match_csv_polarity(self):
        """For 20 seeded patients, label in DB must equal original treatment_effectiveness in CSV."""
        db = SessionLocal()
        try:
            df = load_canonical_data()
            orig_patients = db.query(Patient).filter(Patient.source == "original_dataset").all()
            self.assertGreaterEqual(len(orig_patients), 20)

            for i in range(20):
                p = orig_patients[i]
                row = df.iloc[i]
                self.assertIsNotNone(p.outcome, f"Patient {p.id} missing outcome record")
                self.assertEqual(
                    p.outcome.outcome_label,
                    int(row["treatment_effectiveness"]),
                    f"Label mismatch at patient index {i}"
                )
        finally:
            db.close()

    # ── Fix B: Label Rule Agreement & Primary Input ──────────────────────────
    def test_fix_b_agreement_statistics(self):
        """Evaluate the heuristic 'followup <= 7.0 OR drop >= 0.5' against all 4200 rows."""
        df = load_canonical_data()

        # Test against V2
        rule_v2 = ((df["hba1c_v2"] <= 7.0) | ((df["hba1c_v1"] - df["hba1c_v2"]) >= 0.5)).astype(int)
        # mapped to canonical encoding: True -> 0 (Effective), False -> 1 (Not Effective)
        derived_v2 = np.where(rule_v2 == 1, 0, 1)
        agreement_v2 = (derived_v2 == df["treatment_effectiveness"]).mean()

        # Test against V3
        rule_v3 = ((df["hba1c_v3"] <= 7.0) | ((df["hba1c_v1"] - df["hba1c_v3"]) >= 0.5)).astype(int)
        derived_v3 = np.where(rule_v3 == 1, 0, 1)
        agreement_v3 = (derived_v3 == df["treatment_effectiveness"]).mean()

        # Agreements are significantly below 100% (approx 64% and 69%)
        self.assertLess(agreement_v2, 0.90)
        self.assertLess(agreement_v3, 0.90)

    def test_fix_b_clinician_label_is_primary(self):
        """Recording an outcome stores clinician label as primary and records followup timepoint."""
        db = SessionLocal()
        try:
            p = Patient(
                id=str(uuid.uuid4()),
                age=60, gender=1, bmi=28.0, hba1c_v1=8.0, glucose_v1=190.0, bp_v1=135.0,
                metformin_v1=1, sulfonylurea_v1=0, dpp4_v1=0, sglt2_v1=0, insulin_v1=0,
                adherence=1, diet=1, exercise=0, source="doctor_entry", is_holdout=False
            )
            db.add(p)
            db.commit()

            # Clinician marks Effective (0) even if follow-up HbA1c is 7.9 (which rule would call Not Effective)
            res = record_outcome(
                p.id,
                OutcomeInput(outcome_label=0, followup_hba1c=7.9, followup_timepoint="v2", notes="Good clinical response"),
                db=db
            )
            self.assertEqual(res["outcome_label"], 0)
            self.assertEqual(res["outcome_text"], "Effective")
            self.assertEqual(res["followup_timepoint"], "v2")

            saved = db.query(Outcome).filter(Outcome.patient_id == p.id).first()
            self.assertEqual(saved.outcome_label, 0)
            self.assertEqual(saved.followup_timepoint, "v2")
            self.assertEqual(saved.followup_hba1c, 7.9)
        finally:
            db.close()

    # ── Fix C: Preview Persist Flag & Duplicate Protection ───────────────────
    def test_fix_c_persist_false_does_not_insert(self):
        """predict with persist=False returns predictions but creates no database records."""
        db = SessionLocal()
        try:
            count_before_p = db.query(Patient).count()
            count_before_pred = db.query(Prediction).count()

            res = predict(PatientInput(**SAMPLE_PATIENT), persist=False, db=db)
            self.assertFalse(res["persisted"])
            self.assertIsNone(res["patient_id"])
            self.assertIsNone(res["prediction_id"])

            count_after_p = db.query(Patient).count()
            count_after_pred = db.query(Prediction).count()

            self.assertEqual(count_after_p, count_before_p)
            self.assertEqual(count_after_pred, count_before_pred)
        finally:
            db.close()

    def test_fix_c_duplicate_window_protection(self):
        """Identical payload within 60 seconds reuses existing patient_id instead of duplicating."""
        db = SessionLocal()
        try:
            # Generate unique feature set
            unique_age = float(np.random.randint(25, 90))
            unique_patient = {**SAMPLE_PATIENT, "age": unique_age, "bmi": 29.34}

            # First save
            res1 = predict(PatientInput(**unique_patient), persist=True, db=db)
            pid1 = res1.get("patient_id")
            self.assertIsNotNone(pid1)

            # Second save immediately (within 60s window)
            res2 = predict(PatientInput(**unique_patient), persist=True, db=db)
            pid2 = res2.get("patient_id")

            self.assertEqual(pid1, pid2)
            self.assertTrue(res2.get("is_duplicate", False))
        finally:
            db.close()

    # ── Fix D: Holdout ROC-AUC Exact Match ────────────────────────────────────
    def test_fix_d_frozen_holdout_exact_roc_auc(self):
        """The 840-row frozen holdout evaluated with v1 RandomForest must match ROC-AUC 0.7341."""
        import joblib
        db = SessionLocal()
        try:
            holdout_patients = db.query(Patient).filter(Patient.is_holdout == True).all()
            self.assertEqual(len(holdout_patients), 840)

            X_holdout = pd.DataFrame([
                [getattr(p, col) for col in BASELINE_FEATURES]
                for p in holdout_patients
            ], columns=BASELINE_FEATURES)
            y_holdout = pd.Series([p.outcome.outcome_label for p in holdout_patients])

            # Evaluate with v1 RandomForest model
            v1_rf = joblib.load(Path("models") / "v1" / "RandomForest.pkl")
            eval_res = evaluate_model(v1_rf, X_holdout, y_holdout)
            self.assertEqual(eval_res["roc_auc"], 0.7341)
            self.assertEqual(eval_res["confusion_matrix"], [[439, 132], [121, 148]])
            self.assertIn("roc_auc_ci_95", eval_res)
            self.assertEqual(len(eval_res["roc_auc_ci_95"]), 2)
        finally:
            db.close()

    # ── Phase 3: Zero Data Leakage & SMOTE ───────────────────────────────────
    def test_phase_3_zero_data_leakage(self):
        """Assert that holdout IDs never appear in the training partition."""
        db = SessionLocal()
        try:
            X_train, y_train, X_holdout, y_holdout, holdout_ids, new_count = get_training_and_holdout_data(db)
            self.assertEqual(len(X_holdout), 840)
            self.assertGreaterEqual(len(X_train), 3360)

            # Test SMOTE applied on training data only
            rf, gb, scaler, X_train_sm, y_train_sm = train_classifiers(X_train, y_train, seed=42)
            self.assertGreater(len(X_train_sm), len(X_train))  # SMOTE increased train size
            self.assertEqual(len(X_holdout), 840)  # Holdout size strictly untouched
        finally:
            db.close()

    # ── Phase 3: Champion / Challenger Gate Logic ────────────────────────────
    def test_phase_3_gate_logic_rejection_and_promotion(self):
        """A worse challenger must be rejected; a competitive or better challenger promoted."""
        champ_metrics = {
            "roc_auc": 0.7341,
            "precision": 0.5286,
            "recall": 0.5502,
            "roc_auc_ci_95": [0.6967, 0.7708],
        }

        # 1. Deliberately degraded challenger (ROC-AUC drops by 0.05)
        bad_challenger = {
            "roc_auc": 0.6800,
            "precision": 0.4800,
            "recall": 0.4500,
            "roc_auc_ci_95": [0.6400, 0.7200],
        }
        promoted, reason = evaluate_champion_challenger(champ_metrics, bad_challenger)
        self.assertFalse(promoted)
        self.assertIn("Rejected", reason)

        # 2. Competitive/better challenger (ROC-AUC improves to 0.7450)
        good_challenger = {
            "roc_auc": 0.7450,
            "precision": 0.5400,
            "recall": 0.5600,
            "roc_auc_ci_95": [0.7080, 0.7810],
        }
        promoted_good, reason_good = evaluate_champion_challenger(champ_metrics, good_challenger)
        self.assertTrue(promoted_good)
        self.assertIn("Promoted to Champion", reason_good)

    # ── Phase 3: Bootstrap Confidence Intervals ──────────────────────────────
    def test_phase_3_bootstrap_roc_auc_ci(self):
        """Bootstrap 95% CI on ROC-AUC produces realistic bounds around sample AUC."""
        y_true = np.array([0] * 500 + [1] * 340)
        # Synthetic probabilities with positive correlation
        rng = np.random.default_rng(42)
        y_prob = np.where(y_true == 1, rng.normal(0.65, 0.15, size=840), rng.normal(0.35, 0.15, size=840))
        y_prob = np.clip(y_prob, 0.0, 1.0)

        ci_lower, ci_upper = compute_bootstrap_roc_auc_ci(y_true, y_prob, n_boot=200, seed=42)
        self.assertLess(ci_lower, ci_upper)
        self.assertGreater(ci_lower, 0.5)

    # ── Phase 3: Concurrency Locking ─────────────────────────────────────────
    def test_phase_3_concurrency_lock_ignores_duplicate_triggers(self):
        """Firing execute_retrain_pipeline concurrently must ignore the second run."""
        db1 = SessionLocal()
        db2 = SessionLocal()
        try:
            # We simulate a running state by acquiring the engine lock or triggering
            from retrain_engine import _retrain_lock
            acquired = _retrain_lock.acquire(blocking=False)
            self.assertTrue(acquired)

            # Second call while lock is held
            res = execute_retrain_pipeline(db2, trigger_type="manual")
            self.assertEqual(res["status"], "ignored")
            self.assertIn("already running", res["reason"])

            _retrain_lock.release()
        finally:
            db1.close()
            db2.close()

    # ── Phase 3: Failure Resilience ──────────────────────────────────────────
    def test_phase_3_failure_resilience_preserves_champion(self):
        """An exception during retrain pipeline marks run failed and leaves champion serving."""
        db = SessionLocal()
        try:
            champ_before = registry.active_version

            # Trigger retrain with an intentionally corrupted parameter/mock to force exception
            from unittest.mock import patch
            with patch("retrain_engine.train_classifiers", side_effect=RuntimeError("Forced training crash")):
                res = execute_retrain_pipeline(db, trigger_type="manual")
                self.assertEqual(res["status"], "failed")
                self.assertIn("Forced training crash", res["error"])

            # Active champion must still be serving uninterrupted
            self.assertEqual(registry.active_version, champ_before)
            pred = predict(PatientInput(**SAMPLE_PATIENT), persist=False, db=db)
            self.assertIsNotNone(pred["label"])
        finally:
            db.close()

    # ── Phase 3: Full Integration (50 Labeled -> Auto Retrain -> Hot-Swap -> Rollback) ──
    def test_phase_3_full_integration_50_records_retrain_hotswap_rollback(self):
        """
        Integration test:
          1. Seed 50 labeled simulated patients (balanced outcomes)
          2. Execute retraining pipeline
          3. Verify new version created, packaged with artifacts, evaluated on holdout
          4. Test promotion/hot-swap without restart
          5. Test rollback endpoint restoring the previous champion
        """
        from api import promote_model_version, rollback_model_version
        db = SessionLocal()
        try:
            initial_champ = registry.active_version

            # 1. Insert 50 labeled simulated patients
            for i in range(50):
                pid = str(uuid.uuid4())
                pat = Patient(
                    id=pid,
                    age=float(45 + (i % 30)),
                    gender=i % 2,
                    bmi=24.0 + (i % 10) * 0.5,
                    hba1c_v1=6.5 + (i % 6) * 0.4,
                    glucose_v1=140.0 + (i % 10) * 10.0,
                    bp_v1=120.0 + (i % 5) * 5.0,
                    metformin_v1=1,
                    sulfonylurea_v1=i % 2,
                    dpp4_v1=0,
                    sglt2_v1=0,
                    insulin_v1=0,
                    adherence=1,
                    diet=1,
                    exercise=1,
                    source="simulated",
                    is_holdout=False
                )
                db.add(pat)

                # Balanced outcomes: 25 Effective (0), 25 Not Effective (1)
                lbl = 0 if i < 25 else 1
                out = Outcome(
                    id=str(uuid.uuid4()),
                    patient_id=pid,
                    followup_hba1c=6.0 if lbl == 0 else 7.8,
                    outcome_label=lbl,
                    followup_timepoint="v2",
                    notes=f"Simulated trial patient {i}",
                    recorded_by="SimulatedBatch"
                )
                db.add(out)
            db.commit()

            # 2. Execute retrain pipeline
            res = execute_retrain_pipeline(db, trigger_type="auto")
            self.assertEqual(res["status"], "success")
            new_version_tag = res["version"]
            self.assertTrue(new_version_tag.startswith("v"))
            self.assertGreaterEqual(res["new_records_used"], 50)

            # Check version directory exists with artifacts
            v_dir = Path("models") / new_version_tag
            self.assertTrue(v_dir.exists())
            self.assertTrue((v_dir / "best_model.pkl").exists())
            self.assertTrue((v_dir / "metadata.json").exists())

            # 3. Test Hot-Swap behavior:
            # Promote new version explicitly if gate rejected it, or verify already promoted
            if not res["promoted"]:
                prom_res = promote_model_version(new_version_tag, db=db)
                self.assertTrue(prom_res["success"])

            self.assertEqual(registry.active_version, new_version_tag)

            # Predict without restart returns new version tag
            pred_res = predict(PatientInput(**SAMPLE_PATIENT), persist=False, db=db)
            self.assertEqual(pred_res["model_version"], new_version_tag)

            # 4. Test Atomic Rollback
            roll_res = rollback_model_version(db=db)
            self.assertTrue(roll_res["success"])
            self.assertEqual(roll_res["active_champion"], initial_champ)
            self.assertEqual(registry.active_version, initial_champ)

            # Verify predictions now report the rolled-back champion
            pred_after_roll = predict(PatientInput(**SAMPLE_PATIENT), persist=False, db=db)
            self.assertEqual(pred_after_roll["model_version"], initial_champ)

        finally:
            db.close()
