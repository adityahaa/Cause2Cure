"""
CDSS Backend API — FastAPI
Includes Continuous Learning Pipeline: Persistence, Outcome Capture, Model Management.
"""

import base64
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import threading
import uuid

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from causal import DRUGS, causal_adjustment_features
from constants import (
    DUPLICATE_WINDOW_SECONDS,
    LABEL_EFFECTIVE,
    LABEL_NOT_EFFECTIVE,
    LABEL_TEXT,
)
from database import (
    AppSetting, AuditLog, ModelVersion, Outcome, Patient, Prediction,
    RetrainRun, SessionLocal, get_db, get_setting, init_db, set_setting
)
from explainability import explain_patient
from model_registry import registry
from retrain_engine import (
    is_retraining_in_progress,
    trigger_retrain_in_background,
)

try:
    from recommendations import (
        generate_recommendations,
        GeminiServiceError,
        GeminiConfigError,
    )
    RECOMMENDATIONS_IMPORT_ERROR = None
except Exception as exc:
    generate_recommendations = None
    GeminiServiceError = RuntimeError
    GeminiConfigError = RuntimeError
    RECOMMENDATIONS_IMPORT_ERROR = str(exc)

# Ensure DB initialized
init_db()

BASE = os.path.dirname(__file__)
MODELS = os.path.join(BASE, "models")
CAUSAL_DIR = os.path.join(MODELS, "causal")
CAUSAL_META = None
if os.path.exists(os.path.join(CAUSAL_DIR, "causal_metadata.json")):
    with open(os.path.join(CAUSAL_DIR, "causal_metadata.json"), encoding="utf-8") as f:
        CAUSAL_META = json.load(f)

SHAP_META = None
if os.path.exists(os.path.join(MODELS, "shap_metadata.json")):
    with open(os.path.join(MODELS, "shap_metadata.json"), encoding="utf-8") as f:
        SHAP_META = json.load(f)

FEATURES = registry.features
CLUSTER_FEATURES = registry.cluster_features
best_model = registry.best_model

app = FastAPI(title="CDSS API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -- Schemas ----------------------------------------------------------------
class PatientInput(BaseModel):
    age: float = Field(ge=0, le=120)
    gender: int = Field(ge=0, le=1)
    bmi: float = Field(gt=0, le=100)
    hba1c_v1: float = Field(gt=0, le=30)
    glucose_v1: float = Field(gt=0, le=1000)
    bp_v1: float = Field(gt=0, le=400)
    metformin_v1: int = Field(ge=0, le=3, description="Baseline regimen-state code; not dose intensity")
    sulfonylurea_v1: int = Field(ge=0, le=3, description="Baseline regimen-state code; not dose intensity")
    dpp4_v1: int = Field(ge=0, le=3, description="Baseline regimen-state code; not dose intensity")
    sglt2_v1: int = Field(ge=0, le=3, description="Baseline regimen-state code; not dose intensity")
    insulin_v1: int = Field(ge=0, le=3, description="Baseline regimen-state code; not dose intensity")
    adherence: int = Field(ge=0, le=1)
    diet: int = Field(ge=0, le=1)
    exercise: int = Field(ge=0, le=1)


class OutcomeInput(BaseModel):
    outcome_label: int = Field(ge=0, le=1, description="Primary clinician decision: 0=Effective, 1=Not Effective")
    followup_hba1c: float | None = Field(default=None, ge=3.0, le=25.0, description="Supporting follow-up HbA1c measurement")
    followup_timepoint: str | None = Field(default="v2", description="Visit time-point: 'v2' (3-month follow-up) or 'v3' (6-month endpoint)")
    notes: str | None = None
    recorded_by: str | None = "Clinician"


class RetrainSettingsInput(BaseModel):
    retrain_threshold: int = Field(ge=5, le=1000)
    auto_retrain_enabled: bool = True
    roc_auc_drop_tolerance: float = Field(default=0.015, ge=0.0, le=0.2)
    precision_drop_tolerance: float = Field(default=0.05, ge=0.0, le=0.2)
    recall_drop_tolerance: float = Field(default=0.05, ge=0.0, le=0.2)


# ── Helpers ────────────────────────────────────────────────────────────────
def to_array(p: PatientInput):
    return pd.DataFrame([[
        p.age, p.gender, p.bmi,
        p.hba1c_v1, p.glucose_v1, p.bp_v1,
        p.metformin_v1, p.sulfonylurea_v1, p.dpp4_v1, p.sglt2_v1, p.insulin_v1,
        p.adherence, p.diet, p.exercise
    ]], columns=FEATURES)


def get_cluster(p: PatientInput):
    cf = pd.DataFrame([[p.age, p.bmi, p.hba1c_v1, p.glucose_v1, p.bp_v1, p.adherence]], columns=CLUSTER_FEATURES)
    return registry.get_cluster(cf)


def predict_one(arr):
    return registry.predict(arr)


class TreatmentRequest(BaseModel):
    treatment: str


class CausalPatientRequest(PatientInput):
    treatment: str


class CausalCounterfactualRequest(CausalPatientRequest):
    alternative_state: int = Field(ge=0, le=1)


_CAUSAL_ARTIFACT_CACHE: dict[str, dict] = {}
_CAUSAL_CACHE_LOCK = threading.Lock()


def causal_artifact(treatment: str):
    if treatment not in DRUGS:
        raise HTTPException(422, f"Unknown treatment '{treatment}'. Choose one of: {', '.join(DRUGS)}")
    if CAUSAL_META is None:
        raise HTTPException(503, "Causal artifacts are unavailable. Run train_causal.py.")
    with _CAUSAL_CACHE_LOCK:
        cached = _CAUSAL_ARTIFACT_CACHE.get(treatment)
        if cached is not None:
            return cached
        path = os.path.join(CAUSAL_DIR, f"{treatment}_causal.pkl")
        if not os.path.exists(path):
            raise HTTPException(503, f"Causal artifact for {treatment} is unavailable.")
        artifact = joblib.load(path)
        _CAUSAL_ARTIFACT_CACHE[treatment] = artifact
        return artifact


def causal_patient_values(p: PatientInput, artifact: dict) -> pd.DataFrame:
    values = {
        "age": p.age, "gender": p.gender, "bmi": p.bmi, "hba1c_v1": p.hba1c_v1,
        "glucose_v1": p.glucose_v1, "bp_v1": p.bp_v1, "adherence": p.adherence,
        "diet": p.diet, "exercise": p.exercise
    }
    for drug in DRUGS:
        if f"{drug}_present" in artifact["features"]:
            values[f"{drug}_present"] = int(getattr(p, f"{drug}_v1") > 0)
    return pd.DataFrame([[values[name] for name in artifact["features"]]], columns=artifact["features"])


def causal_patient_result(p: PatientInput, treatment: str) -> dict:
    artifact = causal_artifact(treatment)
    x = causal_patient_values(p, artifact)
    propensity = float(artifact["propensity_model"].predict_proba(x)[0, 1])
    lower, upper = artifact["overlap"]["overlap_region"]
    positivity = bool(PROPENSITY_OK(propensity, lower, upper))
    cate = float(artifact["cate_model"].effect(x)[0])
    cluster_id, _ = get_cluster(p)
    return {
        "artifact": artifact, "patient_cate": cate, "propensity": propensity,
        "positivity_flag": positivity, "cluster": cluster_id
    }


def PROPENSITY_OK(propensity: float, lower: float, upper: float) -> bool:
    return lower <= propensity <= upper and 0.05 <= propensity <= 0.95


# ── Core Endpoints ─────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "CDSS API running",
        "version": "2.0",
        "champion_model_version": registry.active_version
    }


@app.post("/predict")
def predict(p: PatientInput, persist: bool = Query(True), db: Session = Depends(get_db)):
    # Normalize persist if passed directly as Query instance in unit tests
    persist_val = getattr(persist, "default", True) if not isinstance(persist, bool) else persist

    arr = to_array(p)
    pred = registry.predict(arr)
    cluster_id, cluster_info = get_cluster(p)

    response_data = {
        "label": pred["label"],
        "effective": pred["effective"],
        "confidence": pred["confidence"],
        "prob_effective": pred["prob_effective"],
        "prob_not_effective": pred["prob_not_effective"],
        "cluster": cluster_id,
        "cluster_info": cluster_info,
        "model_used": pred["model_used"],
        "model_version": pred["model_version"],
        "patient_id": None,
        "prediction_id": None,
        "persisted": persist_val,
    }

    if not persist_val:
        return response_data

    # Handle db if called directly without FastAPI dependency injection
    db_session = db if isinstance(db, Session) else SessionLocal()
    should_close_db = not isinstance(db, Session)

    # Persist patient + prediction in one database transaction
    try:
        # Duplicate protection: if identical feature payload saved within last 60s, return existing ID
        cutoff_time = datetime.now(timezone.utc) - timedelta(seconds=DUPLICATE_WINDOW_SECONDS)
        existing_dup = db_session.query(Patient).filter(
            Patient.created_at >= cutoff_time,
            Patient.age == p.age,
            Patient.gender == p.gender,
            Patient.bmi == p.bmi,
            Patient.hba1c_v1 == p.hba1c_v1,
            Patient.glucose_v1 == p.glucose_v1,
            Patient.bp_v1 == p.bp_v1,
            Patient.metformin_v1 == p.metformin_v1,
            Patient.sulfonylurea_v1 == p.sulfonylurea_v1,
            Patient.dpp4_v1 == p.dpp4_v1,
            Patient.sglt2_v1 == p.sglt2_v1,
            Patient.insulin_v1 == p.insulin_v1,
            Patient.adherence == p.adherence,
            Patient.diet == p.diet,
            Patient.exercise == p.exercise,
        ).order_by(Patient.created_at.desc()).first()

        if existing_dup:
            existing_pred = db_session.query(Prediction).filter(
                Prediction.patient_id == existing_dup.id
            ).order_by(Prediction.created_at.desc()).first()
            response_data["patient_id"] = existing_dup.id
            response_data["prediction_id"] = existing_pred.id if existing_pred else None
            response_data["is_duplicate"] = True
            return response_data

        new_patient = Patient(
            id=str(uuid.uuid4()),
            age=p.age, gender=p.gender, bmi=p.bmi,
            hba1c_v1=p.hba1c_v1, glucose_v1=p.glucose_v1, bp_v1=p.bp_v1,
            metformin_v1=p.metformin_v1, sulfonylurea_v1=p.sulfonylurea_v1,
            dpp4_v1=p.dpp4_v1, sglt2_v1=p.sglt2_v1, insulin_v1=p.insulin_v1,
            adherence=p.adherence, diet=p.diet, exercise=p.exercise,
            entered_by="Doctor / Clinical Session",
            source="doctor_entry",
            is_holdout=False,
        )
        db_session.add(new_patient)

        # Snapshot top SHAP explanations
        shap_top_json = None
        try:
            shap_res = explain_patient(registry.best_model, FEATURES, p.model_dump(), explainer=registry.shap_explainer)
            shap_top_json = json.dumps(shap_res.get("feature_contributions", [])[:3])
        except Exception:
            pass

        new_pred = Prediction(
            id=str(uuid.uuid4()),
            patient_id=new_patient.id,
            model_version_id=pred["model_version"],
            label=pred["label"],
            prob_effective=pred["prob_effective"],
            prob_not_effective=pred["prob_not_effective"],
            confidence=pred["confidence"],
            cluster_id=cluster_id,
            shap_top=shap_top_json,
        )
        db_session.add(new_pred)
        db_session.commit()

        response_data["patient_id"] = new_patient.id
        response_data["prediction_id"] = new_pred.id
    except Exception as e:
        db_session.rollback()
        response_data["persistence_warning"] = f"Prediction served successfully, but DB persistence encountered: {str(e)}"
    finally:
        if should_close_db:
            db_session.close()

    return response_data


# -- Outcome Capture & Tracking ---------------------------------------------
@app.post("/patients/{patient_id}/outcome")
def record_outcome(patient_id: str, data: OutcomeInput, db: Session = Depends(get_db)):
    db_session = db if isinstance(db, Session) else SessionLocal()
    should_close_db = not isinstance(db, Session)

    try:
        patient = db_session.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(404, f"Patient with ID {patient_id} not found.")

        # Primary clinician-selected outcome
        final_label = data.outcome_label
        timepoint = data.followup_timepoint or "v2"

        existing_outcome = db_session.query(Outcome).filter(Outcome.patient_id == patient_id).first()
        if existing_outcome:
            existing_outcome.followup_hba1c = data.followup_hba1c
            existing_outcome.outcome_label = final_label
            existing_outcome.followup_timepoint = timepoint
            existing_outcome.notes = data.notes
            existing_outcome.recorded_by = data.recorded_by or "Clinician"
            existing_outcome.recorded_at = datetime.now(timezone.utc)
        else:
            new_outcome = Outcome(
                id=str(uuid.uuid4()),
                patient_id=patient_id,
                followup_hba1c=data.followup_hba1c,
                outcome_label=final_label,
                followup_timepoint=timepoint,
                notes=data.notes,
                recorded_by=data.recorded_by or "Clinician",
                recorded_at=datetime.now(timezone.utc),
            )
            db_session.add(new_outcome)

        db_session.add(AuditLog(
            event_type="OUTCOME_RECORDED",
            description=f"Outcome recorded for patient {patient_id}: label={final_label} ({LABEL_TEXT.get(final_label, 'Unknown')}), timepoint={timepoint}, follow-up HbA1c={data.followup_hba1c}",
            actor=data.recorded_by or "Clinician"
        ))
        db_session.commit()

        # Check for continuous learning threshold
        last_retrain_count = get_setting(db_session, "labeled_count_at_last_retrain", default=4200)
        total_labeled = db_session.query(Outcome).count()
        new_labeled_since = total_labeled - last_retrain_count
        retrain_threshold = get_setting(db_session, "retrain_threshold", default=50)
        auto_enabled = get_setting(db_session, "auto_retrain_enabled", default=True)

        triggered = False
        if new_labeled_since >= retrain_threshold and auto_enabled:
            if not is_retraining_in_progress():
                trigger_retrain_in_background(trigger_type="auto")
                triggered = True

        return {
            "success": True,
            "patient_id": patient_id,
            "outcome_label": final_label,
            "outcome_text": LABEL_TEXT.get(final_label, "Unknown"),
            "followup_hba1c": data.followup_hba1c,
            "followup_timepoint": timepoint,
            "total_labeled": total_labeled,
            "new_labeled_since_retrain": new_labeled_since,
            "retrain_threshold": retrain_threshold,
            "retrain_triggered": triggered,
        }
    finally:
        if should_close_db:
            db_session.close()


@app.get("/patients")
def list_patients(
    status: str = Query("pending_outcome", description="pending_outcome | labeled | all"),
    source: str = Query("all", description="all | doctor_entry | simulated | original_dataset"),
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db)
):
    query = db.query(Patient)
    if source != "all":
        query = query.filter(Patient.source == source)

    if status == "pending_outcome":
        query = query.outerjoin(Outcome).filter(Outcome.id == None)
    elif status == "labeled":
        query = query.join(Outcome)

    total_count = query.count()
    patients = query.order_by(Patient.created_at.desc()).offset(offset).limit(limit).all()

    items = []
    for p in patients:
        pred = db.query(Prediction).filter(Prediction.patient_id == p.id).order_by(Prediction.created_at.desc()).first()
        out = p.outcome
        items.append({
            "id": p.id,
            "age": p.age,
            "gender": p.gender,
            "bmi": p.bmi,
            "hba1c_v1": p.hba1c_v1,
            "glucose_v1": p.glucose_v1,
            "bp_v1": p.bp_v1,
            "metformin_v1": p.metformin_v1,
            "adherence": p.adherence,
            "source": p.source,
            "created_at": p.created_at.isoformat(),
            "prediction": {
                "label": pred.label if pred else None,
                "confidence": pred.confidence if pred else None,
                "cluster_id": pred.cluster_id if pred else None,
                "prob_effective": pred.prob_effective if pred else None,
            } if pred else None,
            "outcome": {
                "followup_hba1c": out.followup_hba1c,
                "outcome_label": out.outcome_label,
                "outcome_text": "Effective" if out.outcome_label == 0 else "Not Effective",
                "recorded_at": out.recorded_at.isoformat(),
                "recorded_by": out.recorded_by,
            } if out else None,
        })

    return {
        "total": total_count,
        "limit": limit,
        "offset": offset,
        "patients": items,
    }


@app.get("/stats")
def live_stats(db: Session = Depends(get_db)):
    total_patients = db.query(Patient).count()
    doctor_patients = db.query(Patient).filter(Patient.source.in_(["doctor_entry", "simulated"])).count()
    total_labeled = db.query(Outcome).count()
    pending_outcomes = db.query(Patient).outerjoin(Outcome).filter(Outcome.id == None).count()

    last_retrain_count = get_setting(db, "labeled_count_at_last_retrain", default=4200)
    new_since = max(0, total_labeled - last_retrain_count)
    threshold = get_setting(db, "retrain_threshold", default=50)

    # Current champion model metrics
    champ = db.query(ModelVersion).filter(ModelVersion.version_tag == registry.active_version).first()
    metrics = json.loads(champ.metrics) if champ and champ.metrics else registry.meta.get("results", {}).get(registry.meta.get("best_model", "RandomForest"), {})

    return {
        "total_patients": total_patients,
        "doctor_patients": doctor_patients,
        "total_labeled": total_labeled,
        "pending_outcomes": pending_outcomes,
        "new_labeled_since_retrain": new_since,
        "retrain_threshold": threshold,
        "progress_percent": min(100, round((new_since / threshold) * 100)),
        "champion_version": registry.active_version,
        "metrics": metrics,
        "auto_retrain_enabled": get_setting(db, "auto_retrain_enabled", default=True),
        "cluster_distribution": {k: v.get("size") for k, v in registry.meta.get("cluster_summary", {}).items()}
    }


@app.get("/retrain/status")
def retrain_status(db: Session = Depends(get_db)):
    last_retrain_count = get_setting(db, "labeled_count_at_last_retrain", default=4200)
    total_labeled = db.query(Outcome).count()
    new_since = max(0, total_labeled - last_retrain_count)
    threshold = get_setting(db, "retrain_threshold", default=50)

    last_run = db.query(RetrainRun).order_by(RetrainRun.created_at.desc()).first()
    last_run_dict = None
    if last_run:
        last_run_dict = {
            "id": last_run.id,
            "trigger_type": last_run.trigger_type,
            "status": last_run.status,
            "labeled_count_at_trigger": last_run.labeled_count_at_trigger,
            "created_at": last_run.created_at.isoformat(),
            "completed_at": last_run.completed_at.isoformat() if last_run.completed_at else None,
        }

    return {
        "is_training": is_retraining_in_progress(),
        "new_labeled_count": new_since,
        "retrain_threshold": threshold,
        "ready_to_retrain": new_since >= threshold,
        "auto_retrain_enabled": get_setting(db, "auto_retrain_enabled", default=True),
        "active_champion": registry.active_version,
        "last_run": last_run_dict,
    }


@app.post("/retrain/trigger")
def trigger_retrain(db: Session = Depends(get_db)):
    """Manually trigger background model retraining."""
    if is_retraining_in_progress():
        raise HTTPException(409, "A retraining run is already in progress.")

    db.add(AuditLog(
        event_type="RETRAIN_TRIGGERED",
        description="Manual model retraining triggered by admin",
        actor="Admin"
    ))
    db.commit()

    trigger_retrain_in_background(trigger_type="manual")
    return {"success": True, "message": "Retraining job launched in background."}


@app.get("/models")
def list_models(db: Session = Depends(get_db)):
    versions = db.query(ModelVersion).order_by(ModelVersion.created_at.desc()).all()
    items = []
    for v in versions:
        items.append({
            "id": v.id,
            "version_tag": v.version_tag,
            "status": v.status,
            "metrics": json.loads(v.metrics) if v.metrics else {},
            "rejection_reason": v.rejection_reason,
            "created_at": v.created_at.isoformat(),
            "promoted_at": v.promoted_at.isoformat() if v.promoted_at else None,
        })
    return {"models": items, "active_champion": registry.active_version}


@app.post("/models/{version_tag}/promote")
def promote_model_version(version_tag: str, db: Session = Depends(get_db)):
    """Manually promote a candidate/archived model version to Champion."""
    target_version = db.query(ModelVersion).filter(ModelVersion.version_tag == version_tag).first()
    if not target_version:
        raise HTTPException(404, f"Model version '{version_tag}' not found.")

    current_champ = db.query(ModelVersion).filter(ModelVersion.status == "champion").first()
    if current_champ and current_champ.version_tag == version_tag:
        return {"success": True, "message": f"{version_tag} is already the active champion.", "champion": version_tag}

    if current_champ:
        current_champ.status = "archived"

    target_version.status = "champion"
    target_version.promoted_at = datetime.now(timezone.utc)
    set_setting(db, "champion_version", version_tag)

    db.add(AuditLog(
        event_type="MODEL_PROMOTED",
        description=f"Model version {version_tag} manually promoted to champion (previous: {current_champ.version_tag if current_champ else 'none'})",
        actor="Admin"
    ))
    db.commit()

    # Hot-swap atomically
    registry.load_champion(force=True)

    return {
        "success": True,
        "message": f"Successfully promoted {version_tag} to champion.",
        "active_champion": registry.active_version
    }


@app.post("/models/rollback")
def rollback_model_version(db: Session = Depends(get_db)):
    """Atomically rollback Champion to previous version."""
    current_champ = db.query(ModelVersion).filter(ModelVersion.status == "champion").first()
    if not current_champ:
        raise HTTPException(404, "No current champion found to roll back from.")

    # Find previous version
    prev_version = None
    if current_champ.parent_version_id:
        prev_version = db.query(ModelVersion).filter(ModelVersion.id == current_champ.parent_version_id).first()
    if not prev_version:
        prev_version = db.query(ModelVersion).filter(
            ModelVersion.status == "archived",
            ModelVersion.version_tag != current_champ.version_tag
        ).order_by(ModelVersion.promoted_at.desc(), ModelVersion.created_at.desc()).first()

    if not prev_version:
        raise HTTPException(400, f"Cannot rollback: no previous archived champion found before {current_champ.version_tag}.")

    current_champ.status = "archived"
    prev_version.status = "champion"
    prev_version.promoted_at = datetime.now(timezone.utc)
    set_setting(db, "champion_version", prev_version.version_tag)

    db.add(AuditLog(
        event_type="MODEL_ROLLBACK",
        description=f"Champion rolled back from {current_champ.version_tag} to {prev_version.version_tag}",
        actor="Admin"
    ))
    db.commit()

    # Hot-swap atomically
    registry.load_champion(force=True)

    return {
        "success": True,
        "message": f"Successfully rolled back champion from {current_champ.version_tag} to {prev_version.version_tag}.",
        "active_champion": registry.active_version,
        "previous_champion": current_champ.version_tag
    }


@app.get("/models/{tag_a}/compare/{tag_b}")
def compare_models(tag_a: str, tag_b: str, db: Session = Depends(get_db)):
    """Compare two model versions metrics and characteristics."""
    va = db.query(ModelVersion).filter(ModelVersion.version_tag == tag_a).first()
    vb = db.query(ModelVersion).filter(ModelVersion.version_tag == tag_b).first()
    if not va or not vb:
        raise HTTPException(404, f"One or both models not found: {tag_a}, {tag_b}")

    metrics_a = json.loads(va.metrics) if va.metrics else {}
    metrics_b = json.loads(vb.metrics) if vb.metrics else {}

    # Compute deltas (B - A)
    deltas = {}
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        val_a = metrics_a.get(k)
        val_b = metrics_b.get(k)
        if val_a is not None and val_b is not None:
            deltas[k] = round(val_b - val_a, 4)

    return {
        "model_a": {
            "version_tag": va.version_tag,
            "status": va.status,
            "metrics": metrics_a,
            "rejection_reason": va.rejection_reason,
            "created_at": va.created_at.isoformat(),
        },
        "model_b": {
            "version_tag": vb.version_tag,
            "status": vb.status,
            "metrics": metrics_b,
            "rejection_reason": vb.rejection_reason,
            "created_at": vb.created_at.isoformat(),
        },
        "deltas_b_minus_a": deltas,
    }


@app.get("/settings/retrain")
def get_retrain_settings(db: Session = Depends(get_db)):
    return {
        "retrain_threshold": get_setting(db, "retrain_threshold", 50),
        "auto_retrain_enabled": get_setting(db, "auto_retrain_enabled", True),
        "roc_auc_drop_tolerance": get_setting(db, "roc_auc_drop_tolerance", 0.015),
        "precision_drop_tolerance": get_setting(db, "precision_drop_tolerance", 0.05),
        "recall_drop_tolerance": get_setting(db, "recall_drop_tolerance", 0.05),
    }


@app.put("/settings/retrain")
def update_retrain_settings(settings: RetrainSettingsInput, db: Session = Depends(get_db)):
    set_setting(db, "retrain_threshold", settings.retrain_threshold)
    set_setting(db, "auto_retrain_enabled", settings.auto_retrain_enabled)
    set_setting(db, "roc_auc_drop_tolerance", settings.roc_auc_drop_tolerance)
    set_setting(db, "precision_drop_tolerance", settings.precision_drop_tolerance)
    set_setting(db, "recall_drop_tolerance", settings.recall_drop_tolerance)
    db.add(AuditLog(
        event_type="SETTINGS_UPDATED",
        description=f"Retrain settings updated: threshold={settings.retrain_threshold}, auto={settings.auto_retrain_enabled}",
        actor="Admin"
    ))
    db.commit()
    return {"success": True, "settings": settings.model_dump()}


# ── Existing Analytics Endpoints (Fully Preserved) ─────────────────────────
@app.post("/counterfactual")
def counterfactual(p: PatientInput):
    original_arr = to_array(p)
    original_pred = predict_one(original_arr)
    scenarios = []

    # Scenario 1 — Improve adherence
    p1 = p.model_copy()
    p1.adherence = 1
    p1.diet = 1
    p1.exercise = 1
    arr1 = to_array(p1)
    pred1 = predict_one(arr1)
    scenarios.append({
        "name": "Scenario 1: Improve Lifestyle Adherence",
        "description": "Predictive what-if analysis: set lifestyle/adherence fields to observed positive states; this is not a causal treatment effect or dosing recommendation.",
        "changes": {"adherence": 1, "diet": 1, "exercise": 1},
        "prediction": pred1,
        "delta_confidence": round(pred1["prob_effective"] - original_pred["prob_effective"], 1),
        "recommendation": "Predictive what-if analysis only; this is not a causal treatment effect or dosing recommendation."
    })

    # Scenario 2 — Regimen activation
    p2 = p.model_copy()
    p2.metformin_v1 = 1 if p.metformin_v1 == 0 else p.metformin_v1
    p2.sulfonylurea_v1 = 1 if p.sulfonylurea_v1 == 0 else p.sulfonylurea_v1
    arr2 = to_array(p2)
    pred2 = predict_one(arr2)
    scenarios.append({
        "name": "Scenario 2: Activate Baseline Regimen States",
        "description": "Set absent Metformin and Sulfonylurea regimen states to present for a predictive what-if comparison",
        "changes": {
            "metformin_v1": p2.metformin_v1,
            "sulfonylurea_v1": p2.sulfonylurea_v1
        },
        "prediction": pred2,
        "delta_confidence": round(pred2["prob_effective"] - original_pred["prob_effective"], 1),
        "recommendation": "Predictive what-if comparison only; this is not a causal treatment effect or dosing recommendation."
    })

    # Scenario 3 — Combination therapy
    p3 = p.model_copy()
    p3.metformin_v1 = 1 if p.metformin_v1 == 0 else p.metformin_v1
    p3.dpp4_v1 = max(p.dpp4_v1, 1)
    p3.sglt2_v1 = max(p.sglt2_v1, 1)
    p3.adherence = 1
    arr3 = to_array(p3)
    pred3 = predict_one(arr3)
    scenarios.append({
        "name": "Scenario 3: Combination Therapy + Full Adherence",
        "description": "Baseline regimen-state activation combined with DPP-4, SGLT-2, and adherence changes for a predictive what-if comparison",
        "changes": {
            "metformin_v1": p3.metformin_v1,
            "dpp4_v1": p3.dpp4_v1,
            "sglt2_v1": p3.sglt2_v1,
            "adherence": 1
        },
        "prediction": pred3,
        "delta_confidence": round(pred3["prob_effective"] - original_pred["prob_effective"], 1),
        "recommendation": "Predictive what-if comparison only; it is not a causal effect estimate or treatment recommendation."
    })

    return {
        "original": original_pred,
        "scenarios": scenarios,
        "best_scenario": max(scenarios, key=lambda s: s["prediction"]["prob_effective"])["name"]
    }


@app.get("/clusters")
def clusters():
    return {
        "optimal_k": registry.meta.get("optimal_k", 4),
        "cluster_summary": registry.meta.get("cluster_summary", {})
    }


@app.get("/insights")
def insights():
    return {
        "model_results": registry.meta.get("results", {}),
        "best_model": registry.meta.get("best_model", "RandomForest"),
        "feature_importance": registry.meta.get("feature_importance", {}),
        "dataset_size": registry.meta.get("dataset_size", 4200),
        "class_distribution": registry.meta.get("class_distribution", {})
    }


@app.post("/explain")
def explain(p: PatientInput):
    if SHAP_META is None:
        raise HTTPException(503, "SHAP artifacts are unavailable. Regenerate shap_metadata.json.")
    return {
        **explain_patient(registry.best_model, FEATURES, p.model_dump()),
        "global_feature_importance": SHAP_META.get("global_mean_abs_shap", {})
    }


@app.post("/predictive-what-if")
def predictive_what_if(p: PatientInput):
    return counterfactual(p)


@app.post("/causal/ate")
def causal_ate(request: TreatmentRequest):
    artifact = causal_artifact(request.treatment)
    return {
        "treatment": request.treatment,
        "ate_estimate": round(float(artifact["ate_estimate"]), 6),
        "ci_lower": round(float(artifact["ci"][0]), 6),
        "ci_upper": round(float(artifact["ci"][1]), 6),
        "treated_count": artifact["treated_count"],
        "untreated_count": artifact["untreated_count"],
        "propensity_range": artifact["overlap"]["propensity_range"],
        "overlap_region": artifact["overlap"]["overlap_region"],
        "positivity_status": artifact["overlap"]["status"],
        "interpretation": "Average treatment effect (AIPW) across the full observational cohort, adjusting for baseline confounders.",
    }


@app.post("/causal/cate")
def causal_cate(request: CausalPatientRequest):
    result = causal_patient_result(request, request.treatment)
    artifact = result["artifact"]
    cluster_stats = artifact["cluster_cate"][str(result["cluster"])]
    return {
        "treatment": request.treatment,
        "patient_cate": round(result["patient_cate"], 6),
        "propensity": round(result["propensity"], 6),
        "positivity_flag": result["positivity_flag"],
        "cluster": result["cluster"],
        "cluster_mean_cate": cluster_stats["mean_cate"],
        "cluster_median_cate": cluster_stats["median_cate"],
        "cluster_sample_count": cluster_stats["sample_count"],
        "interpretation": "Conditional Average Treatment Effect (X-Learner) for this patient's specific baseline profile.",
    }


def recommendation_evidence(p: PatientInput) -> dict:
    predictive = predict_one(to_array(p))
    explanation = explain_patient(registry.best_model, FEATURES, p.model_dump())
    cluster_id, cluster_info = get_cluster(p)
    prediction = {**predictive, "cluster": cluster_id, "cluster_info": cluster_info}
    causal_evidence = []
    for treatment in DRUGS:
        ate = causal_ate(TreatmentRequest(treatment=treatment))
        cate = causal_cate(CausalPatientRequest(**p.model_dump(), treatment=treatment))
        causal_evidence.append({
            "drug": treatment,
            "patient_cate": cate["patient_cate"],
            "population_ate": ate["ate_estimate"],
            "confidence_interval": [ate["ci_lower"], ate["ci_upper"]],
            "positivity_flag": cate["positivity_flag"],
            "interpretation": cate["interpretation"],
        })
    return {
        "patient_profile": {
            "age": p.age, "bmi": p.bmi, "hba1c_v1": p.hba1c_v1,
            "glucose_v1": p.glucose_v1, "bp_v1": p.bp_v1,
            "adherence": p.adherence, "diet": p.diet, "exercise": p.exercise,
        },
        "prediction": {
            "label": "Effective" if prediction["effective"] else "Not Effective",
            "effectiveness_probability": prediction["prob_effective"] / 100,
            "model": prediction["model_used"],
            "model_version": registry.active_version,
        },
        "shap": [
            {"feature": item["feature"], "value": item["value"],
             "shap_value": item["shap_value"], "direction": item["direction"]}
            for item in explanation["feature_contributions"][:5]
        ],
        "cluster": {"id": prediction["cluster"], "summary": prediction["cluster_info"]},
        "causal_evidence": causal_evidence,
        "limitations": [
            "Cause2Cure is a research prototype using synthetic data.",
            "Predictive and SHAP outputs are associations, not causal effects.",
            "Causal estimates are model-based and do not encode safety, contraindications, or prescribing rules.",
        ],
    }


@app.post("/recommendations")
def ai_recommendations(p: PatientInput):
    if generate_recommendations is None:
        raise HTTPException(503, "AI recommendations are unavailable because the Gemini integration is not installed.")
    try:
        result = generate_recommendations(recommendation_evidence(p))
    except (GeminiServiceError, GeminiConfigError) as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(502, f"AI recommendations returned an invalid response: {exc}") from exc
    except Exception as exc:
        raise HTTPException(500, "An unexpected error occurred while generating recommendations.") from exc
    recommendations = result.get("recommendations") if isinstance(result, dict) else None
    if not isinstance(recommendations, list) or len(recommendations) != 5:
        raise HTTPException(502, "AI recommendations returned an invalid response.")
    return {
        "recommendations": recommendations,
        "model_version": registry.active_version,
        "disclaimer": "AI-assisted decision support for a synthetic-data research prototype; not a prescription or treatment recommendation.",
    }


@app.post("/causal/counterfactual")
def causal_counterfactual(request: CausalCounterfactualRequest):
    result = causal_patient_result(request, request.treatment)
    current_state = int(getattr(request, f"{request.treatment}_v1") > 0)
    effect = result["patient_cate"] * (request.alternative_state - current_state)
    return {
        "treatment": request.treatment, "current_state": current_state, "alternative_state": request.alternative_state,
        "estimated_effect": round(float(effect), 6), "ci_lower": None, "ci_upper": None,
        "positivity_flag": result["positivity_flag"], "cluster_id": result["cluster"],
        "interpretation": "Estimated conditional treatment effect for patients with similar baseline characteristics.",
        "disclaimer": "This is not the exact outcome this patient would have experienced. It is a model-based conditional causal estimate under standard causal assumptions.",
    }


@app.post("/causal/recommendation")
def causal_recommendation(p: PatientInput):
    predictive = predict_one(to_array(p))
    candidates = []
    for treatment in DRUGS:
        result = causal_patient_result(p, treatment)
        artifact = result["artifact"]
        cluster_stats = artifact["cluster_cate"][str(result["cluster"])]
        candidates.append({
            "type": "causal_recommendation", "treatment": treatment,
            "estimated_effect": round(result["patient_cate"], 6),
            "ate_estimate": round(float(artifact["ate_estimate"]), 6),
            "confidence_interval": [round(float(v), 6) for v in artifact["ci"]],
            "positivity_flag": result["positivity_flag"], "cluster": result["cluster"],
            "cluster_mean_cate": cluster_stats["mean_cate"],
            "basis": "Baseline-only AIPW ATE plus EconML X-Learner conditional estimate; other baseline drug presence is adjusted for.",
            "limitations": "Research prototype: no safety, contraindication, dose, or prescribing rules are encoded."
        })
    return {
        "predictive_model_output": predictive, "candidates": candidates,
        "disclaimer": "This clinical decision-support prototype presents estimated effects and uncertainty; it does not prescribe treatment or guarantee benefit."
    }


@app.get("/causal/summary")
def causal_summary():
    if CAUSAL_META is None:
        raise HTTPException(503, "Causal artifacts are unavailable. Run train_causal.py.")
    return CAUSAL_META


@app.get("/causal/clusters")
def causal_clusters():
    if CAUSAL_META is None:
        raise HTTPException(503, "Causal artifacts are unavailable. Run train_causal.py.")
    return {drug: info["cluster_cate"] for drug, info in CAUSAL_META["treatments"].items()}


@app.get("/causal/refutation")
def causal_refutation():
    if CAUSAL_META is None:
        raise HTTPException(503, "Causal artifacts are unavailable. Run train_causal.py.")
    return CAUSAL_META.get("refutations", {"status": "unavailable", "reason": "Refutation artifacts were not generated."})


@app.get("/plot/{name}")
def get_plot(name: str):
    path = f"{MODELS}/plots/{name}.png"
    if not os.path.exists(path):
        raise HTTPException(404, "Plot not found")
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"image": f"data:image/png;base64,{data}"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8001)
