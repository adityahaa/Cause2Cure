"""
Continuous Learning Retrain Engine for CAUSE2CURE (DiaCDSS).
Refactored, reusable modular training, validation, holdout evaluation,
champion/challenger gating, versioning, and zero-downtime hot-swapping.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import traceback
import uuid

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
import sklearn
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from constants import (
    DEFAULT_MIN_MINORITY_CLASS_COUNT,
    DEFAULT_MIN_TOTAL_SAMPLES,
    DEFAULT_PRECISION_DROP_TOLERANCE,
    DEFAULT_RECALL_DROP_TOLERANCE,
    DEFAULT_RETRAIN_THRESHOLD,
    DEFAULT_ROC_AUC_DROP_TOLERANCE,
    LABEL_EFFECTIVE,
    LABEL_NOT_EFFECTIVE,
)
from database import (
    AppSetting, AuditLog, ModelVersion, Outcome, Patient, Prediction,
    RetrainRun, SessionLocal, get_setting, set_setting
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "diabetes_drug_effectiveness.csv"
MODELS_DIR = ROOT / "models"

BASELINE_FEATURES = [
    "age", "gender", "bmi",
    "hba1c_v1", "glucose_v1", "bp_v1",
    "metformin_v1", "sulfonylurea_v1", "dpp4_v1", "sglt2_v1", "insulin_v1",
    "adherence", "diet", "exercise"
]
CLUSTER_FEATURES = ["age", "bmi", "hba1c_v1", "glucose_v1", "bp_v1", "adherence"]
TARGET = "treatment_effectiveness"

_retrain_lock = threading.Lock()
_is_retraining_active = False


def is_retraining_in_progress() -> bool:
    return _is_retraining_active


def load_canonical_data(data_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the canonical baseline diabetes drug effectiveness dataset."""
    df = pd.read_csv(data_path)
    return df


def compute_bootstrap_roc_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for ROC-AUC on holdout."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # Ensure resample has both classes
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    if not aucs:
        base_auc = float(roc_auc_score(y_true, y_prob))
        return (base_auc, base_auc)
    ci_lower = float(np.percentile(aucs, 2.5))
    ci_upper = float(np.percentile(aucs, 97.5))
    return (round(ci_lower, 4), round(ci_upper, 4))


def evaluate_model(clf, X_eval: pd.DataFrame, y_eval: pd.Series, n_bootstrap: int = 1000) -> dict:
    """
    Evaluate classifier metrics on evaluation set.
    Stores accuracy, precision, recall, f1, roc_auc, and [[TN, FP], [FN, TP]].
    Computes 95% bootstrap confidence interval for ROC-AUC.
    """
    y_pred = clf.predict(X_eval)
    y_prob = clf.predict_proba(X_eval)[:, 1]

    acc = float(accuracy_score(y_eval, y_pred))
    # In canonical dataset, 0 = Effective, 1 = Not Effective.
    # We evaluate class 1 precision/recall consistently with scikit-learn convention
    prec = float(precision_score(y_eval, y_pred, zero_division=0))
    rec = float(recall_score(y_eval, y_pred, zero_division=0))
    f1 = float(f1_score(y_eval, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_eval, y_prob))
    cm = confusion_matrix(y_eval, y_pred).tolist()  # [[TN, FP], [FN, TP]]

    ci_lower, ci_upper = compute_bootstrap_roc_auc_ci(y_eval.to_numpy(), y_prob, n_boot=n_bootstrap)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "roc_auc_ci_95": [ci_lower, ci_upper],
        "confusion_matrix": cm,
    }


def train_classifiers(X_train: pd.DataFrame, y_train: pd.Series, seed: int = 42):
    """
    Balance training partition with SMOTE and fit RF & GB models.
    SMOTE is applied STRICTLY on the training split only.
    """
    smote = SMOTE(random_state=seed)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    scaler.fit(X_train_sm)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )
    rf.fit(X_train_sm, y_train_sm)

    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=seed
    )
    gb.fit(X_train_sm, y_train_sm)

    return rf, gb, scaler, X_train_sm, y_train_sm


def train_kmeans_phenotyping(df: pd.DataFrame, cluster_features: list[str] = CLUSTER_FEATURES, k: int = 4, seed: int = 42):
    """KMeans phenotyping clustering on baseline clinical features."""
    cluster_scaler = StandardScaler()
    X_cluster = cluster_scaler.fit_transform(df[cluster_features])

    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    clusters = kmeans.fit_predict(X_cluster)
    df_clustered = df.copy()
    df_clustered["cluster"] = clusters

    cluster_summary = {}
    for c in range(k):
        sub = df_clustered[df_clustered["cluster"] == c]
        cluster_summary[int(c)] = {
            "size": int(len(sub)),
            "mean_hba1c": round(float(sub["hba1c_v1"].mean()), 2),
            "mean_bmi": round(float(sub["bmi"].mean()), 2),
            "mean_age": round(float(sub["age"].mean()), 2),
            "mean_adherence": round(float(sub["adherence"].mean()), 2),
            "effectiveness_rate": round(float((sub[TARGET] == LABEL_EFFECTIVE).mean()), 3),
        }

    return kmeans, cluster_scaler, cluster_summary


def evaluate_champion_challenger(
    champion_metrics: dict,
    challenger_metrics: dict,
    tolerance: float = DEFAULT_ROC_AUC_DROP_TOLERANCE,
    prec_drop_limit: float = DEFAULT_PRECISION_DROP_TOLERANCE,
    rec_drop_limit: float = DEFAULT_RECALL_DROP_TOLERANCE,
) -> tuple[bool, str]:
    """
    Champion/Challenger decision gate.
    Promote if ROC-AUC >= champion - tolerance AND precision/recall drop <= limits.
    Notes bootstrap uncertainty if delta is within 95% CI margin.
    """
    champ_auc = champion_metrics.get("roc_auc", 0.0)
    chall_auc = challenger_metrics.get("roc_auc", 0.0)
    champ_prec = champion_metrics.get("precision", 0.0)
    chall_prec = challenger_metrics.get("precision", 0.0)
    champ_rec = champion_metrics.get("recall", 0.0)
    chall_rec = challenger_metrics.get("recall", 0.0)

    auc_diff = chall_auc - champ_auc
    prec_drop = champ_prec - chall_prec
    rec_drop = champ_rec - chall_rec

    # Bootstrap CI note
    ci = challenger_metrics.get("roc_auc_ci_95", [chall_auc, chall_auc])
    ci_margin = (ci[1] - ci[0]) / 2.0
    within_ci = abs(auc_diff) < ci_margin

    reasons = []
    if auc_diff < -tolerance:
        reasons.append(f"ROC-AUC dropped by {abs(auc_diff):.4f} (allowed tolerance: {tolerance:.4f}).")
    if prec_drop > prec_drop_limit:
        reasons.append(f"Precision dropped by {prec_drop:.4f} (allowed limit: {prec_drop_limit:.4f}).")
    if rec_drop > rec_drop_limit:
        reasons.append(f"Recall dropped by {rec_drop:.4f} (allowed limit: {rec_drop_limit:.4f}).")

    if reasons:
        full_reason = f"Rejected: {' '.join(reasons)} Challenger ROC-AUC: {chall_auc:.4f} (95% CI: [{ci[0]}, {ci[1]}]) vs Champion: {champ_auc:.4f}."
        return False, full_reason

    note = ""
    if within_ci:
        note = f" Note: ROC-AUC delta ({auc_diff:+.4f}) is within the 95% bootstrap CI margin (±{ci_margin:.4f})."

    promote_reason = (
        f"Promoted to Champion: Challenger ROC-AUC {chall_auc:.4f} (95% CI: [{ci[0]}, {ci[1]}]) "
        f"vs Champion {champ_auc:.4f} (Δ={auc_diff:+.4f}). Precision Δ={-prec_drop:+.4f}, Recall Δ={-rec_drop:+.4f}.{note}"
    )
    return True, promote_reason


def get_training_and_holdout_data(db) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[str], int]:
    """
    Assemble the training dataset:
      - 3,360 original dataset training rows (excluding frozen holdout rows)
      - All doctor-entered or simulated patients with verified outcomes
    Strictly asserts that none of the frozen holdout IDs appear in the training split.
    """
    df_raw = load_canonical_data()

    # Retrieve holdout IDs from app settings or Patient table
    holdout_ids = get_setting(db, "frozen_holdout_patient_ids")
    if not holdout_ids:
        # Fallback to DB query
        holdout_ids = [p.id for p in db.query(Patient.id).filter(Patient.is_holdout == True).all()]

    holdout_set = set(holdout_ids)
    assert len(holdout_set) == 840, f"Expected exactly 840 holdout records, found {len(holdout_set)}"

    # 1. Historical holdout rows
    holdout_patients = db.query(Patient).filter(Patient.is_holdout == True).all()
    holdout_rows = []
    holdout_labels = []
    for p in holdout_patients:
        holdout_rows.append([getattr(p, col) for col in BASELINE_FEATURES])
        holdout_labels.append(p.outcome.outcome_label)

    X_holdout = pd.DataFrame(holdout_rows, columns=BASELINE_FEATURES)
    y_holdout = pd.Series(holdout_labels)

    # 2. Historical training rows (the 3,360 non-holdout original records)
    orig_train_patients = db.query(Patient).filter(
        Patient.source == "original_dataset",
        Patient.is_holdout == False
    ).all()

    train_rows = []
    train_labels = []
    train_patient_ids = []

    for p in orig_train_patients:
        train_patient_ids.append(p.id)
        train_rows.append([getattr(p, col) for col in BASELINE_FEATURES])
        train_labels.append(p.outcome.outcome_label)

    # 3. New verified clinician and simulated outcomes
    new_patients = db.query(Patient).join(Outcome).filter(
        Patient.source.in_(["doctor_entry", "simulated"]),
        Patient.is_holdout == False
    ).all()

    new_count = 0
    for p in new_patients:
        if p.outcome and p.outcome.outcome_label is not None:
            train_patient_ids.append(p.id)
            train_rows.append([getattr(p, col) for col in BASELINE_FEATURES])
            train_labels.append(p.outcome.outcome_label)
            new_count += 1

    # Critical Assertion: Zero Data Leakage
    leaked_ids = set(train_patient_ids).intersection(holdout_set)
    assert not leaked_ids, f"CRITICAL LEAKAGE DETECTED: {len(leaked_ids)} holdout records found in training split!"

    X_train = pd.DataFrame(train_rows, columns=BASELINE_FEATURES)
    y_train = pd.Series(train_labels)

    return X_train, y_train, X_holdout, y_holdout, list(holdout_set), new_count


def package_version_artifacts(
    version_tag: str,
    rf, gb, kmeans, scaler, cluster_scaler,
    metadata: dict
) -> Path:
    """Save version bundle to models/vN/ without overwriting old versions."""
    version_dir = MODELS_DIR / version_tag
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(rf, version_dir / "RandomForest.pkl")
    joblib.dump(gb, version_dir / "GradientBoosting.pkl")
    joblib.dump(rf, version_dir / "best_model.pkl")
    joblib.dump(kmeans, version_dir / "kmeans.pkl")
    joblib.dump(scaler, version_dir / "scaler.pkl")
    joblib.dump(cluster_scaler, version_dir / "cluster_scaler.pkl")

    try:
        import shap
        explainer = shap.TreeExplainer(rf)
        joblib.dump(explainer, version_dir / "shap_explainer.pkl")
    except Exception as e:
        print(f"Warning: could not serialize shap_explainer: {e}")

    with open(version_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return version_dir


def execute_retrain_pipeline(db, trigger_type: str = "auto") -> dict:
    """
    Full continuous learning retraining execution:
    1. Check lock and data guards.
    2. Assemble training data (train split + new labeled) and frozen holdout.
    3. Train RF & GB with SMOTE on train split.
    4. Evaluate on frozen holdout with bootstrap CIs.
    5. Champion/challenger decision gate.
    6. Promote or reject, package bundle, atomic hot-swap.
    """
    global _is_retraining_active

    if not _retrain_lock.acquire(blocking=False):
        return {"status": "ignored", "reason": "Retraining job is already running."}

    _is_retraining_active = True
    run_record = RetrainRun(
        id=str(uuid.uuid4()),
        trigger_type=trigger_type,
        status="running",
        labeled_count_at_trigger=db.query(Outcome).count(),
        created_at=datetime.now(timezone.utc)
    )
    db.add(run_record)
    db.commit()

    try:
        # Data Guards
        min_total = get_setting(db, "min_total_samples", DEFAULT_MIN_TOTAL_SAMPLES)
        min_minority = get_setting(db, "min_minority_class_count", DEFAULT_MIN_MINORITY_CLASS_COUNT)

        X_train, y_train, X_holdout, y_holdout, holdout_ids, new_records_count = get_training_and_holdout_data(db)
        total_available = len(X_train) + len(X_holdout)

        # Minority class check in new data
        if new_records_count > 0:
            new_labels = y_train.iloc[-new_records_count:]
            minority_count = min(int((new_labels == 0).sum()), int((new_labels == 1).sum()))
            if minority_count < min_minority and trigger_type == "auto":
                msg = f"Data guard: minority class count in new data ({minority_count}) is below minimum ({min_minority})."
                run_record.status = "skipped"
                run_record.log_output = msg
                run_record.completed_at = datetime.now(timezone.utc)
                db.commit()
                return {"status": "skipped", "reason": msg}

        # Train models with SMOTE
        rf, gb, scaler, X_train_sm, y_train_sm = train_classifiers(X_train, y_train, seed=42)

        # Evaluate on Frozen Holdout
        rf_metrics = evaluate_model(rf, X_holdout, y_holdout)
        gb_metrics = evaluate_model(gb, X_holdout, y_holdout)

        # Determine challenger model
        best_clf = rf if rf_metrics["roc_auc"] >= gb_metrics["roc_auc"] else gb
        challenger_metrics = rf_metrics if best_clf is rf else gb_metrics
        best_name = "RandomForest" if best_clf is rf else "GradientBoosting"

        # Fit KMeans phenotyping
        df_for_clustering = pd.concat([X_train, X_holdout], ignore_index=True)
        df_for_clustering[TARGET] = pd.concat([y_train, y_holdout], ignore_index=True)
        kmeans, cluster_scaler, cluster_summary = train_kmeans_phenotyping(df_for_clustering)

        # Retrieve current Champion
        current_champ = db.query(ModelVersion).filter(ModelVersion.status == "champion").first()
        champ_metrics = json.loads(current_champ.metrics) if current_champ else rf_metrics

        # Champion / Challenger Gate
        roc_tol = get_setting(db, "roc_auc_drop_tolerance", DEFAULT_ROC_AUC_DROP_TOLERANCE)
        prec_tol = get_setting(db, "precision_drop_tolerance", DEFAULT_PRECISION_DROP_TOLERANCE)
        rec_tol = get_setting(db, "recall_drop_tolerance", DEFAULT_RECALL_DROP_TOLERANCE)

        should_promote, decision_reason = evaluate_champion_challenger(
            champ_metrics, challenger_metrics,
            tolerance=roc_tol, prec_drop_limit=prec_tol, rec_drop_limit=rec_tol
        )

        # Determine new version tag
        all_versions = db.query(ModelVersion.version_tag).all()
        version_numbers = [int(v[0].replace("v", "")) for v in all_versions if v[0].startswith("v") and v[0][1:].isdigit()]
        next_ver_num = max(version_numbers, default=1) + 1
        new_tag = f"v{next_ver_num}"

        # Feature importance
        fi = pd.Series(rf.feature_importances_, index=BASELINE_FEATURES).sort_values(ascending=False).to_dict()

        # Compute data hash
        all_data_for_hash = pd.concat([X_train, X_holdout], ignore_index=True)
        data_hash = hashlib.sha256(all_data_for_hash.to_csv(index=False).encode()).hexdigest()

        metadata = {
            "version": new_tag,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "best_model": best_name,
            "target_encoding": {"0": "Effective", "1": "Not Effective"},
            "features": BASELINE_FEATURES,
            "cluster_features": CLUSTER_FEATURES,
            "results": {
                "RandomForest": rf_metrics,
                "GradientBoosting": gb_metrics,
            },
            "feature_importance": {k: round(float(v), 4) for k, v in fi.items()},
            "cluster_summary": cluster_summary,
            "optimal_k": 4,
            "seed": 42,
            "library_versions": {
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "data_hash": data_hash,
            "row_counts": {
                "train_rows_raw": len(X_train),
                "train_rows_smote": len(X_train_sm),
                "holdout_rows": len(X_holdout),
                "total_rows": len(X_train) + len(X_holdout),
            },
            "new_rows_used": new_records_count,
            "decision": {
                "promoted": should_promote,
                "reason": decision_reason
            }
        }

        # Save artifact bundle
        version_dir = package_version_artifacts(
            new_tag, rf, gb, kmeans, scaler, cluster_scaler, metadata
        )

        # Record in database
        status_val = "champion" if should_promote else "rejected"
        new_model_version = ModelVersion(
            version_tag=new_tag,
            artifact_path=str(version_dir),
            status=status_val,
            metrics=json.dumps(challenger_metrics),
            feature_importance=json.dumps(fi),
            cluster_profiles=json.dumps(cluster_summary),
            rejection_reason=None if should_promote else decision_reason,
            parent_version_id=current_champ.id if current_champ else None,
            promoted_at=datetime.now(timezone.utc) if should_promote else None
        )
        db.add(new_model_version)
        db.flush()

        if should_promote:
            if current_champ:
                current_champ.status = "archived"
            set_setting(db, "champion_version", new_tag)
            set_setting(db, "labeled_count_at_last_retrain", db.query(Outcome).count())

        run_record.status = "completed" if should_promote else "rejected"
        run_record.resulting_version_id = new_model_version.id
        run_record.log_output = decision_reason
        run_record.completed_at = datetime.now(timezone.utc)

        db.add(AuditLog(
            event_type="RETRAIN_COMPLETED",
            description=f"Model retraining {new_tag} ({best_name}) finished with status={status_val}: {decision_reason}",
            actor=f"RetrainEngine ({trigger_type})"
        ))
        db.commit()

        # Atomic Hot-Swap in ModelRegistry
        if should_promote:
            from model_registry import registry
            registry.load_champion(force=True)

        return {
            "status": "success",
            "version": new_tag,
            "promoted": should_promote,
            "decision_reason": decision_reason,
            "metrics": challenger_metrics,
            "new_records_used": new_records_count
        }

    except Exception as exc:
        db.rollback()
        tb = traceback.format_exc()
        run_record.status = "failed"
        run_record.log_output = f"Exception: {str(exc)}\n{tb}"
        run_record.completed_at = datetime.now(timezone.utc)
        db.commit()
        return {"status": "failed", "error": str(exc), "traceback": tb}
    finally:
        _is_retraining_active = False
        _retrain_lock.release()


def trigger_retrain_in_background(trigger_type: str = "auto"):
    """Spawn background thread for non-blocking retraining execution."""
    def worker():
        db = SessionLocal()
        try:
            execute_retrain_pipeline(db, trigger_type=trigger_type)
        finally:
            db.close()

    t = threading.Thread(target=worker, daemon=True, name="ContinuousLearningWorker")
    t.start()
    return t
