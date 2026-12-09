"""
CAUSE2CURE (DiaCDSS) — Model Registry & Atomic Hot-Swap Singleton
Loads and serves the active Champion model version across single or multi-worker processes.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time

import joblib
import pandas as pd
import shap

from database import AppSetting, ModelVersion, SessionLocal, get_setting

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


class ModelRegistry:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._registry_lock = threading.RLock()
        self.active_version = "v1"
        self.artifact_path = MODELS_DIR / "v1"
        self.best_model = None
        self.rf_model = None
        self.gb_model = None
        self.kmeans = None
        self.cluster_scaler = None
        self.scaler = None
        self.meta = {}
        self.shap_explainer = None
        self.features = []
        self.cluster_features = ["age", "bmi", "hba1c_v1", "glucose_v1", "bp_v1", "adherence"]

        self._last_db_check = 0
        self._check_interval = 2.0  # seconds between DB version checks

        # Initial load
        self.load_champion(force=True)

    def _get_champion_from_db(self) -> tuple[str, str]:
        """Query DB for current champion version tag and path."""
        db = SessionLocal()
        try:
            champ_tag = get_setting(db, "champion_version", default="v1")
            version_rec = db.query(ModelVersion).filter(ModelVersion.version_tag == champ_tag).first()
            if version_rec and version_rec.artifact_path:
                return champ_tag, version_rec.artifact_path
            return champ_tag, str(MODELS_DIR / champ_tag)
        except Exception as e:
            # Fallback if DB is temporarily busy
            return self.active_version, str(self.artifact_path)
        finally:
            db.close()

    def check_for_updates(self):
        """Cheap check (cached with TTL) for multi-worker hot-swap synchronization."""
        now = time.time()
        if now - self._last_db_check < self._check_interval:
            return
        self._last_db_check = now

        db_tag, db_path = self._get_champion_from_db()
        if db_tag != self.active_version:
            with self._registry_lock:
                if db_tag != self.active_version:
                    print(f"[ModelRegistry] Champion change detected: {self.active_version} -> {db_tag}. Hot-swapping...")
                    self.load_version(db_tag, db_path)

    def load_champion(self, force: bool = False):
        with self._registry_lock:
            tag, path = self._get_champion_from_db()
            if force or tag != self.active_version:
                self.load_version(tag, path)

    def load_version(self, version_tag: str, artifact_path: str):
        """Atomically load model artifacts from disk into memory."""
        with self._registry_lock:
            target_path = Path(artifact_path)
            if not target_path.exists():
                # Fallback to models/ root if directory doesn't exist
                target_path = MODELS_DIR

            print(f"[ModelRegistry] Loading artifacts for {version_tag} from {target_path}...")

            # Load models
            new_best = joblib.load(target_path / "best_model.pkl")
            new_rf = joblib.load(target_path / "RandomForest.pkl") if (target_path / "RandomForest.pkl").exists() else new_best
            new_gb = joblib.load(target_path / "GradientBoosting.pkl") if (target_path / "GradientBoosting.pkl").exists() else None
            new_cluster_scaler = joblib.load(target_path / "cluster_scaler.pkl")
            new_kmeans = joblib.load(target_path / "kmeans.pkl")

            # Load metadata
            meta_path = target_path / "metadata.json"
            if meta_path.exists():
                new_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            else:
                new_meta = {"best_model": "RandomForest", "optimal_k": 4, "features": self.features}

            # Initialize SHAP explainer on tree model
            try:
                new_explainer = shap.TreeExplainer(new_best)
            except Exception as e:
                print(f"[ModelRegistry] Warning: TreeExplainer fallback: {e}")
                new_explainer = None

            # Atomically rebind references
            self.best_model = new_best
            self.rf_model = new_rf
            self.gb_model = new_gb
            self.cluster_scaler = new_cluster_scaler
            self.kmeans = new_kmeans
            self.meta = new_meta
            self.shap_explainer = new_explainer
            self.features = new_meta.get("features", [
                "age", "gender", "bmi", "hba1c_v1", "glucose_v1", "bp_v1",
                "metformin_v1", "sulfonylurea_v1", "dpp4_v1", "sglt2_v1", "insulin_v1",
                "adherence", "diet", "exercise"
            ])
            self.cluster_features = new_meta.get("cluster_features", [
                "age", "bmi", "hba1c_v1", "glucose_v1", "bp_v1", "adherence"
            ])
            self.active_version = version_tag
            self.artifact_path = target_path

            print(f"[ModelRegistry] Successfully hot-swapped to champion {version_tag}.")

    def predict(self, df_features: pd.DataFrame) -> dict:
        self.check_for_updates()
        with self._registry_lock:
            prob = self.best_model.predict_proba(df_features)[0]
            label = int(self.best_model.predict(df_features)[0])
            prob_eff = round(float(prob[0]) * 100, 1)
            prob_not_eff = round(float(prob[1]) * 100, 1)
            confidence = round(float(prob[0] if label == 0 else prob[1]) * 100, 1)

            return {
                "label": label,
                "effective": label == 0,
                "confidence": confidence,
                "prob_effective": prob_eff,
                "prob_not_effective": prob_not_eff,
                "model_used": self.meta.get("best_model", "RandomForest"),
                "model_version": self.active_version,
            }

    def get_cluster(self, cluster_df: pd.DataFrame) -> tuple[int, dict]:
        self.check_for_updates()
        with self._registry_lock:
            cf_sc = self.cluster_scaler.transform(cluster_df)
            cluster_id = int(self.kmeans.predict(cf_sc)[0])
            cluster_info = self.meta.get("cluster_summary", {}).get(str(cluster_id), {
                "size": 0, "mean_hba1c": 0, "mean_bmi": 0, "mean_age": 0, "effectiveness_rate": 0
            })
            return cluster_id, cluster_info


registry = ModelRegistry()
