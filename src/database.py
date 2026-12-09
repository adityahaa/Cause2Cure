"""
CAUSE2CURE (DiaCDSS) — Database Layer
SQLite + SQLAlchemy with WAL mode, fully extensible to Postgres.
"""

from datetime import datetime, timezone
import json
import os
import uuid
from pathlib import Path

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey, Integer,
    String, Text, create_engine, event, Index, text
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "cdss.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH}")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {},
    echo=False
)

# Enable WAL mode and foreign keys for SQLite
if "sqlite" in DATABASE_URL:
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utc_now():
    return datetime.now(timezone.utc)


class Patient(Base):
    __tablename__ = "patients"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    # 14 Baseline Features (V1 Only)
    age = Column(Float, nullable=False)
    gender = Column(Integer, nullable=False)
    bmi = Column(Float, nullable=False)
    hba1c_v1 = Column(Float, nullable=False)
    glucose_v1 = Column(Float, nullable=False)
    bp_v1 = Column(Float, nullable=False)
    metformin_v1 = Column(Integer, nullable=False, default=0)
    sulfonylurea_v1 = Column(Integer, nullable=False, default=0)
    dpp4_v1 = Column(Integer, nullable=False, default=0)
    sglt2_v1 = Column(Integer, nullable=False, default=0)
    insulin_v1 = Column(Integer, nullable=False, default=0)
    adherence = Column(Integer, nullable=False, default=0)
    diet = Column(Integer, nullable=False, default=0)
    exercise = Column(Integer, nullable=False, default=0)

    # Metadata & Provenance
    entered_by = Column(String(100), nullable=True)
    source = Column(String(50), nullable=False, default="doctor_entry")  # original_dataset, doctor_entry, simulated
    is_holdout = Column(Boolean, nullable=False, default=False)  # Frozen test holdout flag

    created_at = Column(DateTime, nullable=False, default=utc_now)
    updated_at = Column(DateTime, nullable=False, default=utc_now, onupdate=utc_now)

    predictions = relationship("Prediction", back_populates="patient", cascade="all, delete-orphan")
    outcome = relationship("Outcome", back_populates="patient", uselist=False, cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_patient_source", "source"),
        Index("idx_patient_holdout", "is_holdout"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    patient_id = Column(String(36), ForeignKey("patients.id", ondelete="CASCADE"), nullable=False)
    model_version_id = Column(String(50), nullable=False)  # e.g., "v1"
    label = Column(Integer, nullable=False)  # 0 = Effective, 1 = Not Effective
    prob_effective = Column(Float, nullable=False)
    prob_not_effective = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    cluster_id = Column(Integer, nullable=False)
    shap_top = Column(Text, nullable=True)  # JSON list of top SHAP drivers

    created_at = Column(DateTime, nullable=False, default=utc_now)

    patient = relationship("Patient", back_populates="predictions")


class Outcome(Base):
    __tablename__ = "outcomes"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    patient_id = Column(String(36), ForeignKey("patients.id", ondelete="CASCADE"), unique=True, nullable=False)
    followup_hba1c = Column(Float, nullable=True)  # Recorded HbA1c at follow-up (supporting clinical value)
    followup_timepoint = Column(String(50), nullable=True, default="v2")  # "v2" (3-month follow-up) or "v3" (6-month endpoint)
    outcome_label = Column(Integer, nullable=False)  # 0 = Effective, 1 = Not Effective (single source of truth)
    recorded_by = Column(String(100), nullable=True)
    recorded_at = Column(DateTime, nullable=False, default=utc_now)
    notes = Column(Text, nullable=True)

    created_at = Column(DateTime, nullable=False, default=utc_now)
    updated_at = Column(DateTime, nullable=False, default=utc_now, onupdate=utc_now)

    patient = relationship("Patient", back_populates="outcome")

    __table_args__ = (
        Index("idx_outcome_label", "outcome_label"),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version_tag = Column(String(50), unique=True, nullable=False)  # e.g. "v1", "v2"
    artifact_path = Column(String(255), nullable=False)
    status = Column(String(50), nullable=False, default="training")  # champion, archived, rejected, training
    metrics = Column(Text, nullable=False)  # JSON: accuracy, precision, recall, f1, roc_auc, confusion_matrix
    feature_importance = Column(Text, nullable=True)  # JSON
    cluster_profiles = Column(Text, nullable=True)  # JSON
    rejection_reason = Column(Text, nullable=True)
    parent_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=True)

    created_at = Column(DateTime, nullable=False, default=utc_now)
    promoted_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_model_status", "status"),
    )


class RetrainRun(Base):
    __tablename__ = "retrain_runs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    trigger_type = Column(String(50), nullable=False)  # auto, manual
    status = Column(String(50), nullable=False, default="running")  # running, completed, failed, rejected
    labeled_count_at_trigger = Column(Integer, nullable=False)
    log_output = Column(Text, nullable=True)
    resulting_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=True)

    created_at = Column(DateTime, nullable=False, default=utc_now)
    completed_at = Column(DateTime, nullable=True)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key = Column(String(100), primary_key=True)
    value = Column(Text, nullable=False)  # JSON encoded value
    updated_at = Column(DateTime, nullable=False, default=utc_now, onupdate=utc_now)


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_type = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)
    actor = Column(String(100), nullable=False, default="system")
    created_at = Column(DateTime, nullable=False, default=utc_now)


def init_db():
    Base.metadata.create_all(bind=engine)
    # Idempotent column migration for SQLite
    with engine.connect() as conn:
        try:
            result = conn.execute(text("PRAGMA table_info(outcomes)")).fetchall()
            existing_cols = [row[1] for row in result]
            if "followup_timepoint" not in existing_cols:
                conn.execute(text("ALTER TABLE outcomes ADD COLUMN followup_timepoint VARCHAR(50) DEFAULT 'v2'"))
                conn.commit()
        except Exception:
            pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_setting(db, key, default=None):
    setting = db.query(AppSetting).filter(AppSetting.key == key).first()
    if setting is None:
        return default
    try:
        return json.loads(setting.value)
    except Exception:
        return setting.value


def set_setting(db, key, val):
    setting = db.query(AppSetting).filter(AppSetting.key == key).first()
    serialized = json.dumps(val)
    if setting is None:
        setting = AppSetting(key=key, value=serialized)
        db.add(setting)
    else:
        setting.value = serialized
    db.commit()
