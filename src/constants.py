"""
Constants module for CAUSE2CURE CDSS.
Single source of truth for label polarity and domain constants.
"""

# Ground truth label encoding: exactly matches data/diabetes_drug_effectiveness.csv
# 0 = Effective (2,854 rows, 68% of cohort, significant HbA1c drop)
# 1 = Not Effective (1,346 rows, 32% of cohort, negligible HbA1c drop)
LABEL_EFFECTIVE: int = 0
LABEL_NOT_EFFECTIVE: int = 1

LABEL_TEXT: dict[int, str] = {
    LABEL_EFFECTIVE: "Effective",
    LABEL_NOT_EFFECTIVE: "Not Effective",
}

# Continuous Learning Defaults
DEFAULT_RETRAIN_THRESHOLD: int = 50
DEFAULT_MIN_TOTAL_SAMPLES: int = 4250
DEFAULT_MIN_MINORITY_CLASS_COUNT: int = 10
DEFAULT_ROC_AUC_DROP_TOLERANCE: float = 0.015
DEFAULT_PRECISION_DROP_TOLERANCE: float = 0.05
DEFAULT_RECALL_DROP_TOLERANCE: float = 0.05
DUPLICATE_WINDOW_SECONDS: int = 60
