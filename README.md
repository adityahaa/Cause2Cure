# Cause2Cure

Explainable treatment-response research for Type 2 diabetes, with baseline prediction, causal analysis and model versioning.

**Cause2Cure: Causal AI for Drug Effectiveness Across Patient Groups** is a final-year B.Tech major project. Its research dashboard, **DiaCDSS**, brings three separate questions into one workflow: how likely a recorded treatment response is, what drives the model's prediction, and what an observational estimator suggests under explicit assumptions.

[Architecture](#architecture) · [Methodology](#methodology) · [Results](#recorded-results) · [Local setup and API](docs/FINAL_IMPLEMENTATION.md) · [Team and research](#team-and-research)

## Architecture

```mermaid
flowchart LR
    UI[React dashboard] <--> API[FastAPI]
    API --> B[Baseline inputs]
    B --> P[Predictive classifier]
    B --> C[Standardized K-Means]
    P --> S[SHAP]
    P --> W[Predictive what-if]
    B --> E[AIPW and X-Learner]
    E --> R[Optional Gemini review]
    S --> R
    C --> R
    API <--> DB[(SQLAlchemy and SQLite)]
    DB --> M[Retrain and evaluate challenger]
    M --> V[Version registry and rollback]
    V --> P
```

Predict & Intake displays effectiveness probabilities and cluster assignment. Follow-up outcomes feed the registry. Research views expose historical metrics, curves and cluster summaries. The optional Gemini layer turns structured results into five review points with output validation. It adds no independent quantitative evidence, and its prompts cannot guarantee safe clinical interpretation.

## Methodology

The supplied synthetic CSV has 4,200 records, 32 columns and three visit timepoints. The predictive model uses 14 inputs available at the intended baseline assessment: demographics and V1 labs (age, gender, BMI, HbA1c, glucose and blood pressure), five V1 drug regimen states, and adherence, diet and exercise. Excluding V2 and V3 measurements makes the prediction correspond more closely to the first visit and reduces a source of temporal leakage. Regimen codes 0–3 encode states, not validated dosages. Dataset generation and the timing of every behavioral feature have not been independently verified.

The archive uses a stratified 80/20 split with seed 42. Standard SMOTE expands 3,360 training rows to 4,566 while leaving the 840 evaluation rows unresampled. It can interpolate unrealistic encoded categorical states. Random Forest (200 trees, depth 8, balanced class weights) and Gradient Boosting (200 estimators, depth 4, learning rate 0.1) are compared on the same partition. The code does not establish the presentation diagram's Borderline-SMOTE, IQR clipping, fitted calibration, F1 threshold tuning or DiCE stages.

- **Prediction and phenotyping.** Class 0 is Effective (2,854 records) and class 1 is Not Effective (1,346); class 1 is positive for predictive precision, recall and F1. StandardScaler and four-cluster K-Means use age, BMI, three V1 labs and adherence. Clusters characterize the full synthetic cohort and were not validated as clinical phenotypes.
- **Explanation and scenarios.** TreeExplainer attributes the Random Forest prediction to inputs. The scenario API edits predefined lifestyle/adherence or regimen fields and predicts again. A change in model probability describes fitted model behavior.
- **Causal estimation.** For each of five drug categories, treatment means baseline presence (code above zero), and the causal outcome is **1 for Effective**. AIPW estimates a cohort-average add-on contrast; an X-Learner estimates conditional contrasts. About 90% of records have multiple baseline categories, so this is not a monotherapy comparison. See the [technical notes](docs/FINAL_IMPLEMENTATION.md#evidence-and-limits) for assumptions and diagnostics.
- **Model lifecycle.** A configurable trigger starts challenger training from labeled, non-holdout records. The original holdout is reused for tolerance checks before promotion, and the version registry supports reloading and rollback. The defaults include 50 additional outcomes and at least 4,250 labeled rows. Repeated holdout checks limit independent interpretation of later versions.

## Recorded results

These are archived v1 evaluation figures on **840 synthetic records**, not new runs.

| Metric | Random Forest | Gradient Boosting | Logistic Regression audit |
|---|---:|---:|---:|
| ROC-AUC | 0.7341 | 0.7302 | 0.7300 |
| Accuracy | 0.6988 | 0.7036 | 0.7262 |
| Precision (class 1) | 0.5286 | 0.5373 | 0.6345 |
| Recall (class 1) | 0.5502 | 0.5353 | 0.3420 |
| F1 (class 1) | 0.5392 | 0.5363 | 0.4444 |

Random Forest was selected for recorded ROC-AUC and had the highest minority-class F1 in these comparisons. Its confusion matrix was `[[439, 132], [121, 148]]` in label order 0, 1. The small AUC differences do not establish statistical superiority. The logistic-regression values come from the supplied blackbook audit summary.

After 50 additional synthetic outcomes, v2 recorded ROC-AUC **0.7322** and class-1 F1 **0.5458**. The archived promotion decision accepted the AUC decrease within tolerance. v3 has the same data hash, sample count and metrics, so it does not represent an independent improvement.

## Source and local use

The December archive supplies the original FastAPI application, React dashboard and JSX under `src/`. The registry and persistence live in `model_registry.py` and `database.py`; `retrain_engine.py` controls candidate evaluation. See [verified paths and setup](docs/FINAL_IMPLEMENTATION.md) for prerequisites, artifact generation and API categories. The checkout excludes private settings and serialized model binaries, so initialize an isolated copy before attempting launch.

This academic prototype takes synthetic inputs. It has no independent clinical validation, and its client-side demo login is not production authentication. It must not be used for prescribing, diagnosis or autonomous treatment decisions.

## Team and research

**Group 17, 2026–27** · Artificial Intelligence & Data Science, K. J. Somaiya Institute of Technology, affiliated with the University of Mumbai. Final presentation: 8 December 2026.

**Team:** Aditya Hambire, Kaustubh Jadhav and Shubham Jainapur. **Academic guide:** Prof. D. K. Bathe.

Aditya led the literature review, contributed to model development, evaluation and baseline-only feature design, worked on manuscript preparation and interpretation workflows, and presented the research at ISRSD 2026. The system and research are team work.

The paper was accepted and presented at **ISRSD 2026** at Ibn Tofail University, Morocco, 23–24 July 2026, as documented in the supplied project brief. The December dashboard and lifecycle features are described separately from that milestone. See [manuscript status](paper/README.md) and [attribution and rights](RIGHTS.md).
