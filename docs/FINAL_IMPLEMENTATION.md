# DiaCDSS final implementation

Source paths below refer to the December major-project implementation under `src/`. The earlier [technical report](TECHNICAL_REPORT.md) documents the conference-era archive, which used a different release layout. The December implementation should not be attributed retroactively to the conference manuscript.

## API and persistence

| Workflow | Entry points |
|---|---|
| Prediction and interpretation | `POST /predict`, `/explain`, `/predictive-what-if`, `/recommendations` |
| Causal analysis | `POST /causal/ate`, `/causal/cate`, `/causal/counterfactual`; `GET /causal/summary`, `/causal/clusters`, `/causal/refutation` |
| Registry and outcomes | `GET /patients`, `GET /stats`, `POST /patients/{patient_id}/outcome` |
| Model management | `GET /models`, `GET /retrain/status`, `POST /retrain/trigger`, version comparison, promotion and rollback |

FastAPI exposes request schemas in its local OpenAPI UI. SQLAlchemy persists patients, prediction and outcome records, versions, settings and audit events in SQLite by default. The dashboard login is a client-side demo gate. The API and its CORS settings require a security review before any broader use.

## Reproduce locally

Use Python 3.11 and an isolated environment. Execute from a disposable checkout because training writes artifacts under `src/models/` and seeding writes registry state. Use only the synthetic CSV and generated or trusted local artifacts.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location src
..\.venv\Scripts\python.exe train_models.py
..\.venv\Scripts\python.exe seed_db.py
..\.venv\Scripts\python.exe train_causal.py
..\.venv\Scripts\python.exe api.py
```

Open `http://127.0.0.1:8001/docs` for the API. To view the dashboard, serve `src/` in a second terminal with `python -m http.server 8080 --bind 127.0.0.1` from that directory and open `http://127.0.0.1:8080/dashboard.html`. The HTML uses browser CDN dependencies. Its demo login values are synthetic placeholders and can be filled from the UI. The API launcher was changed to bind to loopback for local review.

Training must precede seeding because seeding copies fitted classifier and clustering artifacts into `models/v1/` and records the frozen holdout. Generate causal artifacts separately before exercising the causal views. Create a local `.env` from `.env.example` only if you need environment settings. Leave Gemini unconfigured for local checks. Database overrides can be set in the shell before running the Python scripts.

These commands were checked against the source, not executed. Archive databases, installed dependencies, logs, credentials and serialized models were excluded. No clinical records were used and no external inference was invoked.

## Evidence and limits

- The v1 simulated holdout has 840 rows. Random Forest's recorded ROC-AUC was 0.7341, with a separate archived bootstrap interval of 0.6967–0.7708. Gradient Boosting recorded 0.7302 (interval 0.6946–0.7664). The differences do not establish superiority.
- The supplied v1 subgroup audit reports recall of 0.5986 for female-coded and 0.4961 for male-coded groups (420 each). ROC-AUC was 0.6149 for the under-45 group (156), compared with 0.7421 and 0.7891 in the two older age bands. These are descriptive synthetic-data audit results, not an assessment of clinical fairness.
- The causal layer estimates binary add-on contrasts, adjusting for nine baseline covariates and the other four drug-presence indicators. Cross-fitted AIPW uses five folds and records 400 bootstrap repetitions. EconML fits one X-Learner per drug category over the full cohort; cluster views aggregate estimates. Insulin's archived ATE was +0.043031 (95% interval −0.001257 to +0.093708). The interval crosses zero. Effects depend on identification assumptions, and the data provide no known clinical ground truth.
- DoWhy placebo-treatment, random-common-cause and subset checks use a separate propensity-weighting estimator. They do not validate the primary AIPW estimates. SHAP and predictive input edits describe model behavior.
- The synthetic lifecycle experiment reused the same holdout. The v2 and v3 metadata have matching data hashes, row counts and metrics. Their recorded promotion is a tolerance-gate result. Cluster IDs can shift on retraining, while causal summaries are stored separately.

## Source reconciliation

The December ZIP supplied the current application modules, dashboard, JSX and tests. Demo login literals were replaced, SQLAlchemy was added to the dependency list, and the local API launcher was restricted to loopback. The existing dataset matched the ZIP after normalizing line endings. Existing model reports and figures remain historical artifacts. Archive maintenance and blackbook experiment scripts were kept outside the application import. The release does not contain the ZIP, presentation, manuscript or new data/model binaries.

The existing [source manifest](SOURCE_MANIFEST.json) describes the earlier publication, before this replacement. It does not provide checksums for the December files. Review checks covered changed Python syntax, Markdown references, selected credential patterns, dataset dimensions and labels, and archived v1–v3 metric consistency. No runtime test result is claimed.
