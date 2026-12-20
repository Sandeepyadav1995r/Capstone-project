
# Capstone Project

End-to-end data pipeline covering synthetic dataset generation, cleaning, validation, auditing, and downstream modeling preparation.

## Project Structure

```text
Capstone-project/
├── data/
│   ├── cleaned/               # Cleaned CSV and JSON outputs
│   ├── generate_data.py       # Deterministic generator (seed=2026)
│   ├── anomaly_truth.csv
│   ├── customers.csv
│   ├── golden_set.json
│   ├── help_center.json
│   ├── interactions.csv
│   ├── orders.csv
│   ├── restaurants.csv
│   └── tickets.csv
├── src/
│   ├── cleaning.py            # Cleaning & normalization logic
│   └── validate_data.py       # Schema, duplicate, null & FK checks
├── scripts/
│   └── partA_clean_audit.py   # Unified runner for Part A cleaning & audit
└── reports/
    ├── partA_audit_raw.txt    # Captured console output
    └── partA_data_audit.md    # Formatted audit report

Part A Audit Highlights
Datasets covered: 6 CSVs (anomaly_truth.csv, customers.csv, interactions.csv, orders.csv, restaurants.csv, tickets.csv) and 2 JSONs (golden_set.json with 16 items, help_center.json with 18 items).

Deduplication: orders.csv deduplicated from 12,400 raw rows (400 duplicates) to 12,000 unique order_id rows.

Foreign keys: orders.csv.customer_id -> customers.csv.customer_id and orders.csv.restaurant_id -> restaurants.csv.restaurant_id both have 0 orphan rows.

Retained nulls in orders.csv: distance_km (480), prep_time_min (360), rider_load (360), and weather (240) — kept for planned handling in modeling/feature engineering.

Schema caveats: interactions.csv uses ['user_id', 'restaurant_id', 'rating'] (no interaction_id or customer_id), and tickets.csv has no customer_id.

Leakage note: Audit refund_issued in orders.csv carefully before training downstream models.

 (Part B)
  Predictive Modeling (ETA, Cancellation Risk & PyTorch Challenger)

Predictive modeling pipeline covering leak-free preprocessing, cost-weighted classification, threshold tuning, explainability, neural challenger comparison, and model cards.

### Scripts
- `scripts/partB_eta.py` — Delivery ETA regression pipeline (`models/eta_pipeline.joblib`)
- `scripts/partB_cancel.py` — Cancellation risk classification with leak-free preprocessing, 5-fold cross-validation, pruned tree Gini verification, out-of-fold cost threshold tuning, and SHAP additivity checks (`models/cancel_pipeline.joblib`, `models/cancel_threshold.json`)
- `scripts/partB_neural.py` — Stage 3 PyTorch `CancelMLP` challenger (He initialization, hidden `BatchNorm1d` before `ReLU`, weighted `BCEWithLogitsLoss`, Adam, `ReduceLROnPlateau`, early stopping, checkpoint reload verification) saved as `models/cancel_mlp.pt`

### How to Run (PowerShell)
Run from the repository root (`D:\capstone project\Capstone-project`):

```powershell
$env:PYTHONPATH="."
python scripts\partB_eta.py
python scripts\partB_cancel.py
python scripts\partB_neural.py


# Part C — Customer Intelligence

Customer analytics and intelligence pipeline built on top of the cleaned datasets and Part B modeling outputs.

### Scripts
- `scripts/partC_intelligence.py` — Customer intelligence pipeline (`reports/partC_customer_intelligence.md`)

### How to Run (PowerShell)
Run from the repository root (`D:\capstone project\Capstone-project`):

```powershell
$env:PYTHONPATH="."
python scripts\partC_intelligence.py


## Part D — RAG Support Assistant, Guardrails & Evaluation

Retrieval-augmented support assistant pipeline featuring a local/cosine index builder, prompt suite, input/output guardrails, and evaluation reporting.

### Scripts & Components
- `scripts/partD_build_index.py` — Builds the 128-dim cosine index (`help_center_cosine`, 18 docs) with a local fallback when `chromadb` is unavailable
- `scripts/partD_support_assistant.py` — Full Part D evaluation suite generating `reports/partD_support_assistant.md`
- `scripts/partD_assistant.py` — Starter/draft support assistant script
- `guardrails/input_guard.py` — Keyword and regex prompt-injection/safety checks
- `guardrails/output_guard.py` — PII (email, phone, card) and link masking
- `prompts/` — Triage (zero-shot and few-shot), RAG answer, and judge rubric prompt templates

### How to Run (PowerShell)
Run from the repository root (`D:\capstone project\Capstone-project`):

```powershell
$env:PYTHONPATH="."
python scripts\partD_build_index.py
python scripts\partD_support_assistant.py
## Part E — Serving, MLOps & Final Verification

End-to-end serving, monitoring, drift detection, packaging, and API verification layer for `Capstone-project`.

### Components
- `app/main.py` — FastAPI inference service and health/validation endpoints
- `src/features.py` — Shared feature engineering (`build_features`) embedded in saved `joblib` pipelines
- `mlops/pipeline_gates.py` — Release and quality gates
- `mlops/monitoring.py` — Structured logging and `MetricsRegistry`
- `mlops/drift.py` — KS and PSI drift detection
- `tests/api_checks.py` — 5-row offline/API parity, `422` schema validation, and prompt-injection refusal checks
- `Dockerfile`, `.dockerignore`, `requirements.txt` — Containerization and CPU-PyTorch dependency setup
- `docs/` — Model cards and Responsible AI documentation

### How to Run (PowerShell)
Run from the repository root (`D:\capstone project\Capstone-project`):

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="."

python -m py_compile tests\api_checks.py app\main.py src\features.py
python tests\api_checks.py
uvicorn app.main:app --reload