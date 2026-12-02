# YantraDrishti — Backend Service

FastAPI backend and machine learning inference engine for the YantraDrishti predictive maintenance digital twin platform.

---

## Architecture Overview

```text
backend/
├── app/
│   ├── api/
│   │   ├── anomalies.py             # Isolation Forest anomaly detection API (/api/v1/anomalies/detect)
│   │   ├── explanations.py          # Global SHAP feature importance API (/api/v1/explanations/feature-importance)
│   │   ├── machines.py              # Machine registration, query, and machine prediction history routes
│   │   └── predictions.py           # RUL inference, history, and local SHAP explanation routes
│   ├── core/
│   │   └── config.py                # Environment configuration (DATABASE_URL, MODEL_ARTIFACT_PATH)
│   ├── db/
│   │   ├── base.py                  # DeclarativeBase SQLAlchemy 2.x class
│   │   └── session.py               # Engine creation, SessionLocal, get_db dependency, init_db()
│   ├── models/
│   │   └── machine.py               # MachineModel SQLAlchemy ORM model ('machines' table)
│   ├── repositories/
│   │   └── machine_repository.py    # Database query operations and exception handling
│   ├── schemas/
│   │   ├── machine.py               # Strict Pydantic v2 schemas for asset telemetry and state
│   │   └── prediction.py            # Strict Pydantic v2 schemas for RUL prediction requests/responses
│   ├── services/
│   │   ├── anomaly_service.py       # Stateless Isolation Forest anomaly detection service
│   │   ├── explanation_service.py   # Lazy SHAP TreeExplainer service & global importance loader
│   │   ├── feature_service.py       # Canonical 46-feature extraction service
│   │   └── inference_service.py     # RUL model loading, verification, and prediction service
│   └── main.py                      # FastAPI application entrypoint with lifespan DB initialization
├── requirements.txt                 # Exact pinned backend dependencies
└── test_*.py                        # Standalone unit and integration test suites
```

---

## Database Persistence (Day 4)

The backend uses **SQLAlchemy 2.x** with a dedicated Repository pattern separating API routes from database operations.

### Supported Databases

1. **Production / Local Development:** PostgreSQL with `psycopg2-binary`.
2. **Automated Testing / CI:** In-memory SQLite (`sqlite:///:memory:`) using `StaticPool` for isolated, fast execution without external infrastructure dependencies.

### Database Configuration

Environment variables should be placed in a `.env` file at the repository root:

```env
# Production / Local PostgreSQL
# Format: postgresql+psycopg2://<user>:<password>@<host>:<port>/<database>
DATABASE_URL=postgresql+psycopg2://username:password@localhost:5432/yantradrishti

# Or SQLite In-Memory for Testing
# DATABASE_URL=sqlite:///:memory:

# Optional: Path to trained ML model artifact (relative to repository root)
# MODEL_ARTIFACT_PATH=ml/models/rul_baseline.joblib
```

> [!IMPORTANT]
> `DATABASE_URL` must be explicitly configured. To prevent insecure defaults, the application does not hardcode fallback credentials; if `DATABASE_URL` is missing, an actionable `ConfigurationError` is raised.

### Table Schema (`machines`)

| Column | Type | Constraints / Description |
|---|---|---|
| `id` | Integer | Primary key, autoincrement |
| `machine_id` | String(128) | Unique, indexed, not null |
| `source_dataset` | String(64) | Dataset identifier (e.g. `NASA_CMAPSS_FD001`) |
| `engine_id` | Integer | Indexed, not null |
| `cycle` | Integer | Monitored cycle number, not null |
| `operating_settings` | JSON | Exactly `setting_1`, `setting_2`, `setting_3` |
| `sensors` | JSON | Monitored sensor channels (`sensor_01` .. `sensor_21`) |
| `predicted_rul_cycles` | Float | Nullable predicted RUL |
| `anomaly_score` | Float | Nullable anomaly score |
| `health_status` | String(32) | Asset health status enum (`unknown`, `normal`, `warning`, `critical`) |
| `replay_status` | String(32) | Replay status enum (`idle`, `running`, `paused`, `completed`) |
| `sequence_number` | Integer | Sequence index in telemetry replay |
| `replay_timestamp` | DateTime(tz) | Timestamp of replay cycle |
| `created_at` | DateTime(tz) | Server default UTC timestamp |
| `updated_at` | DateTime(tz) | Server default UTC timestamp with auto-update |

### Migrations & Table Initialization

- **Development / Testing:** Tables are initialized during FastAPI application startup inside the `lifespan` handler via `init_db()` in `backend/app/db/session.py`. Connection errors are cleanly logged as warnings without hiding code errors.
- **Production:** Production deployments should execute schema migrations via Alembic.

---

## Setup & Local Execution

### 1. Prerequisites

- Python 3.12+
- PostgreSQL 14+ (optional for local testing; SQLite in-memory is supported for tests)

### 2. Environment Setup

```bash
# From repository root:
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt
```

### 3. PostgreSQL Database Setup (Local)

If running PostgreSQL locally:

```bash
# Create database
createdb yantradrishti

# Configure environment from repository template
cp .env.example .env
# Edit DATABASE_URL in .env with your local PostgreSQL credentials:
# DATABASE_URL=postgresql+psycopg2://username:password@localhost:5432/yantradrishti
```

### 4. Running the Backend Server

```bash
# From repository root:
uvicorn app.main:app --app-dir backend --reload --port 8000

# Or from backend/ directory:
cd backend
uvicorn app.main:app --reload --port 8000
```

Interactive documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## API Endpoints

### Machine Asset Management

| Method | Endpoint | Description | Status Codes |
|---|---|---|---|
| `POST` | `/api/v1/machines` | Register an industrial machine asset | 201, 409, 422, 503 |
| `GET` | `/api/v1/machines` | List all registered machines | 200, 503 |
| `GET` | `/api/v1/machines/{machine_id}` | Retrieve specific machine by ID | 200, 404, 503 |

### Machine Learning Inference & Explainability

| Method | Endpoint | Description | Status Codes |
|---|---|---|---|
| `POST` | `/api/v1/predictions/rul` | Predict Remaining Useful Life (RUL) and persist history | 200, 422, 503, 500 |
| `GET` | `/api/v1/predictions/history` | Retrieve paginated prediction history (`skip`, `limit`) | 200, 503 |
| `GET` | `/api/v1/machines/{machine_id}/predictions` | Retrieve prediction history for a registered machine | 200, 404, 503 |
| `GET` | `/api/v1/predictions/{prediction_id}/explanation` | Compute local SHAP explanation for a persisted prediction | 200, 404, 422, 503, 500 |
| `GET` | `/api/v1/explanations/feature-importance` | Return verified global SHAP feature importance (46 features) | 200, 503 |
| `POST` | `/api/v1/anomalies/detect` | Detect anomalous telemetry using Day 5 Isolation Forest | 200, 422, 503, 500 |

### Anomaly Detection Notes (Day 7)

- **Endpoint:** `POST /api/v1/anomalies/detect` (stateless; accepts the same canonical 46-feature `RULPredictionRequest` JSON payload as `POST /api/v1/predictions/rul`).
- **Response (`AnomalyDetectionResponse`):**
  - `machine_id`, `anomaly_score`, `is_anomaly`, `threshold`, `score_direction`, `model_name`, `model_version`, `detection_status`, `interpretation_note`.
- **Score & Threshold Semantics:**
  - `anomaly_score = -model.decision_function(frame)` where **higher score means more anomalous** (negative values are normal inliers; values strictly `> threshold` (`0.0`) set `is_anomaly = true`).
  - `anomaly_score` is **not** a calibrated probability and **does not confirm an actual machine failure**.
- **Environment Override:** Set `ANOMALY_MODEL_ARTIFACT_PATH` to override the default `ml/models/anomaly_isolation_forest.joblib` artifact path.
- **Compatibility Note:** `ml/models/anomaly_isolation_forest.joblib` was serialized with `scikit-learn==1.6.1` and loads in the `1.7.1` runtime with `InconsistentVersionWarning`s; inference matches Day 5 validation outputs.

### SHAP Explainability Notes (Day 6)

- **Local Explanations (`GET /api/v1/predictions/{prediction_id}/explanation`):**
  - Uses `shap.TreeExplainer` lazily initialized against the production Random Forest RUL model (`ml/models/rul_baseline.joblib`) and validates exact 46-feature `feature_snapshot` order and additivity (`expected_value + sum(shap_values) == model_prediction` within `1e-4` tolerance).
  - Response fields include `prediction_id`, `predicted_rul`, `model_name`, `model_version`, `expected_value`, `base_value`, `feature_contributions` (all 46 features), `top_positive_contributors`, `top_negative_contributors`, `reconstruction_check`, and `explanation_method`.
  - **Interpretation:** SHAP values quantify how each feature shifts the model's predicted RUL relative to `expected_value` (`increases_predicted_rul`, `decreases_predicted_rul`, or `neutral`). They explain model behavior and **do not establish physical causality**.
- **Global Importance (`GET /api/v1/explanations/feature-importance`):**
  - Reads the verified Day 6 ML global SHAP importance JSON artifact (configurable via `GLOBAL_SHAP_IMPORTANCE_PATH` or `ml/metrics/day6_shap_importance.json`).
  - Returns HTTP `503 Service Unavailable` if the verified artifact is not yet present rather than fabricating values.

### System Health

| Method | Endpoint | Description | Status Codes |
|---|---|---|---|
| `GET` | `/` | API root metadata | 200 |
| `GET` | `/api/v1/health` | Service health status | 200 |

---

## Running the Automated Test Suite

All tests run cleanly with isolated in-memory SQLite and mock/real ML models without requiring external services:

```bash
# Run complete pytest suite from repository root:
pytest -v backend

# Or run individual test suites:
python backend/test_machine_schema.py
python backend/test_prediction_schema.py
python backend/test_feature_service.py
python backend/test_inference_service.py
python backend/test_prediction_api.py
python backend/test_database.py
```
