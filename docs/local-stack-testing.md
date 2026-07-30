# Local stack testing — Sentinel backend

Practical guide to bring up Docker Compose, generate offline XGBoost evaluation artifacts, and verify the new persistence / analytics / dashboard endpoints.

This document is for local development. It does not change production deploy behavior.

---

## Recommendation on where this lives

- Keep this file in `docs/` and **commit it** (do not put it in `.gitignore`).
- Root `README.md` stays the product overview / quick start.
- `docsAgent/` stays the product/business bible for the agent.
- Operational how-tos belong in `docs/` so both you and Cursor can find them.

---

## Prerequisites

- Docker Desktop running
- Project root: `ProgettoFrodi`
- Dataset for evaluation/training: `data/creditcard.csv` (gitignored; must exist locally)
- Trained XGBoost artifact: `models/xgb_sentinel_v1.pkl`

---

## 1. Start the infrastructure

From the project root:

```powershell
docker-compose up --build
```

Expected services:

| Service | URL / port |
|---------|------------|
| Backend API | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| FastHTML dashboard | http://localhost:5000 and/or http://localhost:8000/dashboard/ |
| PostgreSQL | localhost:5432 |

Smoke-check:

- http://localhost:8000/
- http://localhost:8000/docs

Stop stack (when done):

```powershell
docker-compose down
```

---

## 2. Verify API endpoints before evaluation

Open or call:

- http://localhost:8000/api/stats
- http://localhost:8000/api/analytics/recent
- http://localhost:8000/api/evaluation/xgb

Expected initially:

- `/api/stats` → JSON with totals (often zeros) and database health
- `/api/analytics/recent` → `{ "items": [] }` if no predictions yet
- `/api/evaluation/xgb` → `"status": "unavailable"` until the offline artifact exists

That fallback is intentional.

---

## 3. Generate the XGBoost evaluation artifact

Run inside the backend container (preferred, Docker-consistent):

```powershell
docker-compose exec backend python scripts/evaluate_xgb_model.py
```

Success creates:

```text
models/xgb_evaluation_v1.json
```

Then re-check:

- http://localhost:8000/api/evaluation/xgb

Expect `"status": "ready"` plus:

- precision / recall / f1
- roc_auc / pr_auc
- confusion_matrix
- threshold_analysis
- shap_summary
- roc_curve / pr_curve

### If `shap` is missing in the container

Symptom:

```text
ModuleNotFoundError: No module named 'shap'
```

Temporary fix:

```powershell
docker-compose exec backend pip install shap
docker-compose exec backend python scripts/evaluate_xgb_model.py
```

Permanent fix: ensure `shap` is installed via `requirements.txt` in the backend Docker image, then rebuild:

```powershell
docker-compose up --build
```

### Host Python (optional, not preferred)

Only if you intentionally use a local venv:

```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
python scripts/evaluate_xgb_model.py
```

---

## 4. Populate operational analytics (simulation producer)

Send scenario batches through FastAPI (persisted in PostgreSQL):

```powershell
docker-compose exec backend python scripts/simulate_api_pipeline.py --scenario zero-day --events 5
docker-compose exec backend python scripts/simulate_api_pipeline.py --scenario coarse-fraud --events 5
docker-compose exec backend python scripts/simulate_api_pipeline.py --scenario known-pattern --events 5
```

Then verify:

- http://localhost:8000/api/stats
- http://localhost:8000/api/analytics/recent

Expect:

- `total_predictions` increasing
- `recent_runs` populated
- recent decisions with `decision`, scores, scenario metadata

Simulation run API (also used by the script):

- `POST /api/v1/simulation-runs`
- `POST /api/v1/simulation-runs/{run_id}/complete`
- `POST /api/v1/predict`

---

## 5. Verify the FastHTML dashboard

Open:

- http://localhost:8000/dashboard/
- and/or http://localhost:5000/

Check:

1. **Enterprise snapshot** — totals, alerts, blocked, DB status, recent decisions / runs  
   (backed by `/api/stats` and `/api/analytics/recent`)
2. **XGBoost evaluation** — holdout metrics, confusion matrix, threshold trade-off, ROC/PR, SHAP  
   (backed by `/api/evaluation/xgb`)
3. **Live stream** — existing HTMX feed and latest analysis

Design rule: dashboard widgets consume **reusable backend APIs**, so the external Astro frontend can reuse the same contracts.

---

## 6. Minimal end-to-end checklist

```powershell
# 1) Start
docker-compose up --build

# 2) Fallback check (browser or curl)
# GET http://localhost:8000/api/evaluation/xgb

# 3) Offline evaluation artifact
docker-compose exec backend python scripts/evaluate_xgb_model.py

# 4) Ready check
# GET http://localhost:8000/api/evaluation/xgb

# 5) Operational data
docker-compose exec backend python scripts/simulate_api_pipeline.py --scenario zero-day --events 5

# 6) Analytics + UI
# GET http://localhost:8000/api/stats
# GET http://localhost:8000/api/analytics/recent
# open http://localhost:8000/dashboard/
```

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `shap` import error | missing dep in image/venv | `pip install shap` then rebuild image for permanence |
| evaluation `unavailable` | no `models/xgb_evaluation_v1.json` | run `evaluate_xgb_model.py` |
| empty recent predictions | no simulate/predict traffic | run `simulate_api_pipeline.py` |
| DB unavailable / simulation 503 | Postgres not up or `DATABASE_URL` wrong | `docker-compose ps`, check `db` service |
| dashboard empty panels | artifact or DB empty | complete steps 3–4 above |

Useful:

```powershell
docker-compose ps
docker-compose logs backend --tail 100
docker-compose logs db --tail 50
```

---

## Key scripts / contracts

| Path / endpoint | Role |
|-----------------|------|
| `scripts/evaluate_xgb_model.py` | Offline XGB metrics + SHAP → JSON artifact |
| `scripts/simulate_api_pipeline.py` | Scenario producer → FastAPI → DB |
| `GET /api/stats` | Operational aggregates |
| `GET /api/analytics/recent` | Recent persisted decisions |
| `GET /api/evaluation/xgb` | Offline evaluation artifact for UI / Astro |
| `POST /api/v1/predict` | Inference via `FraudWrapper.predict_all()` + persistence |
