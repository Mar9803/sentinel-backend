# 🛡️ SentinelGraph AI - Fraud Detection Engine

![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688?style=flat&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph--Enriched-blueviolet)
![License](https://img.shields.io/badge/license-MIT-green)

**SentinelGraph** is an advanced analytical engine that merges **Static rules**, **Network analysis** and **Machine Learning** to identify anomalies within massive financial datasets. 

---

### 🚀 Quick Start with Docker
The entire stack (Backend, Frontend, and Database) is orchestrated via Docker Compose for a consistent environment.

1. **Clone & Enter**
```bash
   git clone [https://github.com/Mar9803/sentinel-backend.git](https://github.com/Mar9803/sentinel-backend.git)
   cd sentinel-backend
```

2. **Launch the Stack**

```bash
   docker-compose up --build
```
3. **Access the Services**

* **Frontend Dashboard**: `http://localhost:5000` (Powered by FastHTML)
* **API Backend**: `http://localhost:8000`
* **API Documentation**: `http://localhost:8000/docs` (Swagger UI)

4. **Local testing guide**: see [`docs/local-stack-testing.md`](docs/local-stack-testing.md) for Docker smoke tests, evaluation artifacts, simulation runs, and dashboard checks.
---

## 🏗️ System Architecture

The project is divided into three main containers:

* `sentinel_backend`: FastAPI server for online inference (`FraudWrapper`), analytics APIs, and persistence.
* `sentinel_frontend`: FastHTML dashboard (live stream + enterprise snapshot + XGBoost evaluation panels).
* `sentinel_db`: PostgreSQL for transactions, predictions, model scores, and simulation runs.

This repo is the **backend** (Render-ready). The personal blog/portfolio (**Astro**, separate repo) consumes these APIs / embeds the dashboard.

```mermaid
flowchart LR
    clients[Simulator_Astro_FastHTML] --> api[FastAPI]
    api --> wrapper[FraudWrapper]
    wrapper --> db[(PostgreSQL)]
    eval[Offline_XGB_Eval] --> api
    db --> api
    api --> ui[Dashboard_and_Blog]
```

For **current vs target** architecture diagrams and the full hybrid-wall narrative, see [**DOCUMENTATION.md**](./DOCUMENTATION.md).

---

## 📄 API at a Glance

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Health check. |
| `/api/v1/predict` | `POST` | Single-transaction inference via `FraudWrapper` + optional DB audit. |
| `/api/stats` | `GET` | Operational aggregates (predictions, alerts, runs, DB health). |
| `/api/analytics/recent` | `GET` | Recent persisted decisions. |
| `/api/evaluation/xgb` | `GET` | Offline XGBoost metrics (F1/Recall/ROC/SHAP/thresholds). |
| `/api/v1/simulation-runs` | `POST` | Start a simulation batch run. |
| `/api/v1/simulation-runs/{id}/complete` | `POST` | Complete a simulation run. |
| `/analyze` | `POST` | Batch CSV analysis (graph + legacy detector path). |
| `/dashboard/` | `GET` | FastHTML live dashboard (also `/dashboard/embed` for Astro). |

---

## 📚 Full Documentation
Architecture depth, current/target Mermaid schemas, and metric strategy: [**DOCUMENTATION.md**](./DOCUMENTATION.md).  
Local Docker smoke tests: [`docs/local-stack-testing.md`](docs/local-stack-testing.md).

---

## 🛠️ Tech Stack
* **Backend**: `FastAPI`, `Pydantic`, `PostgreSQL`
* **ML**: `XGBoost`, `Scikit-Learn`, `SHAP`, `NetworkX`
* **Data**: `Pandas`, `NumPy`
* **Dashboard**: `FastHTML` / HTMX
* **Frontend**: `Astro` (decoupled portfolio)