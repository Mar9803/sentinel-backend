# 🛡️ SentinelGraph AI - Fraud Detection Engine

**SentinelGraph** is a personal project inspired by a real-time fraud detection ecosystem engineered for scalability, modularity, and high-precision anomaly detection. The system integrates **Static Rules**, **Graph Theory**, **Supervised / Unsupervised Machine Learning**, and a **Docker-orchestrated** stack to identify complex fraudulent patterns in financial transaction streams.

This repository is the **backend** (FastAPI + ML engine), intended for deployment on **Render**. A separate Astro portfolio (`mio-portfolio`) consumes these APIs / embeds the FastHTML dashboard.

---

## 📖 Table of Contents
1. [System Design & Architecture](#-system-design--architecture)
2. [Key Components](#key-components)
3. [Orchestration & Deployment](#-orchestration--deployment)
4. [Detection Pipeline: The Hybrid Approach](#-detection-pipeline-the-hybrid-approach)
5. [Tech Stack](#-tech-stack)
6. [Performance & Metric Strategy](#-performance--metric-strategy)
7. [Roadmap & Future Developments](#-roadmap--future-developments)

---

## 🏗️ System Design & Architecture

Designed following **MLOps** best practice, SentinelGraph keeps a strict decoupling between:

- **Serving / inference** (online decisions)
- **Persistence / analytics** (audit trail & operational KPIs)
- **Offline evaluation** (model quality metrics for XGBoost)
- **UI clients** (FastHTML dashboard + external Astro frontend)

> **Note on diagrams:** detailed Mermaid schemas belong in this document (architecture depth). The root `README.md` stays a short overview and links here for the full picture.

### Current architecture (implemented)

This is the pipeline that runs today: simulation / clients call FastAPI; inference goes through `FraudWrapper.predict_all()`; results are persisted in PostgreSQL; dashboard widgets and Astro reuse the same API contracts.

```mermaid
flowchart LR
    simulator[PythonSimulator] --> api[FastAPI]
    astro[AstroPortfolio] --> api
    fasthtml[FastHTMLDashboard] --> api

    api --> wrapper[FraudWrapper]
    wrapper --> rules[StaticRules]
    wrapper --> xgb[XGBoost]
    wrapper --> anomaly[IsolationForest_AE]

    wrapper --> decision[PASS_ALERT_BLOCK]
    decision --> db[(PostgreSQL)]

    evalJob[evaluate_xgb_model] --> artifact[xgb_evaluation_json]
    artifact --> evalApi["/api/evaluation/xgb"]

    db --> statsApi["/api/stats"]
    db --> recentApi["/api/analytics/recent"]
    statsApi --> fasthtml
    recentApi --> fasthtml
    evalApi --> fasthtml
    statsApi --> astro
```

### Target architecture (aspirational)

The diagram below is the **north-star** MLOps shape (Champion-Challenger orchestration, richer graph enrichment on every online path, deeper ensemble). Parts of it already exist as modules; the full orchestration is not yet the default online path.

```mermaid
graph TD
    User((User)) --> Dashboard[FastHTML_Dashboard]
    Dashboard --> API[FastAPI_Backend]

    subgraph CoreEngine [Core_Engine]
    API --> Rules[Static_Rules]
    API --> Graph[Graph_Intelligence]
    API --> DB[(PostgreSQL)]
    end

    Rules --> Orchestrator{Champion_Challenger}
    Graph --> Orchestrator

    subgraph MLEnsemble [ML_Ensemble]
    Orchestrator --> IF[Isolation_Forest]
    Orchestrator --> XGB[XGBoost]
    Orchestrator --> AE[Autoencoders]
    end

    IF --> Result[Final_Fraud_Score]
    XGB --> Result
    AE --> Result
    Result --> Dashboard
```

---

## ⚙️ Key Components

**1. Backend (FastAPI):** Async inference and analytics surface. Validates payloads with Pydantic, calls `FraudWrapper.predict_all()`, and persists decisions when `DATABASE_URL` is available.

**2. ML Wrapper Layer:** Unified inference entrypoint in `src/engine/wrapper.py`. FastAPI never talks to raw sklearn pipelines. Flow: static rules → XGBoost → unsupervised anomaly scorers → `PASS` / `ALERT` / `BLOCK`.

**3. Persistence Layer (PostgreSQL):** Operational source of truth for `simulation_runs`, `transactions`, `predictions`, and `model_scores`. Powers `/api/stats` and `/api/analytics/recent`.

**4. Offline Evaluation Store:** Script `scripts/evaluate_xgb_model.py` writes holdout metrics (confusion matrix, Precision/Recall/F1, ROC/PR, threshold analysis, SHAP) to a JSON artifact consumed by `/api/evaluation/xgb`.

**5. Simulation Producer:** `scripts/simulate_api_pipeline.py` is no longer the “center” of the system. It creates a simulation run, POSTs transactions to `/api/v1/predict`, and completes the run — a lightweight enterprise-style ingestion path.

**6. Graph Engine (NetworkX):** Topological features (PageRank, clustering, …) used especially on the batch `/analyze` CSV path and as part of the broader intelligence layer.

**7. Dashboard (FastHTML):** Live stream + **Enterprise snapshot** (DB-backed) + **XGBoost evaluation** panel. Designed **API-first** so the external Astro frontend can reuse the same contracts.

**8. External Frontend (Astro):** Separate repository. Embeds or calls this backend; CORS allows local Astro and GitHub Pages origins.

---

## 🚀 Orchestration & Deployment

The stack is containerized for reproducible local runs; the API is intended for **Render** in production.

#### Docker services
- `backend`: Python FastAPI + ML workload
- `frontend`: FastHTML / Uvicorn dashboard service
- `db`: PostgreSQL 16 with a persistent volume

#### Local verification
See [`docs/local-stack-testing.md`](docs/local-stack-testing.md) for the full smoke-test checklist (Compose up, evaluation artifact, simulation runs, dashboard checks).

---

## 📈 Detection Pipeline: The Hybrid Approach

SentinelGraph does not rely on a single point of failure. Online scoring uses layered defense through the wrapper.

### Online inference (current)

```mermaid
flowchart TD
    tx[Transaction_JSON] --> parse[Schema_Validation]
    parse --> wall1[Wall1_StaticRules]
    wall1 -->|critical_hit| block1[BLOCK_ml_bypassed]
    wall1 -->|clear| wall2[Wall2_XGBoost]
    wall2 -->|score_ge_threshold| block2[BLOCK]
    wall2 -->|below_threshold| wall3[Wall3_Anomaly]
    wall3 --> decide[PASS_or_BLOCK]
    block1 --> persist[(PostgreSQL_Audit)]
    block2 --> persist
    decide --> persist
```

* **Wall 1 — Deterministic heuristics:** velocity check, impossible travel, high-risk amount. Critical hits short-circuit and bypass ML.
* **Wall 2 — Supervised (XGBoost):** pattern specialist on labeled historical fraud; risk threshold currently aligned with the wrapper.
* **Wall 3 — Unsupervised anomaly:** Isolation Forest (+ autoencoder path in the anomaly scorer) for zero-day style deviations.

### Parallel data paths (current)

| Path | Role | Primary outputs |
|------|------|-----------------|
| Simulation / live predict | Serving | Decisions + DB audit trail |
| Offline XGBoost evaluation | Model quality | Confusion matrix, F1/Recall/Precision, ROC/PR, SHAP, thresholds |
| Batch `/analyze` CSV | Graph + IF-oriented analysis | Risk distribution / suspicious rows |

### Graph enrichment (module + batch path)

For batch CSV analysis, the system can rebuild a similarity graph and inject structural features:

* **PageRank:** hubs of influence / suspicious connectivity
* **Clustering coefficient:** local density, coordinated rings

Full graph enrichment on every single-transaction online call remains part of the **target** architecture rather than the default lightweight predict path.

---

## 🛠️ Tech Stack
* **Language**: Python 3.11+
* **API Framework**: `FastAPI` (async I/O)
* **ML & Analytics**: `Scikit-Learn`, `XGBoost`, `NumPy`, `Pandas`, `SHAP`
* **Network Science**: `NetworkX`
* **Persistence**: `PostgreSQL` + `psycopg2`
* **UI/UX**: `FastHTML`, Tailwind CSS, HTMX
* **Infrastructure**: `Docker`, `Docker Compose`
* **External Frontend**: `Astro` (separate repository)

---

## 📊 Performance & Metric Strategy

In fraud detection, **accuracy is a vanity metric** under severe class imbalance. SentinelGraph separates:

1. **Operational analytics** (live / simulated traffic in PostgreSQL): volumes, alerts, blocks, recent decisions.
2. **Offline model evaluation** (holdout artifact for XGBoost): scientific quality of the supervised wall.

Primary metrics:

* **Precision / Recall / F1** — balance customer friction (FP) vs missed fraud (FN)
* **PR-AUC** — especially relevant under imbalance
* **ROC-AUC** — ranking quality across thresholds
* **Threshold analysis** — explicit FP vs FN trade-off
* **SHAP (XGBoost)** — explainability of the supervised wall

Dashboard narrative:

* Operations tell **what the engine is doing now**
* Evaluation tells **whether XGBoost is trustworthy**
* Business copy reminds that **false negatives burn money**; raw accuracy does not.

---

## 🗺️ Roadmap & Future Developments

* **Closer to the target diagram:** richer Champion-Challenger orchestration and deeper online graph enrichment.
* **Real-time streaming:** Kafka / Redis streams for high-throughput ingestion.
* **Broader XAI:** SHAP/LIME beyond the current XGBoost offline panel.
* **Astro productization:** more native widgets in the portfolio consuming `/api/stats`, `/api/analytics/recent`, `/api/evaluation/xgb`.
* **Training / experiment tracking:** versioned datasets, MLflow-style comparison, cost-sensitive threshold policies in production.
