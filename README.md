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

* `sentinel_backend`: A FastAPI server that orchestrates the ML pipeline (Cleaning -> Graph Analysis -> Prediction).

* `sentinel_frontend`: A responsive dashboard built with FastHTML for real-time data visualization.

* `sentinel_db`: A PostgreSQL instance for persistent storage of analysis results.

```mermaid
graph TD
    subgraph Client ["Client Side (Browser)"]
        UI[FastHTML Dashboard]
    end

    subgraph Backend ["sentinel_backend (FastAPI)"]
        Main[app/main.py]
        
        subgraph Logic ["src/ (Core Logic)"]
            FE[FeatureEngineer]
            SG[SentinelGraph]
            FD[FraudDetector]
        end
    end

    subgraph Database ["sentinel_db (PostgreSQL)"]
        DB[(Analysis Results)]
    end

    %% Flusso Dati
    UI -- "1. Upload CSV" --> Main
    Main -- "2. Clean Data" --> FE
    FE -- "Cleaned DF" --> SG
    SG -- "3. Build Graph & Extract Features" --> SG
    SG -- "PageRank/Clustering" --> FE
    FE -- "4. Merge Features" --> Main
    Main -- "5. Prediction" --> FD
    FD -- "Anomaly Scores" --> Main
    Main -- "6. Return JSON Results" --> UI
    Main -.-> DB
```

---

## 📄 API at a Glance

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/analyze` | `POST` | Analyzes a CSV file and returns the top 10 suspicious records. |
| `/api/stats` | `GET` | Returns global engine statistics and metrics. |
| `/` | `GET` | System health check (Status: Online). |

---


## 📚 Full Documentation
For in-depth details regarding the architecture, class logic, and customization, please refer to the [**DOCUMENTATION.md**](./DOCUMENTATION.md).

---

## 🛠️ Tech Stack
* **Backend**: `FastAPI`
* **Analisi**: `NetworkX`, `Scikit-Learn`
* **Data**: `Pandas`, `NumPy`
* **Frontend**: `Astro` (Decoupled)