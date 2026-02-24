# FraudShield AI – System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FraudShield AI Platform                       │
├─────────────────┬──────────────────┬────────────────────────────────┤
│   Data Layer    │  Intelligence    │   Serving Layer                │
│                 │     Layer        │                                │
│  ┌───────────┐  │  ┌────────────┐  │  ┌──────────┐  ┌───────────┐ │
│  │ Raw CSV   │──│─▶│ ML Models  │──│─▶│ REST API │  │ Dashboard │ │
│  │ Kafka     │  │  │ DL Models  │  │  │ /predict │  │ Streamlit │ │
│  └───────────┘  │  │ GNN        │  │  └──────────┘  └───────────┘ │
│       │         │  └────────────┘  │       │                       │
│       ▼         │       │          │       ▼                       │
│  ┌───────────┐  │  ┌────────────┐  │  ┌──────────┐               │
│  │ Preprocess│  │  │ Risk Score │  │  │ Kafka    │               │
│  │ Features  │  │  │ SHAP       │  │  │ Consumer │               │
│  │ SMOTE     │  │  │ RAG        │  │  └──────────┘               │
│  └───────────┘  │  └────────────┘  │                              │
├─────────────────┴──────────────────┴────────────────────────────────┤
│                     Monitoring & MLOps                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │ MLflow   │  │ Evidently│  │ Metrics  │  │ Auto-Retrain     │   │
│  │ Tracking │  │ Drift    │  │ Store    │  │ Pipeline         │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Data Layer (`src/data/`)

| Component | File | Responsibility |
|-----------|------|----------------|
| Ingestion | `ingestion.py` | Load CSV, validate schema, save processed |
| Preprocessing | `preprocessing.py` | Missing values, scaling, SMOTE, train/test split |
| Feature Engineering | `features/engineering.py` | Time features, amount transforms, interactions |

**Flow:** Raw CSV → Validation → Cleaning → Feature Engineering → Scaling → SMOTE → Train/Test

### 2. Intelligence Layer (`src/models/`, `src/graph/`)

#### ML Models (`ml_models.py`)
- **Logistic Regression** – Baseline linear model with balanced class weights
- **Random Forest** – Ensemble of 200 trees with depth limit
- **XGBoost** – Gradient boosting with `scale_pos_weight` for imbalance

#### DL Models (`dl_models.py`)
- **ANN** – 3-layer network (128→64→32) with dropout + batch norm, trained with class weighting
- **Autoencoder** – Trained on legitimate-only data; fraud = high reconstruction error

#### Graph Model (`graph/`)
- **Builder** – Constructs similarity graph from PCA features
- **Community Detection** – Greedy modularity for fraud ring identification
- **GAT** – Graph Attention Network with multi-head attention for node classification

### 3. Risk Scoring (`models/predictor.py`)

For each transaction:
```
Input Features → Scaler → Model → Probability → Risk Level → Alert Decision
                                     │
                                     ├── < 0.3  → MINIMAL
                                     ├── < 0.7  → LOW
                                     ├── < 0.9  → MEDIUM
                                     └── ≥ 0.9  → HIGH (+ alert)
```

### 4. Explainability (`src/utils/explainability.py`)

- **SHAP KernelExplainer** for model-agnostic explanations
- Outputs top-N feature attributions + reason codes per prediction
- Stored alongside predictions for audit trail

### 5. RAG Compliance Assistant (`src/rag/`)

```
User Query / Fraud Alert
        │
        ▼
┌─────────────────┐    ┌──────────────┐    ┌──────────────┐
│ Embedding Model │───▶│   ChromaDB   │───▶│ Top-K Chunks │
│ (MiniLM-L6-v2) │    │ Vector Store │    │  Retrieved   │
└─────────────────┘    └──────────────┘    └──────┬───────┘
                                                   │
                                                   ▼
                                    ┌──────────────────────┐
                                    │ LLM (GPT-3.5-turbo)  │
                                    │ + Compliance Prompt   │
                                    └──────────┬───────────┘
                                               │
                                               ▼
                                    Compliance Explanation
                                    + Policy References
                                    + Recommended Actions
```

### 6. Streaming Architecture (`src/streaming/`)

```
Transaction Source                      Fraud Detection
      │                                      │
      ▼                                      ▼
┌──────────┐    ┌───────────────┐    ┌──────────────┐
│ Producer │───▶│ Kafka Topic   │───▶│  Consumer    │
│          │    │ transactions  │    │ (scoring)    │
└──────────┘    └───────────────┘    └──────┬───────┘
                                            │
                                            ▼
                                    ┌───────────────┐
                                    │ Kafka Topic   │
                                    │ predictions   │
                                    └───────────────┘
```

- **Latency target:** <200ms per transaction
- **Consumer group:** `fraud_detector` for horizontal scaling

### 7. API Layer (`src/api/`)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check + model status |
| `/predict` | POST | Single transaction scoring |
| `/predict/batch` | POST | Batch scoring |

### 8. Monitoring (`src/monitoring/`)

- **Evidently** for feature/target drift detection
- **MLflow** for experiment tracking and model registry
- **Custom metrics** tracking (precision, recall, F1, AUC-PR, FPR)

### 9. Dashboard (`dashboard/app.py`)

Streamlit-based dashboard with 5 views:
1. **Overview** – Transaction stats, distributions
2. **Real-Time Monitor** – Live scoring interface
3. **Model Performance** – Metrics comparison, PR curves
4. **Data Drift** – Evidently drift reports
5. **Transaction Lookup** – Individual transaction inspection

## Deployment

Fully containerized via Docker Compose:
- Kafka + Zookeeper (streaming)
- ChromaDB (vector store)
- MLflow (experiment tracking)
- FraudShield API (FastAPI + uvicorn)
- Dashboard (Streamlit)

## Technology Stack

| Category | Technology |
|----------|-----------|
| ML | scikit-learn, XGBoost, imbalanced-learn |
| DL | TensorFlow/Keras |
| Graph | PyTorch, PyG (torch-geometric), NetworkX |
| RAG | LangChain, ChromaDB, sentence-transformers, OpenAI |
| API | FastAPI, uvicorn, Pydantic |
| Streaming | Apache Kafka (confluent-kafka) |
| MLOps | MLflow |
| Monitoring | Evidently |
| Dashboard | Streamlit, Plotly |
| Infra | Docker, Docker Compose |
