# 🛡️ FraudShield AI – Enterprise Credit Card Fraud Intelligence Platform

> Real-time fraud detection powered by Machine Learning, Deep Learning, Graph Intelligence, and RAG-based compliance explanations.

**Author:** Roshan Peeter Jacob  
**Version:** 1.0  
**Domain:** FinTech / Risk Analytics / Artificial Intelligence

---

## Overview

FraudShield AI is an enterprise-grade platform designed to detect, explain, and monitor credit card fraud in real time. It combines multiple AI paradigms to minimize financial losses while maintaining regulatory compliance.

### Key Capabilities

| Capability | Technology |
|-----------|-----------|
| **ML Models** | Logistic Regression, Random Forest, XGBoost |
| **Deep Learning** | ANN (classifier), Autoencoder (anomaly detection) |
| **Graph Intelligence** | GNN-based fraud ring detection |
| **Real-Time Scoring** | Kafka streaming with <200ms latency |
| **Explainability** | SHAP feature attributions + reason codes |
| **Compliance** | RAG pipeline with policy-grounded explanations |
| **Monitoring** | Drift detection, MLflow tracking, live dashboard |

### Performance Targets

- **Recall ≥ 90%** – Catch the vast majority of fraud
- **Precision ≥ 85%** – Minimize false positives
- **Latency < 200ms** – Real-time scoring

---

## Project Structure

```
fraudshield-ai-enterprise/
├── config/config.yaml          # Master configuration
├── data/                       # Raw, processed, drift, graph data
├── notebooks/
│   ├── eda.ipynb               # Exploratory Data Analysis
│   ├── ml_models.ipynb         # ML model training & evaluation
│   ├── dl_models.ipynb         # ANN + Autoencoder
│   ├── graph_model.ipynb       # GNN fraud ring detection
│   └── rag_pipeline.ipynb      # RAG compliance assistant
├── src/
│   ├── data/                   # Ingestion, preprocessing
│   ├── features/               # Feature engineering
│   ├── models/                 # ML/DL models, trainer, predictor
│   ├── graph/                  # Graph builder, GNN model
│   ├── rag/                    # Document loader, RAG chain
│   ├── monitoring/             # Drift detection, metrics
│   ├── api/                    # FastAPI endpoints
│   ├── streaming/              # Kafka producer/consumer
│   └── utils/                  # Logger, config, SHAP, helpers
├── models/                     # Trained model artifacts
├── mlruns/                     # MLflow tracking
├── dashboard/app.py            # Streamlit monitoring dashboard
├── tests/                      # Unit tests
├── docs/architecture.md        # System architecture
├── docker-compose.yml          # Full-stack deployment
├── Dockerfile
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Dataset

Download the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in `data/raw/`.

### 3. Run Notebooks (Recommended Order)

1. **`eda.ipynb`** – Explore the dataset
2. **`ml_models.ipynb`** – Train Logistic Regression, Random Forest, XGBoost
3. **`dl_models.ipynb`** – Train ANN and Autoencoder
4. **`graph_model.ipynb`** – Build graph and train GNN
5. **`rag_pipeline.ipynb`** – Set up RAG compliance assistant

### 4. Start the API

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

### 6. Full Stack with Docker

```bash
docker-compose up -d
```

This starts Kafka, ChromaDB, MLflow, the API, and the dashboard.

---

## API Reference

### `POST /predict`

Score a single transaction.

**Request:**
```json
{
  "transaction_features": {
    "V1": -1.35, "V2": -0.07, "V3": 2.53,
    "...": "...",
    "V28": -0.19,
    "Amount": 149.62,
    "Time": 0.0
  }
}
```

**Response:**
```json
{
  "fraud_probability": 0.0234,
  "risk_level": "MINIMAL",
  "alert": false,
  "latency_ms": 12.5
}
```

### `POST /predict/batch`

Score multiple transactions in one call.

### `GET /health`

Returns platform health status and model loading state.

---

## Architecture

See [docs/architecture.md](docs/architecture.md) for detailed component diagrams and data flows.

---

## Testing

```bash
pytest tests/ -v
```

---

## Dataset

**Credit Card Fraud Detection Dataset** (Kaggle, 2013)

- 284,807 transactions over 2 days
- 28 PCA-transformed features (V1–V28) + Amount + Time
- Binary target: 0 = legitimate, 1 = fraud
- Highly imbalanced: ~0.17% fraud rate

---

## Technology Stack

| Layer | Technologies |
|-------|-------------|
| ML / DL | scikit-learn, XGBoost, TensorFlow/Keras |
| Graph | PyTorch, PyTorch Geometric, NetworkX |
| RAG | LangChain, ChromaDB, OpenAI, sentence-transformers |
| API | FastAPI, Pydantic, uvicorn |
| Streaming | Apache Kafka |
| MLOps | MLflow, Evidently |
| Dashboard | Streamlit, Plotly |
| Infra | Docker, Docker Compose |

---

## License

This project is for educational and research purposes.
