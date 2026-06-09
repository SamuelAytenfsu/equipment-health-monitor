# 🏭 Industrial Equipment Health Monitor

> An end-to-end machine learning project for real-time equipment anomaly detection and failure prediction — built with Python, Java, Streamlit, and scikit-learn using a real industry dataset.

---

## 📌 Project Overview

This project demonstrates a full data engineering and ML pipeline that ingests real industrial sensor data, trains multiple machine learning models, exposes a Java REST API backend, and delivers an interactive dashboard with an AI-powered chatbot — all deployed for free.

It is built to reflect real-world use cases in **predictive maintenance**, closely aligned with industries such as power, oil & gas, and manufacturing.

---

## 🗺️ Project Architecture

> *(See `roadmap.svg` in the root of this repo for the full visual)*

```
UCI AI4I 2020 Dataset (10,000 records)
        ↓
Data Pipeline (Python · pandas · ucimlrepo)
  ├── Data Ingestion
  ├── Data Cleaning
  └── Feature Engineering
        ↓
ML Models (scikit-learn)
  ├── Isolation Forest      → Unsupervised anomaly detection
  ├── Random Forest         → Binary failure prediction
  └── Gradient Boosting     → 5-class failure type classification
        ↓
Java Spring Boot REST API
  ├── GET /api/sensor-data
  └── GET /api/stats
        ↓
Streamlit Dashboard (Python UI)
  ├── KPI Cards
  ├── Interactive Charts (Plotly)
  ├── High Risk Records Table
  └── AI Chatbot (Claude API)
        ↓
Deployed: GitHub + Streamlit Cloud (Free)
```

---

## 📊 Dataset

**AI4I 2020 Predictive Maintenance Dataset** — UCI Machine Learning Repository

| Property | Value |
|---|---|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) |
| Records | 10,000 |
| Features | Air temp, process temp, rotational speed, torque, tool wear |
| Failure types | Tool Wear · Heat Dissipation · Power · Overstrain · Random |
| License | CC BY 4.0 (free to use) |

Citation:
```
AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020).
UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ · Java 17 |
| ML Models | scikit-learn (Isolation Forest, Random Forest, Gradient Boosting) |
| Data Processing | pandas · numpy · ucimlrepo |
| Dashboard UI | Streamlit · Plotly |
| Backend API | Java Spring Boot |
| AI Chatbot | Anthropic Claude API |
| IDE | VS Code |
| Deployment | GitHub · Streamlit Cloud (free) |

---

## 📁 Project Structure

```
equipment-health-monitor/
│
├── pipeline/
│   └── generate_data.py        # Downloads and prepares UCI dataset
│
├── ml/
│   ├── train_model.py          # Trains all 3 ML models
│   ├── data/
│   │   └── sensor_data.csv     # Processed dataset
│   └── models/
│       ├── isolation_forest.pkl
│       ├── random_forest.pkl
│       ├── gradient_boosting.pkl
│       ├── scaler.pkl
│       └── label_encoder.pkl
│
├── backend/
│   ├── pom.xml
│   └── src/main/java/com/healthmonitor/
│       ├── HealthMonitorApp.java
│       └── SensorController.java
│
├── dashboard/
│   └── app.py                  # Streamlit dashboard + AI chatbot
│
├── requirements.txt
├── roadmap.svg
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Java 17+ ([Temurin](https://adoptium.net))
- VS Code
- Git

### 1 — Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/equipment-health-monitor.git
cd equipment-health-monitor
```

### 2 — Set up Python environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### 3 — Download and prepare the dataset

```bash
python pipeline/generate_data.py
```

### 4 — Train the ML models

```bash
python ml/train_model.py
```

### 5 — Start the Java API

```bash
cd backend
./mvnw spring-boot:run
# API running at http://localhost:8080
```

### 6 — Launch the dashboard

```bash
# From project root
streamlit run dashboard/app.py
```

Open your browser at `http://localhost:8501`

---

## 🤖 ML Models

### Isolation Forest
- Unsupervised anomaly detection
- Flags sensor readings that deviate from normal operating patterns
- No labeled data required for training

### Random Forest
- Binary classification: will this machine fail?
- 200 estimators with class balancing for imbalanced data
- Outputs failure probability score per record

### Gradient Boosting
- Multi-class classification: what type of failure?
- Predicts across 5 failure modes: Tool Wear, Heat Dissipation, Power, Overstrain, Random
- Provides actionable maintenance guidance

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service health check |
| GET | `/api/sensor-data` | Returns sensor records (default: 200, max: 10000) |
| GET | `/api/stats` | Returns failure summary statistics |

Example:
```bash
curl http://localhost:8080/api/stats
```

---

## 🌐 Deployment

### Deploy to Streamlit Cloud (free)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repo and set main file to `dashboard/app.py`
5. Click **Deploy** — you get a live public URL instantly

---

## 📸 Dashboard Features

- **KPI Cards** — total records, actual failures, AI-detected anomalies, high-risk count
- **Scatter Plot** — temperature vs rotational speed colored by failure type
- **Failure Breakdown** — horizontal bar chart of all 5 failure types
- **Risk Distribution** — histogram with adjustable risk threshold slider
- **Anomaly Overlay** — tool wear vs torque with anomalies highlighted
- **High Risk Table** — sortable records above your risk threshold
- **AI Chatbot** — ask natural language questions, answered using live data context
- **Sidebar Filters** — filter by machine type (L/M/H) and risk threshold

---

## 👤 Author

**Samuel (Phil) Aytenfsu**
Senior Data & AI Engineer · Microsoft Fabric Certified · 8+ Years Experience

- 🔗 [Portfolio](https://SamuelAytenfsu.github.io)
- 💼 [LinkedIn](https://linkedin.com/in/YOUR_LINKEDIN)
- 🐙 [GitHub](https://github.com/YOUR_USERNAME)

---

## 📄 License

This project is open source under the [MIT License](LICENSE).
Dataset licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) via UCI ML Repository.
