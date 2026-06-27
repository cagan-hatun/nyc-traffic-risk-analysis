# NYC Traffic Risk Analysis 

ML-powered traffic risk analysis and route safety advisory system for New York City.

> **Related Repositories:**
> [Backend (Spring Boot)](https://github.com/cagan-hatun/nyc-traffic-backend) |
> [Frontend (React PWA)](https://github.com/cagan-hatun/nyc-traffic-frontend)

## Overview

Analyzed 368K+ NYC collision records (2022–2026) to build a real-time route
risk scoring system with interactive heatmap, 90-day forecasting and citizen
incident reporting.

## ML Results

| Model | Metric | Score |
|-------|--------|-------|
| Random Forest | F1 Score | **0.755** (67% above baseline) |
| Prophet | MAPE | **13.1%** |
| K-Means | k | **3** (Low / Medium / High risk) |

## 🏗️ System Architecture

```
React (PWA)  ←→  Spring Boot (8080)  ←→  FastAPI (8000)
                        ↕
                   PostgreSQL
```

**External APIs:** TomTom (traffic) · Open-Meteo (weather) ·
OSRM (routing) · Nominatim (geocoding) · Stadia Maps (tiles)

## ML Pipeline

```
NYC Open Data (368K records)
    ↓
Data Preprocessing (COVID period & missing data removed)
    ↓
Grid Creation (3,408 cells, ~445×390m)
    ↓
EPDO Severity Score (5×Death + 1×Injury)
    ↓
PCA-Weighted Danger Score (0–100)
    ↓
K-Means Clustering (k=3, Silhouette: 0.256)
    ↓
SMOTE + Random Forest Classification (F1: 0.755)
    ↓
Prophet Time Series Forecasting (MAPE: 13.1%, 90-day projection)
    ↓
Wang Formula Route Risk Scoring
```

## Repository Structure

```
├── api/                    → FastAPI entry point
├── src/                    → ML service (Python)
│   ├── risk_score.py       → Wang formula & route scoring
│   ├── grid_utils.py       → Grid creation & Point-in-Polygon
│   └── prophet_model.py    → Time series forecasting
├── notebooks/
│   └── 01_eda_clean.ipynb  → Full EDA & model training notebook
├── data/                   → Processed datasets & visualizations
├── .env.example            → Environment variable template
└── .gitignore
```

## Setup

### Requirements
- Python 3.10+

### Installation

```bash
git clone https://github.com/cagan-hatun/nyc-traffic-risk-analysis.git
cd nyc-traffic-risk-analysis

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API keys

uvicorn api.main:app --reload --port 8000
```

### Environment Variables

```
TOMTOM_API_KEY=your_key
```

## Dataset

Raw collision data is not included due to file size. Download from:

[NYC Open Data — Motor Vehicle Collisions](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95)

Place the CSV file in `data/` and run `notebooks/01_eda_clean.ipynb`.

## Tech Stack

**ML:** Python · scikit-learn · Prophet · pandas · NumPy · SMOTE

**Backend:** Java 21 · Spring Boot · PostgreSQL · JWT

**Frontend:** React · MapLibre GL · Recharts · PWA

**APIs:** TomTom · Open-Meteo · OSRM · Nominatim · Stadia Maps

## Academic

Işık University — Management Information Systems Capstone Project (2026)

Grade: **AA** | Advisor: Dr. Öğr. Üyesi Gülsüm Çiğdem Çavdaroğlu