# Rail-Ripple

An AI-powered **Indian Railways train delay prediction dashboard** that combines a high-accuracy gradient-boosting ensemble with a local LLM for natural-language explanations, all running on your own machine.

## Features

- **Predict** – Enter journey details (or pick a real train from the built-in database of 6,290 trains) and get a delay probability from the XGBoost + LightGBM ensemble, shown on an animated gauge with the top contributing risk factors.
- **Compare Models** – Side-by-side comparison of the tabular ensemble and the local LLM's independent analysis.
- **Chat** – Ask the local Ollama model anything about railway operations, train delays, or the current prediction (context-aware).
- **Live Trains** – Searchable, filterable table of 6,290 real trains aggregated from the training dataset; one click fills the prediction form.
- **Project Info** – Architecture, metrics, feature list and usage notes.

## Architecture

```
Browser (HTML/CSS/JS)
        │  REST (JSON)
        ▼
Flask backend (dashboard/app.py, port 5000)
        ├── /api/predict        → XGBoost + LightGBM ensemble (40 features)
        ├── /api/qwen/explain   → Ollama /api/chat (explains the prediction)
        ├── /api/qwen/chat      → Ollama /api/chat (general Q&A)
        ├── /api/train/<number> → train profile lookup (train_database.json)
        └── /api/trains/search  → search trains by number/name/type/zone
        │
        ▼  HTTP
Ollama server (localhost:11434) → local LLM (default: tinyllama:latest)
```

### Tabular ensemble

- **XGBoost** + **LightGBM**, blended with validation-tuned weights (XGBoost 0.44 / LightGBM 0.56).
- 40 engineered features covering train type, zone, season/weather, route, infrastructure, rolling-stock age, maintenance and operational factors.
- **No class weighting**: unweighted log-loss training keeps probabilities calibrated, so a 0.5 threshold is optimal for accuracy.
- Preprocessing: `LabelEncoder` per categorical feature + `StandardScaler` for numeric features, fitted on the full training set by `train_railway_delay.py` and exported to `dashboard/preprocessors.pkl`.

### Model performance & limits

Evaluated on a held-out, stratified 300,000-journey validation split:

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9232** |
| Accuracy | **86.25%** |
| Precision | 89.05% |
| Recall | 92.20% |
| F1 | 0.9060 |
| Log loss | 0.3104 |
| High-confidence accuracy (p < 0.2 or p > 0.8) | **94.55%** on 70.7% of journeys |

**Why accuracy caps around 86%:** the model is well calibrated — the expected accuracy of a perfect Bayes classifier on these probabilities (`E[max(p, 1−p)]`) is ~86.1%. The remaining ~14% of journeys are intrinsically ambiguous given the available features. Experiments with a higher-capacity LightGBM (255 leaves), target encoding of train/date, and derived interaction features produced no improvement (AUC stayed ~0.922). Predicting `delay_minutes` explains only ~50% of its variance (RMSE ~47 min), confirming substantial irreducible noise. The train-only columns `delay_minutes` and `primary_delay_cause` would leak the target and are not available at prediction time, so they are never used.

Retrain everything (models, metadata, preprocessors, test submission) with:

```bash
python train_railway_delay.py
```

### Local LLM (Ollama)

- Default model: `tinyllama:latest` (set by `OLLAMA_MODEL` in `dashboard/app.py`; switch to e.g. `qwen3.5:4b` if you have it pulled).
- No data leaves your machine. No API keys required.
- If the model returns a reasoning `thinking` field instead of `content` (e.g. Qwen3.5), the backend falls back to it automatically.

## Project Structure

```
.
├── dashboard/
│   ├── app.py                  # Flask backend + inference + Ollama client
│   ├── preprocessors.pkl       # Cached encoders/scaler (fitted on training sample)
│   ├── train_database.json     # 6,290 aggregated train profiles
│   └── static/
│       ├── index.html
│       ├── styles.css
│       └── script.js
├── railway_delay_output/
│   ├── xgboost_model.json
│   ├── lightgbm_model.txt
│   ├── training_metadata.json
│   └── ...                     # feature importance, sample submission
├── indian-railways-predict-train-delay/
│   ├── ir_test.csv
│   ├── ir_sample_submission.csv
│   └── ...                     # ir_train.csv is NOT in git (see Data note)
├── train_railway_delay.py      # Training script
├── predict_delay.py            # CLI prediction helper
├── run_inference.py            # Inference / submission generator
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Prerequisites

- Python 3.11+ (tested on 3.15)
- [Ollama](https://ollama.com/) installed and running locally
- A model pulled, e.g. TinyLlama:

```bash
ollama pull tinyllama
ollama serve
```

> Keep `ollama serve` running in a terminal before starting the dashboard.

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the dashboard

```bash
cd dashboard
python app.py
```

Open **http://localhost:5000** in your browser.

## Data note

The raw training file `indian-railways-predict-train-delay/ir_train.csv` is **~321 MB** and exceeds GitHub's 100 MB per-file limit, so it is excluded via `.gitignore`.

The app still runs without it because the fitted preprocessors are committed in `dashboard/preprocessors.pkl`. To re-fit them from scratch, download the dataset (Indian Railways delay dataset, e.g. from Kaggle) and place `ir_train.csv` in `indian-railways-predict-train-delay/`, then delete `dashboard/preprocessors.pkl` and restart the app.

## Configuration

Edit the constants at the top of `dashboard/app.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `tinyllama:latest` | Model tag to use for explanations/chat |

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Run ensemble prediction on 40 journey features |
| POST | `/api/qwen/explain` | Explain a prediction with the local LLM |
| POST | `/api/qwen/chat` | Chat with the local LLM (optional journey context) |
| GET | `/api/qwen/status` | Ollama connectivity + model status |
| GET | `/api/model-info` | Model metrics and feature metadata |
| GET | `/api/feature-importance` | Feature importance scores |
| GET | `/api/project-info` | Project overview for the info tab |
| GET | `/api/train/<number>` | Lookup a real train profile |
| GET | `/api/trains/search?q=...` | Search the train database |
