#!/usr/bin/env python
"""
Railway Delay Prediction Dashboard - Advanced Flask Backend
Supports: XGBoost/LightGBM ensemble + Qwen LLM for natural language queries
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import threading
import time

app = Flask(__name__, static_folder='static')
CORS(app)

# ============================================================
# GLOBAL STATE
# ============================================================
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(DASHBOARD_DIR)
MODEL_DIR = os.path.join(BASE_DIR, "railway_delay_output")
DATA_DIR = os.path.join(BASE_DIR, "indian-railways-predict-train-delay")
PREPROCESSOR_PATH = os.path.join(DASHBOARD_DIR, "preprocessors.pkl")

# Model state
xgb_model = None
lgb_model = None
metadata = None
FEATURE_COLS = None
CAT_COLS = None
NUM_COLS = None
encoders = {}
scaler = None

# LLM state (Ollama)
qwen_loaded = False
qwen_loading = False

# ============================================================
# LOAD TABULAR MODELS (at startup)
# ============================================================
def load_tabular_models():
    global xgb_model, lgb_model, metadata, FEATURE_COLS, CAT_COLS, NUM_COLS
    global encoders, scaler
    
    print("Loading tabular models and preprocessors...")
    
    # Load models
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(f"{MODEL_DIR}/xgboost_model.json")
    
    lgb_model = lgb.Booster(model_file=f"{MODEL_DIR}/lightgbm_model.txt")
    
    # Load metadata
    with open(f"{MODEL_DIR}/training_metadata.json") as f:
        metadata = json.load(f)
    
    FEATURE_COLS = metadata['feature_columns']
    CAT_COLS = metadata['categorical_columns']
    NUM_COLS = metadata['numerical_columns']
    
    # Fit (or load) encoders and scaler
    global encoders, scaler
    if os.path.exists(PREPROCESSOR_PATH):
        print("Loading saved preprocessors...")
        with open(PREPROCESSOR_PATH, "rb") as f:
            saved = pickle.load(f)
        encoders = saved["encoders"]
        scaler = saved["scaler"]
    else:
        print("Loading training data to fit preprocessors...")
        train_df = pd.read_csv(os.path.join(DATA_DIR, "ir_train.csv"), nrows=50000)

        # Fit encoders
        encoders = {}
        for col in CAT_COLS:
            le = LabelEncoder()
            train_df[col] = le.fit_transform(train_df[col].astype(str))
            encoders[col] = le

        # Fit scaler
        scaler = StandardScaler()
        train_df[NUM_COLS] = scaler.fit_transform(train_df[NUM_COLS])

        # Cache so the app can run without the full training CSV
        with open(PREPROCESSOR_PATH, "wb") as f:
            pickle.dump({"encoders": encoders, "scaler": scaler}, f)

    print("Tabular models ready!")

# ============================================================
# OLLAMA LLM INTEGRATION
# ============================================================
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "tinyllama:latest"  # Using the locally installed tinyllama (637MB, faster)

qwen_loaded = False
qwen_loading = False

def check_ollama():
    """Check if Ollama is running and model is available"""
    global qwen_loaded, qwen_loading
    
    if qwen_loaded or qwen_loading:
        return qwen_loaded
    
    qwen_loading = True
    try:
        import requests
        # Check if Ollama is running
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if r.status_code == 200:
            models = r.json().get('models', [])
            model_names = [m['name'] for m in models]
            if OLLAMA_MODEL in model_names:
                qwen_loaded = True
                qwen_loading = False
                print(f"Ollama connected - using model: {OLLAMA_MODEL}")
                return True
            else:
                print(f"Model {OLLAMA_MODEL} not found. Available: {model_names}")
        else:
            print("Ollama not responding")
    except Exception as e:
        print(f"Ollama check failed: {e}")
    
    qwen_loading = False
    return False

def query_ollama(prompt: str, max_tokens: int = 512, temperature: float = 0.7):
    """Query Ollama API for completion"""
    try:
        import requests
        
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9
            }
        }
        
        r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=120)
        if r.status_code == 200:
            data = r.json()
            response = data.get('response', '').strip()
            # Check if there's a thinking field (for reasoning models)
            thinking = data.get('thinking', '').strip()
            if not response and thinking:
                return thinking
            return response
        else:
            return f"Ollama error: {r.status_code} - {r.text}"
            
    except Exception as e:
        return f"Error querying Ollama: {str(e)}"

def query_ollama_chat(messages: list, max_tokens: int = 512, temperature: float = 0.7):
    """Query Ollama chat API"""
    try:
        import requests
        
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9
            }
        }
        
        r = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
        if r.status_code == 200:
            data = r.json()
            msg = data.get('message', {})
            # Qwen3.5 puts reasoning in 'thinking' field, actual response in 'content'
            content = msg.get('content', '').strip()
            thinking = msg.get('thinking', '').strip()
            # If content is empty but thinking has content, use thinking
            if not content and thinking:
                return thinking
            return content
        else:
            return f"Ollama chat error: {r.status_code} - {r.text}"
            
    except Exception as e:
        return f"Error querying Ollama chat: {str(e)}"

# ============================================================
# LOAD TRAIN DATABASE
# ============================================================
TRAIN_DB_PATH = os.path.join(DASHBOARD_DIR, "train_database.json")
with open(TRAIN_DB_PATH) as f:
    TRAIN_DATABASE = json.load(f)

# Create lookup dict
TRAIN_LOOKUP = {t['train_number']: t for t in TRAIN_DATABASE}

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def get_dropdown_options():
    """Extract unique values from training data for form dropdowns"""
    try:
        full_df = pd.read_csv(f"{DATA_DIR}/ir_train.csv", nrows=100000)
        options = {}
        for col in CAT_COLS:
            if col in full_df.columns:
                options[col] = sorted(full_df[col].dropna().unique().tolist())
        
        for col in NUM_COLS:
            if col in full_df.columns:
                options[f"{col}_min"] = float(full_df[col].min())
                options[f"{col}_max"] = float(full_df[col].max())
        
        # Add train list for selector
        options['trains'] = [
            {"number": t['train_number'], "type": t['train_type'], "zone": t['zone']}
            for t in TRAIN_DATABASE
        ]
        
        return options
    except Exception as e:
        print(f"Error loading dropdown options: {e}")
        return {}

# DROPDOWN_OPTIONS will be initialized after load_tabular_models() in main
DROPDOWN_OPTIONS = {}

def preprocess_input(input_dict):
    """Convert raw input dict to model-ready DataFrame"""
    df = pd.DataFrame([input_dict])[FEATURE_COLS].copy()
    
    for col in CAT_COLS:
        if col in encoders:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    
    df[NUM_COLS] = scaler.transform(df[NUM_COLS])
    return df

def predict_tabular(journey_data: dict):
    """Predict using XGBoost + LightGBM ensemble (calibrated, weighted blend)"""
    X = preprocess_input(journey_data)

    xgb_proba = float(xgb_model.predict_proba(X)[:, 1][0])
    lgb_proba = float(lgb_model.predict(X)[0])

    weights = (metadata or {}).get("ensemble_weights", {"xgb": 0.5, "lgb": 0.5})
    threshold = (metadata or {}).get("decision_threshold", 0.5)
    ensemble_proba = weights["xgb"] * xgb_proba + weights["lgb"] * lgb_proba
    prediction = "DELAYED" if ensemble_proba > threshold else "ON_TIME"

    return {
        "prediction": prediction,
        "delay_probability": round(ensemble_proba, 4),
        "xgb_probability": round(xgb_proba, 4),
        "lgb_probability": round(lgb_proba, 4),
        "confidence": "HIGH" if ensemble_proba > 0.8 or ensemble_proba < 0.2 else "MEDIUM",
        "model": "ensemble"
    }

def generate_qwen_prompt(journey_data: dict, tabular_result: dict = None):
    """Generate a prompt for Qwen to explain the prediction"""
    features_str = "\n".join([f"- {k}: {v}" for k, v in journey_data.items()])
    
    context = f"""You are an expert Indian Railways operations analyst. A user has asked for a delay prediction for the following journey:

Journey Details:
{features_str}

Tabular Model Prediction (XGBoost + LightGBM Ensemble):
- Prediction: {tabular_result['prediction'] if tabular_result else 'N/A'}
- Delay Probability: {tabular_result['delay_probability']*100:.1f}% if tabular_result else 'N/A'
- Confidence: {tabular_result['confidence'] if tabular_result else 'N/A'}

Please provide:
1. A clear, natural language explanation of the delay risk
2. Key factors driving this prediction
3. Practical recommendations for the passenger/operator
4. Any caveats or uncertainties

Keep it concise, practical, and conversational. Use bullet points for readability."""
    
    return context

def query_qwen(prompt: str, max_tokens: int = 512):
    """Query Ollama for completion"""
    if not check_ollama():
        return "Ollama not available. Make sure Ollama is running (ollama serve) and model 'qwen3.5:4b' is installed."
    
    # Use chat format for better results
    messages = [
        {"role": "system", "content": "You are an expert Indian Railways operations analyst specializing in train delay prediction and railway operations."},
        {"role": "user", "content": prompt}
    ]
    return query_ollama_chat(messages, max_tokens=max_tokens)

def query_qwen_completion(prompt: str, max_tokens: int = 512):
    """Query Ollama using completion API (simpler, for some cases)"""
    if not check_ollama():
        return "Ollama not available."
    return query_ollama(prompt, max_tokens=max_tokens)

# ============================================================
# ROUTES
# ============================================================
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/options')
def api_options():
    return jsonify(DROPDOWN_OPTIONS)

@app.route('/api/train/<int:train_number>')
def api_train_lookup(train_number):
    """Get typical characteristics for a train number"""
    if train_number in TRAIN_LOOKUP:
        train = TRAIN_LOOKUP[train_number]
        return jsonify({"success": True, "train": train})
    else:
        # Search for similar train numbers
        similar = [t for t in TRAIN_DATABASE if abs(t['train_number'] - train_number) < 10]
        return jsonify({
            "success": False, 
            "error": f"Train {train_number} not found",
            "similar": similar[:5]
        }), 404

@app.route('/api/trains/search')
def api_train_search():
    """Search trains by number, type, or zone"""
    query = request.args.get('q', '').lower()
    limit = int(request.args.get('limit', 50))
    
    if not query:
        return jsonify({"trains": []})
    
    results = []
    for t in TRAIN_DATABASE:
        if (query in str(t['train_number']) or 
            query in t['train_type'].lower() or 
            query in t['zone'].lower()):
            results.append({
                "number": t['train_number'],
                "type": t['train_type'],
                "zone": t['zone'],
                "zone_abbr": t['zone_abbr'],
                "source": t['source_station_category'],
                "destination": t['destination_station_category'],
                "distance_km": t['distance_km']
            })
            if len(results) >= limit:
                break
    
    return jsonify({"trains": results})

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        
        # Validate required fields
        missing = [col for col in FEATURE_COLS if col not in data]
        if missing:
            return jsonify({
                "error": f"Missing required fields: {missing[:10]}{'...' if len(missing) > 10 else ''}"
            }), 400
        
        # Run tabular prediction
        result = predict_tabular(data)
        
        return jsonify({
            "success": True,
            "result": result,
            "input": data
        })
    
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/qwen/explain', methods=['POST'])
def api_qwen_explain():
    """Get natural language explanation from Qwen"""
    try:
        data = request.get_json()
        journey_data = data.get('journey_data', {})
        tabular_result = data.get('tabular_result', None)
        
        prompt = generate_qwen_prompt(journey_data, tabular_result)
        explanation = query_qwen(prompt)
        
        return jsonify({
            "success": True,
            "explanation": explanation
        })
    
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/qwen/chat', methods=['POST'])
def api_qwen_chat():
    """General chat with Qwen about railways"""
    try:
        data = request.get_json()
        message = data.get('message', '')
        context = data.get('context', '')
        
        prompt = f"""Context: {context}

User Question: {message}

Answer as an expert Indian Railways analyst. Be concise and practical."""
        
        response = query_qwen(prompt, max_tokens=256)
        
        return jsonify({
            "success": True,
            "response": response
        })
    
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/qwen/status')
def api_qwen_status():
    # Check Ollama status on each request
    ollama_ok = check_ollama()
    return jsonify({
        "loaded": ollama_ok,
        "loading": qwen_loading,
        "model": OLLAMA_MODEL,
        "backend": "Ollama",
        "ollama_url": OLLAMA_BASE_URL
    })

@app.route('/api/model-info')
def api_model_info():
    return jsonify({
        "xgb_metrics": metadata.get('xgb_metrics', {}),
        "lgb_metrics": metadata.get('lgb_metrics', {}),
        "ensemble_metrics": metadata.get('ensemble_metrics', {}),
        "high_confidence": metadata.get('high_confidence', {}),
        "calibrated_accuracy_ceiling": metadata.get('calibrated_accuracy_ceiling', None),
        "ensemble_weights": metadata.get('ensemble_weights', {}),
        "decision_threshold": metadata.get('decision_threshold', 0.5),
        "feature_count": len(FEATURE_COLS),
        "categorical_features": CAT_COLS,
        "numerical_features": NUM_COLS,
        "training_time_seconds": metadata.get('training_time_seconds', 0),
        "train_samples": metadata.get('train_samples', 0),
        "val_samples": metadata.get('val_samples', 0)
    })

@app.route('/api/feature-importance')
def api_feature_importance():
    importance_df = pd.DataFrame({
        'feature': FEATURE_COLS,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    return jsonify(importance_df.to_dict('records'))

@app.route('/api/project-info')
def api_project_info():
    return jsonify({
        "name": "Indian Railways Train Delay Prediction",
        "description": "An AI system that predicts whether a train will be delayed by more than 15 minutes using historical data from Indian Railways.",
        "dataset": {
            "name": "Indian Railways Train Delay Dataset",
            "size": "~1.5M journeys, 337MB",
            "features": len(FEATURE_COLS) if FEATURE_COLS else 0,
            "target": "is_delayed (binary: delay > 15 min)",
            "source": "Kaggle / Indian Railways open data"
        },
        "models": {
            "tabular_ensemble": {
                "type": "XGBoost + LightGBM (weighted average)",
                "metrics": metadata.get('ensemble_metrics', {}) if metadata else {},
                "features": f"{len(FEATURE_COLS) if FEATURE_COLS else 0} engineered features including train, route, weather, infrastructure, rolling stock, and operational factors"
            },
            "llm": {
                "type": f"{OLLAMA_MODEL} via Ollama (local)",
                "purpose": "Natural language explanations, Q&A, reasoning about predictions"
            }
        },
        "approach": "Gradient boosting on tabular data + LLM for interpretability",
        "performance": {
            "ensemble_auc": round(metadata.get('ensemble_metrics', {}).get('auc', 0), 4),
            "accuracy": round(metadata.get('ensemble_metrics', {}).get('accuracy', 0), 4),
            "precision": round(metadata.get('ensemble_metrics', {}).get('precision', 0), 4),
            "recall": round(metadata.get('ensemble_metrics', {}).get('recall', 0), 4),
            "f1": round(metadata.get('ensemble_metrics', {}).get('f1', 0), 4),
            "high_confidence_coverage": round(metadata.get('high_confidence', {}).get('coverage', 0), 4),
            "high_confidence_accuracy": round(metadata.get('high_confidence', {}).get('accuracy', 0), 4)
        },
        "feature_categories": {
            "train_identity": ["train_number", "train_type", "year", "month", "day_of_week", "departure_hour"],
            "schedule": ["is_weekend", "is_night_departure", "is_peak_hour", "is_festival_season", "scheduled_travel_hours", "num_scheduled_stops"],
            "route_infrastructure": ["season", "zone", "zone_abbr", "source_station_category", "destination_station_category", "distance_km", "track_doubled", "is_hdn_route", "psr_count", "is_circular_route"],
            "traction": ["traction_type", "is_electrified"],
            "weather_seasonal": ["is_monsoon_season", "is_fog_risk", "fog_risk_score", "zone_fog_index", "zone_congestion_index", "season_severity_score"],
            "rolling_stock": ["loco_age_years", "coach_age_years", "has_lhb_coaches", "is_rake_shared", "maintenance_score"],
            "operations": ["seat_utilisation_pct", "is_overloaded", "late_incoming_rake", "is_special_train", "route_historical_ontime_pct"]
        }
    })

# ============================================================
# MAIN
# ============================================================
def init_dropdown_options():
    global DROPDOWN_OPTIONS
    DROPDOWN_OPTIONS = get_dropdown_options()
    print(f"Loaded {len(DROPDOWN_OPTIONS.get('trains', []))} trains for selector")

if __name__ == '__main__':
    load_tabular_models()
    init_dropdown_options()
    
    print("=" * 60)
    print("RAILWAY DELAY PREDICTION DASHBOARD - ADVANCED")
    print("=" * 60)
    print(f"Tabular models: XGBoost + LightGBM Ensemble")
    print(f"LLM: {OLLAMA_MODEL} via Ollama ({OLLAMA_BASE_URL})")
    print(f"Ensemble AUC: {metadata.get('ensemble_metrics', {}).get('auc', 'N/A')}")
    print("=" * 60)
    print("Starting server at http://localhost:5000")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)