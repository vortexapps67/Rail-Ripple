#!/usr/bin/env python
"""
Run inference with trained railway delay models
Usage: python run_inference.py
"""

import os
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import json
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ============================================================
# LOAD MODELS & PREPROCESSING
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "railway_delay_output")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "dashboard", "preprocessors.pkl")

# Load models
xgb_model = xgb.XGBClassifier()
xgb_model.load_model(os.path.join(MODEL_DIR, "xgboost_model.json"))

lgb_model = lgb.Booster(model_file=os.path.join(MODEL_DIR, "lightgbm_model.txt"))

# Load metadata
with open(os.path.join(MODEL_DIR, "training_metadata.json")) as f:
    metadata = json.load(f)

FEATURE_COLS = metadata['feature_columns']
CAT_COLS = metadata['categorical_columns']
NUM_COLS = metadata['numerical_columns']
WEIGHTS = metadata.get('ensemble_weights', {'xgb': 0.5, 'lgb': 0.5})
THRESHOLD = metadata.get('decision_threshold', 0.5)

# Load the encoders/scaler exported by train_railway_delay.py
if os.path.exists(PREPROCESSOR_PATH):
    with open(PREPROCESSOR_PATH, "rb") as f:
        saved = pickle.load(f)
    encoders = saved["encoders"]
    scaler = saved["scaler"]
    print("Loaded saved preprocessors.")
else:
    print("Preprocessors not found - fitting on training data sample...")
    train_df = pd.read_csv(
        os.path.join(BASE_DIR, "indian-railways-predict-train-delay", "ir_train.csv"),
        nrows=50000,
    )
    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        encoders[col] = le
    scaler = StandardScaler()
    train_df[NUM_COLS] = scaler.fit_transform(train_df[NUM_COLS])
    print("Preprocessors ready!")

# ============================================================
# PREPROCESS FUNCTION
# ============================================================
def preprocess_input(input_dict):
    """Convert raw input dict to model-ready DataFrame"""
    df = pd.DataFrame([input_dict])[FEATURE_COLS].copy()
    
    # Encode categorical
    for col in CAT_COLS:
        if col in encoders:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    
    # Scale numerical
    df[NUM_COLS] = scaler.transform(df[NUM_COLS])
    
    return df

# ============================================================
# PREDICTION FUNCTION
# ============================================================
def predict_delay(journey_data: dict):
    """
    Predict if a train will be delayed (>15 min)
    
    Args:
        journey_data: Dict with all features listed in metadata['feature_columns']
        
    Returns:
        Dict with prediction and probabilities
    """
    # Preprocess
    X = preprocess_input(journey_data)
    
    # Get probabilities from both models
    xgb_proba = float(xgb_model.predict_proba(X)[:, 1][0])
    lgb_proba = float(lgb_model.predict(X)[0])
    
    # Weighted ensemble (weights tuned on validation)
    ensemble_proba = WEIGHTS["xgb"] * xgb_proba + WEIGHTS["lgb"] * lgb_proba
    prediction = "DELAYED" if ensemble_proba > THRESHOLD else "ON_TIME"
    
    return {
        "prediction": prediction,
        "delay_probability": round(ensemble_proba, 4),
        "xgb_probability": round(xgb_proba, 4),
        "lgb_probability": round(lgb_proba, 4),
        "confidence": "HIGH" if ensemble_proba > 0.8 or ensemble_proba < 0.2 else "MEDIUM"
    }

# ============================================================
# EXAMPLE USAGE
# ============================================================
if __name__ == "__main__":
    # Example 1: High-risk journey (monsoon, late incoming rake)
    journey1 = {
        "train_number": 12536,
        "train_type": "Superfast Express",
        "departure_date": "2024-07-15",
        "year": 2024,
        "month": 7,
        "day_of_week": 0,
        "departure_hour": 7,
        "is_weekend": 0,
        "is_night_departure": 0,
        "is_peak_hour": 1,
        "is_festival_season": 0,
        "season": "Monsoon",
        "zone": "North Western Railway (NWR)",
        "zone_abbr": "NWR",
        "source_station_category": "A",
        "destination_station_category": "B",
        "distance_km": 620,
        "num_scheduled_stops": 12,
        "scheduled_travel_hours": 10.33,
        "track_doubled": 1,
        "is_hdn_route": 0,
        "traction_type": "Dual",
        "is_electrified": 1,
        "psr_count": 3,
        "is_circular_route": 0,
        "is_monsoon_season": 1,
        "is_fog_risk": 0,
        "fog_risk_score": 0.0,
        "zone_fog_index": 0.58,
        "zone_congestion_index": 0.75,
        "season_severity_score": 0.90,
        "loco_age_years": 16.7,
        "coach_age_years": 7.8,
        "has_lhb_coaches": 0,
        "is_rake_shared": 1,
        "maintenance_score": 5.5,
        "seat_utilisation_pct": 88.8,
        "is_overloaded": 0,
        "late_incoming_rake": 1,
        "is_special_train": 0,
        "route_historical_ontime_pct": 67.8
    }
    
    # Example 2: Low-risk journey (winter, good conditions)
    journey2 = {
        "train_number": 22416,
        "train_type": "Vande Bharat Express",
        "departure_date": "2024-12-15",
        "year": 2024,
        "month": 12,
        "day_of_week": 4,
        "departure_hour": 18,
        "is_weekend": 0,
        "is_night_departure": 0,
        "is_peak_hour": 1,
        "is_festival_season": 0,
        "season": "Winter/Fog",
        "zone": "North Eastern Railway (NER)",
        "zone_abbr": "NER",
        "source_station_category": "E",
        "destination_station_category": "A1",
        "distance_km": 449,
        "num_scheduled_stops": 13,
        "scheduled_travel_hours": 4.73,
        "track_doubled": 1,
        "is_hdn_route": 1,
        "traction_type": "Electric (25kV AC)",
        "is_electrified": 1,
        "psr_count": 6,
        "is_circular_route": 0,
        "is_monsoon_season": 0,
        "is_fog_risk": 1,
        "fog_risk_score": 0.0,
        "zone_fog_index": 0.78,
        "zone_congestion_index": 0.82,
        "season_severity_score": 0.65,
        "loco_age_years": 10.2,
        "coach_age_years": 34.4,
        "has_lhb_coaches": 1,
        "is_rake_shared": 0,
        "maintenance_score": 4.1,
        "seat_utilisation_pct": 81.6,
        "is_overloaded": 0,
        "late_incoming_rake": 0,
        "is_special_train": 0,
        "route_historical_ontime_pct": 81.8
    }
    
    print("=" * 60)
    print("RAILWAY DELAY PREDICTION")
    print("=" * 60)
    
    for i, journey in enumerate([journey1, journey2], 1):
        result = predict_delay(journey)
        print(f"\n--- Journey {i} ---")
        print(f"Train: {journey['train_number']} ({journey['train_type']})")
        print(f"Route: {journey['source_station_category']} -> {journey['destination_station_category']}")
        print(f"Season: {journey['season']}, Zone: {journey['zone_abbr']}")
        print(f"Late incoming rake: {'Yes' if journey['late_incoming_rake'] else 'No'}")
        print(f"\n🎯 Prediction: {result['prediction']}")
        print(f"📊 Delay Probability: {result['delay_probability']*100:.1f}%")
        print(f"   XGBoost: {result['xgb_probability']*100:.1f}% | LightGBM: {result['lgb_probability']*100:.1f}%")
        print(f"   Confidence: {result['confidence']}")