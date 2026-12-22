#!/usr/bin/env python
"""
Quick single-journey inference for the trained railway delay models.

Uses the preprocessors exported by train_railway_delay.py
(dashboard/preprocessors.pkl) and the tuned ensemble weights/threshold
stored in railway_delay_output/training_metadata.json.
"""

import os
import json
import pickle

import pandas as pd
import xgboost as xgb
import lightgbm as lgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "railway_delay_output")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "dashboard", "preprocessors.pkl")

xgb_model = xgb.XGBClassifier()
xgb_model.load_model(os.path.join(MODEL_DIR, "xgboost_model.json"))
lgb_model = lgb.Booster(model_file=os.path.join(MODEL_DIR, "lightgbm_model.txt"))

with open(os.path.join(MODEL_DIR, "training_metadata.json")) as f:
    metadata = json.load(f)

with open(PREPROCESSOR_PATH, "rb") as f:
    saved = pickle.load(f)
encoders = saved["encoders"]
scaler = saved["scaler"]

FEATURE_COLS = metadata["feature_columns"]
CAT_COLS = metadata["categorical_columns"]
NUM_COLS = metadata["numerical_columns"]
WEIGHTS = metadata.get("ensemble_weights", {"xgb": 0.5, "lgb": 0.5})
THRESHOLD = metadata.get("decision_threshold", 0.5)


def preprocess_input(input_dict):
    """Convert raw input dict to model-ready DataFrame."""
    df = pd.DataFrame([input_dict])[FEATURE_COLS].copy()
    for col in CAT_COLS:
        if col in encoders:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    df[NUM_COLS] = scaler.transform(df[NUM_COLS].astype(float))
    return df


def predict_single(journey_data: dict):
    """Predict delay for a single journey."""
    X = preprocess_input(journey_data)
    xgb_proba = float(xgb_model.predict_proba(X)[:, 1][0])
    lgb_proba = float(lgb_model.predict(X)[0])
    ensemble_proba = WEIGHTS["xgb"] * xgb_proba + WEIGHTS["lgb"] * lgb_proba
    prediction = "DELAYED" if ensemble_proba > THRESHOLD else "ON_TIME"
    return {
        "delay_probability": float(ensemble_proba),
        "prediction": prediction,
        "xgb_prob": float(xgb_proba),
        "lgb_prob": float(lgb_proba),
        "confidence": "HIGH" if ensemble_proba > 0.8 or ensemble_proba < 0.2 else "MEDIUM",
    }


if __name__ == "__main__":
    example = {
        "train_number": 12536,
        "train_type": "Superfast Express",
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
        "route_historical_ontime_pct": 67.8,
    }

    result = predict_single(example)
    print(f"Prediction: {result['prediction']}")
    print(f"Delay Probability: {result['delay_probability']:.4f} ({result['confidence']})")
    print(f"XGBoost: {result['xgb_prob']:.4f}, LightGBM: {result['lgb_prob']:.4f}")
