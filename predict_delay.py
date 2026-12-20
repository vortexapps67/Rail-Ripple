#!/usr/bin/env python
"""
Quick inference script for trained railway delay models
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import json
import joblib

# Load models and preprocessing artifacts
xgb_model = xgb.XGBClassifier()
xgb_model.load_model(r"D:\AI\railway_delay_output\xgboost_model.json")

lgb_model = lgb.Booster(model_file=r"D:\AI\railway_delay_output\lightgbm_model.txt")

with open(r"D:\AI\railway_delay_output\training_metadata.json") as f:
    metadata = json.load(f)

# Note: In production, you'd save/load the encoders and scaler too
# For now, this shows the model structure

def predict_single(journey_data: dict):
    """
    Predict delay for a single journey
    
    journey_data should contain all 41 features from feature_columns
    """
    # Convert to DataFrame with correct column order
    df = pd.DataFrame([journey_data])[metadata['feature_columns']]
    
    # Apply same preprocessing (you'd load saved encoders/scaler in production)
    # This is a simplified version
    
    # XGBoost prediction
    xgb_proba = xgb_model.predict_proba(df)[:, 1][0]
    
    # LightGBM prediction
    lgb_proba = lgb_model.predict(df)[0]
    
    # Ensemble
    ensemble_proba = (xgb_proba + lgb_proba) / 2
    prediction = "DELAYED" if ensemble_proba > 0.5 else "ON_TIME"
    
    return {
        "delay_probability": float(ensemble_proba),
        "prediction": prediction,
        "xgb_prob": float(xgb_proba),
        "lgb_prob": float(lgb_proba)
    }

# Example usage
if __name__ == "__main__":
    # Example journey (you'd fill in real values)
    example = {
        "train_number": 12536,
        "train_type": "Superfast Express",
        "departure_date": "2024-01-15",
        "year": 2024,
        "month": 1,
        "day_of_week": 0,
        "departure_hour": 7,
        "is_weekend": 0,
        "is_night_departure": 0,
        "is_peak_hour": 1,
        "is_festival_season": 0,
        "season": "Winter/Fog",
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
        "is_monsoon_season": 0,
        "is_fog_risk": 1,
        "fog_risk_score": 0.0,
        "zone_fog_index": 0.58,
        "zone_congestion_index": 0.75,
        "season_severity_score": 0.78,
        "loco_age_years": 16.7,
        "coach_age_years": 7.8,
        "has_lhb_coaches": 0,
        "is_rake_shared": 1,
        "maintenance_score": 5.5,
        "seat_utilisation_pct": 88.8,
        "is_overloaded": 0,
        "late_incoming_rake": 0,
        "is_special_train": 0,
        "route_historical_ontime_pct": 67.8
    }
    
    result = predict_single(example)
    print(f"Prediction: {result['prediction']}")
    print(f"Delay Probability: {result['delay_probability']:.4f}")
    print(f"XGBoost: {result['xgb_prob']:.4f}, LightGBM: {result['lgb_prob']:.4f}")