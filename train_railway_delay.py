#!/usr/bin/env python
"""
Indian Railways Train Delay Prediction - Training Pipeline
===========================================================
Trains an XGBoost + LightGBM ensemble on the Indian Railways delay dataset.

Target: is_delayed (binary: 1 if delay > 15 min)

Notes
-----
* Class weighting is intentionally NOT used: the dataset is 72% positive, and
  balanced weighting biases the decision boundary, hurting accuracy and
  distorting predicted probabilities. Unweighted log-loss training produces
  calibrated probabilities where a 0.5 threshold is Bayes-optimal for accuracy.
* `departure_date` is dropped: validation showed no signal, and label-encoding
  calendar dates does not generalise to unseen dates.
* Encoders/scaler fitted on the full training set are exported to
  dashboard/preprocessors.pkl so the dashboard preprocesses input identically
  to training.
"""

import os
import json
import time
import gc
import pickle
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, log_loss, classification_report, confusion_matrix,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "indian-railways-predict-train-delay")
DATA_PATH = os.path.join(DATA_DIR, "ir_train.csv")
TEST_PATH = os.path.join(DATA_DIR, "ir_test.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "railway_delay_output")
DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")
PREPROCESSOR_PATH = os.path.join(DASHBOARD_DIR, "preprocessors.pkl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Columns never used as model inputs.
#   journey_id / departure_date : identifiers with no generalisable signal
#   primary_delay_cause / delay_minutes : train-only (target leakage, absent at inference)
DROP_COLS = ["journey_id", "departure_date", "primary_delay_cause", "delay_minutes"]
TARGET_COL = "is_delayed"
RANDOM_STATE = 42
TEST_SIZE = 0.2


# ============================================================
# DATA LOADING & PREPROCESSING
# ============================================================
def load_training_data():
    """Load only the columns needed for training to keep memory low."""
    header = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
    usecols = [c for c in header if c not in DROP_COLS]
    cat_cols = [
        "train_type", "season", "zone", "zone_abbr",
        "source_station_category", "destination_station_category", "traction_type",
    ]
    dtypes = {c: "category" for c in cat_cols if c in usecols}
    df = pd.read_csv(DATA_PATH, usecols=usecols, dtype=dtypes)
    return df, cat_cols


def engineer_features(df, cat_cols, encoders=None, scaler=None, num_cols=None):
    """Encode categoricals and scale numerics.

    When encoders/scaler are None they are fitted on df (training mode).
    Returns (X, y_or_None, encoders, scaler, cat_cols, num_cols).
    """
    df = df.copy()
    if TARGET_COL in df.columns:
        y = df[TARGET_COL].astype(int).values
        df = df.drop(columns=[TARGET_COL])
    else:
        y = None

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    cat_cols = [c for c in cat_cols if c in df.columns]

    if encoders is None:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

        num_cols = [c for c in df.columns if c not in cat_cols]
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols].astype(np.float64))
    else:
        for col in cat_cols:
            le = encoders[col]
            df[col] = (
                df[col].astype(str)
                .map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
                .astype(np.int32)
            )
        df[num_cols] = scaler.transform(df[num_cols].astype(np.float64))

    df = df[[c for c in df.columns if c not in (TARGET_COL,)]]
    return df, y, encoders, scaler, cat_cols, num_cols


# ============================================================
# MODEL TRAINING
# ============================================================
def train_xgboost(X_train, y_train, X_val, y_val):
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_estimators": 1500,
        "early_stopping_rounds": 50,
        "verbosity": 0,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_lightgbm(X_train, y_train, X_val, y_val):
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 50,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_estimators": 1500,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "verbose": -1,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    return model


def compute_metrics(y_true, proba, threshold=0.5):
    pred = (proba > threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "log_loss": float(log_loss(y_true, proba)),
    }


def evaluate_model(name, y_true, proba, threshold=0.5):
    m = compute_metrics(y_true, proba, threshold)
    print(f"\n{name} Performance:")
    for k, v in m.items():
        print(f"  {k}: {v:.4f}")
    pred = (proba > threshold).astype(int)
    print(classification_report(y_true, pred, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, pred))
    return m


def optimize_blend(y_val, p_xgb, p_lgb):
    """Find the blend weight that maximises validation accuracy (tie-break: log-loss)."""
    best = None
    for w in np.linspace(0.0, 1.0, 101):
        p = w * p_xgb + (1 - w) * p_lgb
        acc = accuracy_score(y_val, (p > 0.5).astype(int))
        ll = log_loss(y_val, p)
        key = (round(acc, 6), -ll)
        if best is None or key > best[0]:
            best = (key, float(w), float(acc), float(ll))
    return best[1], best[2], best[3]


# ============================================================
# MAIN
# ============================================================
def main():
    start_time = time.time()
    print("=" * 60)
    print("INDIAN RAILWAYS TRAIN DELAY PREDICTION - TRAINING")
    print("=" * 60)

    print("\nLoading training data...")
    df, cat_cols = load_training_data()
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    print(f"Target rate: {df[TARGET_COL].mean():.4f}")

    print("\nPreprocessing...")
    X, y, encoders, scaler, cat_cols, num_cols = engineer_features(df, cat_cols)
    del df
    gc.collect()
    print(f"Features: {X.shape[1]} ({len(cat_cols)} categorical, {len(num_cols)} numerical)")

    # Export the exact preprocessors for the dashboard
    with open(PREPROCESSOR_PATH, "wb") as f:
        pickle.dump({"encoders": encoders, "scaler": scaler}, f)
    print(f"Saved preprocessors -> {PREPROCESSOR_PATH}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train):,}  Validation: {len(X_val):,}")

    # --- XGBoost ---
    print("\n" + "=" * 60)
    print("TRAINING XGBOOST (unweighted, calibrated)")
    print("=" * 60)
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
    p_xgb = xgb_model.predict_proba(X_val)[:, 1]
    xgb_metrics = evaluate_model("XGBoost", y_val, p_xgb)
    xgb_model.save_model(os.path.join(OUTPUT_DIR, "xgboost_model.json"))
    print(f"Best iteration: {xgb_model.best_iteration}")

    # --- LightGBM ---
    print("\n" + "=" * 60)
    print("TRAINING LIGHTGBM (unweighted, calibrated)")
    print("=" * 60)
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
    p_lgb = lgb_model.predict_proba(X_val)[:, 1]
    lgb_metrics = evaluate_model("LightGBM", y_val, p_lgb)
    lgb_model.booster_.save_model(os.path.join(OUTPUT_DIR, "lightgbm_model.txt"))
    print(f"Best iteration: {lgb_model.best_iteration_}")

    # --- Ensemble ---
    print("\n" + "=" * 60)
    print("ENSEMBLE")
    print("=" * 60)
    w_xgb, _, _ = optimize_blend(y_val, p_xgb, p_lgb)
    w_lgb = 1.0 - w_xgb
    ensemble_proba = w_xgb * p_xgb + w_lgb * p_lgb
    ensemble_metrics = evaluate_model("Ensemble", y_val, ensemble_proba)
    print(f"Blend weights: XGBoost={w_xgb:.2f}, LightGBM={w_lgb:.2f}")

    # Threshold tuned on validation (expected ~0.5 for calibrated probabilities)
    thresholds = np.linspace(0.30, 0.70, 81)
    threshold = round(float(max(thresholds, key=lambda th: accuracy_score(y_val, (ensemble_proba > th).astype(int)))), 2)
    threshold_metrics = compute_metrics(y_val, ensemble_proba, threshold)
    print(f"Optimal threshold: {threshold:.2f} -> accuracy {threshold_metrics['accuracy']:.4f}")

    # Calibration / confidence analysis
    calibrated_ceiling = float(np.maximum(ensemble_proba, 1 - ensemble_proba).mean())
    high_conf_mask = (ensemble_proba < 0.2) | (ensemble_proba > 0.8)
    high_conf = {
        "coverage": float(high_conf_mask.mean()),
        "accuracy": float(accuracy_score(y_val[high_conf_mask], (ensemble_proba[high_conf_mask] > threshold).astype(int))),
    }
    print(f"Calibrated accuracy ceiling (E[max(p,1-p)]): {calibrated_ceiling:.4f}")
    print(f"High-confidence subset: coverage {high_conf['coverage']*100:.1f}%  accuracy {high_conf['accuracy']*100:.2f}%")

    # --- Feature importance ---
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE (XGBoost gain)")
    print("=" * 60)
    importance = pd.DataFrame({
        "feature": list(X.columns),
        "importance": xgb_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(importance.head(20).to_string(index=False))
    importance.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)

    # --- Test set predictions ---
    print("\n" + "=" * 60)
    print("PREDICTING ON TEST SET")
    print("=" * 60)
    test_df = pd.read_csv(TEST_PATH)
    test_X, _, _, _, _, _ = engineer_features(
        test_df, cat_cols, encoders=encoders, scaler=scaler, num_cols=num_cols
    )
    test_X = test_X[X.columns]
    test_xgb = xgb_model.predict_proba(test_X)[:, 1]
    test_lgb = lgb_model.predict_proba(test_X)[:, 1]
    test_ensemble = w_xgb * test_xgb + w_lgb * test_lgb
    test_pred = (test_ensemble > threshold).astype(int)
    submission = pd.DataFrame({"journey_id": test_df["journey_id"], "is_delayed": test_pred})
    submission_path = os.path.join(OUTPUT_DIR, "submission.csv")
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved: {submission_path}")
    print(f"Predicted delay rate: {test_pred.mean():.4f} (train rate {y.mean():.4f})")

    # --- Metadata ---
    metadata = {
        "xgb_metrics": xgb_metrics,
        "lgb_metrics": lgb_metrics,
        "ensemble_metrics": ensemble_metrics,
        "threshold_metrics": threshold_metrics,
        "ensemble_weights": {"xgb": w_xgb, "lgb": w_lgb},
        "decision_threshold": threshold,
        "calibrated_accuracy_ceiling": calibrated_ceiling,
        "high_confidence": high_conf,
        "feature_columns": list(X.columns),
        "categorical_columns": cat_cols,
        "numerical_columns": num_cols,
        "training_time_seconds": time.time() - start_time,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(test_X)),
        "positive_rate": float(y.mean()),
    }
    with open(os.path.join(OUTPUT_DIR, "training_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total time: {time.time() - start_time:.1f}s")
    print(f"Ensemble: AUC {ensemble_metrics['auc']:.4f} | Accuracy {ensemble_metrics['accuracy']:.4f} "
          f"| Precision {ensemble_metrics['precision']:.4f} | Recall {ensemble_metrics['recall']:.4f} "
          f"| F1 {ensemble_metrics['f1']:.4f}")
    return metadata


if __name__ == "__main__":
    main()
