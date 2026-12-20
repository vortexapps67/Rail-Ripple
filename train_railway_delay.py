#!/usr/bin/env python
"""
Indian Railways Train Delay Prediction - Training Pipeline
===========================================================
This script provides two approaches:
1. Tabular ML (XGBoost/LightGBM) - RECOMMENDED for this data, fast on CPU
2. Qwen 3.5-4B Fine-tuning - LLM approach with 4-bit quantization

Dataset: ir_train.csv (337MB, ~1M+ rows)
Target: is_delayed (binary: 1 if delay > 15 min)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

import xgboost as xgb
import lightgbm as lgb

import json
import time
import gc
import os

# ============================================================
# CONFIGURATION
# ============================================================
DATA_PATH = r"D:\AI\indian-railways-predict-train-delay\ir_train.csv"
TEST_PATH = r"D:\AI\indian-railways-predict-train-delay\ir_test.csv"
DICT_PATH = r"D:\AI\indian-railways-predict-train-delay\ir_data_dictionary.csv"
SUBMISSION_PATH = r"D:\AI\indian-railways-predict-train-delay\ir_sample_submission.csv"

OUTPUT_DIR = r"D:\AI\railway_delay_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# For Qwen approach (optional, requires GPU for reasonable speed)
USE_QWEN = False  # Set to True if you want to try Qwen fine-tuning
QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"  # 3B version more feasible on CPU
MAX_THINK_TIME = 3  # seconds

# ============================================================
# DATA ANALYSIS
# ============================================================
def analyze_dataset():
    """Comprehensive dataset analysis"""
    print("=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60)
    
    # Read data dictionary
    dict_df = pd.read_csv(DICT_PATH)
    print("\nData Dictionary:")
    print(dict_df.to_string())
    
    # Read training data (sample for quick analysis)
    print("\nLoading training data...")
    train_df = pd.read_csv(DATA_PATH, nrows=100000)  # Sample for analysis
    print(f"Sample shape: {train_df.shape}")
    print(f"Columns: {list(train_df.columns)}")
    
    print("\nData types:")
    print(train_df.dtypes)
    
    print("\nMissing values:")
    print(train_df.isnull().sum())
    
    print("\nTarget distribution:")
    print(train_df['is_delayed'].value_counts())
    print(f"Delay rate: {train_df['is_delayed'].mean():.4f}")
    
    print("\nNumerical features statistics:")
    num_cols = train_df.select_dtypes(include=[np.number]).columns
    print(train_df[num_cols].describe())
    
    print("\nCategorical features:")
    cat_cols = train_df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        print(f"  {col}: {train_df[col].nunique()} unique values")
        if train_df[col].nunique() < 20:
            print(f"    Values: {train_df[col].unique()}")
    
    # Correlation with target
    print("\nTop correlations with is_delayed:")
    corr = train_df[num_cols].corr()['is_delayed'].sort_values(ascending=False)
    print(corr.head(15))
    
    return train_df, dict_df

# ============================================================
# FEATURE ENGINEERING
# ============================================================
def engineer_features(df, is_train=True, encoders=None, scaler=None):
    """Feature engineering for tabular models"""
    df = df.copy()
    
    # Drop non-predictive columns
    drop_cols = ['journey_id']
    if is_train:
        drop_cols += ['primary_delay_cause', 'delay_minutes']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # Identify column types
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if is_train:
        # Remove target from numerical
        if 'is_delayed' in num_cols:
            num_cols.remove('is_delayed')
        
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        
        return df, encoders, scaler, cat_cols, num_cols
    else:
        # Apply saved encoders
        for col in cat_cols:
            if col in encoders:
                le = encoders[col]
                # Handle unseen categories
                df[col] = df[col].astype(str).map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        
        if scaler and num_cols:
            df[num_cols] = scaler.transform(df[num_cols])
        
        return df

# ============================================================
# TABULAR MODEL TRAINING (RECOMMENDED)
# ============================================================
def train_xgboost(X_train, y_train, X_val, y_val, params=None):
    """Train XGBoost model"""
    if params is None:
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 8,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'n_estimators': 500,
            'early_stopping_rounds': 50,
            'verbosity': 1,
            'n_jobs': -1,
            'random_state': 42,
            'scale_pos_weight': (y_train == 0).sum() / (y_train == 1).sum()
        }
    
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
    )
    return model

def train_lightgbm(X_train, y_train, X_val, y_val, params=None):
    """Train LightGBM model"""
    if params is None:
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 63,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'n_estimators': 500,
            'verbose': -1,
            'n_jobs': -1,
            'random_state': 42,
            'class_weight': 'balanced'
        }
    
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
    )
    return model

def evaluate_model(model, X_val, y_val, name="Model"):
    """Evaluate model performance"""
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    metrics = {
        'auc': roc_auc_score(y_val, y_pred_proba),
        'accuracy': accuracy_score(y_val, y_pred),
        'precision': precision_score(y_val, y_pred),
        'recall': recall_score(y_val, y_pred),
        'f1': f1_score(y_val, y_pred)
    }
    
    print(f"\n{name} Performance:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_val, y_pred))
    
    print(f"Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))
    
    return metrics

# ============================================================
# QWEN FINE-TUNING APPROACH (OPTIONAL)
# ============================================================
def prepare_qwen_data(df, max_samples=10000):
    """Convert tabular data to Qwen instruction format"""
    print("Preparing data for Qwen fine-tuning...")
    
    # Sample data for feasibility
    df_sample = df.sample(n=min(max_samples, len(df)), random_state=42)
    
    def row_to_prompt(row):
        features = []
        for col in df.columns:
            if col not in ['journey_id', 'primary_delay_cause', 'delay_minutes', 'is_delayed']:
                features.append(f"{col}: {row[col]}")
        
        prompt = f"""You are an expert railway operations analyst. Predict if this train will be delayed (>15 minutes).

Train Details:
{chr(10).join(features)}

Think step by step for maximum 3 seconds, then answer with ONLY "DELAYED" or "ON_TIME"."""
        
        target = "DELAYED" if row['is_delayed'] == 1 else "ON_TIME"
        
        return {
            "prompt": prompt,
            "target": target,
            "journey_id": row['journey_id']
        }
    
    data = df_sample.apply(row_to_prompt, axis=1).tolist()
    return data

def train_qwen_lora(train_data, val_data, output_dir):
    """Fine-tune Qwen with LoRA (4-bit quantization for CPU)"""
    try:
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer, 
            TrainingArguments, Trainer, DataCollatorForLanguageModeling
        )
        from peft import LoraConfig, get_peft_model, TaskType
        import torch
        from datasets import Dataset
        
        print(f"Loading {QWEN_MODEL} with 4-bit quantization...")
        
        # Load model with 4-bit quantization
        model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL,
            load_in_4bit=True,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        
        tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        
        # LoRA config
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        
        # Prepare dataset
        def format_example(example):
            text = f"<|im_start|>user\n{example['prompt']}<|im_end|>\n<|im_start|>assistant\n{example['target']}<|im_end|>"
            return {"text": text}
        
        train_dataset = Dataset.from_list(train_data).map(format_example)
        val_dataset = Dataset.from_list(val_data).map(format_example)
        
        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=512,
                padding="max_length",
                return_tensors="pt"
            )
        
        train_dataset = train_dataset.map(tokenize_function, batched=True)
        val_dataset = val_dataset.map(tokenize_function, batched=True)
        
        train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
        val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            warmup_steps=50,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=10,
            evaluation_strategy="steps",
            eval_steps=50,
            save_steps=100,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",
            remove_unused_columns=False
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
        )
        
        print("Starting Qwen fine-tuning (this will be slow on CPU)...")
        trainer.train()
        
        # Save model
        model.save_pretrained(os.path.join(output_dir, "qwen_lora_final"))
        tokenizer.save_pretrained(os.path.join(output_dir, "qwen_lora_final"))
        
        return model, tokenizer
        
    except Exception as e:
        print(f"Qwen training failed: {e}")
        print("Falling back to tabular models...")
        return None, None

# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================
def main():
    start_time = time.time()
    
    print("=" * 60)
    print("INDIAN RAILWAYS TRAIN DELAY PREDICTION")
    print("=" * 60)
    
    # 1. Analyze dataset
    train_df, dict_df = analyze_dataset()
    
    # 2. Feature engineering
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)
    
    # Use full dataset for training (or sample if memory constrained)
    print("Loading full training data...")
    full_train = pd.read_csv(DATA_PATH)
    print(f"Full dataset shape: {full_train.shape}")
    
    # Feature engineering
    processed_df, encoders, scaler, cat_cols, num_cols = engineer_features(full_train, is_train=True)
    
    # Split features and target
    X = processed_df.drop('is_delayed', axis=1)
    y = processed_df['is_delayed']
    
    print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}")
    
    # 3. Train XGBoost
    print("\n" + "=" * 60)
    print("TRAINING XGBOOST")
    print("=" * 60)
    
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
    xgb_metrics = evaluate_model(xgb_model, X_val, y_val, "XGBoost")
    
    # Save XGBoost model
    xgb_model.save_model(os.path.join(OUTPUT_DIR, "xgboost_model.json"))
    
    # 4. Train LightGBM
    print("\n" + "=" * 60)
    print("TRAINING LIGHTGBM")
    print("=" * 60)
    
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
    lgb_metrics = evaluate_model(lgb_model, X_val, y_val, "LightGBM")
    
    # Save LightGBM model
    lgb_model.booster_.save_model(os.path.join(OUTPUT_DIR, "lightgbm_model.txt"))
    
    # 5. Ensemble prediction (average of both)
    print("\n" + "=" * 60)
    print("ENSEMBLE PREDICTION")
    print("=" * 60)
    
    xgb_proba = xgb_model.predict_proba(X_val)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_val)[:, 1]
    ensemble_proba = (xgb_proba + lgb_proba) / 2
    ensemble_pred = (ensemble_proba > 0.5).astype(int)
    
    ensemble_metrics = {
        'auc': roc_auc_score(y_val, ensemble_proba),
        'accuracy': accuracy_score(y_val, ensemble_pred),
        'precision': precision_score(y_val, ensemble_pred),
        'recall': recall_score(y_val, ensemble_pred),
        'f1': f1_score(y_val, ensemble_pred)
    }
    
    print(f"\nEnsemble Performance:")
    for k, v in ensemble_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # 6. Feature importance
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE (XGBoost)")
    print("=" * 60)
    
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(importance.head(20).to_string())
    importance.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)
    
    # 7. Predict on test set
    print("\n" + "=" * 60)
    print("PREDICTING ON TEST SET")
    print("=" * 60)
    
    test_df = pd.read_csv(TEST_PATH)
    print(f"Test shape: {test_df.shape}")
    
    test_processed = engineer_features(test_df, is_train=False, encoders=encoders, scaler=scaler)
    test_X = test_processed.drop('is_delayed', axis=1) if 'is_delayed' in test_processed.columns else test_processed
    
    # Ensemble predictions
    test_xgb = xgb_model.predict_proba(test_X)[:, 1]
    test_lgb = lgb_model.predict_proba(test_X)[:, 1]
    test_ensemble = (test_xgb + test_lgb) / 2
    test_pred = (test_ensemble > 0.5).astype(int)
    
    # Create submission
    submission = pd.DataFrame({
        'journey_id': test_df['journey_id'],
        'is_delayed': test_pred
    })
    
    submission_path = os.path.join(OUTPUT_DIR, "submission.csv")
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to: {submission_path}")
    print(f"Predicted delay rate: {test_pred.mean():.4f}")
    
    # 8. Save metadata
    metadata = {
        'xgb_metrics': xgb_metrics,
        'lgb_metrics': lgb_metrics,
        'ensemble_metrics': ensemble_metrics,
        'feature_columns': list(X.columns),
        'categorical_columns': cat_cols,
        'numerical_columns': num_cols,
        'training_time_seconds': time.time() - start_time,
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(test_X)
    }
    
    with open(os.path.join(OUTPUT_DIR, "training_metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # 9. Optional: Qwen fine-tuning
    if USE_QWEN:
        print("\n" + "=" * 60)
        print("QWEN FINE-TUNING (EXPERIMENTAL)")
        print("=" * 60)
        
        qwen_train_data = prepare_qwen_data(full_train.sample(5000, random_state=42))
        qwen_val_data = prepare_qwen_data(full_train.sample(1000, random_state=123))
        
        qwen_model, qwen_tokenizer = train_qwen_lora(
            qwen_train_data, qwen_val_data, 
            os.path.join(OUTPUT_DIR, "qwen_lora")
        )
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total time: {time.time() - start_time:.1f} seconds")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"\nBest model: Ensemble (AUC: {ensemble_metrics['auc']:.4f})")
    
    return {
        'xgb_model': xgb_model,
        'lgb_model': lgb_model,
        'encoders': encoders,
        'scaler': scaler,
        'metrics': ensemble_metrics
    }

if __name__ == "__main__":
    results = main()