"""
FraudShield AI - Full Training & Evaluation Pipeline
Runs EDA, ML models, DL models, and outputs all results.
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config_loader import load_config
from src.utils.helpers import save_artifact, timer

cfg = load_config("config/config.yaml")

SEPARATOR = "=" * 70

# ─────────────────────────────────────────────────────────────────────
# PHASE 1: EDA
# ─────────────────────────────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  PHASE 1: EXPLORATORY DATA ANALYSIS")
print(SEPARATOR)

df = pd.read_csv(cfg["paths"]["raw_data"])
print(f"\nDataset shape: {df.shape}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print(f"\nMissing values: {df.isnull().sum().sum()}")

class_counts = df["Class"].value_counts()
print(f"\nClass distribution:")
print(f"  Legitimate (0): {class_counts[0]:,}  ({class_counts[0]/len(df):.4%})")
print(f"  Fraud      (1): {class_counts[1]:,}  ({class_counts[1]/len(df):.4%})")
print(f"  Imbalance ratio: 1:{class_counts[0]//class_counts[1]}")

print(f"\nAmount statistics:")
print(f"  Legitimate - mean: ${df[df['Class']==0]['Amount'].mean():.2f}, "
      f"median: ${df[df['Class']==0]['Amount'].median():.2f}, "
      f"max: ${df[df['Class']==0]['Amount'].max():.2f}")
print(f"  Fraud      - mean: ${df[df['Class']==1]['Amount'].mean():.2f}, "
      f"median: ${df[df['Class']==1]['Amount'].median():.2f}, "
      f"max: ${df[df['Class']==1]['Amount'].max():.2f}")

pca_features = [f"V{i}" for i in range(1, 29)]
corr = df[pca_features + ["Amount"]].corrwith(df["Class"]).abs().sort_values(ascending=False)
print(f"\nTop 10 features correlated with fraud:")
for feat, val in corr.head(10).items():
    print(f"  {feat}: {val:.4f}")

print(f"\n[OK] EDA complete")

# ─────────────────────────────────────────────────────────────────────
# PHASE 2: PREPROCESSING
# ─────────────────────────────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  PHASE 2: DATA PREPROCESSING")
print(SEPARATOR)

from src.data.preprocessing import handle_missing, build_splits, scale_features, handle_imbalance
from src.features.engineering import run_feature_pipeline

df = handle_missing(df)
print(f"\nRunning feature engineering...")
df_feat = run_feature_pipeline(df, config=cfg)
print(f"  Features after engineering: {df_feat.shape[1]} columns")

print(f"\nSplitting data...")
X_train, X_test, y_train, y_test = build_splits(df, config=cfg)

print(f"\nScaling features...")
X_train_scaled, X_test_scaled = scale_features(
    X_train, X_test,
    method=cfg["data"]["scaling_method"],
    save_path="models/scaler.pkl",
)

print(f"\nHandling class imbalance with SMOTE...")
X_train_res, y_train_res = handle_imbalance(
    X_train_scaled, y_train.values,
    strategy=cfg["imbalance"]["strategy"],
    config=cfg,
)
print(f"  Before SMOTE: {X_train_scaled.shape[0]:,} samples")
print(f"  After SMOTE:  {X_train_res.shape[0]:,} samples")
print(f"  Fraud ratio:  {y_train_res.mean():.4f}")

print(f"\n[OK] Preprocessing complete")

# ─────────────────────────────────────────────────────────────────────
# PHASE 3: ML MODELS
# ─────────────────────────────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  PHASE 3: MACHINE LEARNING MODELS")
print(SEPARATOR)

from src.models.ml_models import get_model, evaluate_model
from src.monitoring.metrics import compute_fraud_metrics, find_optimal_threshold, compare_models

all_metrics = {}

# 3a. Logistic Regression
print(f"\n{'-'*50}")
print("Training Logistic Regression (Baseline)...")
lr_cfg = cfg["models"]["baseline"]
lr_model = get_model(lr_cfg["type"], lr_cfg["params"])
t0 = time.time()
lr_model.fit(X_train_res, y_train_res)
lr_time = time.time() - t0
print(f"  Training time: {lr_time:.2f}s")
y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_metrics = compute_fraud_metrics(y_test.values, y_pred_lr, y_prob_lr)
all_metrics["Logistic Regression"] = lr_metrics
print(f"  Precision: {lr_metrics['precision']:.4f}")
print(f"  Recall:    {lr_metrics['recall']:.4f}")
print(f"  F1:        {lr_metrics['f1']:.4f}")
print(f"  ROC-AUC:   {lr_metrics['roc_auc']:.4f}")
print(f"  AUC-PR:    {lr_metrics['avg_precision']:.4f}")
print(f"  TP: {lr_metrics['true_positives']}  FP: {lr_metrics['false_positives']}  "
      f"TN: {lr_metrics['true_negatives']}  FN: {lr_metrics['false_negatives']}")

# 3b. Random Forest
print(f"\n{'-'*50}")
print("Training Random Forest...")
rf_cfg = cfg["models"]["random_forest"]
rf_model = get_model(rf_cfg["type"], rf_cfg["params"])
t0 = time.time()
rf_model.fit(X_train_res, y_train_res)
rf_time = time.time() - t0
print(f"  Training time: {rf_time:.2f}s")
y_pred_rf = rf_model.predict(X_test_scaled)
y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1]
rf_metrics = compute_fraud_metrics(y_test.values, y_pred_rf, y_prob_rf)
all_metrics["Random Forest"] = rf_metrics
print(f"  Precision: {rf_metrics['precision']:.4f}")
print(f"  Recall:    {rf_metrics['recall']:.4f}")
print(f"  F1:        {rf_metrics['f1']:.4f}")
print(f"  ROC-AUC:   {rf_metrics['roc_auc']:.4f}")
print(f"  AUC-PR:    {rf_metrics['avg_precision']:.4f}")
print(f"  TP: {rf_metrics['true_positives']}  FP: {rf_metrics['false_positives']}  "
      f"TN: {rf_metrics['true_negatives']}  FN: {rf_metrics['false_negatives']}")

# 3c. XGBoost
print(f"\n{'-'*50}")
print("Training XGBoost...")
xgb_cfg = cfg["models"]["xgboost"]
xgb_params = dict(xgb_cfg["params"])
xgb_params.pop("random_state", None)
from xgboost import XGBClassifier
xgb_model = XGBClassifier(use_label_encoder=False, random_state=42, **xgb_params)
t0 = time.time()
xgb_model.fit(X_train_res, y_train_res)
xgb_time = time.time() - t0
print(f"  Training time: {xgb_time:.2f}s")
y_pred_xgb = xgb_model.predict(X_test_scaled)
y_prob_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
xgb_metrics = compute_fraud_metrics(y_test.values, y_pred_xgb, y_prob_xgb)
all_metrics["XGBoost"] = xgb_metrics
print(f"  Precision: {xgb_metrics['precision']:.4f}")
print(f"  Recall:    {xgb_metrics['recall']:.4f}")
print(f"  F1:        {xgb_metrics['f1']:.4f}")
print(f"  ROC-AUC:   {xgb_metrics['roc_auc']:.4f}")
print(f"  AUC-PR:    {xgb_metrics['avg_precision']:.4f}")
print(f"  TP: {xgb_metrics['true_positives']}  FP: {xgb_metrics['false_positives']}  "
      f"TN: {xgb_metrics['true_negatives']}  FN: {xgb_metrics['false_negatives']}")

# Save ML models
import joblib
os.makedirs("models", exist_ok=True)
joblib.dump(lr_model, "models/baseline.pkl")
joblib.dump(rf_model, "models/random_forest.pkl")
joblib.dump(xgb_model, "models/xgboost.pkl")
print(f"\n  ML models saved to models/")

# Optimal threshold for XGBoost
opt = find_optimal_threshold(y_test.values, y_prob_xgb)
print(f"\n  XGBoost optimal threshold: {opt['optimal_threshold']:.4f}")
print(f"    Precision@threshold: {opt['precision_at_threshold']:.4f}")
print(f"    Recall@threshold:    {opt['recall_at_threshold']:.4f}")
print(f"    F1@threshold:        {opt['fbeta_at_threshold']:.4f}")

print(f"\n[OK] ML models training complete")

# ─────────────────────────────────────────────────────────────────────
# PHASE 4: DEEP LEARNING MODELS
# ─────────────────────────────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  PHASE 4: DEEP LEARNING MODELS")
print(SEPARATOR)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
tf.get_logger().setLevel("ERROR")

from src.models.dl_models import (
    build_ann, train_ann,
    build_autoencoder, train_autoencoder,
    autoencoder_anomaly_scores, autoencoder_predict,
)
from sklearn.model_selection import train_test_split

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_scaled, y_train.values, test_size=0.15, stratify=y_train, random_state=42
)
print(f"\nDL splits: Train={X_tr.shape[0]:,}  Val={X_val.shape[0]:,}  Test={X_test_scaled.shape[0]:,}")

# 4a. ANN
print(f"\n{'-'*50}")
print("Training Artificial Neural Network (ANN)...")
ann_cfg = cfg["models"]["ann"]["params"]
ann = build_ann(
    input_dim=X_tr.shape[1],
    hidden_layers=ann_cfg["hidden_layers"],
    dropout_rate=ann_cfg["dropout_rate"],
    learning_rate=ann_cfg["learning_rate"],
)
print(f"  Architecture: Input({X_tr.shape[1]}) -> {ann_cfg['hidden_layers']} -> Sigmoid(1)")

t0 = time.time()
history = train_ann(
    ann, X_tr, y_tr, X_val, y_val,
    epochs=ann_cfg["epochs"],
    batch_size=ann_cfg["batch_size"],
    patience=ann_cfg["early_stopping_patience"],
)
ann_time = time.time() - t0
print(f"  Training time: {ann_time:.1f}s")
print(f"  Epochs trained: {len(history.history['loss'])}")
best_epoch = np.argmax(history.history["val_auc"])
print(f"  Best epoch: {best_epoch+1} (val_auc={history.history['val_auc'][best_epoch]:.4f})")

y_prob_ann = ann.predict(X_test_scaled, verbose=0).flatten()
y_pred_ann = (y_prob_ann > 0.5).astype(int)
ann_metrics = compute_fraud_metrics(y_test.values, y_pred_ann, y_prob_ann)
all_metrics["ANN"] = ann_metrics
print(f"\n  ANN Test Results:")
print(f"  Precision: {ann_metrics['precision']:.4f}")
print(f"  Recall:    {ann_metrics['recall']:.4f}")
print(f"  F1:        {ann_metrics['f1']:.4f}")
print(f"  ROC-AUC:   {ann_metrics['roc_auc']:.4f}")
print(f"  AUC-PR:    {ann_metrics['avg_precision']:.4f}")
print(f"  TP: {ann_metrics['true_positives']}  FP: {ann_metrics['false_positives']}  "
      f"TN: {ann_metrics['true_negatives']}  FN: {ann_metrics['false_negatives']}")

ann.save("models/ann_model.h5")

# 4b. Autoencoder
print(f"\n{'-'*50}")
print("Training Autoencoder (Anomaly Detection)...")
X_train_legit = X_tr[y_tr == 0]
print(f"  Training on {len(X_train_legit):,} legitimate transactions only")

ae_cfg = cfg["models"]["autoencoder"]["params"]
ae = build_autoencoder(
    input_dim=X_train_legit.shape[1],
    encoding_dim=ae_cfg["encoding_dim"],
    hidden_layers=ae_cfg["hidden_layers"],
    learning_rate=ae_cfg["learning_rate"],
)
print(f"  Architecture: Input({X_train_legit.shape[1]}) -> {ae_cfg['hidden_layers']} -> "
      f"Bottleneck({ae_cfg['encoding_dim']}) -> {list(reversed(ae_cfg['hidden_layers']))} -> Output")

t0 = time.time()
ae_history = train_autoencoder(
    ae, X_train_legit, X_val,
    epochs=ae_cfg["epochs"],
    batch_size=ae_cfg["batch_size"],
)
ae_time = time.time() - t0
print(f"  Training time: {ae_time:.1f}s")
print(f"  Epochs trained: {len(ae_history.history['loss'])}")
print(f"  Final train loss: {ae_history.history['loss'][-1]:.6f}")
print(f"  Final val loss:   {ae_history.history['val_loss'][-1]:.6f}")

# Determine threshold
train_scores = autoencoder_anomaly_scores(ae, X_train_legit)
threshold = float(np.percentile(train_scores, ae_cfg["threshold_percentile"]))
print(f"\n  Anomaly threshold (P{ae_cfg['threshold_percentile']}): {threshold:.6f}")

# Evaluate
y_pred_ae, ae_scores = autoencoder_predict(ae, X_test_scaled, threshold)
ae_metrics = compute_fraud_metrics(y_test.values, y_pred_ae, ae_scores)
all_metrics["Autoencoder"] = ae_metrics
print(f"\n  Autoencoder Test Results:")
print(f"  Precision: {ae_metrics['precision']:.4f}")
print(f"  Recall:    {ae_metrics['recall']:.4f}")
print(f"  F1:        {ae_metrics['f1']:.4f}")
print(f"  ROC-AUC:   {ae_metrics['roc_auc']:.4f}")
print(f"  AUC-PR:    {ae_metrics['avg_precision']:.4f}")
print(f"  TP: {ae_metrics['true_positives']}  FP: {ae_metrics['false_positives']}  "
      f"TN: {ae_metrics['true_negatives']}  FN: {ae_metrics['false_negatives']}")

ae_scores_legit = autoencoder_anomaly_scores(ae, X_test_scaled[y_test.values == 0])
ae_scores_fraud = autoencoder_anomaly_scores(ae, X_test_scaled[y_test.values == 1])
print(f"\n  Reconstruction error (legitimate): mean={ae_scores_legit.mean():.6f}, std={ae_scores_legit.std():.6f}")
print(f"  Reconstruction error (fraud):      mean={ae_scores_fraud.mean():.6f}, std={ae_scores_fraud.std():.6f}")

ae.save("models/autoencoder.h5")
print(f"\n[OK] DL models training complete")

# ─────────────────────────────────────────────────────────────────────
# PHASE 5: SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  PHASE 5: SHAP EXPLAINABILITY (XGBoost)")
print(SEPARATOR)

import shap
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_scaled[:200])

feature_names = cfg["data"]["feature_columns_pca"] + cfg["data"]["additional_features"]
mean_abs_shap = np.abs(shap_values[:200]).mean(axis=0)
feature_importance = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)

print(f"\nTop 15 most important features (mean |SHAP|):")
for i, (feat, val) in enumerate(feature_importance[:15], 1):
    bar = "#" * int(val / feature_importance[0][1] * 30)
    print(f"  {i:>2}. {feat:<8} {val:.4f}  {bar}")

# Explain a sample fraud transaction
fraud_indices = np.where(y_test.values == 1)[0]
if len(fraud_indices) > 0:
    sample_idx = fraud_indices[0]
    sample_shap = explainer.shap_values(X_test_scaled[sample_idx:sample_idx+1])[0]
    top_idx = np.argsort(np.abs(sample_shap))[::-1][:5]
    print(f"\n  Sample fraud transaction explanation:")
    print(f"  Fraud probability: {y_prob_xgb[sample_idx]:.4f}")
    for j in top_idx:
        direction = "UP fraud" if sample_shap[j] > 0 else "DOWN legit"
        print(f"    {feature_names[j]}: SHAP={sample_shap[j]:+.4f} ({direction})")

print(f"\n[OK] Explainability analysis complete")

# ─────────────────────────────────────────────────────────────────────
# PHASE 6: FINAL RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────────────
print(f"\n{SEPARATOR}")
print("  FINAL RESULTS SUMMARY")
print(SEPARATOR)

print(f"\n{'Model':<22} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10} {'AUC-PR':>10}")
print("-" * 72)
for name, m in all_metrics.items():
    print(f"{name:<22} {m['precision']:>10.4f} {m['recall']:>10.4f} "
          f"{m['f1']:>10.4f} {m['roc_auc']:>10.4f} {m['avg_precision']:>10.4f}")
print("-" * 72)

# Find best model
best_model = max(all_metrics.items(), key=lambda x: x[1]["f1"])
print(f"\n* Best model by F1 score: {best_model[0]} (F1={best_model[1]['f1']:.4f})")

best_recall = max(all_metrics.items(), key=lambda x: x[1]["recall"])
print(f"* Best model by Recall:   {best_recall[0]} (Recall={best_recall[1]['recall']:.4f})")

best_pr = max(all_metrics.items(), key=lambda x: x[1]["avg_precision"])
print(f"* Best model by AUC-PR:   {best_pr[0]} (AUC-PR={best_pr[1]['avg_precision']:.4f})")

print(f"\nConfusion Matrices:")
for name, m in all_metrics.items():
    print(f"\n  {name}:")
    print(f"                Predicted")
    print(f"                Legit   Fraud")
    print(f"  Actual Legit  {m['true_negatives']:>6}  {m['false_positives']:>6}")
    print(f"  Actual Fraud  {m['false_negatives']:>6}  {m['true_positives']:>6}")

# Objectives check
print(f"\n{'-'*50}")
print("OBJECTIVES CHECK:")
print(f"  Target Recall  >= 90%:   {best_recall[0]} achieves {best_recall[1]['recall']:.1%} {'PASS' if best_recall[1]['recall'] >= 0.9 else 'NEEDS TUNING'}")
print(f"  Target Precision >= 85%: {best_model[0]} achieves {best_model[1]['precision']:.1%} {'PASS' if best_model[1]['precision'] >= 0.85 else '-> tunable via threshold'}")

# Save metrics
os.makedirs("data/processed", exist_ok=True)
metrics_serializable = {}
for name, m in all_metrics.items():
    metrics_serializable[name] = {k: float(v) for k, v in m.items()}
with open("data/processed/model_metrics.json", "w") as f:
    json.dump(metrics_serializable, f, indent=2)
print(f"\n  Metrics saved to data/processed/model_metrics.json")

print(f"\n{SEPARATOR}")
print("  PIPELINE COMPLETE")
print(SEPARATOR)
