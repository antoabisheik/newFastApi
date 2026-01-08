#!/usr/bin/env python3

"""

train_infer_bilstm_cluster_enhanced.py
 
Extended BiLSTM training + evaluation + inference pipeline

Includes:

  - Tuple-safe feature expansion

  - Sequence generation

  - Class-weighted BiLSTM training

  - Full metric suite (Acc, Precision, Recall, F1, ROC, Correlation)

  - Visualization of losses, accuracy, confusion matrix, and ROC curve

"""
 
import os

import ast

import numpy as np

import pandas as pd

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout, BatchNormalization

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (

    confusion_matrix, classification_report, roc_curve, auc,

    accuracy_score, precision_score, recall_score, f1_score

)

import seaborn as sns

import matplotlib.pyplot as plt

import joblib
 
# =========================================================

# CONFIG

# =========================================================

file_path = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/cluster_output_dataset_train_new/cluster_frame_data.csv"

MODEL_OUT = "bilstm_seq_model_cluster.h5"

SCALER_OUT = "scaler_cluster.pkl"

FEATURE_COLS_OUT = "feature_columns_cluster.pkl"

PREDICTION_OUT = "bilstm_predictions_cluster.csv"
 
TIMESTEPS = 10

EPOCHS = 80

BATCH_SIZE = 32

os.makedirs("plots", exist_ok=True)
 
# =========================================================

# SAFE TUPLE EXPANSION

# =========================================================

def expand_tuple_columns(df):

    """Expand tuple/string feature columns."""

    def safe_parse(x):

        if isinstance(x, str):

            try:

                val = ast.literal_eval(x)

                if isinstance(val, (list, tuple)):

                    return list(val)

                return [float(val)]

            except Exception:

                return [0.0]

        elif isinstance(x, (list, tuple, np.ndarray)):

            return list(x)

        elif np.isscalar(x):

            return [float(x)]

        else:

            return [0.0]
 
    new_cols, expanded_data = [], []

    for col in df.columns:

        if col.startswith(("smpl_v", "yolo_", "cluster_")):

            expanded = df[col].apply(safe_parse)

            max_len = max(len(v) for v in expanded)

            padded = np.array([v + [0.0]*(max_len - len(v)) for v in expanded])

            for i in range(padded.shape[1]):

                axis = ["x", "y", "z", "conf"][i] if i < 4 else f"v{i}"

                new_cols.append(f"{col}_{axis}")

                expanded_data.append(padded[:, i])

        else:

            new_cols.append(col)

            expanded_data.append(df[col].values)

    return pd.DataFrame(np.column_stack(expanded_data), columns=new_cols)
 
# =========================================================

# LOAD DATA

# =========================================================

print("[INFO] Loading dataset...")

df = pd.read_csv(file_path)

print(f"[INFO] Original shape: {df.shape}")

df_expanded = expand_tuple_columns(df)

print(f"[INFO] Expanded shape: {df_expanded.shape}")
 
# =========================================================

# FEATURES + LABELS

# =========================================================

label_col = [c for c in df_expanded.columns if c.lower() in ["label", "pose_label", "target", "y"]][0]

y_raw = df_expanded[label_col].astype(int).values

X_raw = df_expanded.drop(columns=[label_col, "frame_number"], errors="ignore")

print(f"[INFO] Features: {X_raw.shape}, Labels: {y_raw.shape}")
 
# =========================================================

# SCALING

# =========================================================

print("[INFO] Scaling features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_raw)
 
# =========================================================

# SEQUENCE CREATION

# =========================================================

def make_sequences(X, y, timesteps):

    X_seq, y_seq = [], []

    for i in range(len(X) - timesteps):

        X_seq.append(X[i:i+timesteps])

        y_seq.append(y[i+timesteps])

    return np.array(X_seq), np.array(y_seq)
 
X_seq, y_seq = make_sequences(X_scaled, y_raw, TIMESTEPS)

print(f"[INFO] Built sequences: {X_seq.shape}, {y_seq.shape}")
 
# =========================================================

# TRAIN/TEST SPLIT

# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42

)

print(f"[INFO] Train: {X_train.shape}, Test: {X_test.shape}")
 
# =========================================================

# CLASS WEIGHTS

# =========================================================

cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)

class_weights = dict(zip(np.unique(y_train), cw))

print("[INFO] Class Weights:", class_weights)
 
# =========================================================

# MODEL

# =========================================================

model = Sequential([

    Bidirectional(LSTM(128, return_sequences=True), input_shape=(TIMESTEPS, X_seq.shape[2])),

    BatchNormalization(), Dropout(0.4),

    Bidirectional(LSTM(64)), BatchNormalization(), Dropout(0.4),

    Dense(64, activation='relu'), BatchNormalization(), Dropout(0.3),

    Dense(1, activation='sigmoid')

])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),

              loss='binary_crossentropy', metrics=['accuracy'])

model.summary()
 
# =========================================================

# TRAINING

# =========================================================

early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(

    X_train, y_train, validation_data=(X_test, y_test),

    epochs=EPOCHS, batch_size=BATCH_SIZE,

    class_weight=class_weights, callbacks=[early_stop], verbose=1

)
 
# =========================================================

# SAVE MODEL + SCALER

# =========================================================

model.save(MODEL_OUT)

joblib.dump(scaler, SCALER_OUT)

joblib.dump(X_raw.columns.tolist(), FEATURE_COLS_OUT)

print(f"[INFO] Model saved → {MODEL_OUT}")

print(f"[INFO] Scaler saved → {SCALER_OUT}")
 
# =========================================================

# PREDICTIONS

# =========================================================

y_pred_prob = model.predict(X_test)

y_pred = (y_pred_prob >= 0.5).astype(int).flatten()
 
# =========================================================

# METRICS

# =========================================================

acc = accuracy_score(y_test, y_pred)

prec = precision_score(y_test, y_pred)

rec = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

roc_auc = auc(fpr, tpr)

corr = np.corrcoef(y_test, y_pred_prob.flatten())[0, 1]
 
print("\n================ METRICS ================")

print(f"Accuracy  : {acc:.4f}")

print(f"Precision : {prec:.4f}")

print(f"Recall    : {rec:.4f}")

print(f"F1-score  : {f1:.4f}")

print(f"ROC AUC   : {roc_auc:.4f}")

print(f"Corr(True,Prob): {corr:.4f}")

print("========================================")
 
# =========================================================

# VISUALIZATIONS

# =========================================================

# 1️⃣ Accuracy / Loss curves

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label='Train Acc')

plt.plot(history.history['val_accuracy'], label='Val Acc')

plt.title("Accuracy over Epochs")

plt.legend(); plt.tight_layout(); plt.savefig("plots/train_val_accuracy.png"); plt.close()
 
plt.figure(figsize=(8,5))

plt.plot(history.history['loss'], label='Train Loss')

plt.plot(history.history['val_loss'], label='Val Loss')

plt.title("Loss over Epochs")

plt.legend(); plt.tight_layout(); plt.savefig("plots/train_val_loss.png"); plt.close()
 
# 2️⃣ Confusion Matrix

plt.figure(figsize=(5,4))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")

plt.tight_layout(); plt.savefig("plots/confusion_matrix.png"); plt.close()
 
# 3️⃣ ROC Curve

plt.figure(figsize=(6,5))

plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")

plt.plot([0,1],[0,1],'k--')

plt.title("ROC Curve"); plt.xlabel("FPR"); plt.ylabel("TPR")

plt.legend(); plt.tight_layout(); plt.savefig("plots/roc_curve.png"); plt.close()
 
# 4️⃣ Correlation Matrix

plt.figure(figsize=(4,3))

sns.heatmap([[corr]], annot=True, fmt=".3f", cmap="coolwarm", cbar=False,

            xticklabels=["Pred Prob"], yticklabels=["True Label"])

plt.title("Correlation Matrix")

plt.tight_layout(); plt.savefig("plots/pred_corr_matrix.png"); plt.close()
 
# =========================================================

# SAVE PREDICTIONS

# =========================================================

pred_df = pd.DataFrame({

    "true_label": y_test,

    "pred_label": y_pred,

    "probability": y_pred_prob.flatten()

})

pred_df.to_csv(PREDICTION_OUT, index=False)

print(f"[INFO] Predictions saved → {PREDICTION_OUT}")
 
# =========================================================

# SUMMARY

# =========================================================

print("\n🏁 TRAINING COMPLETE")

print(f"Final Test Accuracy: {acc:.4f}")

print(f"Precision / Recall / F1: {prec:.4f} / {rec:.4f} / {f1:.4f}")

print(f"ROC AUC: {roc_auc:.4f}")

print("Plots saved in ./plots/")

 