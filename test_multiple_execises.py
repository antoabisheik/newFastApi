
import os
import ast
import cv2
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from natsort import natsorted

# -------------------------------
# Configuration
# -------------------------------
input_csv = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/output/frame_data_unlabeled.csv"       # CSV with frame, YOLO keys, SMPL vertices
output_csv = "frame_data_predicted19.csv"     # CSV with predicted label
frames_folder = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images"
output_video_path = "predicted.mp4"
fps = 20

model_path = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/multitask_bilstm_model.h5"
scaler_path = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/multitask_scaler.pkl"

# -------------------------------
# Expand tuple columns (YOLO + SMPL)
# -------------------------------
def expand_tuple_columns(df):
    new_cols = []
    expanded_data = []

    for col in df.columns:
        if col.startswith("smpl_v"):
            expanded = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
            expanded = np.vstack(expanded.values)  # (n, 3)
            for i, axis in enumerate(["x", "y", "z"]):
                new_cols.append(f"{col}_{axis}")
                expanded_data.append(expanded[:, i])

        elif col.startswith("yolo_"):
            expanded = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
            expanded = np.vstack(expanded.values)  # (n, 3)
            for i, axis in enumerate(["x", "y", "conf"]):
                new_cols.append(f"{col}_{axis}")
                expanded_data.append(expanded[:, i])

        else:
            expanded_data.append(df[col].values)
            new_cols.append(col)

    expanded_df = pd.DataFrame(np.column_stack(expanded_data), columns=new_cols)
    return expanded_df

# -------------------------------
# Load CSV
# -------------------------------
df = pd.read_csv(input_csv)
print("[INFO] Loaded CSV:", df.shape)

# Expand tuples into numeric columns
df_expanded = expand_tuple_columns(df)
print("[INFO] Expanded CSV shape:", df_expanded.shape)

# -------------------------------
# Load scaler and model
# -------------------------------
scaler = joblib.load(scaler_path)
model = load_model(model_path)
print("[INFO] Model and scaler loaded")

# -------------------------------
# Extract features and normalize
# -------------------------------
X_raw = df_expanded.drop(columns=["frame_number", "label"], errors="ignore").values
X_scaled = scaler.transform(X_raw)
X = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))  # (samples, timesteps=1, features)
print("[INFO] Features reshaped for LSTM:", X.shape)

# -------------------------------
# Predict labels
# -------------------------------
y_pred_prob = model.predict(X, batch_size=32, verbose=1)
y_pred = (y_pred_prob >= 0.5).astype(int).flatten()  # threshold at 0.5
print("[INFO] Predictions done. Sample:", y_pred[:10])

# -------------------------------
# Add predicted label to DataFrame
# -------------------------------
df_expanded['label'] = y_pred

# -------------------------------
# Print predictions in terminal (concise)
# -------------------------------
print("\n[INFO] Frame predictions:")
for idx, label in zip(df_expanded['frame_number'], y_pred):
    print(f"Frame {idx}: {'Correct' if label == 1 else 'Incorrect'}")

# -------------------------------
# Summary statistics
# -------------------------------
total = len(y_pred)
correct_count = int(np.sum(y_pred))
incorrect_count = total - correct_count
print(f"\n[SUMMARY] Total frames: {total}")
print(f"[SUMMARY] Correct poses: {correct_count} ({correct_count/total*100:.2f}%)")
print(f"[SUMMARY] Incorrect poses: {incorrect_count} ({incorrect_count/total*100:.2f}%)")

# -------------------------------
# Save new CSV
# -------------------------------
df_expanded.to_csv(output_csv, index=False)
print(f"[INFO] Predicted labels saved to: {output_csv}")

# -------------------------------
# Collect frames in order (single folder)
# -------------------------------
def get_images(folder):
    valid_exts = ('.png', '.jpg', '.jpeg')
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(valid_exts)]
    return natsorted(files)

all_images = get_images(frames_folder)

if not all_images:
    raise ValueError("No frames found in the given folder!")

# -------------------------------
# Prepare video writer
# -------------------------------
frame_example = cv2.imread(all_images[0])
height, width, layers = frame_example.shape
frame_size = (width, height)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, frame_size)

# -------------------------------
# Overlay predicted label on each frame and write video
# -------------------------------
for idx, img_path in enumerate(all_images):
    img = cv2.imread(img_path)
    if img.shape[:2] != (height, width):
        img = cv2.resize(img, frame_size)

    if idx < len(y_pred):  # make sure we don’t go out of range
        label_text = 'Correct' if y_pred[idx] == 1 else 'Incorrect'
        color = (0, 255, 0) if y_pred[idx] == 1 else (0, 0, 255)  # green/red
        cv2.putText(img, label_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3, cv2.LINE_AA)

    out.write(img)

out.release()
print(f"[INFO] Predicted video saved at: {output_video_path}")
