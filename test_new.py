import os
import ast
import cv2
import joblib
import numpy as np
import pandas as pd
from natsort import natsorted
from tensorflow.keras.models import load_model
from tqdm import tqdm

# =========================================================
# CONFIG
# =========================================================
test_video = "/home/intern-tech/Downloads/test_video.mp4"
frames_folder = "./test_video_frames"
input_csv = "./frame_cluster_test.csv"      # optional; will be created if absent
output_csv = "./frame_data_predicted_seq_final_cluster.csv"
output_video = "./predicted_seq_vid_final_cluster.mp4"

fps = 10
timesteps_default = 10

model_path = "/home/intern-tech/Downloads/model_4_hammercurl_dynamic_new/gym_form_analyzer/bilstm_seq_model_cluster.h5"
scaler_path = "/home/intern-tech/Downloads/model_4_hammercurl_dynamic_new/gym_form_analyzer/scaler_cluster.pkl"
features_path = "/home/intern-tech/Downloads/model_4_hammercurl_dynamic_new/gym_form_analyzer/feature_columns_cluster.pkl"

# =========================================================
# STEP 1: VIDEO → FRAMES
# =========================================================
def extract_frames(video_path, out_dir, target_fps=10):
    """Extract frames from the given video into a folder."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"❌ Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(video_fps / target_fps)))

    print(f"[INFO] Extracting frames: video_fps={video_fps:.2f}, stride={stride}, total={total_frames}")
    saved = 0
    pbar = tqdm(total=total_frames, desc="Extracting Frames", unit="frame")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % stride == 0:
            out_path = os.path.join(out_dir, f"frame_{saved:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    print(f"[INFO] ✅ Extracted {saved} frames → {out_dir}")
    return saved

# =========================================================
# UTILS
# =========================================================
def safe_eval(v):
    if isinstance(v, str):
        try:
            x = ast.literal_eval(v)
            return list(x) if isinstance(x, (list, tuple)) else [x]
        except Exception:
            return [0.0]
    elif isinstance(v, (list, tuple, np.ndarray)):
        return list(v)
    elif np.isscalar(v):
        return [v]
    return [0.0]

def expand_tuple_columns(df):
    new_cols, data = [], []
    for col in df.columns:
        if col.startswith(("yolo_", "cluster_")):
            expanded = df[col].apply(safe_eval)
            maxlen = max(len(x) for x in expanded)
            padded = np.array([x + [0.0] * (maxlen - len(x)) for x in expanded])
            for i in range(padded.shape[1]):
                new_cols.append(f"{col}_{['x','y','z','conf'][i] if i<4 else f'v{i}'}")
                data.append(padded[:, i])
        else:
            new_cols.append(col)
            data.append(df[col].values)
    return pd.DataFrame(np.column_stack(data), columns=new_cols)

def make_sequences(X, t):
    return np.array([X[i:i+t] for i in range(len(X)-t)])

def get_images(root):
    valid = (".jpg",".jpeg",".png")
    paths=[]
    for s,_,fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(valid):
                paths.append(os.path.join(s,f))
    return natsorted(paths)

# =========================================================
# STEP 2: EXTRACT FRAMES
# =========================================================
extract_frames(test_video, frames_folder, fps)

# =========================================================
# STEP 3: LOAD MODEL + SCALER
# =========================================================
print("[INFO] Loading model and scaler...")
model = load_model(model_path)
scaler = joblib.load(scaler_path)
feature_cols = joblib.load(features_path)
model_timesteps = model.input_shape[1] or timesteps_default
print(f"[INFO] Model timesteps: {model_timesteps}")

# =========================================================
# STEP 4: PREPARE INPUT CSV (features per frame)
# =========================================================
if not os.path.exists(input_csv):
    raise FileNotFoundError(
        f"[ERROR] {input_csv} not found.\n"
        f"You must generate frame_cluster_test.csv from your clustering pipeline first."
    )

print("[INFO] Loading CSV data...")
df = pd.read_csv(input_csv)
labels = df["label"].values if "label" in df.columns else np.zeros(len(df))
X = df.drop(columns=["frame_number","label"], errors="ignore").values
print(f"[INFO] Loaded CSV shape: {X.shape}")

# Align feature dimensions
def align_features(X, scaler, model):
    model_in = model.input_shape[-1]
    scaler_in = getattr(scaler, "n_features_in_", model_in)
    print(f"[DEBUG] Features: X={X.shape[1]}, scaler={scaler_in}, model={model_in}")
    target = min(X.shape[1], scaler_in, model_in)
    if X.shape[1] > target:
        X = X[:, :target]
    elif X.shape[1] < target:
        X = np.hstack([X, np.zeros((X.shape[0], target - X.shape[1]))])
    return X

X = align_features(X, scaler, model)
X_scaled = scaler.transform(X)

# =========================================================
# STEP 5: SEQUENCE GENERATION + PREDICTION
# =========================================================
print("[INFO] Creating sequences and running inference...")
X_seq = make_sequences(X_scaled, model_timesteps)
y_prob = model.predict(X_seq, batch_size=32, verbose=1)
y_pred = (y_prob >= 0.5).astype(int).flatten()

# Pad predictions to align with original frame count
pad = np.zeros(model_timesteps)
pred_full = np.concatenate([pad, y_pred])[:len(X_scaled)]
prob_full = np.concatenate([np.zeros(model_timesteps), y_prob.flatten()])[:len(X_scaled)]

print(f"[RESULT] Frames: {len(pred_full)}, Mean prob={y_prob.mean():.4f}")

# =========================================================
# STEP 6: SAVE PREDICTIONS CSV
# =========================================================
pred_df = pd.DataFrame({
    "frame_number": np.arange(len(pred_full)),
    "pred_label": pred_full.astype(int),
    "probability": prob_full
})
pred_df.to_csv(output_csv, index=False)
print(f"[INFO] Saved predictions → {output_csv}")

# =========================================================
# STEP 7: ANNOTATED VIDEO CREATION
# =========================================================
print("[INFO] Creating annotated video...")
frames = get_images(frames_folder)
if not frames:
    raise RuntimeError(f"No frames found in {frames_folder}")

frame0 = cv2.imread(frames[0])
h, w, _ = frame0.shape
out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

for i, path in enumerate(frames):
    img = cv2.imread(path)
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h))
    if i < len(pred_full):
        lbl = "Correct" if pred_full[i] == 1 else "Incorrect"
        color = (0,255,0) if lbl == "Correct" else (0,0,255)
        prob = f"{prob_full[i]:.2f}"
        cv2.putText(img, f"{lbl} ({prob})", (40,60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
    out.write(img)

out.release()
print(f"[INFO] ✅ Annotated video saved → {output_video}")
print("[DONE] Inference completed successfully.")
