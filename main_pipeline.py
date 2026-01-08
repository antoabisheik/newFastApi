import os
import numpy as np
import cv2
from PIL import Image
import time
import torch
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator

# Detectron2 imports
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg

# Renderer import (for SMPL overlay)#!/usr/bin/env python3
"""
Train BiLSTM model on band-wise mapped vertex CSV dataset
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================================================
# CONFIG
# =========================================================
CSV_PATH = "/home/intern-tech/camerahmr_bandwise/CameraHMR/output_videos_NEW/training_data.csv"

SEQ_LEN = 16
TEST_SIZE = 0.15
VAL_SIZE = 0.15

MODEL_OUT = "bilstm_canonical_model.h5"
SCALER_OUT = "scaler_canonical.pkl"

BATCH_SIZE = 16
EPOCHS = 50

PLOT_DIR = "training_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# =========================================================
# DATA GENERATOR (MEMORY-SAFE)
# =========================================================
class SlidingSequence(tf.keras.utils.Sequence):

    def __init__(self, X, y, seq_len=16, batch_size=16, shuffle=True):
        self.X = X
        self.y = y
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.start_indices = np.arange(0, len(X) - seq_len + 1)
        if shuffle:
            np.random.shuffle(self.start_indices)

    def __len__(self):
        return int(np.ceil(len(self.start_indices) / self.batch_size))

    def __getitem__(self, idx):
        batch_starts = self.start_indices[
            idx * self.batch_size : (idx + 1) * self.batch_size
        ]

        batch_X, batch_y = [], []
        for s in batch_starts:
            e = s + self.seq_len
            batch_X.append(self.X[s:e])
            batch_y.append(self.y[e - 1])

        return np.array(batch_X), np.array(batch_y)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.start_indices)

# =========================================================
# LOAD DATA
# =========================================================
print("\n========================")
print(" LOADING DATASET")
print("========================")

df = pd.read_csv(CSV_PATH)
print(f"✓ Loaded CSV: {CSV_PATH}")
print(f"✓ Total rows: {len(df)}")

# ---------------------------------------------------------
# ROBUST FEATURE DETECTION (FIXED)
# ---------------------------------------------------------
feature_cols = [
    c for c in df.columns
    if re.fullmatch(r"v\d+", c) or re.fullmatch(r"f_\d+", c)
]

if len(feature_cols) == 0:
    raise ValueError("❌ No valid numeric feature columns found!")

def feature_index(col):
    if col.startswith("v"):
        return int(col[1:])
    else:  # f_
        return int(col.split("_")[1])

feature_cols = sorted(feature_cols, key=feature_index)

print("✓ Feature columns detected:", len(feature_cols))
print("✓ First 5:", feature_cols[:5])
print("✓ Last 5 :", feature_cols[-5:])

X = df[feature_cols].values.astype(np.float32)
y = df["label"].values.astype(int)

print(f"✓ Feature dims: {X.shape[1]}")
print(f"✓ Labels: {np.unique(y)}")

# =========================================================
# NORMALIZE
# =========================================================
print("\n========================")
print(" NORMALIZING")
print("========================")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_OUT)

print(f"✓ Saved scaler → {SCALER_OUT}")

# =========================================================
# SPLIT
# =========================================================
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_scaled,
    y,
    test_size=TEST_SIZE,
    random_state=42,
    shuffle=True,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=VAL_SIZE,
    random_state=42,
    shuffle=True,
)

print("\n✓ Train:", X_train.shape)
print("✓ Val:  ", X_val.shape)
print("✓ Test: ", X_test.shape)

# =========================================================
# CREATE GENERATORS
# =========================================================
train_gen = SlidingSequence(X_train, y_train, SEQ_LEN, BATCH_SIZE, shuffle=True)
val_gen   = SlidingSequence(X_val,   y_val,   SEQ_LEN, BATCH_SIZE, shuffle=False)
test_gen  = SlidingSequence(X_test,  y_test,  SEQ_LEN, BATCH_SIZE, shuffle=False)

print(f"\n✓ Train batches: {len(train_gen)}")
print(f"✓ Val batches:   {len(val_gen)}")
print(f"✓ Test batches:  {len(test_gen)}")

# =========================================================
# MODEL
# =========================================================
print("\n========================")
print(" BUILDING MODEL")
print("========================")

num_features = len(feature_cols)

model = Sequential([
    Bidirectional(
        LSTM(128, return_sequences=True),
        input_shape=(SEQ_LEN, num_features),
    ),
    Dropout(0.25),
    Bidirectional(LSTM(64)),
    BatchNormalization(),
    Dense(64, activation="relu"),
    Dropout(0.25),
    Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# =========================================================
# TRAIN
# =========================================================
callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    ModelCheckpoint(MODEL_OUT, monitor="val_accuracy", save_best_only=True),
]

print("\n========================")
print(" TRAINING")
print("========================")

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

print(f"✓ Best model saved → {MODEL_OUT}")

# =========================================================
# PLOTS
# =========================================================
plt.figure(figsize=(7,5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.grid(True)
plt.savefig(f"{PLOT_DIR}/loss_curve.png")
plt.close()

plt.figure(figsize=(7,5))
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.legend()
plt.grid(True)
plt.savefig(f"{PLOT_DIR}/accuracy_curve.png")
plt.close()

print("✓ Training curves saved")

# =========================================================
# EVALUATE
# =========================================================
print("\n========================")
print(" EVALUATING")
print("========================")

y_true, y_pred = [], []

for Xb, yb in test_gen:
    prob = model.predict(Xb, verbose=0).flatten()
    pred = (prob > 0.5).astype(int)
    y_true.extend(yb.tolist())
    y_pred.extend(pred.tolist())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, digits=4))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Incorrect", "Correct"],
    yticklabels=["Incorrect", "Correct"],
)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/confusion_matrix.png")
plt.close()

print("\n✅ Training Completed Successfully\n")

from core.utils.renderer_pyrd import Renderer



import struct
import lzma
import asyncio
from websockets import serve
from flask import Flask
from threading import Thread

import asyncio



 
# ----------------------------------
# CONFIG
# ----------------------------------
INPUT_FOLDER = "obj_folder_"
OUTPUT_FOLDER = "main_output_lmza_objtobin_int16_3decimal"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
 
SCALE = 1000
PORT = 8766

# II=1

# ----------------------------------
# GLOBAL CACHE (IMPORTANT)
# ----------------------------------
compressed_frames = asyncio.Queue()
 
# ----------------------------------
# Flask HTTP server
# ----------------------------------
app = Flask(__name__)
 
@app.route("/")
def index():
    return "WebSocket file streaming server is running"

# ==========================================================
# CONFIGURATION
# ==========================================================

# ---- Which pipelines to run ----
RUN_IMAGE_PIPELINE = False   # Set True to run the single-folder image pipeline
RUN_VIDEO_PIPELINE = True    # Set True to run the batch video pipeline

# ---- Image pipeline configuration (first script) ----
IMAGE_BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/extracted_frames"
IMAGE_OUTPUT_FOLDER = "./output_test"
os.makedirs(IMAGE_OUTPUT_FOLDER, exist_ok=True)

# ---- Video pipeline configuration (second script) ----
VIDEO_BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/pose_normalization_pipeline/data"
OUTPUT_BASE_FOLDER = "./output_videos"
os.makedirs(OUTPUT_BASE_FOLDER, exist_ok=True)

# ---- YOLO Configuration (shared) ----
YOLO_MODEL = 'yolov8n.pt'
YOLO_CONFIDENCE = 0.3  # Lowered for better detection

# ---- OBJ Batching Configuration ----
OBJ_BATCH_SIZE = 64

# ==========================================================
# GLOBAL STATS FOR FINAL SUMMARY
# ==========================================================
GLOBAL_STATS = {
    "total_start_time": None,
    "categories": {},  # category -> exercise -> stats
    "timing_breakdown": {
        "image_loading": [],
        "yolo_detection": [],
        "detectron2_detection": [],
        "bbox_processing": [],
        "cam_intrinsics": [],
        "dataset_creation": [],
        "batch_preparation": [],
        "camerahmr_forward": [],
        "smpl_mesh_generation": [],
        "numpy_conversion": [],
        "vertices_extraction": [],
        "obj_saving": [],
        "mesh_normalization": []
    }
}

# ==========================================================
# MODEL INITIALIZATION (SHARED)
# ==========================================================
print("🚀 Initializing models...")
init_start = time.time()

# Initialize SMPL mesh estimator
estimator = HumanMeshEstimator()
estimator.model.eval()
device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
estimator.model.to(device)

# Initialize YOLO detection model
yolo_model = YOLO(YOLO_MODEL)
print(f"   ✓ YOLO model loaded: {YOLO_MODEL}")

# Initialize Detectron2 for fallback
print("   Loading Detectron2...")
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
cfg.MODEL.DEVICE = device
detectron2_predictor = DefaultPredictor(cfg)
print(f"   ✓ Detectron2 loaded")

init_time = time.time() - init_start
print(f"✅ Models initialized in {init_time:.2f}s\n")

# ==========================================================
# HELPER FUNCTIONS (SHARED)
# ==========================================================
def get_yolo_bbox(image, yolo_model, confidence=0.5, debug=False):
    """
    Get bounding box from YOLO detection
    Returns: bbox (x1, y1, x2, y2) or None
    """
    results = yolo_model(image, conf=confidence, verbose=False)

    if debug:
        print(f"  [YOLO DEBUG] Results count: {len(results)}")

    if len(results) == 0:
        if debug:
            print(f"  [YOLO DEBUG] No results returned")
        return None

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        if debug:
            print(f"  [YOLO DEBUG] No boxes detected")
        return None

    if debug:
        print(f"  [YOLO DEBUG] Total detections: {len(result.boxes)}")
        print(f"  [YOLO DEBUG] Classes: {result.boxes.cls.cpu().numpy()}")

    # Find person detections (class 0)
    person_detections = []
    for i, (box, cls, conf) in enumerate(zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf)):
        if int(cls) == 0:  # person class
            person_detections.append({
                'index': i,
                'box': box.cpu().numpy(),
                'confidence': float(conf),
                'area': (box[2] - box[0]) * (box[3] - box[1])
            })

    if debug:
        print(f"  [YOLO DEBUG] Person detections: {len(person_detections)}")
        if person_detections:
            for pd in person_detections:
                print(f"    → Conf: {pd['confidence']:.3f}, Area: {pd['area']:.0f}")

    if len(person_detections) == 0:
        return None

    # Get the largest person detection by area
    best_detection = max(person_detections, key=lambda x: x['area'])
    bbox = best_detection['box']

    x1, y1, x2, y2 = bbox.astype(int)

    # Add padding
    pad = 20
    h, w = image.shape[:2]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    if debug:
        print(f"  [YOLO DEBUG] Final bbox: ({x1}, {y1}, {x2}, {y2})")

    return (int(x1), int(y1), int(x2), int(y2))


def get_detectron2_bbox(image, predictor):
    """
    Get bounding box from Detectron2
    Returns: bbox (x1, y1, x2, y2) or None
    """
    outputs = predictor(image)

    pred_classes = outputs["instances"].pred_classes.cpu().numpy()
    scores = outputs["instances"].scores.cpu().numpy()
    boxes = outputs["instances"].pred_boxes.tensor.cpu().numpy()

    # Find person detections (class 0)
    person_mask = (pred_classes == 0) & (scores > 0.5)

    if not person_mask.any():
        return None

    # Get highest confidence person bbox
    person_boxes = boxes[person_mask]
    person_scores = scores[person_mask]
    best_idx = person_scores.argmax()
    bbox = person_boxes[best_idx]

    return tuple(bbox.astype(int))


def bbox_to_smpl_format(bbox):
    """
    Convert bbox (x1, y1, x2, y2) to SMPL format (center, scale)
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    bbox_center = np.array([[x1 + w/2, y1 + h/2]])
    bbox_scale = np.array([[max(w, h) / 200.0]])

    return bbox_center, bbox_scale


def run_smpl_estimation(image, bbox_center, bbox_scale, estimator):
    """
    Run SMPL mesh estimation with detailed timing.
    Returns:
        - vertices_np: (6890, 3) numpy array
        - timing: dict of timing stats
        - output_vertices: torch tensor (B, 6890, 3) for overlay
        - output_cam_trans: torch tensor (B, 3) for overlay
        - focal_length_: torch tensor (B,) predicted by CameraHMR
    """
    timing = {}

    # Camera intrinsics
    t_start = time.time()
    cam_int = estimator.get_cam_intrinsics(image)
    timing['cam_intrinsics'] = time.time() - t_start

    # Create dataset
    t_start = time.time()
    from core.datasets.dataset import Dataset
    dataset = Dataset(image, bbox_center, bbox_scale, cam_int, False, "")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    timing['dataset_creation'] = time.time() - t_start

    # Prepare batch
    t_start = time.time()
    from core.utils import recursive_to
    batch = next(iter(dataloader))
    batch = recursive_to(batch, estimator.device)
    timing['batch_preparation'] = time.time() - t_start

    # CameraHMR forward pass
    t_start = time.time()
    with torch.no_grad():
        out_smpl_params, out_cam, focal_length_ = estimator.model(batch)
    timing['camerahmr_forward'] = time.time() - t_start

    # Generate SMPL mesh
    t_start = time.time()
    output_vertices, output_joints, output_cam_trans = estimator.get_output_mesh(
        out_smpl_params, out_cam, batch
    )
    timing['smpl_mesh_generation'] = time.time() - t_start

    # Convert to numpy for OBJ
    t_start = time.time()
    vertices_np = output_vertices[0].detach().cpu().numpy()
    timing['numpy_conversion'] = time.time() - t_start

    return vertices_np, timing, output_vertices, output_cam_trans, focal_length_


def render_smpl_overlay(image_bgr, output_vertices, output_cam_trans, focal_length_, faces, save_path):
    """
    Render SMPL mesh overlay on the person using the same logic as HumanMeshEstimator.process_image.
    """
    img_h, img_w = image_bgr.shape[:2]

    # Focal length: use first element from predicted focal_length_ tensor
    focal_scalar = float(focal_length_[0].item()) if torch.is_tensor(focal_length_) else float(focal_length_)

    renderer = Renderer(
        focal_length=focal_scalar,
        img_w=img_w,
        img_h=img_h,
        faces=faces,
        same_mesh_color=True
    )

    # output_vertices: (B, 6890, 3), output_cam_trans: (B, 3)
    pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
    front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=image_bgr.copy())
    cv2.imwrite(save_path, front_view)
    renderer.delete()


def get_obj_folder_path(base_obj_folder, frame_idx, batch_size=64):
    """
    Get the appropriate obj folder path based on frame index
    Returns: folder_path (e.g., obj_folder_1, obj_folder_2, etc.)
    """
    folder_num = (frame_idx // batch_size) + 1
    folder_path = os.path.join(base_obj_folder, f"obj_folder_{folder_num}")
    os.makedirs(folder_path, exist_ok=True)
    return folder_path


def record_timing(timing_dict, key, value):
    """Record timing value in global stats"""
    if key in GLOBAL_STATS["timing_breakdown"]:
        GLOBAL_STATS["timing_breakdown"][key].append(value)

# ==========================================================
# IMAGE-ONLY PIPELINE
# ==========================================================
def get_image_files(base_folder):
    """Get all image files from a folder"""
    image_data = []

    if os.path.exists(base_folder):
        image_files = sorted([f for f in os.listdir(base_folder)
                              if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        for img_file in image_files:
            img_path = os.path.join(base_folder, img_file)
            image_data.append((img_path, 0, img_file))
        print(f"Found {len(image_files)} images in {base_folder}")
    else:
        print(f"Error: Folder not found: {base_folder}")
        return []

    return image_data


def process_image_folder():
    """
    Image folder pipeline:
    - Reads images from IMAGE_BASE_FOLDER
    - YOLO + Detectron2 + SMPL
    - Saves meshes as OBJ in batched folders (64 per folder)
    - Saves SMPL overlayed images
    - NO CSV files generated
    """
    print("\n" + "="*80)
    print("🖼  IMAGE FOLDER PIPELINE (EXTRACTED FRAMES)")
    print("="*80)

    image_data = get_image_files(IMAGE_BASE_FOLDER)

    if not image_data:
        print("No images found. Skipping image pipeline.")
        return

    # Overlay folder
    overlay_folder = os.path.join(IMAGE_OUTPUT_FOLDER, "overlays")
    os.makedirs(overlay_folder, exist_ok=True)

    # Base OBJ folder
    base_obj_folder = os.path.join(IMAGE_OUTPUT_FOLDER, "meshes")
    os.makedirs(base_obj_folder, exist_ok=True)

    detection_stats = {
        'yolo': 0,
        'detectron2': 0,
        'none': 0,
        'meshes': 0
    }

    print(f"\n🚀 Processing {len(image_data)} frames...")

    overall_start = time.time()

    for idx, (img_path, label, img_file) in enumerate(image_data):
        if idx % 50 == 0:
            print(f"\nProcessing frame {idx}/{len(image_data)-1}...")

        frame_start = time.time()

        # 1. Image loading
        t_start = time.time()
        original_img = cv2.imread(img_path)
        original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        t_load = time.time() - t_start
        record_timing({}, 'image_loading', t_load)

        # 2. YOLO Detection
        t_start = time.time()
        yolo_bbox = get_yolo_bbox(original_img_rgb, yolo_model, YOLO_CONFIDENCE, debug=(idx < 3))
        t_yolo = time.time() - t_start
        record_timing({}, 'yolo_detection', t_yolo)

        yolo_has_human = yolo_bbox is not None

        # 3. Detectron2 Fallback
        if yolo_has_human:
            bbox = yolo_bbox
            detection_method = 'YOLO'
            detection_stats['yolo'] += 1
            t_detectron = 0.0
        else:
            t_start = time.time()
            detectron2_bbox = get_detectron2_bbox(original_img, detectron2_predictor)
            t_detectron = time.time() - t_start
            record_timing({}, 'detectron2_detection', t_detectron)

            detectron2_has_human = detectron2_bbox is not None

            if detectron2_has_human:
                bbox = detectron2_bbox
                detection_method = 'Detectron2'
                detection_stats['detectron2'] += 1
            else:
                bbox = None
                detection_method = 'None'
                detection_stats['none'] += 1

        # 4. SMPL Mesh Estimation
        if bbox is None:
            continue  # Skip frames without detection

        # Convert bbox format
        t_start = time.time()
        bbox_center, bbox_scale = bbox_to_smpl_format(bbox)
        t_bbox = time.time() - t_start
        record_timing({}, 'bbox_processing', t_bbox)

        # Run SMPL
        vertices_np, smpl_timing, raw_vertices, cam_trans, focal_length_ = run_smpl_estimation(
            original_img_rgb, bbox_center, bbox_scale, estimator
        )

        # Record all SMPL timings
        for key, val in smpl_timing.items():
            record_timing({}, key, val)

        # Get appropriate OBJ folder
        obj_folder = get_obj_folder_path(base_obj_folder, idx, OBJ_BATCH_SIZE)
        
        # Save OBJ
        t_start = time.time()
        obj_path = os.path.join(obj_folder, f"{idx:05d}_smpl_mesh.obj")
        with open(obj_path, "w") as f:
            f.write(f"# Frame {idx} - {img_file}\n")
            f.write(f"# Detected with {detection_method}\n\n")
            for v in vertices_np:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        t_obj = time.time() - t_start
        record_timing({}, 'obj_saving', t_obj)

        # Save overlay image
        overlay_path = os.path.join(overlay_folder, f"{idx:05d}_smpl_overlay.jpg")
        render_smpl_overlay(
            original_img,
            raw_vertices,
            cam_trans,
            focal_length_,
            estimator.smpl_model.faces,
            overlay_path
        )

        detection_stats['meshes'] += 1

    total_time = time.time() - overall_start

    # Summary
    print(f"\n{'='*60}")
    print(f"📊 IMAGE PIPELINE SUMMARY")
    print(f"{'='*60}")

    print(f"\nDetection Statistics:")
    print(f"  YOLO: {detection_stats['yolo']} frames ({detection_stats['yolo']/len(image_data)*100:.1f}%)")
    print(f"  Detectron2: {detection_stats['detectron2']} frames ({detection_stats['detectron2']/len(image_data)*100:.1f}%)")
    print(f"  No detection: {detection_stats['none']} frames ({detection_stats['none']/len(image_data)*100:.1f}%)")
    print(f"  Meshes generated: {detection_stats['meshes']} frames")

    print(f"\nTiming Statistics:")
    print(f"  Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
    print(f"  Avg per frame: {total_time/len(image_data):.4f}s")
    print(f"  FPS: {len(image_data)/total_time:.2f}")

    print(f"\n✅ Image pipeline complete!")

# ==========================================================
# VIDEO PIPELINE
# ==========================================================
def extract_frames_from_video(video_path, output_folder):
    """
    Extract frames from video file
    Returns: list of (frame_path, label, frame_filename)
    """
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return []

    frame_data = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save frame
        frame_filename = f"frame_{frame_idx:05d}.jpg"
        frame_path = os.path.join(output_folder, frame_filename)
        cv2.imwrite(frame_path, frame)

        frame_data.append((frame_path, 0, frame_filename))
        frame_idx += 1

    cap.release()
    print(f"  Extracted {frame_idx} frames from {os.path.basename(video_path)}")
    return frame_data


def get_video_structure():
    """
    Scan the data folder and get all videos organized by category and exercise
    Returns: dict with structure {category: {exercise: [video_paths]}}
    """
    video_structure = {}

    if not os.path.exists(VIDEO_BASE_FOLDER):
        print(f"Error: Base folder not found: {VIDEO_BASE_FOLDER}")
        return video_structure

    # Iterate through categories (correct/incorrect)
    for category in os.listdir(VIDEO_BASE_FOLDER):
        category_path = os.path.join(VIDEO_BASE_FOLDER, category)
        if not os.path.isdir(category_path):
            continue

        video_structure[category] = {}

        # Iterate through exercises (bench_press, bicep_curls, etc.)
        for exercise in os.listdir(category_path):
            exercise_path = os.path.join(category_path, exercise)
            if not os.path.isdir(exercise_path):
                continue

            # Get all video files
            video_files = [f for f in os.listdir(exercise_path)
                           if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

            if video_files:
                video_structure[category][exercise] = [
                    os.path.join(exercise_path, vf) for vf in sorted(video_files)
                ]

    return video_structure



def process_video(video_path, category, exercise, video_name, estimator, yolo_model, detectron2_predictor):
    """
    Process a single video file
    """
    print(f"\n{'='*80}")
    print(f"📹 Processing: {category}/{exercise}/{video_name}")
    print(f"{'='*80}")

    # Create output folder for this video
    video_output_folder = os.path.join(OUTPUT_BASE_FOLDER, category, exercise, video_name.replace('.mp4', ''))
    os.makedirs(video_output_folder, exist_ok=True)

    # Extract frames
    frames_folder = os.path.join(video_output_folder, "frames")
    print(f"📦 Extracting frames...")
    frame_data = extract_frames_from_video(video_path, frames_folder)

    if not frame_data:
        print(f"⚠️ No frames extracted from {video_name}")
        return

    # Overlay folder
    overlay_folder = os.path.join(video_output_folder, "overlays")
    os.makedirs(overlay_folder, exist_ok=True)

    # Base OBJ folder
    base_obj_folder = os.path.join(video_output_folder, "meshes")
    os.makedirs(base_obj_folder, exist_ok=True)

    detection_stats = {
        'yolo': 0,
        'detectron2': 0,
        'none': 0,
        'meshes': 0
    }

    overall_start = time.time()

    # Process each frame
    for idx, (img_path, label, img_file) in enumerate(frame_data):
        if idx % 50 == 0:
            print(f"  Processing frame {idx}/{len(frame_data)-1}...")

        frame_start = time.time()

        # Load image
        t_start = time.time()
        original_img = cv2.imread(img_path)
        original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        t_load = time.time() - t_start
        record_timing({}, 'image_loading', t_load)

        # YOLO Detection
        t_start = time.time()
        yolo_bbox = get_yolo_bbox(original_img_rgb, yolo_model, YOLO_CONFIDENCE, debug=(idx == 0))
        t_yolo = time.time() - t_start
        record_timing({}, 'yolo_detection', t_yolo)

        yolo_has_human = yolo_bbox is not None

        # Detectron2 Fallback
        if yolo_has_human:
            bbox = yolo_bbox
            detection_method = 'YOLO'
            detection_stats['yolo'] += 1
            t_detectron = 0.0
        else:
            t_start = time.time()
            detectron2_bbox = get_detectron2_bbox(original_img, detectron2_predictor)
            t_detectron = time.time() - t_start
            record_timing({}, 'detectron2_detection', t_detectron)

            detectron2_has_human = detectron2_bbox is not None

            if detectron2_has_human:
                bbox = detectron2_bbox
                detection_method = 'Detectron2'
                detection_stats['detectron2'] += 1
            else:
                bbox = None
                detection_method = 'None'
                detection_stats['none'] += 1

        # SMPL Mesh Estimation
        if bbox is None:
            continue

        # Convert bbox format
        t_start = time.time()
        bbox_center, bbox_scale = bbox_to_smpl_format(bbox)
        t_bbox = time.time() - t_start
        record_timing({}, 'bbox_processing', t_bbox)

        # Run SMPL
        vertices_np, smpl_timing, raw_vertices, cam_trans, focal_length_ = run_smpl_estimation(
            original_img_rgb, bbox_center, bbox_scale, estimator
        )

        # Record all SMPL timings
        for key, val in smpl_timing.items():
            record_timing({}, key, val)

        # Get appropriate OBJ folder
        obj_folder = get_obj_folder_path(base_obj_folder, idx, OBJ_BATCH_SIZE)


        quantized = []

        # Save OBJ
        t_start = time.time()
        obj_path = os.path.join(obj_folder, f"{idx:05d}_.obj")
        with open(obj_path, "w") as f:
            f.write(f"# Frame {idx} - {img_file}\n")
            f.write(f"# Detected with {detection_method}\n\n")
            for v in vertices_np:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")





        
        # output_path = os.path.join(OUTPUT_FOLDER, f"{idx}.bin")
        with open(obj_path, "r") as f:
            for line in f:
                    if line.startswith("v "):
                        _, xs, ys, zs = line.split()
                        quantized.extend([
                            int(round(float(xs) * SCALE)),
                            int(round(float(ys) * SCALE)),
                            int(round(float(zs) * SCALE)),
                        ])
 
        binary_data = struct.pack(f"{len(quantized)}h", *quantized)
 
        compressed = lzma.compress(
            binary_data,
            format=lzma.FORMAT_XZ,
            preset=9,
            check=lzma.CHECK_CRC64,
        )
 
        # with open(output_path, "wb") as f:
        #     f.write(compressed)
 
        compressed_frames.put_nowait(compressed)

 
        # print(
        #     # f"[INIT] {file} → {len(compressed)} bytes "
        #     # f"(raw {len(binary_data)} bytes)"
        # )




        t_obj = time.time() - t_start
        record_timing({}, 'obj_saving', t_obj)

        # Save overlay image
        overlay_path = os.path.join(overlay_folder, f"{idx:05d}_smpl_overlay.jpg")
        render_smpl_overlay(
            original_img,
            raw_vertices,
            cam_trans,
            focal_length_,
            estimator.smpl_model.faces,
            overlay_path
        )

        detection_stats['meshes'] += 1

        # preprocess_files(idx+1)

    total_time = time.time() - overall_start






    # Per-video summary
    print(f"\n📊 Summary for {video_name}:")
    print(f"  Frames: {len(frame_data)}")
    print(f"  YOLO: {detection_stats['yolo']} ({detection_stats['yolo']/len(frame_data)*100:.1f}%)")
    print(f"  Detectron2: {detection_stats['detectron2']} ({detection_stats['detectron2']/len(frame_data)*100:.1f}%)")
    print(f"  No detection: {detection_stats['none']} ({detection_stats['none']/len(frame_data)*100:.1f}%)")
    print(f"  Meshes: {detection_stats['meshes']}")
    print(f"  Time: {total_time:.2f}s ({total_time/60:.2f} min)")
    print(f"  FPS: {len(frame_data)/total_time:.2f}")
    print(f"  Output: {video_output_folder}")

    # Update global stats
    if category not in GLOBAL_STATS["categories"]:
        GLOBAL_STATS["categories"][category] = {}

    if exercise not in GLOBAL_STATS["categories"][category]:
        GLOBAL_STATS["categories"][category][exercise] = {
            "videos_processed": 0,
            "total_frames": 0,
            "total_meshes": 0,
            "total_time": 0.0,
        }

    stats = GLOBAL_STATS["categories"][category][exercise]
    stats["videos_processed"] += 1
    stats["total_frames"] += len(frame_data)
    stats["total_meshes"] += detection_stats['meshes']
    stats["total_time"] += total_time




def preprocess_files(i):
    print("[INIT] Preprocessing OBJ files...")

    base_obj_folder = os.path.join("/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/output_videos/correct/bench_press/bench_press_correct", "meshes")

    INPUT_FOLDERs = os.path.join(base_obj_folder, f"obj_folder_{1}")
    obj_files = sorted(
    f for f in os.listdir(INPUT_FOLDERs)
    if f.lower().endswith(".obj"))
 
    for idx, file in enumerate(obj_files, start=1):
        input_path = os.path.join(INPUT_FOLDERs, file)
        output_path = os.path.join(OUTPUT_FOLDER, f"{1}.bin")
 
        quantized = []
 
        with open(input_path, "r") as f:
            for line in f:
                if line.startswith("v "):
                    _, xs, ys, zs = line.split()
                    quantized.extend([
                        int(round(float(xs) * SCALE)),
                        int(round(float(ys) * SCALE)),
                        int(round(float(zs) * SCALE)),
                    ])
 
        binary_data = struct.pack(f"{len(quantized)}h", *quantized)
 
        compressed = lzma.compress(
            binary_data,
            format=lzma.FORMAT_XZ,
            preset=9,
            check=lzma.CHECK_CRC64,
        )
 
        with open(output_path, "wb") as f:
            f.write(compressed)
 
        compressed_frames.append(compressed)
 
        print(
            f"[INIT] {file} → {len(compressed)} bytes "
            f"(raw {len(binary_data)} bytes)"
        )
 
    print(f"[INIT] Preprocessing done. {len(compressed_frames)} frames ready.")


def print_final_report():
    """
    Print comprehensive final report similar to the image provided
    """
    total_pipeline_time = time.time() - GLOBAL_STATS["total_start_time"]
    
    print("\n" + "="*80)
    print("📊 TIMING STATISTICS (seconds)")
    print("="*80)
    print(f"{'Operation':<30} {'Mean':<12} {'Min':<12} {'Max':<12} {'Total':<12}")
    print("-"*80)
    
    # Calculate and display timing statistics
    timing_order = [
        'image_loading',
        'yolo_detection',
        'detectron2_detection',
        'bbox_processing',
        'cam_intrinsics',
        'dataset_creation',
        'batch_preparation',
        'camerahmr_forward',
        'smpl_mesh_generation',
        'numpy_conversion',
        'vertices_extraction',
        'obj_saving',
        'mesh_normalization'
    ]
    
    for operation in timing_order:
        times = GLOBAL_STATS["timing_breakdown"].get(operation, [])
        if times and len(times) > 0:
            mean_val = np.mean(times)
            min_val = np.min(times)
            max_val = np.max(times)
            total_val = np.sum(times)
            print(f"{operation:<30} {mean_val:<12.4f} {min_val:<12.4f} {max_val:<12.4f} {total_val:<12.2f}")
    
    # Calculate total frames across all videos
    total_frames = 0
    for category_data in GLOBAL_STATS["categories"].values():
        for exercise_stats in category_data.values():
            total_frames += exercise_stats["total_frames"]
    
    avg_time_per_frame = total_pipeline_time / total_frames if total_frames > 0 else 0
    fps = total_frames / total_pipeline_time if total_pipeline_time > 0 else 0
    
    print("-"*80)
    print(f"{'TOTAL PER FRAME':<30} {avg_time_per_frame:<12.4f} {'':>12} {'':>12} {total_pipeline_time:<12.2f}")
    print("="*80)
    
    print("\n📋 Processing Summary:")
    print(f"   Total frames: {total_frames}")
    print(f"   Total time: {total_pipeline_time:.2f}s ({total_pipeline_time/60:.2f} minutes)")
    print(f"   Average time per frame: {avg_time_per_frame:.4f}s")
    print(f"   Frames per second: {fps:.2f} FPS")
    
    print("\n" + "="*80)
    print("🏁 EXERCISE-WISE SUMMARY")
    print("="*80)
    
    for category, exercises in GLOBAL_STATS["categories"].items():
        print(f"\n📂 CATEGORY: {category}")
        print("-" * 50)
        
        for exercise, stats in exercises.items():
            fps_exercise = stats["total_frames"] / stats["total_time"] if stats["total_time"] > 0 else 0
            
            print(f"\n  🏋️ Exercise: {exercise}")
            print(f"     • Videos processed : {stats['videos_processed']}")
            print(f"     • Total frames     : {stats['total_frames']}")
            print(f"     • Total meshes     : {stats['total_meshes']}")
            print(f"     • Total time       : {stats['total_time']:.2f}s ({stats['total_time']/60:.2f} min)")
            print(f"     • FPS              : {fps_exercise:.2f}")
    
    print("\n" + "="*80)
    print("✅ ALL PROCESSING COMPLETE!")
    print(f"   Total Pipeline Time: {total_pipeline_time:.2f}s ({total_pipeline_time/60:.2f} minutes)")
    print(f"   Output folder: {OUTPUT_BASE_FOLDER}")
    print("="*80)


def run_video_batch_pipeline():
    """
    Batch mode:
    - Scans VIDEO_BASE_FOLDER by category/exercise
    - Processes all videos
    - At the end, prints comprehensive final report
    """
    print("\n" + "="*80)
    print("🎬 VIDEO PROCESSING PIPELINE - BATCH MODE")
    print("="*80)

    GLOBAL_STATS["total_start_time"] = time.time()

    # Get all videos
    video_structure = get_video_structure()

    if not video_structure:
        print("❌ No videos found in the data folder!")
        return

    # Count total videos
    total_videos = sum(len(videos) for category_data in video_structure.values()
                       for videos in category_data.values())

    print(f"\n📊 Found {total_videos} videos to process:")
    for category, exercises in video_structure.items():
        print(f"\n  {category}:")
        for exercise, videos in exercises.items():
            print(f"    - {exercise}: {len(videos)} videos")

    # Process all videos
    video_counter = 0
    for category, exercises in video_structure.items():
        for exercise, video_paths in exercises.items():
            for video_path in video_paths:
                video_counter += 1
                video_name = os.path.basename(video_path)

                print(f"\n{'#'*80}")
                print(f"VIDEO {video_counter}/{total_videos}")
                print(f"{'#'*80}")

                try:
                    process_video(video_path, category, exercise, video_name,
                                  estimator, yolo_model, detectron2_predictor)
                    print(f"✅ Successfully processed {video_name}")
                except Exception as e:
                    print(f"❌ Error processing {video_name}: {str(e)}")
                    import traceback
                    traceback.print_exc()

    # Print final comprehensive report
    print_final_report()


# ----------------------------------
# WebSocket handler
# ----------------------------------
# async def ws_handler(ws):
#     print("[WS] Client connected")
 
#     for i, frame in enumerate(compressed_frames, start=1):
#         await ws.send(frame)
#         print(f"[WS] Sent frame {i}/{len(compressed_frames)}")
#         await asyncio.sleep(0.001)
 
#     print("[WS] Streaming finished")


async def ws_handler(ws):
    print("[WS] Client connected")

    while True:
        # Wait until next frame exists (non-blocking)
        compressed = await compressed_frames.get()

        # Send frame to client
        await ws.send(compressed)
        print("[WS] Sent frame")

        compressed_frames.task_done()



# ==========================================================
# MASTER MAIN
# ==========================================================
async def main2():
    if RUN_IMAGE_PIPELINE:
        process_image_folder()

    if RUN_VIDEO_PIPELINE:
        # run_video_batch_pipeline()
        Thread(target=run_video_batch_pipeline, daemon=True).start()
    print("Start Streaming.........")
    def run_flask():
        app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
        
    Thread(target=run_flask, daemon=True).start()

        # run_video_batch_pipeline()
        
            # 3️⃣ start WebSocket
    print(f"[SERVER] WebSocket running on ws://0.0.0.0:{PORT}")
    async with serve(ws_handler, "0.0.0.0", PORT):
        await asyncio.Future()


def main():
    if RUN_IMAGE_PIPELINE:
        process_image_folder()

    if RUN_VIDEO_PIPELINE:
        run_video_batch_pipeline()


if __name__ == "__main__":
    # main()
    asyncio.run(main2())












# import os
# import json
# import numpy as np
# import cv2
# from PIL import Image
# import time
# import torch
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # Detectron2 imports
# from detectron2 import model_zoo
# from detectron2.engine import DefaultPredictor
# from detectron2.config import get_cfg

# # Renderer import (for SMPL overlay)
# from core.utils.renderer_pyrd import Renderer

# # ==========================================================
# # CONFIGURATION
# # ==========================================================

# # ---- Which pipelines to run ----
# RUN_IMAGE_PIPELINE = False   # Set True to run the single-folder image pipeline
# RUN_VIDEO_PIPELINE = True    # Set True to run the batch video pipeline

# print(f"🔧 Configuration:")
# print(f"   RUN_IMAGE_PIPELINE: {RUN_IMAGE_PIPELINE}")
# print(f"   RUN_VIDEO_PIPELINE: {RUN_VIDEO_PIPELINE}")

# # ---- Band-wise vertex mapping ----
# VERTEX_MAPPING_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/posture_pipeline/assets/vertex_index_mapping.json"



# # ---- Image pipeline configuration (first script) ----
# IMAGE_BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/extracted_frames"
# IMAGE_OUTPUT_FOLDER = "./output_test_NEW"
# os.makedirs(IMAGE_OUTPUT_FOLDER, exist_ok=True)

# # ---- Video pipeline configuration (second script) ----
# VIDEO_BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/pose_normalization_pipeline/data"
# OUTPUT_BASE_FOLDER = "./output_videos_NEW"
# os.makedirs(OUTPUT_BASE_FOLDER, exist_ok=True)

# # ---- YOLO Configuration (shared) ----
# YOLO_MODEL = 'yolov8n.pt'
# YOLO_CONFIDENCE = 0.3  # Lowered for better detection

# # ---- OBJ Batching Configuration ----
# OBJ_BATCH_SIZE = 64

# # ==========================================================
# # LOAD BAND-WISE VERTEX MAPPING
# # ==========================================================
# def load_vertex_mapping(json_path):
#     with open(json_path, "r") as f:
#         data = json.load(f)

#     if "parts" not in data or not isinstance(data["parts"], list):
#         raise ValueError("'parts' must be a list in vertex_index_mapping.json")

#     vertex_mapping = {}

#     for part in data["parts"]:
#         if not isinstance(part, dict):
#             continue

#         part_name = part.get("part_name")
#         vertex_ids = part.get("global_vertex_ids")

#         if (
#             isinstance(part_name, str)
#             and isinstance(vertex_ids, list)
#             and len(vertex_ids) > 0
#         ):
#             vertex_mapping[part_name] = vertex_ids

#     if not vertex_mapping:
#         raise ValueError("No valid vertex bands found in JSON")

#     print(f"✓ Loaded {len(vertex_mapping)} body parts")
#     print(f"✓ Total vertices:",
#           sum(len(v) for v in vertex_mapping.values()))

#     # Optional: show a few bands
#     for k in list(vertex_mapping.keys())[:5]:
#         print(f"  - {k}: {len(vertex_mapping[k])} vertices")

#     return vertex_mapping


# # 🔴 ADD THIS LINE HERE
# VERTEX_MAPPING = load_vertex_mapping(VERTEX_MAPPING_PATH)
# # ==========================================================
# # BUILD REDUCED VERTEX SET (UNION OF ALL BANDS)
# # ==========================================================
# def get_reduced_vertex_indices(vertex_mapping):
#     idx_set = set()
#     for indices in vertex_mapping.values():
#         idx_set.update(indices)
#     return sorted(idx_set)


# REDUCED_VERTEX_INDICES = get_reduced_vertex_indices(VERTEX_MAPPING)
# print(f"✓ Reduced vertex count: {len(REDUCED_VERTEX_INDICES)}")
# def save_reduced_vertex_obj(vertices, save_path):
#     """
#     Save a single OBJ containing ONLY reduced SMPL vertices (vertex-only)
#     """
#     with open(save_path, "w") as f:
#         f.write("# Reduced SMPL vertices (band-wise union)\n")
#         f.write(f"# Vertex count: {vertices.shape[0]}\n\n")

#         for v in vertices:
#             f.write(f"v {v[0]} {v[1]} {v[2]}\n")

# # ==========================================================
# # GLOBAL STATS FOR FINAL SUMMARY
# # ==========================================================
# GLOBAL_STATS = {
#     "total_start_time": None,
#     "categories": {},  # category -> exercise -> stats
#     "timing_breakdown": {
#         "image_loading": [],
#         "yolo_detection": [],
#         "detectron2_detection": [],
#         "bbox_processing": [],
#         "cam_intrinsics": [],
#         "dataset_creation": [],
#         "batch_preparation": [],
#         "camerahmr_forward": [],
#         "smpl_mesh_generation": [],
#         "numpy_conversion": [],
#         "vertices_extraction": [],
#         "obj_saving": [],
#         "mesh_normalization": []
#     }
# }

# # ==========================================================
# # MODEL INITIALIZATION (SHARED)
# # ==========================================================
# print("🚀 Initializing models...")
# init_start = time.time()

# # Initialize SMPL mesh estimator
# estimator = HumanMeshEstimator()
# estimator.model.eval()
# device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
# estimator.model.to(device)

# # Initialize YOLO detection model
# yolo_model = YOLO(YOLO_MODEL)
# print(f"   ✓ YOLO model loaded: {YOLO_MODEL}")

# # Initialize Detectron2 for fallback
# print("   Loading Detectron2...")
# cfg = get_cfg()
# cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
# cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
# cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
# cfg.MODEL.DEVICE = device
# detectron2_predictor = DefaultPredictor(cfg)
# print(f"   ✓ Detectron2 loaded")

# init_time = time.time() - init_start
# print(f"✅ Models initialized in {init_time:.2f}s\n")

# # ==========================================================
# # HELPER FUNCTIONS (SHARED)
# # ==========================================================
# def get_yolo_bbox(image, yolo_model, confidence=0.5, debug=False):
#     """
#     Get bounding box from YOLO detection
#     Returns: bbox (x1, y1, x2, y2) or None
#     """
#     results = yolo_model(image, conf=confidence, verbose=False)

#     if debug:
#         print(f"  [YOLO DEBUG] Results count: {len(results)}")

#     if len(results) == 0:
#         if debug:
#             print(f"  [YOLO DEBUG] No results returned")
#         return None

#     result = results[0]

#     if result.boxes is None or len(result.boxes) == 0:
#         if debug:
#             print(f"  [YOLO DEBUG] No boxes detected")
#         return None

#     if debug:
#         print(f"  [YOLO DEBUG] Total detections: {len(result.boxes)}")
#         print(f"  [YOLO DEBUG] Classes: {result.boxes.cls.cpu().numpy()}")

#     # Find person detections (class 0)
#     person_detections = []
#     for i, (box, cls, conf) in enumerate(zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf)):
#         if int(cls) == 0:  # person class
#             person_detections.append({
#                 'index': i,
#                 'box': box.cpu().numpy(),
#                 'confidence': float(conf),
#                 'area': (box[2] - box[0]) * (box[3] - box[1])
#             })

#     if debug:
#         print(f"  [YOLO DEBUG] Person detections: {len(person_detections)}")
#         if person_detections:
#             for pd in person_detections:
#                 print(f"    → Conf: {pd['confidence']:.3f}, Area: {pd['area']:.0f}")

#     if len(person_detections) == 0:
#         return None

#     # Get the largest person detection by area
#     best_detection = max(person_detections, key=lambda x: x['area'])
#     bbox = best_detection['box']

#     x1, y1, x2, y2 = bbox.astype(int)

#     # Add padding
#     pad = 20
#     h, w = image.shape[:2]
#     x1 = max(0, x1 - pad)
#     y1 = max(0, y1 - pad)
#     x2 = min(w, x2 + pad)
#     y2 = min(h, y2 + pad)

#     if debug:
#         print(f"  [YOLO DEBUG] Final bbox: ({x1}, {y1}, {x2}, {y2})")

#     return (int(x1), int(y1), int(x2), int(y2))


# def get_detectron2_bbox(image, predictor):
#     """
#     Get bounding box from Detectron2
#     Returns: bbox (x1, y1, x2, y2) or None
#     """
#     outputs = predictor(image)

#     pred_classes = outputs["instances"].pred_classes.cpu().numpy()
#     scores = outputs["instances"].scores.cpu().numpy()
#     boxes = outputs["instances"].pred_boxes.tensor.cpu().numpy()

#     # Find person detections (class 0)
#     person_mask = (pred_classes == 0) & (scores > 0.5)

#     if not person_mask.any():
#         return None

#     # Get highest confidence person bbox
#     person_boxes = boxes[person_mask]
#     person_scores = scores[person_mask]
#     best_idx = person_scores.argmax()
#     bbox = person_boxes[best_idx]

#     return tuple(bbox.astype(int))


# def bbox_to_smpl_format(bbox):
#     """
#     Convert bbox (x1, y1, x2, y2) to SMPL format (center, scale)
#     """
#     x1, y1, x2, y2 = bbox
#     w = x2 - x1
#     h = y2 - y1

#     bbox_center = np.array([[x1 + w/2, y1 + h/2]])
#     bbox_scale = np.array([[max(w, h) / 200.0]])

#     return bbox_center, bbox_scale


# def extract_bandwise_vertices(full_vertices, vertex_mapping):
#     """
#     Extract vertices for each band from the full SMPL mesh
    
#     Args:
#         full_vertices: (6890, 3) numpy array of all SMPL vertices
#         vertex_mapping: dict with band names and vertex indices
    
#     Returns:
#         dict with band names as keys and their corresponding vertices as values
#     """
#     bandwise_vertices = {}
    
#     for band_name, vertex_indices in vertex_mapping.items():
#         try:
#             if not isinstance(vertex_indices, list):
#                 print(f"  ⚠️  Skipping {band_name}: indices are not a list")
#                 continue
            
#             if len(vertex_indices) == 0:
#                 print(f"  ⚠️  Skipping {band_name}: empty vertex list")
#                 continue
            
#             # Convert to numpy array and ensure valid indices
#             indices_array = np.array(vertex_indices, dtype=int)
            
#             # Validate indices are within range
#             if np.any(indices_array < 0) or np.any(indices_array >= len(full_vertices)):
#                 print(f"  ⚠️  Warning: {band_name} has out-of-range indices")
#                 # Filter to valid indices only
#                 valid_mask = (indices_array >= 0) & (indices_array < len(full_vertices))
#                 indices_array = indices_array[valid_mask]
            
#             if len(indices_array) == 0:
#                 print(f"  ⚠️  Skipping {band_name}: no valid indices after filtering")
#                 continue
            
#             # Extract vertices for this band
#             band_vertices = full_vertices[indices_array]
#             bandwise_vertices[band_name] = band_vertices
            
#         except Exception as e:
#             print(f"  ❌ Error extracting vertices for {band_name}: {e}")
#             continue
    
#     return bandwise_vertices


# def run_smpl_estimation(image, bbox_center, bbox_scale, estimator):
#     """
#     Run SMPL mesh estimation with detailed timing.
#     Returns:
#         - vertices_np: (6890, 3) numpy array
#         - bandwise_vertices: dict of band_name -> vertices
#         - timing: dict of timing stats
#         - output_vertices: torch tensor (B, 6890, 3) for overlay
#         - output_cam_trans: torch tensor (B, 3) for overlay
#         - focal_length_: torch tensor (B,) predicted by CameraHMR
#     """
#     timing = {}

#     # Camera intrinsics
#     t_start = time.time()
#     cam_int = estimator.get_cam_intrinsics(image)
#     timing['cam_intrinsics'] = time.time() - t_start

#     # Create dataset
#     t_start = time.time()
#     from core.datasets.dataset import Dataset
#     dataset = Dataset(image, bbox_center, bbox_scale, cam_int, False, "")
#     dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
#     timing['dataset_creation'] = time.time() - t_start

#     # Prepare batch
#     t_start = time.time()
#     from core.utils import recursive_to
#     batch = next(iter(dataloader))
#     batch = recursive_to(batch, estimator.device)
#     timing['batch_preparation'] = time.time() - t_start

#     # CameraHMR forward pass
#     t_start = time.time()
#     with torch.no_grad():
#         out_smpl_params, out_cam, focal_length_ = estimator.model(batch)
#     timing['camerahmr_forward'] = time.time() - t_start

#     # Generate SMPL mesh
#     t_start = time.time()
#     output_vertices, output_joints, output_cam_trans = estimator.get_output_mesh(
#         out_smpl_params, out_cam, batch
#     )
#     timing['smpl_mesh_generation'] = time.time() - t_start

#     # Convert to numpy for OBJ
#     t_start = time.time()
#     vertices_np = output_vertices[0].detach().cpu().numpy()
#     timing['numpy_conversion'] = time.time() - t_start

#     # Extract band-wise vertices
#     t_start = time.time()
#     bandwise_vertices = extract_bandwise_vertices(vertices_np, VERTEX_MAPPING)
#     timing['vertices_extraction'] = time.time() - t_start

#     return vertices_np, bandwise_vertices, timing, output_vertices, output_cam_trans, focal_length_


# def render_smpl_overlay(image_bgr, output_vertices, output_cam_trans, focal_length_, faces, save_path):
#     """
#     Render SMPL mesh overlay on the person using the same logic as HumanMeshEstimator.process_image.
#     """
#     img_h, img_w = image_bgr.shape[:2]

#     # Focal length: use first element from predicted focal_length_ tensor
#     focal_scalar = float(focal_length_[0].item()) if torch.is_tensor(focal_length_) else float(focal_length_)

#     renderer = Renderer(
#         focal_length=focal_scalar,
#         img_w=img_w,
#         img_h=img_h,
#         faces=faces,
#         same_mesh_color=True
#     )

#     # output_vertices: (B, 6890, 3), output_cam_trans: (B, 3)
#     pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
#     front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=image_bgr.copy())
#     cv2.imwrite(save_path, front_view)
#     renderer.delete()


# def save_bandwise_obj(bandwise_vertices, base_path, frame_idx, detection_method):
#     """
#     Save OBJ files for each band separately
    
#     Args:
#         bandwise_vertices: dict with band names and their vertices
#         base_path: base folder path for saving OBJ files
#         frame_idx: frame index
#         detection_method: detection method used (YOLO/Detectron2)
#     """
#     for band_name, vertices in bandwise_vertices.items():
#         # Create band-specific folder
#         band_folder = os.path.join(base_path, band_name)
#         os.makedirs(band_folder, exist_ok=True)
        
#         # Save OBJ file
#         obj_path = os.path.join(band_folder, f"{frame_idx:05d}_{band_name}.obj")
#         with open(obj_path, "w") as f:
#             f.write(f"# Frame {frame_idx} - Band: {band_name}\n")
#             f.write(f"# Detected with {detection_method}\n")
#             f.write(f"# Vertices: {len(vertices)}\n\n")
#             for v in vertices:
#                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")


# def save_bandwise_json(bandwise_vertices, base_path, frame_idx):
#     """
#     Save band-wise vertices as JSON for easier processing
    
#     Args:
#         bandwise_vertices: dict with band names and their vertices
#         base_path: base folder path
#         frame_idx: frame index
#     """
#     json_folder = os.path.join(base_path, "json")
#     os.makedirs(json_folder, exist_ok=True)
    
#     # Convert numpy arrays to lists for JSON serialization
#     json_data = {}
#     for band_name, vertices in bandwise_vertices.items():
#         json_data[band_name] = vertices.tolist()
    
#     json_path = os.path.join(json_folder, f"{frame_idx:05d}_bandwise.json")
#     with open(json_path, 'w') as f:
#         json.dump(json_data, f, indent=2)


# def get_obj_folder_path(base_obj_folder, frame_idx, batch_size=64):
#     """
#     Get the appropriate obj folder path based on frame index
#     Returns: folder_path (e.g., obj_folder_1, obj_folder_2, etc.)
#     """
#     folder_num = (frame_idx // batch_size) + 1
#     folder_path = os.path.join(base_obj_folder, f"obj_folder_{folder_num}")
#     os.makedirs(folder_path, exist_ok=True)
#     return folder_path


# def record_timing(timing_dict, key, value):
#     """Record timing value in global stats"""
#     if key in GLOBAL_STATS["timing_breakdown"]:
#         GLOBAL_STATS["timing_breakdown"][key].append(value)

# # ==========================================================
# # IMAGE-ONLY PIPELINE
# # ==========================================================
# def get_image_files(base_folder):
#     """Get all image files from a folder"""
#     image_data = []

#     if os.path.exists(base_folder):
#         image_files = sorted([f for f in os.listdir(base_folder)
#                               if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for img_file in image_files:
#             img_path = os.path.join(base_folder, img_file)
#             image_data.append((img_path, 0, img_file))
#         print(f"Found {len(image_files)} images in {base_folder}")
#     else:
#         print(f"Error: Folder not found: {base_folder}")
#         return []

#     return image_data


# def process_image_folder():
#     """
#     Image folder pipeline:
#     - Reads images from IMAGE_BASE_FOLDER
#     - YOLO + Detectron2 + SMPL
#     - Saves band-wise meshes as OBJ files
#     - Saves SMPL overlayed images
#     - NO CSV files generated
#     """
#     print("\n" + "="*80)
#     print("🖼  IMAGE FOLDER PIPELINE (EXTRACTED FRAMES)")
#     print("="*80)

#     if VERTEX_MAPPING is None:
#         print("❌ Vertex mapping not loaded. Cannot proceed.")
#         return

#     image_data = get_image_files(IMAGE_BASE_FOLDER)

#     if not image_data:
#         print("No images found. Skipping image pipeline.")
#         return

#     # Overlay folder
#     overlay_folder = os.path.join(IMAGE_OUTPUT_FOLDER, "overlays")
#     os.makedirs(overlay_folder, exist_ok=True)

#     # Base OBJ folder (now will contain band-wise subfolders)
#     base_obj_folder = os.path.join(IMAGE_OUTPUT_FOLDER, "meshes_bandwise")
#     os.makedirs(base_obj_folder, exist_ok=True)

#     detection_stats = {
#         'yolo': 0,
#         'detectron2': 0,
#         'none': 0,
#         'meshes': 0
#     }

#     print(f"\n🚀 Processing {len(image_data)} frames...")

#     overall_start = time.time()

#     for idx, (img_path, label, img_file) in enumerate(image_data):
#         if idx % 50 == 0:
#             print(f"\nProcessing frame {idx}/{len(image_data)-1}...")

#         frame_start = time.time()

#         # 1. Image loading
#         t_start = time.time()
#         original_img = cv2.imread(img_path)
#         original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
#         t_load = time.time() - t_start
#         record_timing({}, 'image_loading', t_load)

#         # 2. YOLO Detection
#         t_start = time.time()
#         yolo_bbox = get_yolo_bbox(original_img_rgb, yolo_model, YOLO_CONFIDENCE, debug=(idx < 3))
#         t_yolo = time.time() - t_start
#         record_timing({}, 'yolo_detection', t_yolo)

#         yolo_has_human = yolo_bbox is not None

#         # 3. Detectron2 Fallback
#         if yolo_has_human:
#             bbox = yolo_bbox
#             detection_method = 'YOLO'
#             detection_stats['yolo'] += 1
#             t_detectron = 0.0
#         else:
#             t_start = time.time()
#             detectron2_bbox = get_detectron2_bbox(original_img, detectron2_predictor)
#             t_detectron = time.time() - t_start
#             record_timing({}, 'detectron2_detection', t_detectron)

#             detectron2_has_human = detectron2_bbox is not None

#             if detectron2_has_human:
#                 bbox = detectron2_bbox
#                 detection_method = 'Detectron2'
#                 detection_stats['detectron2'] += 1
#             else:
#                 bbox = None
#                 detection_method = 'None'
#                 detection_stats['none'] += 1

#         # 4. SMPL Mesh Estimation
#         if bbox is None:
#             continue  # Skip frames without detection

#         # Convert bbox format
#         t_start = time.time()
#         bbox_center, bbox_scale = bbox_to_smpl_format(bbox)
#         t_bbox = time.time() - t_start
#         record_timing({}, 'bbox_processing', t_bbox)

#         # Run SMPL with band-wise extraction
#         vertices_np, bandwise_vertices, smpl_timing, raw_vertices, cam_trans, focal_length_ = run_smpl_estimation(
#             original_img_rgb, bbox_center, bbox_scale, estimator
#         )

#         # Record all SMPL timings
#         for key, val in smpl_timing.items():
#             record_timing({}, key, val)

#         # Get appropriate OBJ folder
#         obj_folder = get_obj_folder_path(base_obj_folder, idx, OBJ_BATCH_SIZE)
        
#         # Save band-wise OBJ files
#         t_start = time.time()
#         save_bandwise_obj(bandwise_vertices, obj_folder, idx, detection_method)
#         t_obj = time.time() - t_start
#         record_timing({}, 'obj_saving', t_obj)

#         # Save band-wise JSON
#         save_bandwise_json(bandwise_vertices, obj_folder, idx)

#         # Save overlay image
#         overlay_path = os.path.join(overlay_folder, f"{idx:05d}_smpl_overlay.jpg")
#         render_smpl_overlay(
#             original_img,
#             raw_vertices,
#             cam_trans,
#             focal_length_,
#             estimator.smpl_model.faces,
#             overlay_path
#         )

#         detection_stats['meshes'] += 1

#     total_time = time.time() - overall_start

#     # Summary
#     print(f"\n{'='*60}")
#     print(f"📊 IMAGE PIPELINE SUMMARY")
#     print(f"{'='*60}")

#     print(f"\nDetection Statistics:")
#     print(f"  YOLO: {detection_stats['yolo']} frames ({detection_stats['yolo']/len(image_data)*100:.1f}%)")
#     print(f"  Detectron2: {detection_stats['detectron2']} frames ({detection_stats['detectron2']/len(image_data)*100:.1f}%)")
#     print(f"  No detection: {detection_stats['none']} frames ({detection_stats['none']/len(image_data)*100:.1f}%)")
#     print(f"  Meshes generated: {detection_stats['meshes']} frames")

#     print(f"\nTiming Statistics:")
#     print(f"  Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
#     print(f"  Avg per frame: {total_time/len(image_data):.4f}s")
#     print(f"  FPS: {len(image_data)/total_time:.2f}")

#     print(f"\n✅ Image pipeline complete!")
#     print(f"   Band-wise meshes saved to: {base_obj_folder}")

# # ==========================================================
# # VIDEO PIPELINE
# # ==========================================================
# def extract_frames_from_video(video_path, output_folder):
#     """
#     Extract frames from video file
#     Returns: list of (frame_path, label, frame_filename)
#     """
#     os.makedirs(output_folder, exist_ok=True)

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"Error: Cannot open video {video_path}")
#         return []

#     frame_data = []
#     frame_idx = 0

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # Save frame
#         frame_filename = f"frame_{frame_idx:05d}.jpg"
#         frame_path = os.path.join(output_folder, frame_filename)
#         cv2.imwrite(frame_path, frame)

#         frame_data.append((frame_path, 0, frame_filename))
#         frame_idx += 1

#     cap.release()
#     print(f"  Extracted {frame_idx} frames from {os.path.basename(video_path)}")
#     return frame_data


# def get_video_structure():
#     """
#     Scan the data folder and get all videos organized by category and exercise
#     Returns: dict with structure {category: {exercise: [video_paths]}}
#     """
#     video_structure = {}

#     if not os.path.exists(VIDEO_BASE_FOLDER):
#         print(f"Error: Base folder not found: {VIDEO_BASE_FOLDER}")
#         return video_structure

#     # Iterate through categories (correct/incorrect)
#     for category in os.listdir(VIDEO_BASE_FOLDER):
#         category_path = os.path.join(VIDEO_BASE_FOLDER, category)
#         if not os.path.isdir(category_path):
#             continue

#         video_structure[category] = {}

#         # Iterate through exercises (bench_press, bicep_curls, etc.)
#         for exercise in os.listdir(category_path):
#             exercise_path = os.path.join(category_path, exercise)
#             if not os.path.isdir(exercise_path):
#                 continue

#             # Get all video files
#             video_files = [f for f in os.listdir(exercise_path)
#                            if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

#             if video_files:
#                 video_structure[category][exercise] = [
#                     os.path.join(exercise_path, vf) for vf in sorted(video_files)
#                 ]

#     return video_structure


# def process_video(video_path, category, exercise, video_name,
#                   estimator, yolo_model, detectron2_predictor):

#     print(f"\n{'='*80}")
#     print(f"📹 Processing: {category}/{exercise}/{video_name}")
#     print(f"{'='*80}")

#     video_output_folder = os.path.join(
#         OUTPUT_BASE_FOLDER, category, exercise, video_name.replace('.mp4', '')
#     )
#     os.makedirs(video_output_folder, exist_ok=True)

#     frames_folder = os.path.join(video_output_folder, "frames")
#     print("📦 Extracting frames...")
#     frame_data = extract_frames_from_video(video_path, frames_folder)

#     if not frame_data:
#         return

#     overlay_folder = os.path.join(video_output_folder, "overlays")
#     os.makedirs(overlay_folder, exist_ok=True)

#     reduced_obj_folder = os.path.join(video_output_folder, "meshes_reduced")
#     os.makedirs(reduced_obj_folder, exist_ok=True)

#     for idx, (img_path, _, _) in enumerate(frame_data):

#         frame_start = time.time()
#         frame_timing = {}

#         # --------------------------------------------------
#         # Image loading
#         # --------------------------------------------------
#         t0 = time.time()
#         img_bgr = cv2.imread(img_path)
#         img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
#         frame_timing["image_loading"] = time.time() - t0

#         # --------------------------------------------------
#         # YOLO detection
#         # --------------------------------------------------
#         t0 = time.time()
#         yolo_bbox = get_yolo_bbox(img_rgb, yolo_model, YOLO_CONFIDENCE)
#         frame_timing["yolo_detection"] = time.time() - t0

#         frame_timing["detectron2_detection"] = 0.0

#         if yolo_bbox is not None:
#             bbox = yolo_bbox
#             detection_method = "YOLO"
#         else:
#             t0 = time.time()
#             det2_bbox = get_detectron2_bbox(img_bgr, detectron2_predictor)
#             frame_timing["detectron2_detection"] = time.time() - t0

#             if det2_bbox is not None:
#                 bbox = det2_bbox
#                 detection_method = "Detectron2"
#             else:
#                 detection_method = "None"
#                 total_time = time.time() - frame_start
#                 print_frame_stats(idx, detection_method, frame_timing, total_time)
#                 continue

#         # --------------------------------------------------
#         # BBox conversion
#         # --------------------------------------------------
#         t0 = time.time()
#         bbox_center, bbox_scale = bbox_to_smpl_format(bbox)
#         frame_timing["bbox_processing"] = time.time() - t0

#         # --------------------------------------------------
#         # SMPL estimation
#         # --------------------------------------------------
#         vertices_np, _, smpl_timing, raw_vertices, cam_trans, focal_len = \
#             run_smpl_estimation(img_rgb, bbox_center, bbox_scale, estimator)

#         frame_timing.update(smpl_timing)

#         # --------------------------------------------------
#         # Save reduced OBJ
#         # --------------------------------------------------
#         reduced_vertices = vertices_np[REDUCED_VERTEX_INDICES]

#         obj_path = os.path.join(reduced_obj_folder, f"{idx:05d}.obj")
#         save_reduced_vertex_obj(reduced_vertices, obj_path)

#         # --------------------------------------------------
#         # Overlay
#         # --------------------------------------------------
#         overlay_path = os.path.join(overlay_folder, f"{idx:05d}_overlay.jpg")
#         render_smpl_overlay(
#             img_bgr,
#             raw_vertices,
#             cam_trans,
#             focal_len,
#             estimator.smpl_model.faces,
#             overlay_path
#         )

#         # --------------------------------------------------
#         # Print per-frame stats
#         # --------------------------------------------------
#         total_time = time.time() - frame_start
#         print_frame_stats(idx, detection_method, frame_timing, total_time)


# def print_frame_stats(frame_idx, detection_method, timing_dict, total_time):
#     def g(k):
#         return timing_dict.get(k, 0.0)

#     print(
#         f"[Frame {frame_idx:05d}] Detected: {detection_method}\n"
#         f"  load={g('image_loading'):.3f}s | "
#         f"yolo={g('yolo_detection'):.3f}s | "
#         f"det2={g('detectron2_detection'):.3f}s | "
#         f"bbox={g('bbox_processing'):.3f}s | "
#         f"camhmr={g('camerahmr_forward'):.3f}s | "
#         f"mesh={g('smpl_mesh_generation'):.3f}s | "
#         f"total={total_time:.3f}s"
#     )



#     # ==========================================================
# # MAIN ENTRY POINT
# # ==========================================================
# if __name__ == "__main__":
#     GLOBAL_STATS["total_start_time"] = time.time()

#     if RUN_IMAGE_PIPELINE:
#         process_image_folder()

#     if RUN_VIDEO_PIPELINE:
#         video_structure = get_video_structure()

#         if not video_structure:
#             print("❌ No videos found in VIDEO_BASE_FOLDER")
#         else:
#             for category, exercises in video_structure.items():
#                 for exercise, videos in exercises.items():
#                     for video_path in videos:
#                         video_name = os.path.basename(video_path)
#                         process_video(
#                             video_path,
#                             category,
#                             exercise,
#                             video_name,
#                             estimator,
#                             yolo_model,
#                             detectron2_predictor
#                         )

#     print("\n✅ Pipeline execution finished.")
