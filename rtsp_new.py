#!/usr/bin/env python3
"""
RTSP Stream Processing with Real-time SMPL, Vertex Mapping, and Inference
Captures ALL frames from RTSP camera stream at ~25 FPS and processes with SMPL
Performs real-time inference and measures timing for each stage
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import json
import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import threading
import queue
import time
import glob
import torch
import pickle
from collections import defaultdict
from tqdm import tqdm

# Import from seg_simple.py
from mesh_estimator import HumanMeshEstimator

# Try to import tensorflow/keras for model loading
try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("⚠️ TensorFlow not available. Install with: pip install tensorflow")

# =========================================================
# GPU CONFIGURATION
# =========================================================
print("\n" + "="*80)
print("GPU CONFIGURATION".center(80))
print("="*80)

if torch.cuda.is_available():
    print(f"\n✓ PyTorch CUDA available")
    print(f"  CUDA version: {torch.version.cuda}")
    print(f"  Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    print(f"\n✓ SMPL mesh estimation will use GPU")
    device = torch.device('cuda')
    print(f"✓ Default device set to: {device}")
else:
    print(f"\n⚠ PyTorch CUDA not available")
    print(f"  SMPL mesh estimation will use CPU (slower)")
    device = torch.device('cpu')

print("\n" + "="*80 + "\n")

# =========================================================
# CONFIGURATION DEFAULTS
# =========================================================
TARGET_HEIGHT = 1.7
FRAME_SKIP = 1  # Process EVERY frame (no skipping)
MAX_QUEUE_SIZE = 1000
TARGET_FPS = 25

# =========================================================
# MODEL LOADER
# =========================================================

class PostureClassifier:
    """Wrapper for loading and using trained posture classification model"""
    
    def __init__(self, model_path: str, scaler_path: Optional[str] = None, 
                 label_encoder_path: Optional[str] = None):
        """
        Initialize the classifier with model and preprocessing files
        
        Args:
            model_path: Path to .h5 model file
            scaler_path: Path to .pkl scaler file (optional)
            label_encoder_path: Path to .pkl label encoder file (optional)
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.label_encoder_path = label_encoder_path
        
        self.model = None
        self.scaler = None
        self.label_encoder = None
        
        self._load_model()
        self._load_preprocessors()
    
    def _load_model(self):
        """Load the Keras/TensorFlow model"""
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError("TensorFlow is required for model inference")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"\n📦 Loading model from: {self.model_path}")
        # self.model = keras.models.load_model(self.model_path)
        from keras.saving import load_model
        self.model = load_model(self.model_path, compile=False)

        print(f"✓ Model loaded successfully")
        
        # Print model summary
        print(f"\nModel Architecture:")
        self.model.summary()
    
    def _load_preprocessors(self):
        """Load scaler and label encoder if provided"""
        if self.scaler_path and os.path.exists(self.scaler_path):
            print(f"\n📦 Loading scaler from: {self.scaler_path}")
            with open(self.scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"✓ Scaler loaded successfully")
        
        if self.label_encoder_path and os.path.exists(self.label_encoder_path):
            print(f"\n📦 Loading label encoder from: {self.label_encoder_path}")
            with open(self.label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            print(f"✓ Label encoder loaded successfully")
    
    def preprocess(self, vertices: np.ndarray) -> np.ndarray:
        """
        Preprocess vertices for model input
        
        Args:
            vertices: Flattened vertex array (N,) or (1, N)
        
        Returns:
            Preprocessed array ready for model
        """
        # Ensure 2D shape
        if vertices.ndim == 1:
            vertices = vertices.reshape(1, -1)
        
        # Apply scaler if available
        if self.scaler is not None:
            vertices = self.scaler.transform(vertices)
        
        return vertices
    
    def predict(self, vertices: np.ndarray) -> Dict:
        """
        Make prediction on vertices
        
        Args:
            vertices: Flattened vertex array
        
        Returns:
            Dictionary with prediction results and timing
        """
        start_time = time.time()
        
        # Preprocess
        preprocess_start = time.time()
        X = self.preprocess(vertices)
        preprocess_time = time.time() - preprocess_start
        
        # Predict
        inference_start = time.time()
        predictions = self.model.predict(X, verbose=0)
        inference_time = time.time() - inference_start
        
        # Get predicted class and confidence
        predicted_proba = predictions[0]
        predicted_class_idx = np.argmax(predicted_proba)
        confidence = predicted_proba[predicted_class_idx]
        
        # Decode label if encoder available
        if self.label_encoder is not None:
            predicted_label = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        else:
            predicted_label = predicted_class_idx
        
        total_time = time.time() - start_time
        
        return {
            'predicted_class': int(predicted_class_idx),
            'predicted_label': predicted_label,
            'confidence': float(confidence),
            'probabilities': predicted_proba.tolist(),
            'timing': {
                'preprocess_ms': preprocess_time * 1000,
                'inference_ms': inference_time * 1000,
                'total_ms': total_time * 1000
            }
        }

# =========================================================
# UTILITY FUNCTIONS
# =========================================================

def print_gpu_memory_usage():
    """Print current GPU memory usage"""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            total = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"GPU {i} Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {total:.2f}GB total")

def ensure_dir(p: str) -> str:
    """Create directory if it doesn't exist"""
    os.makedirs(p, exist_ok=True)
    return p

def to_numpy(x):
    """Convert tensor to numpy array"""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def normalize_and_center(vertices: np.ndarray, target_height: float = 1.7) -> np.ndarray:
    """Normalize vertices to target height and center"""
    v = vertices.copy().astype(np.float32)
    min_y, max_y = v[:, 1].min(), v[:, 1].max()
    h = max_y - min_y
    if h > 1e-8:
        v *= (target_height / h)
    v[:, 1] -= v[:, 1].min()
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2.0
    v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2.0
    return v

# =========================================================
# VERTEX MAPPING APPLICATION
# =========================================================

def load_vertex_mapping(mapping_file: str) -> Dict:
    """Load vertex index mapping from JSON"""
    with open(mapping_file, 'r') as f:
        mapping = json.load(f)
    return mapping

def apply_vertex_mapping(vertices: np.ndarray, 
                         mapping: dict,
                         target_height: float = 1.7) -> Tuple[np.ndarray, Dict[str, int]]:
    """Apply vertex index mapping to extract consistent vertices from a frame."""
    vertices = normalize_and_center(vertices, target_height)
    
    extracted_vertices = []
    part_vertex_counts = defaultdict(int)
    
    for part_data in mapping["parts"]:
        if "joints" not in part_data or len(part_data["joints"]) == 0:
            continue
        
        part_name = part_data["part_name"]
        
        for joint_data in part_data["joints"]:
            global_vertex_ids = np.array(joint_data["global_vertex_ids"])
            
            if np.any(global_vertex_ids >= len(vertices)):
                raise ValueError(
                    f"Invalid vertex index in mapping for {part_name}: "
                    f"max index {global_vertex_ids.max()} exceeds vertex count {len(vertices)}"
                )
            
            joint_vertices = vertices[global_vertex_ids]
            extracted_vertices.append(joint_vertices)
            part_vertex_counts[part_name] += len(joint_vertices)
    
    if extracted_vertices:
        combined = np.vstack(extracted_vertices)
        return combined, dict(part_vertex_counts)
    else:
        return np.array([]), {}

# =========================================================
# OBJ FILE SAVING
# =========================================================

def save_obj(path: str, vertices: np.ndarray, faces: Optional[np.ndarray] = None, name: str = "mesh"):
    """Save vertices (and optionally faces) as OBJ file"""
    with open(path, 'w') as f:
        f.write(f"# {name}\n")
        f.write(f"# {len(vertices)} vertices\n")
        if faces is not None:
            f.write(f"# {len(faces)} faces\n")
        f.write("\n")
        
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        
        if faces is not None:
            f.write("\n")
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

# =========================================================
# VISUALIZATION WITH OVERLAY
# =========================================================

def overlay_mesh_on_frame(frame: np.ndarray, 
                          vertices: np.ndarray,
                          prediction_result: Dict,
                          thickness: int = 2) -> np.ndarray:
    """
    Overlay mesh points and prediction result on frame
    
    Args:
        frame: Original frame image
        vertices: 3D vertices (N, 3)
        prediction_result: Prediction dictionary from classifier
        thickness: Point thickness
    
    Returns:
        Frame with overlay
    """
    overlay = frame.copy()
    h, w = frame.shape[:2]
    
    # Simple orthographic projection (X, Y to image coords)
    # Normalize to image space
    if len(vertices) > 0:
        x_coords = vertices[:, 0]
        y_coords = vertices[:, 1]
        
        # Map to image coordinates (center and scale)
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        
        x_range = x_max - x_min if x_max > x_min else 1.0
        y_range = y_max - y_min if y_max > y_min else 1.0
        
        # Scale to fit 60% of frame
        scale = min(w * 0.6 / x_range, h * 0.6 / y_range)
        
        x_img = ((x_coords - x_min) * scale + w * 0.2).astype(int)
        y_img = (h * 0.8 - (y_coords - y_min) * scale).astype(int)
        
        # Draw points
        color = (0, 255, 0) if prediction_result['predicted_label'] == 1 else (0, 0, 255)
        
        for x, y in zip(x_img, y_img):
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(overlay, (x, y), thickness, color, -1)
    
    # Add prediction info
    label_text = f"Posture: {'CORRECT' if prediction_result['predicted_label'] == 1 else 'INCORRECT'}"
    conf_text = f"Confidence: {prediction_result['confidence']:.2%}"
    time_text = f"Inference: {prediction_result['timing']['total_ms']:.1f}ms"
    
    # Background rectangles for text
    cv2.rectangle(overlay, (10, 10), (400, 90), (0, 0, 0), -1)
    
    # Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (0, 255, 0) if prediction_result['predicted_label'] == 1 else (0, 0, 255)
    
    cv2.putText(overlay, label_text, (20, 35), font, 0.8, color, 2)
    cv2.putText(overlay, conf_text, (20, 60), font, 0.6, (255, 255, 255), 1)
    cv2.putText(overlay, time_text, (20, 80), font, 0.6, (255, 255, 255), 1)
    
    return overlay

# =========================================================
# RTSP FRAME CAPTURE
# =========================================================

class RTSPFrameCapture:
    """Capture frames from RTSP stream at ~25 FPS in a separate thread"""
    
    def __init__(self, rtsp_url: str, frame_folder: str, camera_id: str, 
                 target_fps: int = 25, stop_event: threading.Event = None):
        self.rtsp_url = rtsp_url
        self.frame_folder = frame_folder
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.stop_event = stop_event if stop_event else threading.Event()
        
        self.frame_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.capture_thread = None
        self.frame_count = 0
        self.saved_count = 0
        
        ensure_dir(frame_folder)
    
    def start(self):
        """Start capturing frames"""
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()
        print(f"📹 Started capturing from camera {self.camera_id} at ~{self.target_fps} FPS")
    
    def _capture_frames(self):
        """Internal method to capture frames from RTSP stream at target FPS"""
        cap = cv2.VideoCapture(self.rtsp_url)
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        
        if not cap.isOpened():
            print(f"❌ Camera {self.camera_id}: Failed to open RTSP stream")
            return
        
        stream_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"📹 Camera {self.camera_id} stream: {width}x{height} @ {stream_fps:.1f} FPS")
        
        frame_interval = 1.0 / self.target_fps
        last_capture_time = time.time()
        frames_dropped = 0
        
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if ret:
                current_time = time.time()
                
                if current_time - last_capture_time >= frame_interval:
                    frame_path = os.path.join(
                        self.frame_folder, 
                        f"frame_{self.saved_count:06d}.jpg"
                    )
                    cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    
                    try:
                        self.frame_queue.put((self.saved_count, frame_path, frame), block=False)
                    except queue.Full:
                        frames_dropped += 1
                    
                    self.saved_count += 1
                    last_capture_time = current_time
                
                self.frame_count += 1
                
                if self.saved_count % 100 == 0 and self.saved_count > 0:
                    actual_fps = self.saved_count / (time.time() - (current_time - last_capture_time))
                    print(f"📸 Camera {self.camera_id}: Captured {self.saved_count} frames "
                          f"(actual rate: {actual_fps:.1f} FPS)")
            else:
                time.sleep(0.1)
        
        cap.release()
        self.frame_queue.put(None)
        print(f"✅ Camera {self.camera_id}: Capture completed - {self.saved_count} frames saved")
    
    def get_frame(self, timeout: float = 1.0) -> Optional[Tuple[int, str, np.ndarray]]:
        """Get next frame from queue"""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def stop(self):
        """Stop capturing frames"""
        self.stop_event.set()
        if self.capture_thread:
            self.capture_thread.join(timeout=5)

# =========================================================
# FRAME PROCESSING WITH INFERENCE AND TIMING
# =========================================================

def process_frame_with_inference(frame_path: str,
                                 frame_img: np.ndarray,
                                 estimator: HumanMeshEstimator,
                                 vertex_mapping: Dict,
                                 classifier: PostureClassifier,
                                 obj_output_dir: str,
                                 overlay_output_dir: str,
                                 target_height: float = 1.7) -> Optional[Dict]:
    """
    Process a single frame with SMPL, vertex mapping, inference, and detailed timing
    
    Returns:
        Dictionary with results and timing information
    """
    timing = {}
    
    try:
        # Stage 1: SMPL Mesh Estimation
        mesh_start = time.time()
        res = estimator.run_single_image(frame_path)
        timing['mesh_estimation_ms'] = (time.time() - mesh_start) * 1000
        
        if res is None:
            return None
        
        vertices = to_numpy(res["vertices"][0])
        
        # Stage 2: Vertex Mapping (Bandwise Reduction)
        mapping_start = time.time()
        extracted_vertices, part_vertex_counts = apply_vertex_mapping(
            vertices, vertex_mapping, target_height
        )
        timing['vertex_mapping_ms'] = (time.time() - mapping_start) * 1000
        
        if len(extracted_vertices) == 0:
            return None
        
        # Stage 3: Model Inference
        vertices_flat = extracted_vertices.flatten()
        inference_start = time.time()
        prediction_result = classifier.predict(vertices_flat)
        timing['inference_ms'] = (time.time() - inference_start) * 1000
        
        # Stage 4: Overlay visualization
        overlay_start = time.time()
        overlay_frame = overlay_mesh_on_frame(frame_img, extracted_vertices, prediction_result)
        
        # Save overlay frame
        frame_name = os.path.splitext(os.path.basename(frame_path))[0]
        overlay_path = os.path.join(overlay_output_dir, f"{frame_name}_overlay.jpg")
        cv2.imwrite(overlay_path, overlay_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        timing['overlay_ms'] = (time.time() - overlay_start) * 1000
        
        # Save OBJ file
        obj_start = time.time()
        obj_path = os.path.join(obj_output_dir, f"{frame_name}_mapped.obj")
        save_obj(obj_path, extracted_vertices, None, f"{frame_name} mapped vertices")
        timing['obj_save_ms'] = (time.time() - obj_start) * 1000
        
        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Total processing time
        timing['total_processing_ms'] = sum(timing.values())
        
        return {
            'vertices': extracted_vertices,
            'vertices_flat': vertices_flat,
            'vertex_count': len(extracted_vertices),
            'part_vertex_counts': part_vertex_counts,
            'image_path': frame_path,
            'overlay_path': overlay_path,
            'obj_file': obj_path,
            'prediction': prediction_result,
            'timing': timing
        }
        
    except Exception as e:
        print(f"⚠️ Error processing {frame_path}: {str(e)}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None

# =========================================================
# RTSP STREAM PROCESSING PIPELINE WITH INFERENCE
# =========================================================

def process_rtsp_stream_with_inference(rtsp_url: str,
                                       camera_id: str,
                                       output_dir: str,
                                       vertex_mapping_file: str,
                                       model_path: str,
                                       scaler_path: Optional[str] = None,
                                       label_encoder_path: Optional[str] = None,
                                       duration: Optional[int] = None,
                                       target_fps: int = 25,
                                       target_height: float = 1.7,
                                       countdown: int = 5) -> Tuple[pd.DataFrame, Dict]:
    """
    Process RTSP stream with real-time inference and detailed timing
    
    Args:
        rtsp_url: RTSP stream URL
        camera_id: Camera identifier
        output_dir: Output directory
        vertex_mapping_file: Path to vertex mapping JSON
        model_path: Path to trained model (.h5 file)
        scaler_path: Path to scaler (.pkl file)
        label_encoder_path: Path to label encoder (.pkl file)
        duration: Recording duration in seconds
        target_fps: Target frame capture rate
        target_height: Normalize mesh height
        countdown: Countdown before starting
    """
    
    # Setup output structure
    timestamp = datetime.now().strftime("%H:%M:%S")
    session_name = f"{timestamp}_inference"
    session_dir = os.path.join(output_dir, session_name)
    
    frames_dir = os.path.join(session_dir, "frames")
    objs_dir = os.path.join(session_dir, "obj_files")
    overlay_dir = os.path.join(session_dir, "overlays")
    
    ensure_dir(frames_dir)
    ensure_dir(objs_dir)
    ensure_dir(overlay_dir)
    
    print("="*80)
    print("RTSP STREAM PROCESSING WITH REAL-TIME INFERENCE".center(80))
    print("="*80)
    
    print(f"\n[CONFIG]")
    print(f"  RTSP URL: {rtsp_url}")
    print(f"  Camera ID: {camera_id}")
    print(f"  Session: {session_name}")
    print(f"  Model: {model_path}")
    print(f"  Target FPS: {target_fps}")
    
    # Load vertex mapping
    print(f"\n[1/5] Loading vertex mapping...")
    vertex_mapping = load_vertex_mapping(vertex_mapping_file)
    expected_vertex_count = vertex_mapping["summary"]["total_output_vertices"]
    print(f"  ✓ Expected vertices per frame: {expected_vertex_count}")
    
    # Initialize classifier
    print(f"\n[2/5] Loading trained model...")
    classifier = PostureClassifier(
        model_path=model_path,
        scaler_path=scaler_path,
        label_encoder_path=label_encoder_path
    )
    
    # Initialize SMPL estimator
    print(f"\n[3/5] Initializing SMPL mesh estimator...")
    estimator = HumanMeshEstimator()
    
    # Countdown
    if countdown > 0:
        print(f"\n⏳ Recording will start in:")
        for i in range(countdown, 0, -1):
            print(f"   {i} seconds...")
            time.sleep(1)
    
    print("\n🔴 Recording started with real-time inference!")
    if duration is None:
        print("Press ENTER to stop recording...\n")
    
    # Start frame capture
    print(f"[4/5] Starting RTSP capture...")
    stop_event = threading.Event()
    capture = RTSPFrameCapture(rtsp_url, frames_dir, camera_id, target_fps, stop_event)
    capture.start()
    
    # Setup duration timer
    if duration:
        timer = threading.Timer(duration, stop_event.set)
        timer.start()
    
    # Manual stop listener
    def wait_for_enter():
        if duration is None:
            input()
            stop_event.set()
    
    stop_thread = threading.Thread(target=wait_for_enter, daemon=True)
    stop_thread.start()
    
    # Process frames with inference
    print(f"\n[5/5] Processing frames with real-time inference...")
    all_data = []
    timing_stats = defaultdict(list)
    processed_count = 0
    skipped_count = 0
    correct_count = 0
    incorrect_count = 0
    start_time = time.time()
    
    try:
        while True:
            frame_data = capture.get_frame(timeout=2.0)
            
            if frame_data is None:
                if stop_event.is_set():
                    break
                continue
            
            frame_idx, frame_path, frame_img = frame_data
            
            # Process with inference and timing
            result = process_frame_with_inference(
                frame_path,
                frame_img,
                estimator,
                vertex_mapping,
                classifier,
                obj_output_dir=objs_dir,
                overlay_output_dir=overlay_dir,
                target_height=target_height
            )
            
            if result is None:
                skipped_count += 1
                continue
            
            # Verify vertex count
            if result['vertex_count'] != expected_vertex_count:
                skipped_count += 1
                continue
            
            # Track prediction counts
            if result['prediction']['predicted_label'] == 1:
                correct_count += 1
            else:
                incorrect_count += 1
            
            # Store timing statistics
            for key, value in result['timing'].items():
                timing_stats[key].append(value)
            
            # Prepare data row
            data_row = {
                'session_name': session_name,
                'camera_id': camera_id,
                'frame_number': frame_idx,
                'frame_path': frame_path,
                'overlay_path': result['overlay_path'],
                'obj_file': result['obj_file'],
                'vertex_count': result['vertex_count'],
                'vertices': result['vertices_flat'].tolist(),
                'predicted_class': result['prediction']['predicted_class'],
                'predicted_label': result['prediction']['predicted_label'],
                'confidence': result['prediction']['confidence'],
                'mesh_estimation_ms': result['timing']['mesh_estimation_ms'],
                'vertex_mapping_ms': result['timing']['vertex_mapping_ms'],
                'inference_ms': result['timing']['inference_ms'],
                'overlay_ms': result['timing']['overlay_ms'],
                'total_processing_ms': result['timing']['total_processing_ms']
            }
            
            all_data.append(data_row)
            processed_count += 1
            
            # Print progress
            if processed_count % 10 == 0:
                elapsed = time.time() - start_time
                fps = processed_count / elapsed if elapsed > 0 else 0
                avg_total_ms = np.mean(timing_stats['total_processing_ms'])
                print(f"📊 Processed: {processed_count} | "
                      f"Correct: {correct_count} | Incorrect: {incorrect_count} | "
                      f"Speed: {fps:.2f} FPS | Avg time: {avg_total_ms:.1f}ms")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        stop_event.set()
    
    # Stop capture
    print("\n⏹️  Stopping capture...")
    stop_event.set()
    capture.stop()
    
    if duration and 'timer' in locals():
        timer.cancel()
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    elapsed_time = time.time() - start_time
    
    # Calculate timing statistics
    timing_summary = {}
    for key, values in timing_stats.items():
        timing_summary[key] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values))
        }
    
    print(f"\n[PROCESSING SUMMARY]")
    print(f"  Recording duration: {elapsed_time:.1f} seconds")
    print(f"  Frames captured: {capture.saved_count}")
    print(f"  Frames processed: {processed_count}")
    print(f"  Frames skipped: {skipped_count}")
    print(f"  Average processing speed: {processed_count/elapsed_time:.2f} FPS")
    print(f"\n[PREDICTION SUMMARY]")
    print(f"  Correct posture: {correct_count} ({correct_count/processed_count*100:.1f}%)")
    print(f"  Incorrect posture: {incorrect_count} ({incorrect_count/processed_count*100:.1f}%)")
    print(f"\n[TIMING BREAKDOWN (Average)]")
    print(f"  Mesh Estimation: {timing_summary['mesh_estimation_ms']['mean']:.1f}ms")
    print(f"  Vertex Mapping: {timing_summary['vertex_mapping_ms']['mean']:.1f}ms")
    print(f"  Model Inference: {timing_summary['inference_ms']['mean']:.1f}ms")
    print(f"  Overlay Generation: {timing_summary['overlay_ms']['mean']:.1f}ms")
    print(f"  Total Processing: {timing_summary['total_processing_ms']['mean']:.1f}ms")
    
    if not all_data:
        raise ValueError("No frames were successfully processed!")
    
    # Create DataFrame
    print(f"\n[CREATING DATASET]")
    df = pd.DataFrame(all_data)
    
    # Save to CSV
    output_csv = os.path.join(session_dir, f"{session_name}_processed.csv")
    df.to_csv(output_csv, index=False)
    print(f"  ✓ Saved dataset: {output_csv}")
    
    # Create metadata
    metadata = {
        'session_name': session_name,
        'session_directory': session_dir,
        'camera_id': camera_id,
        'rtsp_url': rtsp_url,
        'timestamp': timestamp,
        'recording_duration': elapsed_time,
        'target_fps': target_fps,
        'frames_captured': capture.saved_count,
        'frames_processed': processed_count,
        'frames_skipped': skipped_count,
        'processing_fps': processed_count / elapsed_time,
        'predictions': {
            'correct_count': correct_count,
            'incorrect_count': incorrect_count,
            'accuracy': correct_count / processed_count if processed_count > 0 else 0
        },
        'timing_statistics': timing_summary,
        'model_info': {
            'model_path': model_path,
            'scaler_path': scaler_path,
            'label_encoder_path': label_encoder_path
        },
        'vertex_dimensions': len(all_data[0]['vertices']),
        'expected_vertex_count': expected_vertex_count,
        'target_height': target_height,
        'output_csv': output_csv,
        'frames_directory': frames_dir,
        'obj_directory': objs_dir,
        'overlay_directory': overlay_dir
    }
    
    # Save metadata
    metadata_path = os.path.join(session_dir, f"{session_name}_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Saved metadata: {metadata_path}")
    
    print("\n" + "="*80)
    print("PROCESSING COMPLETE".center(80))
    print("="*80)
    
    print(f"\n📊 Session Summary:")
    print(f"   Duration: {elapsed_time:.1f}s at {target_fps} FPS target")
    print(f"   Processed: {processed_count} frames ({processed_count/elapsed_time:.2f} FPS)")
    print(f"   Predictions: {correct_count} correct, {incorrect_count} incorrect")
    print(f"   Average inference time: {timing_summary['total_processing_ms']['mean']:.1f}ms/frame")
    
    print(f"\n📁 Output Files:")
    print(f"   Dataset: {output_csv}")
    print(f"   Metadata: {metadata_path}")
    print(f"   Frames: {frames_dir}/ ({capture.saved_count} files)")
    print(f"   Overlays: {overlay_dir}/ ({processed_count} files)")
    print(f"   OBJ files: {objs_dir}/ ({processed_count} files)")
    
    print("\n✅ RTSP stream processing with inference complete!\n")
    
    return df, metadata

# =========================================================
# MAIN EXECUTION
# =========================================================

def main():
    parser = argparse.ArgumentParser(
        description="Process RTSP stream with real-time SMPL inference and detailed timing"
    )
    
    # RTSP configuration
    parser.add_argument("--rtsp_url", 
                       help="RTSP stream URL")
    parser.add_argument("--camera_ip", 
                       help="Camera IP for auto-generated RTSP URL")
    parser.add_argument("--camera_id", default="cam1",
                       help="Camera identifier")
    
    # Model configuration
    parser.add_argument("--model", required=True,
                       help="Path to trained model (.h5 file)")
    parser.add_argument("--scaler",
                       help="Path to scaler (.pkl file)")
    parser.add_argument("--label_encoder",
                       help="Path to label encoder (.pkl file)")
    
    # Processing configuration
    parser.add_argument("--output_dir", 
                       default="/home/intern-tech/output_bandwise",
                       help="Output directory")
    parser.add_argument("--vertex_mapping",
                       default="./vertex_index_mapping.json",
                       help="Path to vertex mapping JSON")
    parser.add_argument("--duration", type=int,
                       help="Recording duration in seconds")
    parser.add_argument("--target_fps", type=int, default=25,
                       help="Target frame capture rate")
    parser.add_argument("--target_height", type=float, default=1.7,
                       help="Normalize mesh height")
    parser.add_argument("--countdown", type=int, default=5,
                       help="Countdown seconds before starting")
    
    args = parser.parse_args()
    
    # Generate RTSP URL if camera_ip provided
    if args.camera_ip and not args.rtsp_url:
        args.rtsp_url = f"rtsp://admin:admin%40123@192.168.0.{args.camera_ip}:554/stream3"
        print(f"Generated RTSP URL: {args.rtsp_url}")
    
    if not args.rtsp_url:
        parser.error("Either --rtsp_url or --camera_ip must be provided")
    
    # Verify model files exist
    if not os.path.exists(args.model):
        parser.error(f"Model file not found: {args.model}")
    
    df, metadata = process_rtsp_stream_with_inference(
        rtsp_url=args.rtsp_url,
        camera_id=args.camera_id,
        output_dir=args.output_dir,
        vertex_mapping_file=args.vertex_mapping,
        model_path=args.model,
        scaler_path=args.scaler,
        label_encoder_path=args.label_encoder,
        duration=args.duration,
        target_fps=args.target_fps,
        target_height=args.target_height,
        countdown=args.countdown
    )
    
    print("\n" + "="*80)
    print("🎉 All done!")
    print("="*80)
    print(f"\nNext steps:")
    print(f"1. Review predictions: {metadata['output_csv']}")
    print(f"2. Check overlays: {metadata['overlay_directory']}")
    print(f"3. Analyze timing: See metadata JSON for detailed statistics")
    print("\n")

if __name__ == "__main__":
    main()
