"""
WebSocket SMPL Pipeline (Lightweight Version)
Receives images from client via WebSocket and processes them through SMPL model
Uses lightweight weight loading to reduce memory usage from 7.5GB to 2.5GB
"""

import os
import cv2
import base64
import numpy as np
import asyncio
import websockets
import json
import time
import torch
import shutil
from datetime import datetime
from ultralytics import YOLO
from mesh_estimator_lightweight import HumanMeshEstimatorLightweight as HumanMeshEstimator
from concurrent.futures import ThreadPoolExecutor
import threading

# Detectron2 imports (optional - used as fallback only)
try:
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    DETECTRON2_AVAILABLE = True
except ImportError:
    print("⚠️  Detectron2 not available - using YOLO only for detection")
    DETECTRON2_AVAILABLE = False

# Renderer import
from core.utils.renderer_pyrd import Renderer

import struct
import lzma

# ==========================================================
# CONFIGURATION
# ==========================================================

# WebSocket Configuration
WEBSOCKET_HOST = "0.0.0.0"
WEBSOCKET_PORT = 8765
WEBSOCKET_PING_INTERVAL = 20  # Send ping every 20 seconds
WEBSOCKET_PING_TIMEOUT = 60   # Close connection if no pong in 60 seconds
WEBSOCKET_CLOSE_TIMEOUT = 10  # Wait 10 seconds for close handshake

# Storage Configuration
STORAGE_BASE_FOLDER = "./websocket_data"
ARCHIVE_FOLDER = "./websocket_data_archive"
IMAGES_FOLDER = os.path.join(STORAGE_BASE_FOLDER, "images")
MESHES_FOLDER = os.path.join(STORAGE_BASE_FOLDER, "meshes")
OVERLAYS_FOLDER = os.path.join(STORAGE_BASE_FOLDER, "overlays")

# Threading Configuration
# Optimized for RTX 3060 (12GB VRAM)
# Can process 6-8 frames in parallel safely
MAX_WORKERS = 3  # Number of parallel processing threads

# Processing Configuration
ENABLE_IMAGE_SAVE = False         # Set to False to disable saving received images (saves ~3ms per frame + storage)
ENABLE_OBJ_SAVE = False           # Set to False to disable saving .obj files (saves ~20-30ms per frame + storage)
ENABLE_BIN_SAVE = True            # Set to False to disable saving .bin files (saves ~20-30ms per frame + storage)
ENABLE_OVERLAY_RENDER = True     # Set to False to disable overlay rendering (saves ~200-250ms per frame)

# Performance Optimization
USE_TORCH_COMPILE = False         # Enable torch.compile for faster inference (PyTorch 2.0+, first run slow)
USE_HALF_PRECISION = True        # Use FP16 (half precision) for ~2x speedup (may reduce accuracy slightly)
BATCH_PROCESSING = True          # Enable batched inference (experimental, for multiple frames)

# Archive old data function
def archive_old_data():
    """
    Move existing websocket_data to archive folder before starting new session
    """
    if os.path.exists(STORAGE_BASE_FOLDER):
        # Check if there's any data to archive
        if os.listdir(STORAGE_BASE_FOLDER):
            # Create archive folder
            os.makedirs(ARCHIVE_FOLDER, exist_ok=True)

            # Create timestamped archive folder
            archive_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_dest = os.path.join(ARCHIVE_FOLDER, f"session_{archive_timestamp}")

            print(f"📦 Archiving old data...")
            print(f"   Moving: {STORAGE_BASE_FOLDER} → {archive_dest}")

            try:
                shutil.move(STORAGE_BASE_FOLDER, archive_dest)
                print(f"   ✓ Archived successfully!")
            except Exception as e:
                print(f"   ⚠️  Archive failed: {e}")
                print(f"   Attempting to remove old data...")
                try:
                    shutil.rmtree(STORAGE_BASE_FOLDER)
                    print(f"   ✓ Old data removed")
                except Exception as e2:
                    print(f"   ❌ Failed to remove old data: {e2}")
        else:
            print(f"📁 Storage folder empty, no archiving needed")
    else:
        print(f"📁 No existing data to archive")

# Archive old data on startup
archive_old_data()

# Create all necessary folders
os.makedirs(IMAGES_FOLDER, exist_ok=True)
os.makedirs(MESHES_FOLDER, exist_ok=True)
os.makedirs(OVERLAYS_FOLDER, exist_ok=True)

# YOLO Configuration
YOLO_MODEL = 'yolov8n.pt'
YOLO_CONFIDENCE = 0.3

# Compression Configuration
SCALE = 1000

# ==========================================================
# GLOBAL VARIABLES
# ==========================================================
frame_counter = 0
frame_counter_lock = threading.Lock()
compressed_frames = asyncio.Queue()
session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

# Track-specific frame counters (thread-safe)
track_frame_counters = {}
track_counter_lock = threading.Lock()

# Renderer lock - prevents EGL context conflicts in multi-threaded environment
renderer_lock = threading.Lock()

# Thread pool executor for parallel processing
executor = None

# ==========================================================
# MODEL INITIALIZATION
# ==========================================================
print("🚀 Initializing models...")
init_start = time.time()

# Initialize SMPL mesh estimator
estimator = HumanMeshEstimator()
estimator.model.eval()
device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
estimator.model.to(device)

# Apply performance optimizations
if USE_HALF_PRECISION and device == 'cuda':
    print("   🚀 Enabling FP16 (half precision) for faster inference...")
    estimator.model = estimator.model.half()
    print("   ✓ FP16 enabled (expect ~2x speedup)")

if USE_TORCH_COMPILE:
    try:
        print("   🚀 Compiling model with torch.compile (first run will be slow)...")
        estimator.model = torch.compile(estimator.model, mode='reduce-overhead')
        print("   ✓ Model compiled (expect 20-30% speedup after warmup)")
    except Exception as e:
        print(f"   ⚠️  torch.compile failed: {e}")
        print("   ℹ️  Requires PyTorch 2.0+, continuing without compilation")

# Initialize YOLO detection model on CPU to save GPU memory
yolo_model = YOLO(YOLO_MODEL)
yolo_model.to('cpu')  # Move to CPU - only used as fallback
print(f"   ✓ YOLO model loaded: {YOLO_MODEL} (CPU mode to save GPU memory)")

# Detectron2 disabled to save GPU memory (1-2GB)
# Client sends bbox in JSON, so detection fallback is rarely needed
detectron2_predictor = None
print("   ⏭️  Detectron2 DISABLED to save GPU memory (using bbox from client)")

init_time = time.time() - init_start
print(f"✅ Models initialized in {init_time:.2f}s\n")

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_track_frame_number(track_id, entry_index):
    """
    Get and increment frame number for a specific track and entry
    Thread-safe counter for each track_id + entry_index combination
    """
    key = f"{track_id}_{entry_index}"
    with track_counter_lock:
        if key not in track_frame_counters:
            track_frame_counters[key] = 0
        track_frame_counters[key] += 1
        return track_frame_counters[key]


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
    Run SMPL mesh estimation
    Returns:
        - vertices_np: (6890, 3) numpy array
        - output_vertices: torch tensor (B, 6890, 3) for overlay
        - output_cam_trans: torch tensor (B, 3) for overlay
        - focal_length_: torch tensor (B,) predicted by CameraHMR
    """
    # Camera intrinsics
    cam_int = estimator.get_cam_intrinsics(image)

    # Create dataset
    from core.datasets.dataset import Dataset
    dataset = Dataset(image, bbox_center, bbox_scale, cam_int, False, "")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Prepare batch
    from core.utils import recursive_to
    batch = next(iter(dataloader))
    batch = recursive_to(batch, estimator.device)

    # Convert to half precision if enabled
    if USE_HALF_PRECISION and estimator.device.type == 'cuda':
        # Convert image tensors to FP16
        if 'img' in batch:
            batch['img'] = batch['img'].half()

    # CameraHMR forward pass
    with torch.no_grad():
        if USE_HALF_PRECISION and estimator.device.type == 'cuda':
            with torch.cuda.amp.autocast():
                out_smpl_params, out_cam, focal_length_ = estimator.model(batch)
        else:
            out_smpl_params, out_cam, focal_length_ = estimator.model(batch)

    # Generate SMPL mesh
    output_vertices, output_joints, output_cam_trans = estimator.get_output_mesh(
        out_smpl_params, out_cam, batch
    )

    # Convert to numpy for OBJ
    vertices_np = output_vertices[0].detach().cpu().numpy()

    return vertices_np, output_vertices, output_cam_trans, focal_length_


def render_smpl_overlay(image_bgr, output_vertices, output_cam_trans, focal_length_, faces, save_path):
    """
    Render SMPL mesh overlay on the person
    """
    img_h, img_w = image_bgr.shape[:2]

    # Focal length: use first element from predicted focal_length_ tensor
    focal_scalar = float(focal_length_[0].item()) if torch.is_tensor(focal_length_) else float(focal_length_)

    # Use lock to prevent EGL context conflicts in multi-threaded environment
    with renderer_lock:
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


def save_obj_and_compress(vertices_np, obj_path, idx):
    """
    Save OBJ file and create compressed binary version
    Returns: compressed binary data
    """
    # Save OBJ file
    with open(obj_path, "w") as f:
        f.write(f"# Frame {idx}\n")
        f.write(f"# Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for v in vertices_np:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")

    # Create compressed binary version
    quantized = []
    for v in vertices_np:
        quantized.extend([
            int(round(float(v[0]) * SCALE)),
            int(round(float(v[1]) * SCALE)),
            int(round(float(v[2]) * SCALE)),
        ])

    binary_data = struct.pack(f"{len(quantized)}h", *quantized)

    compressed = lzma.compress(
        binary_data,
        format=lzma.FORMAT_XZ,
        preset=9,
        check=lzma.CHECK_CRC64,
    )

    # Save compressed binary
    bin_path = obj_path.replace('.obj', '.bin')
    with open(bin_path, "wb") as f:
        f.write(compressed)

    print(f"  💾 Saved: {os.path.basename(obj_path)} ({len(compressed)} bytes compressed)")

    return compressed


def process_frame(frame, camera_id, reid_result, entry_index):
    """
    Process a single frame through the SMPL pipeline with multi-person support
    Uses bbox from JSON for person tracking
    Thread-safe processing with track-specific frame numbering
    """
    global frame_counter

    frame_start = time.time()
    timing = {}

    # Extract tracking information from reid_result (dictionary format)
    if isinstance(reid_result, dict):
        track_id = reid_result.get('track_id', 'unknown')
        person_name = reid_result.get('person_name', 'unknown')
        bbox_from_json = reid_result.get('bbox', None)  # [x1, y1, x2, y2]
        exercise = reid_result.get('exercise', 'unknown')
        reps = reid_result.get('reps', 'unknown')
        similarity = reid_result.get('similarity', 0.0)
    else:
        # Fallback if reid_result is not a dict
        track_id = 'unknown'
        person_name = str(reid_result)
        bbox_from_json = None
        exercise = 'unknown'
        reps = 'unknown'
        similarity = 0.0

    # Get thread-safe frame counter for this track
    track_frame_num = get_track_frame_number(track_id, entry_index)

    # Increment global frame counter (thread-safe)
    with frame_counter_lock:
        global_frame_num = frame_counter
        frame_counter += 1

    # Get thread ID for logging
    thread_id = threading.current_thread().name

    print(f"\n{'='*70}")
    print(f"📸 Global Frame {global_frame_num} | Track Frame {track_frame_num} | Thread: {thread_id}")
    print(f"   Camera: {camera_id} | Entry: {entry_index}")
    print(f"   👤 Track ID: {track_id} | Person: {person_name} | Similarity: {similarity:.3f}")
    print(f"   🏋️  Exercise: {exercise} | Reps: {reps}")
    if bbox_from_json:
        print(f"   📦 BBox from JSON: {bbox_from_json}")
    print(f"{'='*70}")

    # Generate filenames with camera_id, track_id, entry_id, and incremental number
    # Format: camID_trackID_entryID_frameNumber.ext
    base_filename = f"{camera_id}_track{track_id}_entry{entry_index}_frame{track_frame_num:04d}"

    image_filename = f"{base_filename}.jpg"
    mesh_filename = f"{base_filename}.obj"
    mesh_bin_filename = f"{base_filename}.bin"
    overlay_filename = f"{base_filename}_overlay.jpg"

    # File paths
    image_path = os.path.join(IMAGES_FOLDER, image_filename)
    mesh_path = os.path.join(MESHES_FOLDER, mesh_filename)
    mesh_bin_path = os.path.join(MESHES_FOLDER, mesh_bin_filename)
    overlay_path = os.path.join(OVERLAYS_FOLDER, overlay_filename)

    # Save received image (optional)
    if ENABLE_IMAGE_SAVE:
        save_start = time.time()
        success = cv2.imwrite(image_path, frame)
        timing['image_save'] = time.time() - save_start

        if success:
            print(f"  📥 Saved image: {image_filename} ({timing['image_save']*1000:.1f}ms)")
        else:
            print(f"  ⚠️  Failed to save image: {image_filename}")
    else:
        timing['image_save'] = 0.0
        print(f"  ⏭️  Image saving disabled")

    # Convert to RGB for processing
    rgb_start = time.time()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    timing['rgb_conversion'] = time.time() - rgb_start

    # Use bbox from JSON if available, otherwise fallback to detection
    bbox = None
    detection_method = 'None'
    timing['detection'] = 0.0

    if bbox_from_json is not None and len(bbox_from_json) == 4:
        # Use bbox directly from JSON (already in x1, y1, x2, y2 format)
        x1, y1, x2, y2 = bbox_from_json
        # Add small padding for better SMPL estimation
        pad = 10
        h, w = frame.shape[:2]
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        bbox = (int(x1), int(y1), int(x2), int(y2))
        detection_method = 'JSON'
        print(f"  ✓ Using bbox from JSON (with padding): {bbox}")
        timing['detection'] = 0.0  # No detection time needed
    else:
        # Fallback to YOLO detection if bbox not provided
        print(f"  ⚠️  No bbox in JSON, falling back to YOLO detection...")
        detection_start = time.time()
        yolo_bbox = get_yolo_bbox(frame_rgb, yolo_model, YOLO_CONFIDENCE, debug=False)
        timing['detection'] = time.time() - detection_start

        if yolo_bbox is not None:
            bbox = yolo_bbox
            detection_method = 'YOLO'
            print(f"  ✓ Detection: YOLO ({timing['detection']*1000:.1f}ms)")
        elif detectron2_predictor is not None:
            detectron2_start = time.time()
            detectron2_bbox = get_detectron2_bbox(frame, detectron2_predictor)
            detectron2_time = time.time() - detectron2_start
            timing['detection'] += detectron2_time

            if detectron2_bbox is not None:
                bbox = detectron2_bbox
                detection_method = 'Detectron2'
                print(f"  ✓ Detection: Detectron2 ({detectron2_time*1000:.1f}ms, YOLO failed)")
            else:
                print(f"  ⚠️  No person detected (total detection time: {timing['detection']*1000:.1f}ms)")
        else:
            print(f"  ⚠️  No person detected (YOLO: {timing['detection']*1000:.1f}ms, Detectron2 not available)")

    # Check if we have a valid bbox
    if bbox is None:
        print(f"\n⏱️  TIMING BREAKDOWN (SKIPPED FRAME):")
        print(f"  • Image save:        {timing['image_save']*1000:6.1f}ms")
        print(f"  • RGB conversion:    {timing['rgb_conversion']*1000:6.1f}ms")
        print(f"  • Detection:         {timing['detection']*1000:6.1f}ms")
        print(f"  • TOTAL:             {(time.time() - frame_start)*1000:6.1f}ms")
        print(f"  ⏭️  Skipping frame (no valid bbox)")
        return None

    # Convert bbox format
    bbox_start = time.time()
    bbox_center, bbox_scale = bbox_to_smpl_format(bbox)
    timing['bbox_conversion'] = time.time() - bbox_start

    # Run SMPL estimation
    print(f"  🔄 Running SMPL estimation...")
    smpl_start = time.time()
    vertices_np, raw_vertices, cam_trans, focal_length_ = run_smpl_estimation(
        frame_rgb, bbox_center, bbox_scale, estimator
    )
    timing['smpl_estimation'] = time.time() - smpl_start
    print(f"     ⚡ SMPL inference: {timing['smpl_estimation']*1000:.1f}ms")

    # Save OBJ and/or compressed binary (optional)
    obj_start = time.time()
    saved_files = []
    compressed_data = None

    # Always create compressed data if BIN save is enabled (needed for potential future use)
    if ENABLE_BIN_SAVE or ENABLE_OBJ_SAVE:
        # Create compressed binary version
        quantized = []
        for v in vertices_np:
            quantized.extend([
                int(round(float(v[0]) * SCALE)),
                int(round(float(v[1]) * SCALE)),
                int(round(float(v[2]) * SCALE)),
            ])

        binary_data = struct.pack(f"{len(quantized)}h", *quantized)
        compressed_data = lzma.compress(
            binary_data,
            format=lzma.FORMAT_XZ,
            preset=9,
            check=lzma.CHECK_CRC64,
        )

    # Save OBJ file
    if ENABLE_OBJ_SAVE:
        with open(mesh_path, "w") as f:
            f.write(f"# Camera {camera_id} | Track {track_id} | Entry {entry_index} | Frame {track_frame_num}\n")
            f.write(f"# Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for v in vertices_np:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        saved_files.append(mesh_filename)

    # Save compressed binary
    if ENABLE_BIN_SAVE:
        with open(mesh_bin_path, "wb") as f:
            f.write(compressed_data)
        saved_files.append(mesh_bin_filename)

    timing['obj_save_compress'] = time.time() - obj_start

    if saved_files:
        files_str = " + ".join(saved_files)
        size_str = f", {len(compressed_data)} bytes" if compressed_data else ""
        print(f"     💾 Mesh save: {files_str} ({timing['obj_save_compress']*1000:.1f}ms{size_str})")
    else:
        print(f"  ⏭️  Mesh file saving disabled")

    # Save overlay image (optional)
    if ENABLE_OVERLAY_RENDER:
        overlay_start = time.time()
        render_smpl_overlay(
            frame,
            raw_vertices,
            cam_trans,
            focal_length_,
            estimator.smpl_model.faces,
            overlay_path
        )
        timing['overlay_render'] = time.time() - overlay_start
        print(f"  🎨 Saved overlay: {overlay_filename} ({timing['overlay_render']*1000:.1f}ms)")
    else:
        timing['overlay_render'] = 0.0
        print(f"  ⏭️  Overlay rendering disabled")

    # Total time
    total_time = time.time() - frame_start
    timing['total'] = total_time

    # Print detailed timing breakdown
    print(f"\n⏱️  TIMING BREAKDOWN:")
    print(f"  • Image save:        {timing['image_save']*1000:6.1f}ms")
    print(f"  • RGB conversion:    {timing['rgb_conversion']*1000:6.1f}ms")
    if timing['detection'] > 0:
        print(f"  • Detection:         {timing['detection']*1000:6.1f}ms (Fallback - {detection_method})")
    else:
        print(f"  • Detection:         {timing['detection']*1000:6.1f}ms (✓ Used JSON bbox)")
    print(f"  • BBox conversion:   {timing['bbox_conversion']*1000:6.1f}ms")
    print(f"  • SMPL estimation:   {timing['smpl_estimation']*1000:6.1f}ms  ⚡ CORE INFERENCE")
    print(f"  • OBJ + compress:    {timing['obj_save_compress']*1000:6.1f}ms")
    print(f"  • Overlay render:    {timing['overlay_render']*1000:6.1f}ms")
    print(f"  • ────────────────────────────────────")
    print(f"  • TOTAL:             {timing['total']*1000:6.1f}ms ({1.0/timing['total']:.1f} FPS)")
    print(f"  📂 Files: {base_filename}.*")

    return compressed_data


# ==========================================================
# WEBSOCKET HANDLERS
# ==========================================================

async def receive_and_process_frames(websocket):
    """
    Main WebSocket handler - receives frames and processes them in parallel
    Uses ThreadPoolExecutor for parallel SMPL processing
    """
    global executor

    client_address = websocket.remote_address
    print(f"\n🔗 Client connected from {client_address}")

    # Track pending futures for cleanup
    pending_futures = []

    try:
        async for message in websocket:
            try:
                # Parse JSON message
                data = json.loads(message)

                reid_result = data.get('reid_result', 'unknown')
                camera_id = data.get('camera_id', 'unknown')
                entry_index = data.get('entry_index', 0)
                frame_b64 = data.get("frame", None)

                if frame_b64 is None:
                    print("  ⚠️  No frame data in message")
                    continue

                # Decode base64 image
                missing_padding = len(frame_b64) % 4
                if missing_padding:
                    frame_b64 += "=" * (4 - missing_padding)

                jpg = base64.b64decode(frame_b64)
                np_arr = np.frombuffer(jpg, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None:
                    print("  ⚠️  Failed to decode frame")
                    continue

                # Submit frame processing to thread pool (non-blocking)
                loop = asyncio.get_event_loop()
                future = loop.run_in_executor(
                    executor,
                    process_frame,
                    frame.copy(),  # Copy frame to avoid threading issues
                    camera_id,
                    reid_result,
                    entry_index
                )

                # Track future for potential cleanup
                pending_futures.append(future)

                # Clean up completed futures to prevent memory buildup
                pending_futures = [f for f in pending_futures if not f.done()]

                # Optionally await the result (or let it run in background)
                # For true async, don't await here - frames will be processed in parallel
                # compressed_data = await future

                # For fire-and-forget (maximum throughput), just submit and continue
                # The process_frame function will handle all logging and saving

            except json.JSONDecodeError as e:
                print(f"  ❌ JSON decode error: {e}")
            except Exception as e:
                print(f"  ❌ Error processing frame: {e}")
                import traceback
                traceback.print_exc()

    except websockets.exceptions.ConnectionClosedOK:
        print(f"\n🔌 Client {client_address} disconnected gracefully")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"\n⚠️  Client {client_address} connection closed unexpectedly: {e.rcvd_then_sent if hasattr(e, 'rcvd_then_sent') else 'unknown reason'}")
    except Exception as e:
        print(f"\n❌ Unexpected error with client {client_address}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Wait for pending processing to complete (with timeout)
        if pending_futures:
            print(f"⏳ Waiting for {len(pending_futures)} pending frames to finish processing...")
            try:
                # Wait for all pending futures with a reasonable timeout
                await asyncio.wait_for(
                    asyncio.gather(*[asyncio.wrap_future(f) for f in pending_futures], return_exceptions=True),
                    timeout=30.0
                )
                print(f"✅ All pending frames processed")
            except asyncio.TimeoutError:
                print(f"⚠️  Timeout waiting for pending frames, some may be incomplete")
            except Exception as e:
                print(f"⚠️  Error while waiting for pending frames: {e}")

        print(f"🔌 Client {client_address} handler finished")


async def main():
    """
    Main entry point - start WebSocket server with thread pool
    """
    global executor

    print("\n" + "="*70)
    print("🚀 WebSocket SMPL Pipeline Server (Multi-threaded)")
    print("="*70)
    print(f"📁 Storage folder: {STORAGE_BASE_FOLDER}")
    print(f"📁 Images folder: {IMAGES_FOLDER}")
    print(f"📁 Meshes folder: {MESHES_FOLDER}")
    print(f"📁 Overlays folder: {OVERLAYS_FOLDER}")
    print(f"🌐 WebSocket: ws://{WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
    print(f"🆔 Session ID: {session_id}")
    print(f"🧵 Thread Pool: {MAX_WORKERS} workers")
    print(f"\n⚙️  Processing Configuration:")
    print(f"   📸 Image Save:      {'✅ ENABLED' if ENABLE_IMAGE_SAVE else '❌ DISABLED (~3ms saved)'}")
    print(f"   📄 OBJ Save:        {'✅ ENABLED' if ENABLE_OBJ_SAVE else '❌ DISABLED (~15-20ms saved)'}")
    print(f"   📦 BIN Save:        {'✅ ENABLED' if ENABLE_BIN_SAVE else '❌ DISABLED (~15-20ms saved)'}")
    print(f"   🎨 Overlay Render:  {'✅ ENABLED' if ENABLE_OVERLAY_RENDER else '❌ DISABLED (~200-250ms saved)'}")
    print(f"\n🚀 Performance Optimizations:")
    print(f"   ⚡ Torch Compile:   {'✅ ENABLED' if USE_TORCH_COMPILE else '❌ DISABLED (~20-30% speedup)'}")
    print(f"   🔥 Half Precision:  {'✅ ENABLED' if USE_HALF_PRECISION else '❌ DISABLED (~50% speedup)'}")
    print(f"   📦 Batch Process:   {'✅ ENABLED' if BATCH_PROCESSING else '❌ DISABLED (experimental)'}")
    print("="*70 + "\n")

    # Initialize thread pool executor
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="SMPL-Worker")
    print(f"✅ Thread pool initialized with {MAX_WORKERS} workers\n")

    try:
        async with websockets.serve(
            receive_and_process_frames,
            WEBSOCKET_HOST,
            WEBSOCKET_PORT,
            max_size=None,
            ping_interval=WEBSOCKET_PING_INTERVAL,
            ping_timeout=WEBSOCKET_PING_TIMEOUT,
            close_timeout=WEBSOCKET_CLOSE_TIMEOUT
        ):
            print("✅ Server started, waiting for connections...")
            print(f"⏱️  Keepalive: ping every {WEBSOCKET_PING_INTERVAL}s, timeout after {WEBSOCKET_PING_TIMEOUT}s")
            await asyncio.Future()
    finally:
        # Cleanup thread pool on shutdown
        print("\n🔄 Shutting down thread pool...")
        executor.shutdown(wait=True)
        print("✅ Thread pool shut down")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n⏹️  Server stopped by user")
        print(f"📊 Total frames processed: {frame_counter}")
        print(f"📁 Data saved in: {STORAGE_BASE_FOLDER}")
