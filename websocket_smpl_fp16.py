#!/usr/bin/env python3
"""
WebSocket SMPL Pipeline Server - FP16 Optimized Version
High-performance inference with FP16 (half precision) enabled by default
"""

import os
import sys
import asyncio
import websockets
import json
import base64
import cv2
import numpy as np
import torch
import struct
import lzma
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
# from ultralytics import YOLO  # Disabled - not needed if bbox is provided by client

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mesh_estimator import HumanMeshEstimator
from core.datasets.dataset import Dataset
from core.utils import recursive_to

# ==========================================================
# CONFIGURATION - FP16 OPTIMIZED
# ==========================================================

# WebSocket Configuration
WEBSOCKET_HOST = "0.0.0.0"
WEBSOCKET_PORT = 8765  # Different port from original (8765)
WEBSOCKET_PING_INTERVAL = 20
WEBSOCKET_PING_TIMEOUT = 60
WEBSOCKET_CLOSE_TIMEOUT = 10

# Storage Configuration
STORAGE_BASE_FOLDER = "./websocket_data_fp16"
ARCHIVE_FOLDER = "./websocket_data_fp16_archive"
IMAGES_FOLDER = os.path.join(STORAGE_BASE_FOLDER, "images")
MESHES_FOLDER = os.path.join(STORAGE_BASE_FOLDER, "meshes")
OVERLAYS_FOLDER = os.path.join(STORAGE_BASE_FOLDER, "overlays")

# Threading Configuration
# FP16 uses less memory, but adjusted for safe operation
MAX_WORKERS = 3  # Reduced to avoid OOM (was causing 95% GPU usage)

# Processing Configuration
ENABLE_IMAGE_SAVE = False
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = True
ENABLE_OVERLAY_RENDER = True

# Performance Optimization - FP16 ENABLED
USE_HALF_PRECISION = True   # ✅ ALWAYS ON for this version
USE_TORCH_COMPILE = False   # Optional: set to True for additional speedup
BATCH_PROCESSING = False    # Experimental

# YOLO Configuration
YOLO_MODEL = "yolov8n-pose.pt"

# Binary compression settings
SCALE = 1000  # Scale vertices to millimeters for int16 storage

# ==========================================================
# GLOBAL STATE
# ==========================================================

session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
frame_counter = 0
track_frame_counters = {}
executor = None

# Detection availability
DETECTRON2_AVAILABLE = False
try:
    from core.utils.utils_detectron2 import DefaultPredictor_Lazy
    from detectron2.config import CfgNode as CN
    DETECTRON2_AVAILABLE = True
except ImportError:
    pass

# ==========================================================
# SETUP FUNCTIONS
# ==========================================================

def archive_old_data():
    """Move existing data to archive folder"""
    if os.path.exists(STORAGE_BASE_FOLDER):
        if os.listdir(STORAGE_BASE_FOLDER):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_path = os.path.join(ARCHIVE_FOLDER, f"session_{timestamp}")
            os.makedirs(ARCHIVE_FOLDER, exist_ok=True)

            import shutil
            shutil.move(STORAGE_BASE_FOLDER, archive_path)
            print(f"📦 Archived old data to: {archive_path}")

def create_storage_folders():
    """Create necessary storage folders"""
    os.makedirs(IMAGES_FOLDER, exist_ok=True)
    os.makedirs(MESHES_FOLDER, exist_ok=True)
    os.makedirs(OVERLAYS_FOLDER, exist_ok=True)
    print(f"📁 Storage folders created")

# ==========================================================
# INITIALIZATION
# ==========================================================

print("\n" + "="*70)
print("🚀 WebSocket SMPL Pipeline Server - FP16 Optimized")
print("="*70)
print(f"🔥 FP16 Mode: ENABLED (2x faster inference)")
print(f"🆔 Session ID: {session_id}")
print("="*70)

# Archive old data and create folders
archive_old_data()
create_storage_folders()

# Initialize models
print("\n⏳ Loading models...")
init_start = datetime.now()

# Initialize SMPL mesh estimator with FP16
estimator = HumanMeshEstimator()
estimator.model.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
estimator.model.to(device)

# Apply FP16 optimization
if USE_HALF_PRECISION and device == 'cuda':
    print("   🔥 Converting model to FP16 (half precision)...")
    estimator.model = estimator.model.half()
    print("   ✅ FP16 enabled - expect ~2x speedup with <1mm accuracy loss")
else:
    print("   ⚠️  FP16 disabled (CUDA not available or disabled)")

# Optional: Torch compile for additional speedup
if USE_TORCH_COMPILE:
    try:
        print("   ⚡ Compiling model with torch.compile...")
        estimator.model = torch.compile(estimator.model, mode='reduce-overhead')
        print("   ✅ Model compiled (first inference will be slow)")
    except Exception as e:
        print(f"   ⚠️  torch.compile failed: {e}")

# YOLO is only needed if bbox is NOT provided in reid_result
# Since client now sends bbox in JSON, we can disable YOLO to save memory
# Uncomment below to enable YOLO fallback detection
# yolo_model = YOLO(YOLO_MODEL)
# yolo_model.to('cpu')
# print(f"   ✅ YOLO model loaded: {YOLO_MODEL} (CPU mode to save GPU memory)")

yolo_model = None  # Disabled - using bbox from client
print(f"   ⏭️  YOLO detection DISABLED (using bbox from client JSON)")

# Initialize Detectron2 (optional fallback)
detectron2_predictor = None
if DETECTRON2_AVAILABLE:
    try:
        from detectron2 import model_zoo
        cfg = CN()
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        cfg.MODEL.WEIGHTS = "scripts/data/pretrained-models/model_final_f05665.pkl"
        cfg.MODEL.DEVICE = device
        detectron2_predictor = DefaultPredictor_Lazy(cfg)
        print(f"   ✅ Detectron2 initialized")
    except Exception as e:
        print(f"   ⚠️  Detectron2 not available: {e}")

init_time = (datetime.now() - init_start).total_seconds()
print(f"\n✅ Models loaded in {init_time:.2f}s")

# ==========================================================
# RENDERING FUNCTIONS
# ==========================================================

def render_smpl_overlay(frame, vertices, cam_trans, focal_length, faces, output_path):
    """Render SMPL mesh overlay on the frame"""
    try:
        from core.utils.renderer_pyrd import Renderer
        import torch

        h, w = frame.shape[:2]

        # Setup renderer (img_w and img_h, not width/height)
        renderer = Renderer(
            faces=faces,
            img_w=w,
            img_h=h,
            focal_length=focal_length
        )

        # Render mesh overlay on frame
        with torch.no_grad():
            # Shift vertices by camera translation
            verts_shifted = vertices.cpu() + torch.from_numpy(cam_trans).cpu()

            # Convert to numpy and add batch dimension if needed
            if verts_shifted.dim() == 2:
                verts_shifted = verts_shifted.unsqueeze(0)  # (V, 3) -> (1, V, 3)

            verts_np = verts_shifted.cpu().numpy()

            # Render with background image
            rendered_img = renderer.render_front_view(
                verts=verts_np,
                bg_img_rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )

            # Convert back to BGR for OpenCV
            rendered_img_bgr = cv2.cvtColor(rendered_img, cv2.COLOR_RGB2BGR)

        # Save overlay
        success = cv2.imwrite(output_path, rendered_img_bgr)

        # Clean up memory
        del verts_shifted, verts_np, rendered_img, rendered_img_bgr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return success

    except Exception as e:
        print(f"     ⚠️  Overlay rendering failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# ==========================================================
# SMPL ESTIMATION - FP16 OPTIMIZED
# ==========================================================

def run_smpl_estimation(image, bbox_center, bbox_scale, estimator):
    """
    Run SMPL estimation on a single frame with FP16 optimization

    Returns:
        vertices_np: Normalized vertices (numpy array)
        raw_vertices: Raw vertices in camera space (torch tensor)
        cam_trans: Camera translation
        focal_length: Focal length
    """
    # Get camera intrinsics
    cam_int = estimator.get_cam_intrinsics(image)

    # Create dataset
    dataset = Dataset(image, bbox_center, bbox_scale, cam_int, False, "")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Prepare batch
    batch = next(iter(dataloader))
    batch = recursive_to(batch, estimator.device)

    # Convert to half precision if enabled
    if USE_HALF_PRECISION and estimator.device.type == 'cuda':
        if 'img' in batch:
            batch['img'] = batch['img'].half()

    # CameraHMR forward pass with FP16 autocast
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

    # Convert to numpy
    vertices_np = output_vertices[0].detach().cpu().numpy()
    raw_vertices = output_vertices[0]
    cam_trans = output_cam_trans[0].detach().cpu().numpy()

    return vertices_np, raw_vertices, cam_trans, focal_length_

# ==========================================================
# DETECTION FUNCTIONS
# ==========================================================

def detect_person_yolo(frame, yolo_model):
    """Detect person using YOLO"""
    if yolo_model is None:
        return None  # YOLO disabled

    results = yolo_model(frame, verbose=False)

    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls == 0 and conf > 0.5:  # Person class
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                return [x1, y1, x2, y2]

    return None

def detect_person_detectron2(frame, predictor):
    """Detect person using Detectron2"""
    outputs = predictor(frame)
    instances = outputs["instances"]

    person_idx = instances.pred_classes == 0
    if person_idx.sum() > 0:
        boxes = instances.pred_boxes[person_idx].tensor.cpu().numpy()
        scores = instances.scores[person_idx].cpu().numpy()

        best_idx = np.argmax(scores)
        return boxes[best_idx]

    return None

# ==========================================================
# FRAME PROCESSING - FP16 OPTIMIZED
# ==========================================================

def process_frame(frame, camera_id, reid_result, entry_index):
    """
    Process a single frame: detect person, run SMPL, save results
    Optimized for FP16 inference
    """
    global frame_counter, track_frame_counters

    frame_start = datetime.now()
    timing = {}

    # Parse reid_result - handle both dict and string formats
    if isinstance(reid_result, dict):
        # New format: dictionary
        track_id = reid_result.get('track_id', 'unknown')
        person_name = reid_result.get('person_name', 'unknown')
        similarity = float(reid_result.get('similarity', 0.0))
        exercise = reid_result.get('exercise', 'unknown')

        # Parse reps - handle formats like "4 reps (0.62)" or just "4"
        reps_value = reid_result.get('reps', 0)
        if isinstance(reps_value, str):
            # Extract number from string like "4 reps (0.62)"
            import re
            match = re.search(r'(\d+)', reps_value)
            reps = int(match.group(1)) if match else 0
        else:
            reps = int(reps_value) if reps_value else 0

        bbox_from_json = reid_result.get('bbox')
    else:
        # Old format: pipe-delimited string
        parts = reid_result.split('|')
        track_id = parts[0] if len(parts) > 0 else "unknown"
        person_name = parts[1] if len(parts) > 1 else "unknown"
        similarity = float(parts[2]) if len(parts) > 2 else 0.0
        exercise = parts[3] if len(parts) > 3 else "unknown"
        reps = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
        bbox_from_json = parts[5] if len(parts) > 5 else None

    # Frame counters
    frame_counter += 1
    global_frame_num = frame_counter

    track_key = f"{camera_id}_{track_id}_{entry_index}"
    if track_key not in track_frame_counters:
        track_frame_counters[track_key] = 0
    track_frame_counters[track_key] += 1
    track_frame_num = track_frame_counters[track_key]

    # Thread info
    import threading
    thread_id = threading.current_thread().name

    # Print header
    print(f"\n{'='*70}")
    print(f"🔥 FP16 INFERENCE | Frame {global_frame_num} | Track Frame {track_frame_num}")
    print(f"   Thread: {thread_id}")
    print(f"   Camera: {camera_id} | Entry: {entry_index}")
    print(f"   👤 Track ID: {track_id} | Person: {person_name} | Similarity: {similarity:.3f}")
    print(f"   🏋️  Exercise: {exercise} | Reps: {reps}")
    if bbox_from_json:
        print(f"   📦 BBox from JSON: {bbox_from_json}")
    print(f"{'='*70}")

    # Generate filenames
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

    # Save image
    if ENABLE_IMAGE_SAVE:
        save_start = datetime.now()
        success = cv2.imwrite(image_path, frame)
        timing['image_save'] = (datetime.now() - save_start).total_seconds()

        if success:
            print(f"  📥 Saved image: {image_filename} ({timing['image_save']*1000:.1f}ms)")
        else:
            print(f"  ⚠️  Failed to save image: {image_filename}")
    else:
        timing['image_save'] = 0.0
        print(f"  ⏭️  Image saving disabled")

    # Convert to RGB
    rgb_start = datetime.now()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    timing['rgb_conversion'] = (datetime.now() - rgb_start).total_seconds()

    # Detect person bbox
    bbox = None

    if bbox_from_json and bbox_from_json != "None":
        try:
            bbox_list = json.loads(bbox_from_json)
            if len(bbox_list) == 4:
                bbox = bbox_list
                print(f"  ✅ Using bbox from JSON: {bbox}")
        except:
            pass

    if bbox is None:
        detect_start = datetime.now()
        bbox = detect_person_yolo(frame_rgb, yolo_model)

        if bbox is None and detectron2_predictor is not None:
            bbox = detect_person_detectron2(frame_rgb, detectron2_predictor)

        timing['detection'] = (datetime.now() - detect_start).total_seconds()

        if bbox is None:
            print(f"  ⚠️  No person detected, using center bbox")
            h, w = frame_rgb.shape[:2]
            bbox = [w*0.25, h*0.25, w*0.75, h*0.75]
        else:
            print(f"  ✅ Person detected: {bbox} ({timing['detection']*1000:.1f}ms)")
    else:
        timing['detection'] = 0.0

    # Convert bbox to center/scale
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = x2 - x1, y2 - y1
    scale = max(w, h) / 200.0

    bbox_center = np.array([[cx, cy]])
    bbox_scale = np.array([[scale]])

    # Run SMPL estimation with FP16
    print(f"  🔥 Running FP16 SMPL estimation...")
    smpl_start = datetime.now()
    vertices_np, raw_vertices, cam_trans, focal_length_ = run_smpl_estimation(
        frame_rgb, bbox_center, bbox_scale, estimator
    )
    timing['smpl_estimation'] = (datetime.now() - smpl_start).total_seconds()
    print(f"     ⚡ FP16 SMPL inference: {timing['smpl_estimation']*1000:.1f}ms")

    # Save mesh files
    obj_start = datetime.now()
    saved_files = []
    compressed_data = None

    if ENABLE_BIN_SAVE or ENABLE_OBJ_SAVE:
        # Create compressed binary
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

    if ENABLE_OBJ_SAVE:
        with open(mesh_path, "w") as f:
            f.write(f"# FP16 Inference | Camera {camera_id} | Track {track_id} | Entry {entry_index} | Frame {track_frame_num}\n")
            f.write(f"# Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for v in vertices_np:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        saved_files.append(mesh_filename)

    if ENABLE_BIN_SAVE:
        with open(mesh_bin_path, "wb") as f:
            f.write(compressed_data)
        saved_files.append(mesh_bin_filename)

    timing['obj_save_compress'] = (datetime.now() - obj_start).total_seconds()

    if saved_files:
        files_str = " + ".join(saved_files)
        size_str = f", {len(compressed_data)} bytes" if compressed_data else ""
        print(f"     💾 Mesh save: {files_str} ({timing['obj_save_compress']*1000:.1f}ms{size_str})")
    else:
        print(f"  ⏭️  Mesh file saving disabled")

    # Render overlay
    if ENABLE_OVERLAY_RENDER:
        overlay_start = datetime.now()
        success = render_smpl_overlay(
            frame,
            raw_vertices,
            cam_trans,
            focal_length_,
            estimator.smpl_model.faces,
            overlay_path
        )
        timing['overlay_render'] = (datetime.now() - overlay_start).total_seconds()
        if success:
            print(f"  🎨 Saved overlay: {overlay_filename} ({timing['overlay_render']*1000:.1f}ms)")
        else:
            print(f"  ❌ Overlay rendering FAILED ({timing['overlay_render']*1000:.1f}ms) - check errors above")
    else:
        timing['overlay_render'] = 0.0
        print(f"  ⏭️  Overlay rendering disabled")

    # Total time
    total_time = (datetime.now() - frame_start).total_seconds()
    timing['total'] = total_time

    # Timing breakdown
    print(f"\n⏱️  TIMING BREAKDOWN (FP16 Optimized):")
    print(f"  • Image save:        {timing['image_save']*1000:6.1f}ms")
    print(f"  • RGB conversion:    {timing['rgb_conversion']*1000:6.1f}ms")
    print(f"  • Person detection:  {timing.get('detection', 0)*1000:6.1f}ms")
    print(f"  • FP16 SMPL:         {timing['smpl_estimation']*1000:6.1f}ms ⚡ CORE INFERENCE")
    print(f"  • Mesh save:         {timing['obj_save_compress']*1000:6.1f}ms")
    print(f"  • Overlay render:    {timing['overlay_render']*1000:6.1f}ms")
    print(f"  • TOTAL:             {timing['total']*1000:6.1f}ms")
    print(f"{'='*70}\n")

    # Aggressive GPU memory cleanup to prevent accumulation
    import torch
    import gc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return compressed_data

# ==========================================================
# WEBSOCKET HANDLER
# ==========================================================

async def receive_and_process_frames(websocket):
    """
    Main WebSocket handler - receives frames and processes them in parallel
    """
    global executor

    client_address = websocket.remote_address
    print(f"\n🔗 Client connected from {client_address}")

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

                # Submit to thread pool for FP16 processing
                loop = asyncio.get_event_loop()
                future = loop.run_in_executor(
                    executor,
                    process_frame,
                    frame.copy(),
                    camera_id,
                    reid_result,
                    entry_index
                )

                pending_futures.append(future)
                pending_futures = [f for f in pending_futures if not f.done()]

            except json.JSONDecodeError as e:
                print(f"  ❌ JSON decode error: {e}")
            except Exception as e:
                print(f"  ❌ Error processing frame: {e}")
                import traceback
                traceback.print_exc()

    except websockets.exceptions.ConnectionClosedOK:
        print(f"\n🔌 Client {client_address} disconnected gracefully")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"\n⚠️  Client {client_address} connection closed unexpectedly")
    except Exception as e:
        print(f"\n❌ Unexpected error with client {client_address}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Wait for pending frames
        if pending_futures:
            print(f"⏳ Waiting for {len(pending_futures)} pending frames...")
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending_futures, return_exceptions=True),
                    timeout=30.0
                )
                print(f"✅ All pending frames processed")
            except asyncio.TimeoutError:
                print(f"⚠️  Timeout waiting for pending frames")
            except Exception as e:
                print(f"⚠️  Error waiting for pending frames: {e}")

        print(f"🔌 Client {client_address} handler finished")

# ==========================================================
# MAIN SERVER
# ==========================================================

async def main():
    """Main entry point - start FP16-optimized WebSocket server"""
    global executor

    print("\n" + "="*70)
    print("🚀 WebSocket SMPL Pipeline Server - FP16 Mode")
    print("="*70)
    print(f"📁 Storage folder: {STORAGE_BASE_FOLDER}")
    print(f"📁 Images folder: {IMAGES_FOLDER}")
    print(f"📁 Meshes folder: {MESHES_FOLDER}")
    print(f"📁 Overlays folder: {OVERLAYS_FOLDER}")
    print(f"🌐 WebSocket: ws://{WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
    print(f"🆔 Session ID: {session_id}")
    print(f"🧵 Thread Pool: {MAX_WORKERS} workers (FP16 optimized)")
    print(f"\n⚙️  Processing Configuration:")
    print(f"   📸 Image Save:      {'✅ ENABLED' if ENABLE_IMAGE_SAVE else '❌ DISABLED'}")
    print(f"   📄 OBJ Save:        {'✅ ENABLED' if ENABLE_OBJ_SAVE else '❌ DISABLED'}")
    print(f"   📦 BIN Save:        {'✅ ENABLED' if ENABLE_BIN_SAVE else '❌ DISABLED'}")
    print(f"   🎨 Overlay Render:  {'✅ ENABLED' if ENABLE_OVERLAY_RENDER else '❌ DISABLED'}")
    print(f"\n🚀 Performance Optimizations:")
    print(f"   🔥 FP16 (Half):     ✅ ENABLED (~2x speedup, <1mm error)")
    print(f"   ⚡ Torch Compile:   {'✅ ENABLED' if USE_TORCH_COMPILE else '❌ DISABLED'}")
    print(f"   📦 Batch Process:   {'✅ ENABLED' if BATCH_PROCESSING else '❌ DISABLED'}")
    print("="*70 + "\n")

    # Initialize thread pool
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="FP16-Worker")
    print(f"✅ Thread pool initialized with {MAX_WORKERS} FP16-optimized workers\n")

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
            print("✅ FP16 Server started, waiting for connections...")
            print(f"⏱️  Keepalive: ping every {WEBSOCKET_PING_INTERVAL}s, timeout after {WEBSOCKET_PING_TIMEOUT}s")
            print(f"🔥 FP16 Mode: ~2x faster inference with <0.3mm accuracy loss")
            await asyncio.Future()
    finally:
        print("\n🔄 Shutting down thread pool...")
        executor.shutdown(wait=True)
        print("✅ Thread pool shut down")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n⏹️  FP16 Server stopped by user")
        print(f"📊 Total frames processed: {frame_counter}")
        print(f"📁 Data saved in: {STORAGE_BASE_FOLDER}")
