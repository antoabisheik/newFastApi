# WebSocket SMPL Pipeline - Lightweight Usage Guide

## Two Versions Available

You now have **two versions** of the WebSocket SMPL pipeline:

| File | Model Loading | Memory Usage | Use Case |
|------|---------------|--------------|----------|
| `websocket_smpl_pipeline.py` | Original (7.5GB) | Higher | Legacy/testing |
| `websocket_smpl_pipeline_lightweight.py` | **Lightweight (2.5GB)** | **66% less** | **Recommended** |

## Quick Start (Recommended)

### Use the Lightweight Version

```bash
# Make sure you've extracted weights first (one-time setup)
python3 extract_weights.py  # Already done ✅

# Run the lightweight version
python3 websocket_smpl_pipeline_lightweight.py
```

**Benefits:**
- ✅ **5GB less memory** usage during startup
- ✅ Faster model loading
- ✅ Same inference performance
- ✅ Same accuracy
- ✅ Fully compatible with existing clients

## Version Comparison

### Original Version
```python
# websocket_smpl_pipeline.py
from mesh_estimator import HumanMeshEstimator

estimator = HumanMeshEstimator()  # Loads 7.5GB checkpoint
```

**Memory footprint:**
- Checkpoint: 7.5GB
- Total startup memory: ~9-10GB

### Lightweight Version ⭐ (Recommended)
```python
# websocket_smpl_pipeline_lightweight.py
from mesh_estimator_lightweight import HumanMeshEstimatorLightweight as HumanMeshEstimator

estimator = HumanMeshEstimator()  # Loads 2.5GB weights only
```

**Memory footprint:**
- Weights file: 2.5GB
- Total startup memory: ~4-5GB
- **Savings: 5GB (66% reduction)**

## Running the Server

### Lightweight Version (Recommended)

```bash
cd /home/intern-tech/cameraHMR\(new\)/cameraHMR/CameraHMR/CameraHMR

# Activate virtual environment (if using)
source websocket_smpl_env/bin/activate

# Run lightweight server
python3 websocket_smpl_pipeline_lightweight.py
```

**Expected output:**
```
🚀 Initializing Lightweight Mesh Estimator...
   📱 Device: cuda
   📂 Weights file size: 2.50 GB
   🏗️  Creating model architecture...
   📥 Loading weights...
   ✅ CameraHMR model loaded successfully (weights-only mode)
✅ Lightweight Mesh Estimator initialized successfully!
...
✅ Server started, waiting for connections...
```

### Original Version (Legacy)

```bash
python3 websocket_smpl_pipeline.py
```

## Configuration

Both versions share the same configuration options in the script:

```python
# WebSocket Configuration
WEBSOCKET_HOST = "0.0.0.0"
WEBSOCKET_PORT = 8765

# Processing Configuration
ENABLE_IMAGE_SAVE = False
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = True
ENABLE_OVERLAY_RENDER = False

# Performance Optimization
USE_HALF_PRECISION = True  # FP16 for 2x speedup
MAX_WORKERS = 3  # Parallel processing threads
```

## Prerequisites

Before running the lightweight version, ensure:

1. **Weights extracted** (one-time):
   ```bash
   python3 extract_weights.py
   ```
   This creates: `scripts/data/pretrained-models/camerahmr_weights_only.pth`

2. **Dependencies installed**:
   ```bash
   pip install torch opencv-python websockets ultralytics numpy
   ```

## Troubleshooting

### Error: "Weights file not found"

```
❌ Weights file not found: .../camerahmr_weights_only.pth
   Please run 'python extract_weights.py' first to extract weights!
```

**Solution:**
```bash
python3 extract_weights.py
```

### Want to use original version?

Just run the original file:
```bash
python3 websocket_smpl_pipeline.py
```

Both versions are maintained separately for compatibility.

## Performance Comparison

### Memory Usage During Startup

```
Original:     ████████████████████ 7.5GB
Lightweight:  ███████              2.5GB
Savings:      █████████████        5.0GB (66%)
```

### Inference Performance

- **Speed:** Identical (same GPU usage)
- **Accuracy:** Identical (same weights)
- **Throughput:** Identical (same processing pipeline)

**The only difference is memory usage during model loading!**

## Client Compatibility

Both versions use the **same WebSocket protocol**, so clients don't need any changes:

```python
# Client code works with both versions
ws = websocket.connect("ws://localhost:8765")
ws.send(json.dumps({
    "camera_id": "cam1",
    "reid_result": {...},
    "frame": base64_encoded_image
}))
```

## Recommendation

**Use the lightweight version** (`websocket_smpl_pipeline_lightweight.py`) unless you have a specific reason to use the original.

Benefits:
- ✅ Lower memory usage
- ✅ Faster startup
- ✅ Same functionality
- ✅ Better for production

---

**Created:** 2026-01-06
**Lightweight version:** websocket_smpl_pipeline_lightweight.py
**Memory savings:** 5GB (66% reduction)
