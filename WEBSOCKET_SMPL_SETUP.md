# WebSocket SMPL Pipeline Setup Guide

This document provides instructions for setting up and running the WebSocket SMPL pipeline.

## Overview

The `websocket_smpl_pipeline.py` script:
- Receives images from a WebSocket client
- Processes them through the SMPL model (CameraHMR)
- Saves received images to local storage
- Generates 3D mesh outputs (.obj files)
- Creates compressed binary files (.bin)
- Renders SMPL overlay visualizations

## Quick Start

### 1. Activate the Virtual Environment

```bash
cd /home/intern-tech/cameraHMR\(new\)/cameraHMR/CameraHMR/CameraHMR
source websocket_smpl_env/bin/activate
```

### 2. Run the Server

```bash
python websocket_smpl_pipeline.py
```

The server will start on `ws://0.0.0.0:8765`

## Virtual Environment Setup (Already Completed)

The virtual environment has been created with Python 3.10 and includes:

- **Deep Learning**: PyTorch 2.7.1 (CUDA 11.8), torchvision
- **3D Models**: smplx, chumpy, trimesh, pyrender
- **Computer Vision**: OpenCV, ultralytics (YOLO), scikit-image
- **ML Frameworks**: pytorch-lightning, timm, einops
- **Web**: websockets
- **Utilities**: loguru, rich, hydra-core, albumentations

### Note on Detectron2

Detectron2 is optional (used only as fallback detection). The main detection uses YOLO which is already installed.

If you need detectron2, install manually:
```bash
# Install dependencies for compilation
pip install ninja
# Install detectron2
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

## Usage

### Starting the Server

```bash
source websocket_smpl_env/bin/activate
python websocket_smpl_pipeline.py
```

You should see:
```
🚀 Initializing models...
   ✓ YOLO model loaded: yolov8n.pt
   Loading Detectron2...
   ...
✅ Models initialized in X.XXs

======================================================================
🚀 WebSocket SMPL Pipeline Server
======================================================================
📁 Storage folder: ./websocket_data
📁 Images folder: ./websocket_data/received_images
📁 Output folder: ./websocket_data/smpl_output
🌐 WebSocket: ws://0.0.0.0:8765
🆔 Session ID: 20260105_HHMMSS
======================================================================

✅ Server started, waiting for connections...
```

### Client Message Format

Your WebSocket client should send JSON messages:

```json
{
  "reid_result": "person_123",
  "camera_id": "cam_01",
  "entry_index": 0,
  "frame": "<base64_encoded_image>"
}
```

### Output Structure

```
websocket_data/
├── received_images/          # All incoming frames
│   └── {session_id}_{frame_number}_{camera_id}_{timestamp}.jpg
└── smpl_output/
    ├── meshes/               # 3D mesh files
    │   ├── {session_id}_{frame_number}_mesh.obj
    │   └── {session_id}_{frame_number}_mesh.bin  (compressed)
    └── overlays/             # Visualizations
        └── {session_id}_{frame_number}_overlay.jpg
```

## Testing

### Test with a Sample Client (web.py style)

Create a test client:

```python
import cv2
import base64
import json
import asyncio
import websockets

async def send_test_frame():
    # Read a test image
    img = cv2.imread("test_image.jpg")

    # Encode to base64
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    # Create message
    message = {
        "reid_result": "test_person",
        "camera_id": "test_cam",
        "entry_index": 0,
        "frame": img_base64
    }

    # Send to server
    async with websockets.connect('ws://localhost:8765', max_size=None) as websocket:
        await websocket.send(json.dumps(message))
        print("Frame sent!")

asyncio.run(send_test_frame())
```

## Troubleshooting

### CUDA/GPU Issues

If you don't have CUDA/GPU:
1. The model will automatically fall back to CPU
2. Processing will be slower but still functional

### Memory Issues

For low-memory systems:
- Process fewer frames
- Reduce image resolution before sending
- Consider batching frames

### Port Already in Use

If port 8765 is in use, modify in `websocket_smpl_pipeline.py`:
```python
WEBSOCKET_PORT = 8766  # Change to any available port
```

## Configuration

Edit these variables in `websocket_smpl_pipeline.py`:

```python
# WebSocket Configuration
WEBSOCKET_HOST = "0.0.0.0"
WEBSOCKET_PORT = 8765

# Storage Configuration
STORAGE_BASE_FOLDER = "./websocket_data"

# YOLO Configuration
YOLO_MODEL = 'yolov8n.pt'
YOLO_CONFIDENCE = 0.3

# Compression Configuration
SCALE = 1000  # For vertex quantization
```

## Performance Notes

- **YOLO Detection**: ~20-50ms per frame (GPU)
- **SMPL Estimation**: ~100-200ms per frame (GPU)
- **Total Processing**: ~150-300ms per frame (GPU)

On CPU, expect 2-5x longer processing times.

## Integration with main_pipeline.py

The code structure is based on `main_pipeline.py` but adapted for WebSocket:
- Uses the same SMPL estimation pipeline
- Same detection logic (YOLO + Detectron2 fallback)
- Same output format (.obj files, overlays)
- Adds WebSocket communication layer
- Adds image storage functionality

## Next Steps

1. **Run the server**: `python websocket_smpl_pipeline.py`
2. **Connect your client**: Use the web.py style WebSocket client
3. **Monitor output**: Check `./websocket_data/` for results
4. **Process data**: Use the generated .obj files for further analysis

## Support

For issues:
1. Check the console output for error messages
2. Verify all dependencies are installed
3. Ensure SMPL model files are in `scripts/data/models/`
4. Check GPU/CUDA availability with `torch.cuda.is_available()`
