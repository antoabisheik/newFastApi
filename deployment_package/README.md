# CameraHMR Lightweight Deployment Package

This package contains only the necessary files to run the lightweight WebSocket SMPL pipeline.

## Contents

- `websocket_smpl_pipeline_lightweight.py` - Main WebSocket server (uses 2.5GB instead of 7.5GB)
- `mesh_estimator_lightweight.py` - Lightweight mesh estimator
- `extract_weights.py` - One-time weight extraction tool
- `core/` - Core CameraHMR modules (required)
- `requirements.txt` - Python dependencies
- `setup.sh` - Quick setup script

## Directory Structure Required

```
deployment_package/
├── websocket_smpl_pipeline_lightweight.py
├── mesh_estimator_lightweight.py
├── extract_weights.py
├── core/
│   ├── __init__.py
│   ├── constants.py
│   ├── camerahmr_model.py
│   ├── datasets/
│   ├── backbones/
│   ├── components/
│   ├── heads/
│   ├── cam_model/
│   └── utils/
└── scripts/
    └── data/
        ├── models/ (SMPL models - copy from original)
        ├── pretrained-models/ (checkpoints - copy from original)
        └── smpl_mean_params.npz
```

## Setup Instructions

1. **Copy this package** to your deployment location

2. **Copy model files** (not included due to size):
   ```bash
   # From original installation, copy:
   scripts/data/models/SMPL_NEUTRAL.pkl
   scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt
   scripts/data/pretrained-models/cam_model_cleaned.ckpt
   scripts/data/smpl_mean_params.npz
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Extract weights** (one-time):
   ```bash
   python3 extract_weights.py
   ```

5. **Run the server**:
   ```bash
   python3 websocket_smpl_pipeline_lightweight.py
   ```

## Memory Usage

- Original: ~7.5GB checkpoint loading
- Lightweight: ~2.5GB weights only
- **Savings: 5GB (66%)**

## Port & Configuration

- Default WebSocket port: `8765`
- Default host: `0.0.0.0` (all interfaces)
- Edit configuration in `websocket_smpl_pipeline_lightweight.py` if needed

## Excluded from Package

These files are NOT needed for deployment:
- Training scripts
- Demo scripts
- Test scripts
- Documentation (except this README)
- Alternative pipeline versions
- Development tools
