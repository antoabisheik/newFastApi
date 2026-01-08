# Deployment Checklist

Use this checklist when deploying the lightweight WebSocket SMPL pipeline to a new machine.

## Pre-Deployment

- [ ] **System Requirements**
  - [ ] Linux/Ubuntu system
  - [ ] Python 3.8 or higher
  - [ ] CUDA-capable GPU (recommended)
  - [ ] At least 8GB RAM
  - [ ] At least 5GB free disk space

- [ ] **Copy Deployment Package**
  - [ ] Copy entire `deployment_package/` folder to target machine
  - [ ] Verify all files copied successfully (50 files expected)

## Model Files Setup

- [ ] **Copy Model Files** (from original installation)
  - [ ] `scripts/data/models/SMPL_NEUTRAL.pkl` (~120MB)
  - [ ] `scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt` (~7.5GB)
  - [ ] `scripts/data/pretrained-models/cam_model_cleaned.ckpt` (~10MB)
  - [ ] `scripts/data/smpl_mean_params.npz` (~3KB)

- [ ] **Verify File Locations**
  ```bash
  ls -lh scripts/data/models/SMPL_NEUTRAL.pkl
  ls -lh scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt
  ls -lh scripts/data/pretrained-models/cam_model_cleaned.ckpt
  ls -lh scripts/data/smpl_mean_params.npz
  ```

## Software Installation

- [ ] **Python Dependencies**
  ```bash
  pip3 install -r requirements.txt
  ```

- [ ] **Verify PyTorch Installation**
  ```bash
  python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
  python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
  ```

## Weight Extraction (One-Time)

- [ ] **Extract Lightweight Weights**
  ```bash
  python3 extract_weights.py
  ```

- [ ] **Verify Weight File Created**
  ```bash
  ls -lh scripts/data/pretrained-models/camerahmr_weights_only.pth
  # Should be ~2.5GB
  ```

## Testing

- [ ] **Test Model Loading**
  ```bash
  python3 -c "from mesh_estimator_lightweight import HumanMeshEstimatorLightweight; print('✅ Model loads successfully')"
  ```

- [ ] **Test WebSocket Server (Dry Run)**
  ```bash
  # Run server and check it starts without errors
  # Press Ctrl+C to stop
  python3 websocket_smpl_pipeline_lightweight.py
  ```

- [ ] **Check Server Output**
  - [ ] "Lightweight Mesh Estimator initialized successfully!"
  - [ ] "Weights file size: 2.50 GB" (or similar)
  - [ ] "Server started, waiting for connections..."
  - [ ] No error messages

## Network Configuration

- [ ] **Firewall Rules**
  ```bash
  # Allow WebSocket port (if using firewall)
  sudo ufw allow 8765/tcp
  ```

- [ ] **Test WebSocket Connection**
  ```bash
  # From another terminal/machine
  wscat -c ws://localhost:8765
  # Or use a WebSocket client
  ```

## Production Deployment

- [ ] **Create Systemd Service** (optional, for auto-start)
  ```bash
  # See SYSTEMD_SERVICE.md for details
  sudo systemctl enable camerahmr-websocket
  sudo systemctl start camerahmr-websocket
  ```

- [ ] **Configure Logging**
  - [ ] Set up log rotation
  - [ ] Configure log destination
  - [ ] Test log output

- [ ] **Monitor Resource Usage**
  ```bash
  # Check GPU usage
  nvidia-smi

  # Check memory usage
  free -h

  # Check CPU usage
  htop
  ```

## Post-Deployment Verification

- [ ] **Send Test Frame**
  - [ ] Send a test image via WebSocket
  - [ ] Verify SMPL mesh is generated
  - [ ] Check processing time

- [ ] **Check Output Files** (if enabled)
  - [ ] `websocket_data/meshes/*.bin` files created
  - [ ] File sizes are reasonable (~10-50KB per frame)

- [ ] **Performance Metrics**
  - [ ] Processing time per frame: _________ ms
  - [ ] GPU memory usage: _________ MB
  - [ ] RAM usage: _________ GB

## Troubleshooting

If issues occur, check:

- [ ] **Check Logs**
  ```bash
  # Server logs for errors
  tail -f server.log
  ```

- [ ] **Common Issues**
  - [ ] "Weights file not found" → Run `extract_weights.py`
  - [ ] "CUDA out of memory" → Reduce `MAX_WORKERS` in config
  - [ ] "Connection refused" → Check firewall and port

- [ ] **GPU Memory**
  ```bash
  # If GPU memory issues, try:
  # 1. Reduce MAX_WORKERS to 1 or 2
  # 2. Ensure USE_HALF_PRECISION = True
  # 3. Close other GPU applications
  ```

## Rollback Plan

- [ ] **Keep Backup**
  - [ ] Original checkpoint file backed up
  - [ ] Configuration settings documented
  - [ ] Previous version available

## Sign-Off

- [ ] Deployment completed by: _________________
- [ ] Date: _________________
- [ ] Deployed version: Lightweight v1.0
- [ ] Server URL: ws://_________________:8765
- [ ] Notes: _________________________________

---

**Deployment Status:**
- ⬜ Not Started
- 🟡 In Progress
- ✅ Complete
- ❌ Failed

**Overall Status:** __________
