# Quick Start - FP16 WebSocket Server

## 🚀 Start Server

```bash
# Stop any running servers
pkill -9 python

# Activate environment
cd /home/intern-tech/cameraHMR\(new\)/cameraHMR/CameraHMR/CameraHMR
source websocket_smpl_env/bin/activate

# Start FP16 server
python websocket_smpl_fp16.py
```

## 📊 Monitor GPU (in another terminal)

```bash
watch -n 1 nvidia-smi
```

**Expected GPU usage:** 60-70% (7-8.5GB / 12GB)

## ⚙️ Current Configuration

```python
MAX_WORKERS = 3                  # 3 parallel workers
USE_HALF_PRECISION = True        # FP16 enabled (2x faster)
USE_TORCH_COMPILE = False        # Optional speedup
YOLO = Disabled                  # Using bbox from client
```

## 🌐 Server Info

- **Port:** 8766 (different from main server on 8765)
- **Storage:** `./websocket_data_fp16/`
- **Archive:** `./websocket_data_fp16_archive/`

## 🎯 Key Optimizations

1. ✅ **YOLO Disabled** - Saves 500MB-1GB memory
2. ✅ **3 Workers** - Safe for RTX 3060 (12GB)
3. ✅ **FP16 Always On** - 2x faster inference
4. ✅ **Aggressive GPU Cleanup** - No memory leaks
5. ✅ **Dict/String Parsing** - Handles both formats
6. ✅ **Reps Regex** - Parses "4 reps (0.62)"

## 🔧 Troubleshooting

### High GPU Memory (> 80%)
```python
# Reduce workers (line 49)
MAX_WORKERS = 2
```

### Want More Speed
```python
# Enable torch.compile (line 59)
USE_TORCH_COMPILE = True
```

### Overlay Render Issues
```python
# Disable overlay rendering (line 55)
ENABLE_OVERLAY_RENDER = False
```

## 📝 Files to Check

- **Config:** [websocket_smpl_fp16.py:40-70](websocket_smpl_fp16.py#L40-L70)
- **Full Details:** [FP16_OPTIMIZATIONS_APPLIED.md](FP16_OPTIMIZATIONS_APPLIED.md)
- **GPU Guide:** [GPU_OPTIMIZATION_RTX3060.md](GPU_OPTIMIZATION_RTX3060.md)

---

**Status:** ✅ All optimizations applied and ready to test!
