# GPU Optimization Guide - RTX 3060 (12GB)

## Your Hardware Configuration

**GPU:** NVIDIA GeForce RTX 3060
**VRAM:** 12,288 MB (12 GB)
**CUDA:** 11.8
**PyTorch:** 2.7.1+cu118
**Compute Capability:** 8.6 (Ampere architecture)

## Optimal Settings Applied

### Thread Configuration
```python
MAX_WORKERS = 6  # Optimized for RTX 3060
```

**Why 6 workers?**
- RTX 3060 has 12GB VRAM
- Base model loading: ~2-3GB
- Per-worker SMPL inference: ~1.5-2GB
- Safe calculation: (12GB - 3GB) / 1.5GB ≈ 6 workers
- Leaves ~1-2GB buffer for safety

### Performance Expectations

| Workers | Expected Throughput | GPU Memory Usage |
|---------|-------------------|------------------|
| 4 (old) | ~6 FPS | 8-9 GB |
| **6 (new)** | **~9 FPS** | **10-11 GB** |
| 8 (max) | ~12 FPS | 11.5-12 GB (risky) |

**With FP16 enabled** (current):
- Per-worker memory: ~0.8-1GB (reduced from 1.5-2GB)
- You could potentially use **8 workers** safely
- Expected throughput: **12-16 FPS**

## Performance Optimizations Enabled

### ✅ Currently Active

1. **Half Precision (FP16):** ✅ ENABLED
   - Reduces memory by ~50%
   - Speeds up inference by ~40-50%
   - RTX 3060 has Tensor Cores (Ampere) - perfect for FP16!

2. **6 Worker Threads:** ✅ ENABLED
   - 50% more parallel capacity than before
   - Balanced for 12GB VRAM

### 🔧 Recommended Next Steps

1. **Enable Torch Compile** (PyTorch 2.7.1 supports it!)
   ```python
   USE_TORCH_COMPILE = True  # Line 66
   ```
   - Additional 20-30% speedup
   - First frame slow (compilation), then fast
   - **Recommended for production**

2. **Test with 8 workers** (if FP16 is stable)
   ```python
   MAX_WORKERS = 8  # Line 59
   ```
   - Only if current 6 workers uses < 11GB
   - Monitor with `nvidia-smi`

## Monitoring Your GPU

### Real-time Monitoring
```bash
# Watch GPU usage every 1 second
watch -n 1 nvidia-smi

# Or more detailed
nvidia-smi dmon -s u -c 100
```

### Key Metrics to Watch

**GPU Memory Usage:**
- **< 90%** (< 11GB): ✅ Safe, can increase workers
- **90-95%** (11-11.5GB): ⚠️ Optimal, monitor closely
- **> 95%** (> 11.5GB): ❌ Reduce workers immediately

**GPU Utilization:**
- **> 80%**: ✅ Good, GPU is well utilized
- **< 50%**: ⚠️ CPU bottleneck or not enough workers

**Temperature:**
- **< 80°C**: ✅ Safe
- **80-85°C**: ⚠️ Monitor, ensure good cooling
- **> 85°C**: ❌ Reduce load, check cooling

## Performance Tuning Guide

### Conservative (Current - Safe)
```python
MAX_WORKERS = 6
USE_TORCH_COMPILE = False
USE_HALF_PRECISION = True
```
**Expected:** ~9 FPS, 10-11GB VRAM

### Balanced (Recommended)
```python
MAX_WORKERS = 6
USE_TORCH_COMPILE = True   # Add this!
USE_HALF_PRECISION = True
```
**Expected:** ~12 FPS, 10-11GB VRAM

### Maximum Performance (Advanced)
```python
MAX_WORKERS = 8
USE_TORCH_COMPILE = True
USE_HALF_PRECISION = True
```
**Expected:** ~16 FPS, 11.5-12GB VRAM
**Risk:** May hit OOM if other processes use GPU

## Testing Procedure

### Step 1: Test Current Configuration (6 workers)
```bash
# Start server
cd /home/intern-tech/cameraHMR\(new\)/cameraHMR/CameraHMR/CameraHMR
source websocket_smpl_env/bin/activate
python websocket_smpl_pipeline.py

# In another terminal, monitor GPU
watch -n 1 nvidia-smi
```

**Look for:**
- Memory usage should be 10-11GB
- GPU utilization should be > 80%
- No "CUDA out of memory" errors

### Step 2: Enable Torch Compile (if stable)
```python
# Edit line 66
USE_TORCH_COMPILE = True
```

**Note:** First frame will compile (10-30 seconds), then fast

### Step 3: Try 8 Workers (if memory allows)
```python
# Edit line 59
MAX_WORKERS = 8
```

**Monitor:** Memory should stay < 11.5GB

## Troubleshooting

### Error: "CUDA out of memory"

**Solution 1:** Reduce workers
```python
MAX_WORKERS = 4  # Back to conservative
```

**Solution 2:** Disable FP16 (uses more memory but more stable)
```python
USE_HALF_PRECISION = False
```

**Solution 3:** Clear GPU cache
```bash
# In Python
import torch
torch.cuda.empty_cache()
```

### Error: Slower than expected

**Check 1:** GPU utilization
```bash
nvidia-smi
# Should show > 80% GPU utilization
```

**Check 2:** CPU bottleneck
- If GPU utilization < 50%, increase MAX_WORKERS

**Check 3:** Disk I/O bottleneck
- Disable file saving for testing:
```python
ENABLE_IMAGE_SAVE = False
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = True  # Keep only BIN
ENABLE_OVERLAY_RENDER = False
```

## RTX 3060 Specific Optimizations

### Why RTX 3060 is Great for This

1. **Tensor Cores (Ampere):** Native FP16 acceleration
2. **12GB VRAM:** Sweet spot for this workload
3. **PCIe 4.0:** Fast data transfer
4. **CUDA 8.6:** Modern features, good PyTorch support

### Potential Upgrades (Future)

- **RTX 3060 Ti** (8GB): Faster GPU, but less VRAM
- **RTX 4060 Ti** (16GB): Better performance + more VRAM
- **RTX 4070** (12GB): ~30% faster, same VRAM

## Summary

**Your current optimal configuration:**
```python
MAX_WORKERS = 6                  # 50% more than before
USE_HALF_PRECISION = True        # Already enabled
USE_TORCH_COMPILE = False        # Enable for +30% speed
```

**Expected performance:**
- **Throughput:** ~9 FPS (up from ~6 FPS)
- **Memory:** 10-11 GB (safe)
- **Per-frame latency:** ~650ms → ~430ms (with 6 workers)

**Next optimization:**
Enable `USE_TORCH_COMPILE = True` for an additional 30% speedup!

---

## Quick Commands

```bash
# Monitor GPU
watch -n 1 nvidia-smi

# Check current memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# Kill all Python processes (if needed)
pkill -9 python

# Clear GPU cache (in Python)
python -c "import torch; torch.cuda.empty_cache(); print('Cache cleared')"
```
