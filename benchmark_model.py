#!/usr/bin/env python3
"""
Benchmark CameraHMR model - measure size, GPU usage, and inference time
"""

import os
import sys
import time
import torch
import cv2
import numpy as np
import psutil
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mesh_estimator import HumanMeshEstimator
from core.datasets.dataset import Dataset
from core.utils import recursive_to

def get_gpu_memory():
    """Get current GPU memory usage in GB"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
        reserved = torch.cuda.memory_reserved(0) / (1024**3)  # GB
        return allocated, reserved
    return 0, 0

def get_model_size(model):
    """Calculate model size in GB"""
    param_size = 0
    buffer_size = 0

    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    total_size_bytes = param_size + buffer_size
    total_size_gb = total_size_bytes / (1024**3)

    return total_size_gb

def create_dummy_image():
    """Create a dummy 720p image with a person-like shape"""
    img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    return img

def run_benchmark(num_images=5, use_fp16=True):
    """Run benchmark on N images"""

    print("="*70)
    print("🔬 CameraHMR Model Benchmark")
    print(f"   Mode: {'FP16 (Half Precision)' if use_fp16 else 'FP32 (Full Precision)'}")
    print("="*70)

    # Check GPU
    print(f"\n📊 GPU Information:")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"   Total VRAM: {total_memory:.2f} GB")
    else:
        print("   ⚠️  No CUDA GPU detected!")
        return

    # Initial GPU state
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    initial_allocated, initial_reserved = get_gpu_memory()

    print(f"\n📦 Initial GPU Memory (before loading):")
    print(f"   Allocated: {initial_allocated:.3f} GB")
    print(f"   Reserved: {initial_reserved:.3f} GB")
    print(f"   Available: {total_memory - initial_allocated:.3f} GB")

    # Load model to CPU first to avoid OOM
    print(f"\n⏳ Loading CameraHMR model to CPU first...")
    load_start = time.time()

    # Temporarily patch the device to load on CPU
    import mesh_estimator
    original_device = None
    try:
        estimator = HumanMeshEstimator()
        estimator.model.eval()

        print(f"   ✓ Model loaded to CPU in {time.time() - load_start:.2f}s")

        # Move to GPU
        print(f"   🔄 Moving model to GPU...")
        gpu_start = time.time()
        device = torch.device('cuda')
        estimator.model = estimator.model.to(device)

        # Apply FP16 if requested
        if use_fp16:
            print(f"   🔥 Converting to FP16...")
            fp16_start = time.time()
            estimator.model = estimator.model.half()
            print(f"   ✓ FP16 conversion done in {time.time() - fp16_start:.2f}s")

        print(f"   ✓ Model on GPU in {time.time() - gpu_start:.2f}s")

        load_time = time.time() - load_start
        print(f"\n   Total load time: {load_time:.2f}s")
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"\n   ❌ GPU Out of Memory!")
            print(f"   Current GPU usage: {initial_allocated:.3f} GB")
            print(f"   \n   💡 Suggestion: Stop the WebSocket server first:")
            print(f"      pkill -9 python")
            return
        raise

    # Model size
    model_size = get_model_size(estimator.model)
    print(f"\n📏 Model Size:")
    print(f"   Parameters: {model_size:.3f} GB (FP32)")

    # Count parameters
    total_params = sum(p.numel() for p in estimator.model.parameters())
    trainable_params = sum(p.numel() for p in estimator.model.parameters() if p.requires_grad)
    print(f"   Total Parameters: {total_params:,}")
    print(f"   Trainable Parameters: {trainable_params:,}")

    # GPU memory after loading
    after_load_allocated, after_load_reserved = get_gpu_memory()
    print(f"\n📦 GPU Memory After Loading Model:")
    print(f"   Allocated: {after_load_allocated:.3f} GB (+{after_load_allocated - initial_allocated:.3f} GB)")
    print(f"   Reserved: {after_load_reserved:.3f} GB (+{after_load_reserved - initial_reserved:.3f} GB)")

    # Prepare test images
    print(f"\n🖼️  Preparing {num_images} test images...")
    test_images = []
    for i in range(num_images):
        img = create_dummy_image()
        test_images.append(img)
    print(f"   ✓ Created {num_images} dummy images (720p)")

    # Benchmark inference
    print(f"\n⚡ Running inference benchmark on {num_images} images...")
    print(f"   {'Image':<8} {'Inference (ms)':<18} {'GPU Alloc (GB)':<18} {'Peak (GB)':<12}")
    print(f"   {'-'*8} {'-'*18} {'-'*18} {'-'*12}")

    inference_times = []
    gpu_usages = []

    for i, img in enumerate(test_images, 1):
        # Reset peak memory stats for this image
        torch.cuda.reset_peak_memory_stats()

        # Dummy bbox (center of image)
        h, w = img.shape[:2]
        bbox_center = np.array([[w/2, h/2]])
        bbox_scale = np.array([[max(w, h) / 200.0]])

        # Camera intrinsics
        cam_int = estimator.get_cam_intrinsics(img)

        # Create dataset
        dataset = Dataset(img, bbox_center, bbox_scale, cam_int, False, "")
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        # Prepare batch
        batch = next(iter(dataloader))
        batch = recursive_to(batch, estimator.device)

        # Convert to half precision if enabled
        if use_fp16:
            if 'img' in batch:
                batch['img'] = batch['img'].half()

        # Inference
        torch.cuda.synchronize()  # Ensure previous operations complete
        start_time = time.time()

        with torch.no_grad():
            if use_fp16:
                with torch.cuda.amp.autocast():
                    out_smpl_params, out_cam, focal_length_ = estimator.model(batch)
            else:
                out_smpl_params, out_cam, focal_length_ = estimator.model(batch)

            output_vertices, output_joints, output_cam_trans = estimator.get_output_mesh(
                out_smpl_params, out_cam, batch
            )

        torch.cuda.synchronize()  # Wait for GPU to finish
        inference_time = (time.time() - start_time) * 1000  # ms

        # GPU memory
        current_allocated, current_reserved = get_gpu_memory()
        peak_allocated = torch.cuda.max_memory_allocated(0) / (1024**3)

        inference_times.append(inference_time)
        gpu_usages.append(current_allocated)

        print(f"   {i:<8} {inference_time:<18.1f} {current_allocated:<18.3f} {peak_allocated:<12.3f}")

    # Summary statistics
    print(f"\n📈 Summary Statistics:")
    print(f"   Average Inference Time: {np.mean(inference_times):.1f} ms")
    print(f"   Min Inference Time: {np.min(inference_times):.1f} ms")
    print(f"   Max Inference Time: {np.max(inference_times):.1f} ms")
    print(f"   Std Dev: {np.std(inference_times):.1f} ms")
    print(f"\n   Average GPU Memory: {np.mean(gpu_usages):.3f} GB")
    print(f"   Peak GPU Memory: {np.max(gpu_usages):.3f} GB")

    # FPS calculation
    avg_fps = 1000.0 / np.mean(inference_times)
    print(f"\n🚀 Performance:")
    print(f"   Average FPS: {avg_fps:.2f}")
    print(f"   Throughput: {avg_fps * 60:.0f} frames/minute")

    # Memory efficiency
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    memory_utilization = (np.max(gpu_usages) / total_vram) * 100
    print(f"\n💾 Memory Utilization:")
    print(f"   Peak Usage: {np.max(gpu_usages):.3f} GB / {total_vram:.2f} GB ({memory_utilization:.1f}%)")
    print(f"   Available for parallel: {total_vram - np.max(gpu_usages):.3f} GB")

    # Recommendations
    print(f"\n💡 Recommendations:")
    available_memory = total_vram - np.max(gpu_usages)
    per_worker_memory = np.max(gpu_usages) - after_load_allocated
    max_workers = int(available_memory / per_worker_memory) if per_worker_memory > 0 else 0
    print(f"   Model base memory: {after_load_allocated:.3f} GB")
    print(f"   Per-inference overhead: {per_worker_memory:.3f} GB")
    print(f"   Recommended MAX_WORKERS: {max_workers + 1} (safe estimate)")

    print(f"\n{'='*70}")
    print("✅ Benchmark complete!")
    print(f"{'='*70}")

if __name__ == "__main__":
    try:
        run_benchmark(num_images=5)
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
