#!/usr/bin/env python3
"""
FP16 Accuracy Test - Compare FP16 vs FP32 mesh outputs
Tests the accuracy impact of half precision (FP16) on SMPL mesh generation
"""

import os
import sys
import time
import torch
import cv2
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mesh_estimator import HumanMeshEstimator
from core.datasets.dataset import Dataset
from core.utils import recursive_to


def load_test_images(num_images=5):
    """
    Load test images from demo_images folder or create dummy ones
    """
    demo_folder = Path("core/demo_images")
    test_images = []

    if demo_folder.exists():
        # Try to load real images
        image_files = list(demo_folder.glob("*.png")) + list(demo_folder.glob("*.jpg"))

        for img_file in image_files[:num_images]:
            img = cv2.imread(str(img_file))
            if img is not None:
                # Resize to 720p for consistency
                img = cv2.resize(img, (1280, 720))
                test_images.append((str(img_file.name), img))
                print(f"   ✓ Loaded: {img_file.name}")

    # Fill remaining with dummy images if needed
    while len(test_images) < num_images:
        img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        test_images.append((f"dummy_{len(test_images)}.jpg", img))

    return test_images[:num_images]


def run_inference(estimator, image, use_fp16=False):
    """
    Run SMPL inference on a single image
    Returns: vertices_np, inference_time_ms
    """
    # Dummy bbox (center of image)
    h, w = image.shape[:2]
    bbox_center = np.array([[w/2, h/2]])
    bbox_scale = np.array([[max(w, h) / 200.0]])

    # Camera intrinsics
    cam_int = estimator.get_cam_intrinsics(image)

    # Create dataset
    dataset = Dataset(image, bbox_center, bbox_scale, cam_int, False, "")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Prepare batch
    batch = next(iter(dataloader))
    batch = recursive_to(batch, estimator.device)

    # Convert to half precision if enabled
    if use_fp16:
        if 'img' in batch:
            batch['img'] = batch['img'].half()

    # Inference
    torch.cuda.synchronize()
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

    torch.cuda.synchronize()
    inference_time = (time.time() - start_time) * 1000  # ms

    # Convert to numpy
    vertices_np = output_vertices[0].detach().cpu().numpy()

    return vertices_np, inference_time


def calculate_vertex_differences(vertices_fp32, vertices_fp16):
    """
    Calculate detailed statistics on vertex differences
    """
    # Per-vertex Euclidean distance
    diff = vertices_fp32 - vertices_fp16
    per_vertex_dist = np.linalg.norm(diff, axis=1)  # Distance per vertex

    # Statistics
    mean_error = np.mean(per_vertex_dist)
    max_error = np.max(per_vertex_dist)
    min_error = np.min(per_vertex_dist)
    std_error = np.std(per_vertex_dist)
    median_error = np.median(per_vertex_dist)

    # Percentiles
    p95_error = np.percentile(per_vertex_dist, 95)
    p99_error = np.percentile(per_vertex_dist, 99)

    # Per-axis errors
    x_error = np.abs(diff[:, 0])
    y_error = np.abs(diff[:, 1])
    z_error = np.abs(diff[:, 2])

    return {
        'mean': mean_error,
        'max': max_error,
        'min': min_error,
        'std': std_error,
        'median': median_error,
        'p95': p95_error,
        'p99': p99_error,
        'x_mean': np.mean(x_error),
        'y_mean': np.mean(y_error),
        'z_mean': np.mean(z_error),
        'per_vertex_dist': per_vertex_dist
    }


def run_accuracy_test(num_images=5):
    """
    Run accuracy comparison between FP32 and FP16
    """
    print("=" * 70)
    print("🔬 FP16 Accuracy Test - Compare FP32 vs FP16")
    print("=" * 70)

    # Check GPU
    if not torch.cuda.is_available():
        print("\n❌ No CUDA GPU detected! FP16 requires GPU.")
        return

    print(f"\n📊 GPU: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA: {torch.version.cuda}")

    # Load test images
    print(f"\n🖼️  Loading {num_images} test images...")
    test_images = load_test_images(num_images)
    print(f"   ✓ Loaded {len(test_images)} images")

    # Load model once and run both FP32 and FP16 tests
    print(f"\n⏳ Loading model...")
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    estimator.model = estimator.model.to('cuda')
    print(f"   ✓ Model loaded")

    # Run tests - FP32 first
    print(f"\n⚡ Running FP32 inference on {num_images} images...")
    print(f"{'='*70}")

    all_fp32_results = []
    all_fp32_times = []

    for idx, (img_name, img) in enumerate(test_images, 1):
        print(f"   📸 FP32 - Image {idx}/{num_images}: {img_name}")
        vertices_fp32, time_fp32 = run_inference(estimator, img, use_fp16=False)
        all_fp32_results.append(vertices_fp32)
        all_fp32_times.append(time_fp32)
        print(f"      ⏱️  {time_fp32:.1f}ms")

    print(f"\n✅ FP32 inference complete")
    print(f"   Average time: {np.mean(all_fp32_times):.1f}ms")

    # Convert model to FP16
    print(f"\n🔥 Converting model to FP16...")
    estimator.model = estimator.model.half()
    print(f"   ✓ Model converted to FP16")

    # Run FP16 tests
    print(f"\n⚡ Running FP16 inference on {num_images} images...")
    print(f"{'='*70}")

    all_fp16_results = []
    all_fp16_times = []
    all_errors = []

    for idx, (img_name, img) in enumerate(test_images, 1):
        print(f"\n📸 Image {idx}/{num_images}: {img_name}")

        # FP16 inference
        vertices_fp16, time_fp16 = run_inference(estimator, img, use_fp16=True)
        all_fp16_results.append(vertices_fp16)
        all_fp16_times.append(time_fp16)

        # Get corresponding FP32 result
        vertices_fp32 = all_fp32_results[idx - 1]
        time_fp32 = all_fp32_times[idx - 1]

        print(f"   FP32: {time_fp32:.1f}ms")
        print(f"   FP16: {time_fp16:.1f}ms (🚀 {time_fp32/time_fp16:.2f}x faster)")

        # Calculate differences
        errors = calculate_vertex_differences(vertices_fp32, vertices_fp16)
        all_errors.append(errors)

        print(f"\n   📏 Vertex Errors (meters):")
        print(f"      Mean:   {errors['mean']*1000:.3f} mm")
        print(f"      Median: {errors['median']*1000:.3f} mm")
        print(f"      Max:    {errors['max']*1000:.3f} mm")
        print(f"      95th %: {errors['p95']*1000:.3f} mm")
        print(f"      99th %: {errors['p99']*1000:.3f} mm")
        print(f"\n   📊 Per-axis Mean Errors:")
        print(f"      X: {errors['x_mean']*1000:.3f} mm")
        print(f"      Y: {errors['y_mean']*1000:.3f} mm")
        print(f"      Z: {errors['z_mean']*1000:.3f} mm")

    # Aggregate statistics
    print(f"\n{'='*70}")
    print(f"📊 AGGREGATE STATISTICS (across {num_images} images)")
    print(f"{'='*70}")

    # Average errors across all images
    avg_mean_error = np.mean([e['mean'] for e in all_errors])
    avg_max_error = np.mean([e['max'] for e in all_errors])
    avg_median_error = np.mean([e['median'] for e in all_errors])
    avg_p95_error = np.mean([e['p95'] for e in all_errors])
    avg_p99_error = np.mean([e['p99'] for e in all_errors])

    print(f"\n🎯 Average Vertex Errors:")
    print(f"   Mean Error:   {avg_mean_error*1000:.3f} mm")
    print(f"   Median Error: {avg_median_error*1000:.3f} mm")
    print(f"   Max Error:    {avg_max_error*1000:.3f} mm")
    print(f"   95th %:       {avg_p95_error*1000:.3f} mm")
    print(f"   99th %:       {avg_p99_error*1000:.3f} mm")

    # Performance comparison
    avg_fp32_time = np.mean(all_fp32_times)
    avg_fp16_time = np.mean(all_fp16_times)
    speedup = avg_fp32_time / avg_fp16_time

    print(f"\n⚡ Performance Comparison:")
    print(f"   FP32 Avg: {avg_fp32_time:.1f} ms")
    print(f"   FP16 Avg: {avg_fp16_time:.1f} ms")
    print(f"   Speedup:  {speedup:.2f}x faster with FP16 🚀")

    # Error distribution
    all_vertex_errors = np.concatenate([e['per_vertex_dist'] for e in all_errors])

    print(f"\n📈 Error Distribution (all {len(all_vertex_errors)} vertices):")
    print(f"   < 0.1 mm:  {np.sum(all_vertex_errors < 0.0001) / len(all_vertex_errors) * 100:.1f}%")
    print(f"   < 0.5 mm:  {np.sum(all_vertex_errors < 0.0005) / len(all_vertex_errors) * 100:.1f}%")
    print(f"   < 1.0 mm:  {np.sum(all_vertex_errors < 0.001) / len(all_vertex_errors) * 100:.1f}%")
    print(f"   < 5.0 mm:  {np.sum(all_vertex_errors < 0.005) / len(all_vertex_errors) * 100:.1f}%")
    print(f"   >= 5.0 mm: {np.sum(all_vertex_errors >= 0.005) / len(all_vertex_errors) * 100:.1f}%")

    # Verdict
    print(f"\n{'='*70}")
    print(f"🏁 VERDICT")
    print(f"{'='*70}")

    if avg_mean_error < 0.001:  # < 1mm
        verdict = "✅ EXCELLENT - FP16 is virtually identical to FP32"
        recommendation = "🚀 RECOMMENDED for production use"
    elif avg_mean_error < 0.005:  # < 5mm
        verdict = "✅ GOOD - FP16 has minimal accuracy loss"
        recommendation = "👍 SAFE for most use cases"
    elif avg_mean_error < 0.01:  # < 10mm
        verdict = "⚠️  ACCEPTABLE - FP16 has noticeable but small errors"
        recommendation = "⚠️  Use with caution for precision-critical tasks"
    else:
        verdict = "❌ POOR - FP16 has significant accuracy loss"
        recommendation = "❌ NOT RECOMMENDED - stick with FP32"

    print(f"\n{verdict}")
    print(f"{recommendation}")
    print(f"\nAverage error: {avg_mean_error*1000:.3f} mm ({avg_mean_error*100:.3f} cm)")
    print(f"Speedup: {speedup:.2f}x faster")

    print(f"\n💡 Summary:")
    print(f"   • FP16 reduces inference time by {(1 - 1/speedup)*100:.1f}%")
    print(f"   • Average vertex error: {avg_mean_error*1000:.3f} mm")
    print(f"   • 95% of vertices have error < {avg_p95_error*1000:.3f} mm")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    try:
        run_accuracy_test(num_images=5)
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
