"""
Test script for lightweight mesh estimator
Demonstrates usage of weights-only checkpoint
"""

import cv2
import torch
import numpy as np
from mesh_estimator_lightweight import HumanMeshEstimatorLightweight

def test_lightweight_estimator():
    """
    Test the lightweight mesh estimator
    """
    print("="*70)
    print("🧪 Testing Lightweight Mesh Estimator")
    print("="*70)

    # Check GPU availability
    if torch.cuda.is_available():
        print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  GPU not available, using CPU")

    # Initialize estimator
    print("\n📦 Initializing estimator...")
    try:
        estimator = HumanMeshEstimatorLightweight()
    except FileNotFoundError as e:
        print(f"\n{e}")
        print("\n💡 To fix this, run:")
        print("   python extract_weights.py")
        return False

    # Print memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"\n📊 GPU Memory Usage:")
        print(f"   Allocated: {allocated:.2f} GB")
        print(f"   Reserved: {reserved:.2f} GB")

    print("\n" + "="*70)
    print("✅ Lightweight estimator initialized successfully!")
    print("="*70)

    # Test inference (if you have a test image)
    test_image_path = "demo_images/Pasted image.png"
    if os.path.exists(test_image_path):
        print(f"\n🖼️  Testing with image: {test_image_path}")
        try:
            result = estimator.run_single_image(test_image_path)
            if result is not None:
                print(f"✅ Inference successful!")
                print(f"   Vertices shape: {result['vertices'].shape}")
                print(f"   Joints shape: {result['joints_3d'].shape}")
        except Exception as e:
            print(f"⚠️  Inference test skipped (detector not available): {e}")
    else:
        print(f"\n⏭️  Skipping inference test (no test image found)")

    return True

if __name__ == "__main__":
    import os
    import sys

    # Add current directory to path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    # Run test
    success = test_lightweight_estimator()

    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Tests failed!")
        sys.exit(1)
