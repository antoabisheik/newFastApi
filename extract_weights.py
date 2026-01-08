"""
Weight Extraction Script for CameraHMR
Extracts only model weights from checkpoint file (~2.5GB)
instead of loading full checkpoint (~9GB)

This script:
1. Loads the full checkpoint
2. Extracts only the state_dict (model weights)
3. Saves to a new lightweight checkpoint file
4. Reduces memory footprint by ~6.5GB
"""

import torch
import os
from pathlib import Path

# Checkpoint paths
FULL_CHECKPOINT_PATH = '/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt'
WEIGHTS_ONLY_PATH = '/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/pretrained-models/camerahmr_weights_only.pth'

def extract_weights():
    """
    Extract model weights from full checkpoint
    """
    print("="*70)
    print("🔧 CameraHMR Weight Extraction Tool")
    print("="*70)

    # Check if full checkpoint exists
    if not os.path.exists(FULL_CHECKPOINT_PATH):
        print(f"❌ Error: Checkpoint not found at {FULL_CHECKPOINT_PATH}")
        return False

    # Get file size
    full_size = os.path.getsize(FULL_CHECKPOINT_PATH) / (1024**3)  # GB
    print(f"📂 Full checkpoint size: {full_size:.2f} GB")
    print(f"📂 Loading checkpoint from: {FULL_CHECKPOINT_PATH}")

    # Set up safe globals for loading
    print("🔐 Setting up safe globals for torch.load...")
    import typing
    import collections
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    torch.serialization.add_safe_globals([
        DictConfig,
        ListConfig,
        ContainerMetadata,
        Metadata,
        AnyNode,
        OmegaConf,
        typing.Any,
        dict,
        list,
        tuple,
        set,
        int,
        float,
        bool,
        str,
        collections.defaultdict,
        type(None)
    ])

    # Load full checkpoint
    print("⏳ Loading full checkpoint (this may take a moment)...")
    checkpoint = torch.load(FULL_CHECKPOINT_PATH, map_location='cpu', weights_only=False)

    # Print checkpoint keys
    print(f"\n📋 Checkpoint contains the following keys:")
    for key in checkpoint.keys():
        if isinstance(checkpoint[key], dict):
            print(f"   • {key}: dict with {len(checkpoint[key])} items")
        elif isinstance(checkpoint[key], torch.Tensor):
            print(f"   • {key}: tensor with shape {checkpoint[key].shape}")
        else:
            print(f"   • {key}: {type(checkpoint[key]).__name__}")

    # Extract state_dict
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print(f"\n✅ Found state_dict with {len(state_dict)} parameters")

        # Count total parameters
        total_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
        print(f"📊 Total parameters: {total_params:,}")

        # Save weights only
        print(f"\n💾 Saving weights to: {WEIGHTS_ONLY_PATH}")
        torch.save(state_dict, WEIGHTS_ONLY_PATH)

        # Get saved file size
        weights_size = os.path.getsize(WEIGHTS_ONLY_PATH) / (1024**3)  # GB
        print(f"✅ Weights saved successfully!")
        print(f"📂 Weights-only file size: {weights_size:.2f} GB")
        print(f"💰 Space saved: {full_size - weights_size:.2f} GB ({((full_size - weights_size) / full_size * 100):.1f}%)")

        return True
    else:
        print("❌ Error: 'state_dict' not found in checkpoint")
        print(f"Available keys: {list(checkpoint.keys())}")
        return False

def verify_weights():
    """
    Verify that extracted weights can be loaded
    """
    print("\n" + "="*70)
    print("🔍 Verifying extracted weights...")
    print("="*70)

    if not os.path.exists(WEIGHTS_ONLY_PATH):
        print(f"❌ Weights file not found: {WEIGHTS_ONLY_PATH}")
        return False

    # Load weights
    print("⏳ Loading weights-only file...")
    state_dict = torch.load(WEIGHTS_ONLY_PATH, map_location='cpu')

    print(f"✅ Successfully loaded {len(state_dict)} parameters")

    # Show first few parameter names
    print(f"\n📋 Sample parameter names:")
    for i, key in enumerate(list(state_dict.keys())[:10]):
        if isinstance(state_dict[key], torch.Tensor):
            print(f"   • {key}: {state_dict[key].shape}")
        if i >= 9:
            break

    if len(state_dict) > 10:
        print(f"   ... and {len(state_dict) - 10} more")

    return True

if __name__ == "__main__":
    # Extract weights
    success = extract_weights()

    if success:
        # Verify extraction
        verify_weights()

        print("\n" + "="*70)
        print("✅ Weight extraction complete!")
        print("="*70)
        print(f"\nYou can now use the lightweight weights file:")
        print(f"  {WEIGHTS_ONLY_PATH}")
        print(f"\nTo load in your code, use:")
        print(f"  state_dict = torch.load('{WEIGHTS_ONLY_PATH}')")
        print(f"  model.load_state_dict(state_dict)")
        print("="*70)
    else:
        print("\n❌ Weight extraction failed!")
