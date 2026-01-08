#!/bin/bash
# Restart WebSocket SMPL Server with optimizations

echo "🛑 Stopping old server..."
pkill -9 python

echo "⏳ Waiting for GPU to clear..."
sleep 2

echo "🧹 Clearing GPU cache..."
python3 -c "import torch; torch.cuda.empty_cache(); print('✅ GPU cache cleared')" 2>/dev/null || echo "⚠️  Could not clear cache (no GPU or torch not available)"

echo ""
echo "🚀 Starting optimized server..."
cd /home/intern-tech/cameraHMR\(new\)/cameraHMR/CameraHMR/CameraHMR
source websocket_smpl_env/bin/activate
python websocket_smpl_pipeline.py

