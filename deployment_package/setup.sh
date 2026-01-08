#!/bin/bash
# Deployment Package Setup Script
# Sets up the lightweight WebSocket SMPL pipeline

set -e

echo "======================================================================"
echo "🚀 CameraHMR Lightweight Deployment Setup"
echo "======================================================================"
echo ""

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Check Python
echo "1️⃣  Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python3 not found. Please install Python 3.8+${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo -e "${GREEN}✅ Python ${PYTHON_VERSION} found${NC}"
echo ""

# Check model files
echo "2️⃣  Checking model files..."
MISSING_FILES=0

if [ ! -f "scripts/data/models/SMPL_NEUTRAL.pkl" ]; then
    echo -e "${YELLOW}⚠️  Missing: scripts/data/models/SMPL_NEUTRAL.pkl${NC}"
    MISSING_FILES=$((MISSING_FILES + 1))
fi

if [ ! -f "scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt" ]; then
    echo -e "${YELLOW}⚠️  Missing: scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt${NC}"
    MISSING_FILES=$((MISSING_FILES + 1))
fi

if [ ! -f "scripts/data/pretrained-models/cam_model_cleaned.ckpt" ]; then
    echo -e "${YELLOW}⚠️  Missing: scripts/data/pretrained-models/cam_model_cleaned.ckpt${NC}"
    MISSING_FILES=$((MISSING_FILES + 1))
fi

if [ ! -f "scripts/data/smpl_mean_params.npz" ]; then
    echo -e "${YELLOW}⚠️  Missing: scripts/data/smpl_mean_params.npz${NC}"
    MISSING_FILES=$((MISSING_FILES + 1))
fi

if [ $MISSING_FILES -gt 0 ]; then
    echo -e "${YELLOW}"
    echo "⚠️  $MISSING_FILES model file(s) missing!"
    echo "   Please copy model files from your original installation."
    echo "   See README.md for details."
    echo -e "${NC}"
else
    echo -e "${GREEN}✅ All model files present${NC}"
fi
echo ""

# Install dependencies
echo "3️⃣  Installing Python dependencies..."
echo -n "Install dependencies now? (y/n): "
read -r INSTALL_DEPS

if [ "$INSTALL_DEPS" = "y" ] || [ "$INSTALL_DEPS" = "Y" ]; then
    if [ -f "requirements.txt" ]; then
        pip3 install -r requirements.txt
        echo -e "${GREEN}✅ Dependencies installed${NC}"
    else
        echo -e "${RED}❌ requirements.txt not found${NC}"
    fi
else
    echo "⏭️  Skipped dependency installation"
fi
echo ""

# Extract weights
echo "4️⃣  Extracting lightweight weights..."
WEIGHTS_FILE="scripts/data/pretrained-models/camerahmr_weights_only.pth"

if [ -f "$WEIGHTS_FILE" ]; then
    echo -e "${GREEN}✅ Weights already extracted: $WEIGHTS_FILE${NC}"
    WEIGHTS_SIZE=$(du -h "$WEIGHTS_FILE" | cut -f1)
    echo "   Size: $WEIGHTS_SIZE"
else
    if [ -f "scripts/data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt" ]; then
        echo "   Extracting weights (this may take a moment)..."
        python3 extract_weights.py
        if [ -f "$WEIGHTS_FILE" ]; then
            echo -e "${GREEN}✅ Weights extracted successfully${NC}"
        else
            echo -e "${RED}❌ Weight extraction failed${NC}"
        fi
    else
        echo -e "${YELLOW}⚠️  Cannot extract weights - checkpoint file missing${NC}"
    fi
fi
echo ""

# Summary
echo "======================================================================"
echo "📊 Setup Summary"
echo "======================================================================"
echo ""

if [ -f "$WEIGHTS_FILE" ]; then
    echo -e "${GREEN}✅ Ready to run!${NC}"
    echo ""
    echo "🚀 Start the server:"
    echo "   python3 websocket_smpl_pipeline_lightweight.py"
    echo ""
    echo "📡 WebSocket endpoint:"
    echo "   ws://0.0.0.0:8765"
else
    echo -e "${YELLOW}⚠️  Setup incomplete${NC}"
    echo ""
    if [ $MISSING_FILES -gt 0 ]; then
        echo "📋 Next steps:"
        echo "   1. Copy model files to scripts/data/"
        echo "   2. Run: python3 extract_weights.py"
        echo "   3. Run: python3 websocket_smpl_pipeline_lightweight.py"
    fi
fi

echo ""
echo "======================================================================"
