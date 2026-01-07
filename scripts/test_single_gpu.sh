#!/bin/bash
#
# Simple Single-GPU Training Test
# Run this to verify the training loop works before trying multi-GPU
#
# Usage: ./scripts/test_single_gpu.sh
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Activate virtual environment
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
    echo "Activated virtual environment from parent directory"
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "Activated virtual environment"
fi

# Use only GPU 0
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "======================================================================"
echo "  SINGLE GPU TRAINING TEST"
echo "======================================================================"
echo "GPU: 0"
echo "Envs: 4"
echo "Steps: 10"
echo "This is a quick test to verify the training loop works."
echo "======================================================================"
echo ""

# Run a quick training test
python -m rl.train \
    --n-envs 4 \
    --n-steps 10 \
    --batch-size 40 \
    --lr 0.0003 \
    --ent-coef 0.01 \
    --seed 42 \
    --reliability-window 10 \
    --curriculum-threshold 0.7 \
    --termination-threshold 0.95

echo ""
echo "======================================================================"
echo "Test completed successfully!"
echo "======================================================================"

