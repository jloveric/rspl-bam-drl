#!/bin/bash
#
# Distributed GPU Training Script for Building Layout Optimization
#
# Architecture: 1 GPU (learner) + 7 GPUs (workers)
# - GPU 0: Learner (neural network updates)
# - GPUs 1-7: Workers (GPU-accelerated sunlight simulation)
#
# Features:
# - Multi-scene support: train with different obstacle configurations
# - Automatic checkpoints on curriculum advancement and new best discovery
# - Layout visualization saved on new records
# - Adaptive entropy: increases exploration when stuck at plateau
# - Exploration bonus for underutilized quadrants
# - Hindsight bonus for remaining valid spots at termination
#
# Usage:
#   ./scripts/train_multicore.sh                    # Distributed with empty scene
#   ./scripts/train_multicore.sh --single-gpu       # Single GPU mode
#   ./scripts/train_multicore.sh --scene scenes/scene1_large/scene.yaml  # Large 400x400 site
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ============================================================================
# DISTRIBUTED GPU PARAMETERS
# ============================================================================
# Architecture:
# - GPU 0: Learner (small CNN, minimal GPU usage)
# - GPUs 1-7: Workers (7 GPUs × N envs each = parallel simulation)
# 
# With 8 GPUs:
# - 7 worker GPUs × 20 envs each = 140 parallel GPU simulations
# - Each simulation runs at GPU speed (~1 sec/step vs 58 sec on CPU)
# - H100 (80GB) can easily handle 20+ workers per GPU (~1.5GB each)
# ============================================================================

N_ENVS=140                  # Total environments (20 per GPU × 7 GPUs)
N_STEPS=32                  # Steps per rollout
BATCH_SIZE=2240             # 50% of buffer (140 * 32 / 2)
LR=0.0003                   # Learning rate
ENT_COEF=0.02               # Entropy coefficient (higher for exploration)
N_EPOCHS=4                  # PPO epochs per update (default 4 for good sample efficiency)
SEED=42
WORKER_GPUS="1,2,3,4,5,6,7" # GPUs for workers (GPU 0 = learner)
SINGLE_GPU=false            # Distributed mode

# Curriculum learning parameters (tuned for faster plateau breakthroughs)
CURRICULUM_THRESHOLD=0.7    # Easier curriculum advancement (was 0.8)
# NOTE: TERMINATION_THRESHOLD controls when Phase 1 ends. 0.95 = 95% of last
# RELIABILITY_WINDOW episodes must achieve the best building count. This is
# intentionally high for reliable termination. If training never terminates,
# consider lowering to 0.90 or increasing RELIABILITY_WINDOW.
TERMINATION_THRESHOLD=0.95  # Keep high for reliable termination
RELIABILITY_WINDOW=50       # Faster adaptation (was 100)

# Curriculum stagnation parameters (handles physical limits)
# When curriculum target is at physical limit, success rate drops to ~0%
# These parameters detect when to roll back curriculum (NOT terminate)
# Phase 1 training only ends when reliability is achieved OR manual stop (Ctrl+C)
STAGNATION_THRESHOLD=1000   # Episodes with <5% success before curriculum rollback
STAGNATION_GRACE=200        # Grace period after curriculum advance

# Phase control
PHASE2=false
MAX_BUILDINGS=""
LOAD_MODEL=""

# Scene configuration
# Scene file path (e.g., "scenes/scene1_large/scene.yaml")
# If empty, uses the default empty scene (no obstacles)
SCENE="scenes/scene1_large/scene.yaml"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --n-envs)
            N_ENVS="$2"
            shift 2
            ;;
        --n-steps)
            N_STEPS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --ent-coef)
            ENT_COEF="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --n-epochs)
            N_EPOCHS="$2"
            shift 2
            ;;
        --worker-gpus)
            WORKER_GPUS="$2"
            shift 2
            ;;
        --single-gpu)
            SINGLE_GPU=true
            shift
            ;;
        --curriculum-threshold)
            CURRICULUM_THRESHOLD="$2"
            shift 2
            ;;
        --termination-threshold)
            TERMINATION_THRESHOLD="$2"
            shift 2
            ;;
        --reliability-window)
            RELIABILITY_WINDOW="$2"
            shift 2
            ;;
        --stagnation-threshold)
            STAGNATION_THRESHOLD="$2"
            shift 2
            ;;
        --stagnation-grace)
            STAGNATION_GRACE="$2"
            shift 2
            ;;
        --phase2)
            PHASE2=true
            shift
            ;;
        --max-buildings)
            MAX_BUILDINGS="$2"
            shift 2
            ;;
        --load-model)
            LOAD_MODEL="$2"
            shift 2
            ;;
        --scene)
            SCENE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Distributed GPU Training (1 learner + 7 workers)"
            echo ""
            echo "Features:"
            echo "  - Auto-saves checkpoints on curriculum advancement and new records"
            echo "  - Renders layout visualization on new best discoveries"
            echo "  - Adaptive entropy: boosts exploration when stuck at plateau"
            echo "  - Exploration bonus for underutilized site quadrants"
            echo "  - Hindsight bonus for remaining valid spots at termination"
            echo ""
            echo "Options:"
            echo "  --n-envs N         Parallel environments (default: 140)"
            echo "  --n-steps N        Steps per worker per rollout (default: 32)"
            echo "  --batch-size N     Batch size (default: 2240)"
            echo "  --lr N             Learning rate (default: 0.0003)"
            echo "  --ent-coef N       Base entropy coefficient (default: 0.02)"
            echo "                     Note: entropy auto-boosts up to 3x when stuck"
            echo "  --n-epochs N       PPO epochs per update (default: 4)"
            echo "  --seed N           Random seed (default: 42)"
            echo "  --worker-gpus IDs  Worker GPU IDs, comma-separated (default: 1,2,3,4,5,6,7)"
            echo "  --single-gpu       Use single GPU mode (GPU 0 only)"
            echo "  --curriculum-threshold N  Success rate to advance (default: 0.7)"
            echo "  --termination-threshold N Success rate to stop (default: 0.95)"
            echo "  --reliability-window N    Episodes window (default: 50)"
            echo "  --stagnation-threshold N  Episodes with <5% before curriculum rollback (default: 1000)"
            echo "  --stagnation-grace N      Grace period after curriculum advance (default: 200)"
            echo "  --phase2           Run Phase 2 (layout optimization)"
            echo "  --max-buildings N  Max buildings for Phase 2"
            echo "  --load-model PATH  Path to model to load"
            echo "  --scene PATH       Scene YAML file (e.g., scenes/scene1_large/scene.yaml)"
            echo "                     If not specified, uses empty scene (no obstacles)"
            echo "  --no-shadow-projection  Disable shadow projection (use ray-tracing)"
            echo "                          Shadow projection is enabled by default (~48x faster)"
            echo ""
            echo "Available scenes:"
            echo "  scenes/scene1_large/scene.yaml           - Large 400x400m empty site"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Validate Phase 2
if [ "$PHASE2" = true ] && [ -z "$MAX_BUILDINGS" ]; then
    echo "Error: --phase2 requires --max-buildings"
    exit 1
fi

# Activate virtual environment (in parent directory)
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
    echo "Activated virtual environment from parent directory"
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "Activated virtual environment"
fi

# GPU setup
if [ "$SINGLE_GPU" = true ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "Single GPU mode: Using GPU 0"
    WORKER_GPUS=""
else
    # Learner on GPU 0, workers on other GPUs
    export CUDA_VISIBLE_DEVICES=0,$WORKER_GPUS
    echo "Distributed mode: Learner on GPU 0, Workers on GPUs $WORKER_GPUS"
fi

# Thread settings
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# Calculate buffer size
BUFFER_SIZE=$((N_ENVS * N_STEPS))
EPISODES_PER_UPDATE=$((BUFFER_SIZE / 10))  # ~10 steps per episode

echo "======================================================================"
if [ "$SINGLE_GPU" = true ]; then
    echo "  SINGLE GPU TRAINING - Building Layout Optimization"
    echo "======================================================================"
    echo "Using GPU: 0"
    echo "Architecture: 1 GPU = Learner + Sunlight Simulation"
else
    echo "  DISTRIBUTED GPU TRAINING - Building Layout Optimization"
    echo "======================================================================"
    echo "Learner: GPU 0"
    echo "Workers: GPUs $WORKER_GPUS"
    echo "Architecture: 1 GPU (learner) + 7 GPUs (parallel simulation)"
fi
echo ""
echo "Configuration:"
echo "  - Parallel envs: $N_ENVS"
echo "  - Steps per worker: $N_STEPS"
echo "  - Buffer size: $BUFFER_SIZE samples"
echo "  - Batch size: $BATCH_SIZE ($(( BATCH_SIZE * 100 / BUFFER_SIZE ))% of buffer)"
echo "  - Episodes per update: ~$EPISODES_PER_UPDATE"
echo "  - Learning rate: $LR"
echo "  - Entropy coef: $ENT_COEF (adaptive: up to 3x when stuck)"
echo "  - PPO epochs: $N_EPOCHS"
echo "  - Seed: $SEED"
if [ -n "$SCENE" ]; then
    echo "  - Scene: $SCENE"
else
    echo "  - Scene: (empty - no obstacles)"
fi
echo ""
echo "Curriculum Learning:"
echo "  - Advancement threshold: $CURRICULUM_THRESHOLD ($(awk "BEGIN {printf \"%.0f\", $CURRICULUM_THRESHOLD * 100}")% success)"
echo "  - Termination threshold: $TERMINATION_THRESHOLD ($(awk "BEGIN {printf \"%.0f\", $TERMINATION_THRESHOLD * 100}")% at best)"
echo "  - Reliability window: $RELIABILITY_WINDOW episodes"
echo "  - Stagnation threshold: $STAGNATION_THRESHOLD episodes (triggers curriculum rollback, NOT termination)"
echo "  - Stagnation grace period: $STAGNATION_GRACE episodes"
echo "  - Phase 1 runs until: reliability achieved OR manual stop (Ctrl+C)"
echo ""
echo "Anti-Plateau Features:"
echo "  - Checkpoints saved on: curriculum advancement, new best"
echo "  - Layout rendered on: new best discovery"
echo "  - Adaptive entropy: boosts exploration after 500 eps without improvement"
echo "  - Exploration bonus: rewards underutilized site quadrants"
echo "  - Hindsight bonus: rewards remaining potential at termination"
echo ""
echo "Start: $(date)"
echo "======================================================================"
echo ""

# Build command
CMD="python -m rl.train \
    --n-envs $N_ENVS \
    --n-steps $N_STEPS \
    --n-epochs $N_EPOCHS \
    --lr $LR \
    --ent-coef $ENT_COEF \
    --batch-size $BATCH_SIZE \
    --seed $SEED \
    --curriculum-threshold $CURRICULUM_THRESHOLD \
    --termination-threshold $TERMINATION_THRESHOLD \
    --reliability-window $RELIABILITY_WINDOW \
    --stagnation-threshold $STAGNATION_THRESHOLD \
    --stagnation-grace $STAGNATION_GRACE"

# Add worker GPUs for distributed mode
if [ "$SINGLE_GPU" = false ] && [ -n "$WORKER_GPUS" ]; then
    CMD="$CMD --worker-gpus $WORKER_GPUS"
fi

if [ "$PHASE2" = true ]; then
    CMD="$CMD --phase2 --max-buildings $MAX_BUILDINGS"
fi

if [ -n "$LOAD_MODEL" ]; then
    CMD="$CMD --load-model $LOAD_MODEL"
fi

if [ -n "$SCENE" ]; then
    CMD="$CMD --scene $SCENE"
fi

# Run training
eval $CMD
EXIT_CODE=$?

echo ""
echo "======================================================================"
echo "Training completed with exit code: $EXIT_CODE"
echo "End: $(date)"
echo "======================================================================"

exit $EXIT_CODE

