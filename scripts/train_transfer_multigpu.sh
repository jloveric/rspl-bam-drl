#!/bin/bash
# =============================================================================
# Transfer Learning Training Script with Multi-GPU Support
# =============================================================================
# 
# This script performs transfer learning from a pre-trained model (scene 1)
# to a new scene (scene 2) with automatic curriculum initialization.
#
# Usage:
#   ./scripts/train_transfer_multigpu.sh                    # Use defaults
#   ./scripts/train_transfer_multigpu.sh --gpus 1,2,3,4     # Specify GPUs
#   ./scripts/train_transfer_multigpu.sh --single-gpu       # Single GPU mode
#
# =============================================================================

set -e  # Exit on error

# =============================================================================
# Configuration - Modify these as needed
# =============================================================================

# Model to load for transfer learning
# Default: Find the most recent phase1 result directory's best model
# Override with --source-model flag if needed
SOURCE_MODEL=""
_find_latest_model() {
    local latest_dir=$(ls -td results/phase1_* 2>/dev/null | head -1)
    if [ -n "$latest_dir" ] && [ -f "$latest_dir/models/best_model.zip" ]; then
        echo "$latest_dir/models/best_model.zip"
    else
        # Fallback to any scene's phase1 model
        latest_dir=$(ls -td results/*_phase1_* 2>/dev/null | head -1)
        if [ -n "$latest_dir" ] && [ -f "$latest_dir/models/best_model.zip" ]; then
            echo "$latest_dir/models/best_model.zip"
        fi
    fi
}
SOURCE_MODEL=$(_find_latest_model)

# Target scene for transfer learning
TARGET_SCENE="scenes/scene1_large/scene.yaml"

# GPU Configuration
# - For 8 GPUs: use GPUs 1-7 for workers (GPU 0 for learner)
# - Each worker GPU runs ~20 environments
WORKER_GPUS="1,2,3,4,5,6,7"

# Number of parallel environments
# - 8 GPUs: 20 envs/GPU × 7 worker GPUs = 140 envs (GPU 0 for learner)
# - Single GPU: 8-16 recommended
# - IMPORTANT: For large maps (400x400), reduce to 4-6 envs/GPU to avoid
#   CUDA context overhead and memory pressure. See comments below.
# - For scene1_large (400x400): use N_ENVS=28 (4 envs/GPU × 7 GPUs)
N_ENVS=140

# Training hyperparameters
LEARNING_RATE=0.0003
ENTROPY_COEF=0.02
BATCH_SIZE=2240
N_STEPS=32
N_EPOCHS=4
SEED=42

# Curriculum learning parameters
CURRICULUM_THRESHOLD=0.7     # Success rate to advance curriculum (70%)
TERMINATION_THRESHOLD=0.95   # Success rate to terminate (95%)
RELIABILITY_WINDOW=50        # Window size for success rate calculation

# Pre-evaluation settings for transfer learning
PRE_EVAL_EPISODES=20         # Episodes to run for curriculum detection

# =============================================================================
# Parse command line arguments
# =============================================================================

SINGLE_GPU_MODE=false
SKIP_PRE_EVAL=false
INITIAL_CURRICULUM=""
RUN_COMPARE=false
COMPARE_EPISODES=20

while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --gpus requires a value"; exit 1; }
            WORKER_GPUS="$2"
            shift 2
            ;;
        --n-envs)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --n-envs requires a value"; exit 1; }
            N_ENVS="$2"
            shift 2
            ;;
        --batch-size)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --batch-size requires a value"; exit 1; }
            BATCH_SIZE="$2"
            shift 2
            ;;
        --single-gpu)
            SINGLE_GPU_MODE=true
            shift
            ;;
        --source-model)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --source-model requires a value"; exit 1; }
            SOURCE_MODEL="$2"
            shift 2
            ;;
        --target-scene)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --target-scene requires a value"; exit 1; }
            TARGET_SCENE="$2"
            shift 2
            ;;
        --skip-pre-eval)
            SKIP_PRE_EVAL=true
            shift
            ;;
        --initial-curriculum)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --initial-curriculum requires a value"; exit 1; }
            INITIAL_CURRICULUM="$2"
            shift 2
            ;;
        --lr)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --lr requires a value"; exit 1; }
            LEARNING_RATE="$2"
            shift 2
            ;;
        --seed)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --seed requires a value"; exit 1; }
            SEED="$2"
            shift 2
            ;;
        --compare)
            RUN_COMPARE=true
            shift
            ;;
        --compare-episodes)
            [[ -z "$2" || "$2" == --* ]] && { echo "Error: --compare-episodes requires a value"; exit 1; }
            COMPARE_EPISODES="$2"
            shift 2
            ;;
        -h|--help)
            echo "Transfer Learning Training Script"
            echo ""
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --gpus GPUS             Comma-separated GPU IDs for workers (default: 1,2,3,4,5,6,7)"
            echo "  --n-envs N              Number of parallel environments (default: 140, auto-adjusted to 16 for single-gpu)"
            echo "  --batch-size N          Batch size for training (default: 2240, must be <= n-envs * n-steps)"
            echo "  --single-gpu            Use single GPU mode (no multi-GPU workers)"
            echo "  --source-model PATH     Path to source model for transfer learning"
            echo "  --target-scene PATH     Path to target scene YAML file"
            echo "  --skip-pre-eval         Skip pre-evaluation, start curriculum from 1"
            echo "  --initial-curriculum N  Manually set initial curriculum target"
            echo "  --lr RATE               Learning rate (default: 0.0003)"
            echo "  --seed N                Random seed (default: 42)"
            echo "  --compare               Run comparison eval (deterministic vs stochastic) before training"
            echo "  --compare-episodes N    Number of episodes for comparison eval (default: 20)"
            echo "  --no-shadow-projection  Disable shadow projection (use ray-tracing)"
            echo "                          Shadow projection is enabled by default (~48x faster)"
            echo "  -h, --help              Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# =============================================================================
# Setup
# =============================================================================

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# Activate virtual environment if it exists
VENV_PATH="/mnt/project_modelware_roce/zhaojian/lizikang/Building_sunlight/venv"
if [ -d "$VENV_PATH" ]; then
    echo "Activating virtual environment..."
    source "$VENV_PATH/bin/activate"
else
    echo "Warning: Virtual environment not found at $VENV_PATH"
    echo "         Continuing with system Python..."
fi

# Check if source model exists
if [ -z "$SOURCE_MODEL" ]; then
    echo "Error: No source model found. Please specify with --source-model flag."
    echo "       Looking for models in: results/phase1_*/models/best_model.zip"
    echo "       or: results/*_phase1_*/models/best_model.zip"
    exit 1
fi
if [ ! -f "$SOURCE_MODEL" ]; then
    echo "Error: Source model not found: $SOURCE_MODEL"
    exit 1
fi

# Check if target scene exists
if [ ! -f "$TARGET_SCENE" ]; then
    echo "Error: Target scene not found: $TARGET_SCENE"
    exit 1
fi

# =============================================================================
# Build training command
# =============================================================================

# Handle GPU mode configuration first (before building command)
WORKER_GPUS_ARG=""
if [ "$SINGLE_GPU_MODE" = true ]; then
    echo "Running in single-GPU mode..."
    # Auto-adjust N_ENVS and BATCH_SIZE for single GPU if using defaults
    if [ "$N_ENVS" -eq 140 ]; then
        N_ENVS=16
        echo "  Auto-adjusted N_ENVS: 140 -> $N_ENVS (recommended for single GPU)"
    fi
    # Ensure batch_size <= n_envs * n_steps (PPO requirement)
    MAX_BATCH=$((N_ENVS * N_STEPS))
    if [ "$BATCH_SIZE" -gt "$MAX_BATCH" ]; then
        BATCH_SIZE=$MAX_BATCH
        echo "  Auto-adjusted BATCH_SIZE to $BATCH_SIZE (must be <= N_ENVS * N_STEPS)"
    fi
    # Don't specify --worker-gpus, will use default GPU
else
    # Multi-GPU mode: validate batch_size <= n_envs * n_steps
    MAX_BATCH=$((N_ENVS * N_STEPS))
    if [ "$BATCH_SIZE" -gt "$MAX_BATCH" ]; then
        echo "Error: BATCH_SIZE ($BATCH_SIZE) must be <= N_ENVS * N_STEPS ($MAX_BATCH)"
        echo "       Either increase N_ENVS/N_STEPS or decrease BATCH_SIZE"
        exit 1
    fi
    WORKER_GPUS_ARG="--worker-gpus $WORKER_GPUS"
fi

# Build the command once with final values
CMD="python -m rl.train"
CMD="$CMD --load-model $SOURCE_MODEL"
CMD="$CMD --scene $TARGET_SCENE"
CMD="$CMD --n-envs $N_ENVS"
CMD="$CMD --lr $LEARNING_RATE"
CMD="$CMD --ent-coef $ENTROPY_COEF"
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --n-steps $N_STEPS"
CMD="$CMD --n-epochs $N_EPOCHS"
CMD="$CMD --seed $SEED"
CMD="$CMD --curriculum-threshold $CURRICULUM_THRESHOLD"
CMD="$CMD --termination-threshold $TERMINATION_THRESHOLD"
CMD="$CMD --reliability-window $RELIABILITY_WINDOW"
CMD="$CMD --pre-eval-episodes $PRE_EVAL_EPISODES"

# Add worker GPU argument if in multi-GPU mode
if [ -n "$WORKER_GPUS_ARG" ]; then
    CMD="$CMD $WORKER_GPUS_ARG"
fi

# Add pre-evaluation options
if [ "$SKIP_PRE_EVAL" = true ]; then
    CMD="$CMD --skip-pre-eval"
fi

if [ -n "$INITIAL_CURRICULUM" ]; then
    CMD="$CMD --initial-curriculum $INITIAL_CURRICULUM"
fi

# =============================================================================
# Print configuration and run
# =============================================================================

echo "========================================================================"
echo "TRANSFER LEARNING TRAINING"
echo "========================================================================"
echo "Source model: $SOURCE_MODEL"
echo "Target scene: $TARGET_SCENE"
echo "------------------------------------------------------------------------"
if [ "$SINGLE_GPU_MODE" = true ]; then
    echo "GPU mode: Single GPU"
else
    echo "GPU mode: Multi-GPU (workers: $WORKER_GPUS)"
fi
echo "Environments: $N_ENVS"
echo "Learning rate: $LEARNING_RATE"
echo "Entropy coef: $ENTROPY_COEF"
echo "Batch size: $BATCH_SIZE"
echo "Seed: $SEED"
echo "------------------------------------------------------------------------"
echo "Curriculum threshold: $CURRICULUM_THRESHOLD"
echo "Termination threshold: $TERMINATION_THRESHOLD"
echo "Reliability window: $RELIABILITY_WINDOW"
if [ "$SKIP_PRE_EVAL" = true ]; then
    echo "Pre-evaluation: SKIPPED"
elif [ -n "$INITIAL_CURRICULUM" ]; then
    echo "Initial curriculum: $INITIAL_CURRICULUM (manual)"
else
    echo "Pre-evaluation: $PRE_EVAL_EPISODES episodes (auto-detect)"
fi
if [ "$RUN_COMPARE" = true ]; then
    echo "Comparison eval: YES ($COMPARE_EPISODES episodes each)"
fi
echo "========================================================================"
echo ""

# =============================================================================
# Run comparison evaluation (if requested)
# =============================================================================

if [ "$RUN_COMPARE" = true ]; then
    echo "========================================================================"
    echo "STEP 1: Running comparison evaluation (deterministic vs stochastic)"
    echo "========================================================================"
    echo ""
    
    COMPARE_CMD="python scripts/evaluate_cross_scene.py"
    COMPARE_CMD="$COMPARE_CMD --model $SOURCE_MODEL"
    COMPARE_CMD="$COMPARE_CMD --scene $TARGET_SCENE"
    COMPARE_CMD="$COMPARE_CMD --episodes $COMPARE_EPISODES"
    COMPARE_CMD="$COMPARE_CMD --compare"
    
    echo "Command: $COMPARE_CMD"
    echo ""
    
    eval "$COMPARE_CMD"
    
    echo ""
    echo "========================================================================"
    echo "Comparison evaluation complete."
    echo "========================================================================"
    echo ""
    # Only prompt for input if running in interactive terminal
    if [ -t 0 ]; then
        echo "Press Enter to continue with training, or Ctrl+C to abort..."
        read -r
    else
        echo "Non-interactive mode detected, continuing with training..."
    fi
    echo ""
fi

# =============================================================================
# Run training
# =============================================================================

if [ "$RUN_COMPARE" = true ]; then
    echo "========================================================================"
    echo "STEP 2: Starting transfer learning training"
    echo "========================================================================"
else
    echo "Starting training..."
fi
echo ""
echo "Command: $CMD"
echo ""

eval "exec $CMD"
