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
#   ./scripts/train_multicore.sh                    # Distributed with the default large scene
#   ./scripts/train_multicore.sh --single-gpu       # Single GPU mode
#   ./scripts/train_multicore.sh --scene scenes/scene0_empty_200/scene.yaml  # Validation 200x200 site
#   ./scripts/train_multicore.sh --scene scenes/scene1_large/scene.yaml      # Large 400x400 site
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
# - Throughput profile: 7 worker GPUs × 20 envs each = 140 parallel simulations
# - Sample-efficient small-site profile: 7 worker GPUs × 6 envs each = 42 parallel simulations
# - Each simulation runs at GPU speed (~1 sec/step vs 58 sec on CPU)
# ============================================================================

ROLLOUT_PROFILE="throughput"
AUTO_SMALL_SITE_MAX_DIM=200
LOCAL_DEFAULT_N_ENVS=18
LOCAL_DEFAULT_N_STEPS=32
LOCAL_DEFAULT_BATCH_SIZE=256
SAMPLE_EFFICIENT_N_ENVS=42
SAMPLE_EFFICIENT_N_STEPS=48
SAMPLE_EFFICIENT_BATCH_SIZE=1008
SAMPLE_EFFICIENT_CURRICULUM_THRESHOLD=0.7
SAMPLE_EFFICIENT_EARLY_CURRICULUM_THRESHOLD=0.7
SAMPLE_EFFICIENT_RELIABILITY_WINDOW=50
SAMPLE_EFFICIENT_EARLY_RELIABILITY_WINDOW=50
THROUGHPUT_N_ENVS=140
THROUGHPUT_N_STEPS=32
THROUGHPUT_BATCH_SIZE=2240

N_ENVS=$THROUGHPUT_N_ENVS    # Total environments (20 per GPU × 7 GPUs)
N_STEPS=$THROUGHPUT_N_STEPS  # Steps per rollout
N_STEPS_MIN=0               # Disabled rollout floor (pre-timing-optimization behavior)
BATCH_SIZE=$THROUGHPUT_BATCH_SIZE
LR=0.0003                   # Learning rate
ENT_COEF=0.02               # Entropy coefficient (higher for exploration)
GAE_LAMBDA=0.95             # GAE lambda
N_EPOCHS=4                  # PPO epochs per update
SEED=42
WORKER_GPUS="1,2,3,4,5,6,7" # GPUs for workers (GPU 0 = learner)
SINGLE_GPU=false            # Distributed mode
EFFECTIVE_ROLLOUT_PROFILE="$ROLLOUT_PROFILE"
ROLLOUT_PROFILE_REASON="explicit throughput defaults"
N_ENVS_EXPLICIT=false
N_STEPS_EXPLICIT=false
BATCH_SIZE_EXPLICIT=false
CURRICULUM_THRESHOLD_EXPLICIT=false
EARLY_CURRICULUM_THRESHOLD_EXPLICIT=false
RELIABILITY_WINDOW_EXPLICIT=false
EARLY_RELIABILITY_WINDOW_EXPLICIT=false

SHADOW_PROJECTION=true

# Curriculum learning parameters (restored historical train_multicore controller)
CURRICULUM_THRESHOLD=0.7    # Success rate to advance curriculum
EARLY_CURRICULUM_THRESHOLD=0.7
# NOTE: TERMINATION_THRESHOLD controls when training ends. 0.95 = 95% of last
# RELIABILITY_WINDOW episodes must achieve the current best building count or
# higher. This
# is still a strict frontier-consolidation criterion.
TERMINATION_THRESHOLD=0.95
RELIABILITY_WINDOW=50
EARLY_RELIABILITY_WINDOW=50
EARLY_CURRICULUM_STEP=1
FAST_START_TARGET_MAX=0
NEAR_FRONTIER_GAP=0
FRONTIER_ACTIVATION_BUILDINGS=0
EARLY_TARGET_LEAD=0
CURRICULUM_BAND=0
HELPER_ACTIVATION_TARGET=1

# Curriculum stagnation parameters (handles physical limits)
# When curriculum target is at physical limit, success rate drops to ~0%
# These parameters detect when to roll back curriculum (NOT terminate)
# Training only ends when reliability is achieved OR manual stop (Ctrl+C)
STAGNATION_THRESHOLD=1000   # Episodes with <5% success before curriculum rollback
STAGNATION_GRACE=200        # Grace period after curriculum advance
FRONTIER_EXTRA_EPISODES=0
FRONTIER_ENTROPY_MULTIPLIER=1.0
ENTROPY_BOOST_THRESHOLD=500
CURRICULUM_EXCESS_BONUS=10.0
CURRICULUM_MEET_BONUS=2.0
CURRICULUM_PENALTY_SCALE=1.0
EARLY_CURRICULUM_EXCESS_BONUS=10.0 # Stronger early bonus per building above target
EARLY_CURRICULUM_MEET_BONUS=2.0  # Stronger early bonus for hitting target
EARLY_CURRICULUM_PENALTY_SCALE=1.0 # Stronger early penalty below target
NEAR_TARGET_BONUS_SCALE=0.0
EARLY_NEAR_TARGET_BONUS_SCALE=0.0
GUIDED_EXPLORATION_PROB=0.15 # Chance to start from partial reference layout
EARLY_GUIDED_EXPLORATION_PROB=0.35
GUIDED_FRONTIER_MULTIPLIER=2.0
REFERENCE_SIMILARITY_BONUS=0.5 # Max similarity bonus for matching reference positions
EARLY_REFERENCE_SIMILARITY_BONUS=0.75
MIN_REFERENCE_BUILDINGS_FOR_GUIDED=2
EARLY_GUIDED_PREFIX_RESERVE=1
EARLY_GUIDED_EPISODE_BUDGET=4
EARLY_SIMILARITY_PLACEMENT_BUDGET=12
EARLY_GUIDANCE_DECAY_FLOOR=0.25
MAX_OBSERVATION_DIM=200
POLICY_STACK="legacy-cnn"
FEATURE_EXTRACTOR="auto"
FEATURE_DIM=0
POLICY_HIDDEN_DIM=0
EFFICIENCY_BONUS_SCALE=1.0
PROGRESSIVE_BONUS_SCALE=1.0
TERMINAL_REWARD_SCALE=1.0

MAX_BUILDINGS=""

# Scene configuration
# Scene file path (e.g., "scenes/scene0_empty_200/scene.yaml")
# Defaults to the large 400x400 site scene
SCENE="scenes/scene1_large/scene.yaml"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --n-envs)
            N_ENVS="$2"
            N_ENVS_EXPLICIT=true
            shift 2
            ;;
        --n-steps)
            N_STEPS="$2"
            N_STEPS_EXPLICIT=true
            shift 2
            ;;
        --n-steps-min)
            N_STEPS_MIN="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            BATCH_SIZE_EXPLICIT=true
            shift 2
            ;;
        --rollout-profile)
            ROLLOUT_PROFILE="$2"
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
        --gae-lambda)
            GAE_LAMBDA="$2"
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
            CURRICULUM_THRESHOLD_EXPLICIT=true
            shift 2
            ;;
        --early-curriculum-threshold)
            EARLY_CURRICULUM_THRESHOLD="$2"
            EARLY_CURRICULUM_THRESHOLD_EXPLICIT=true
            shift 2
            ;;
        --termination-threshold)
            TERMINATION_THRESHOLD="$2"
            shift 2
            ;;
        --reliability-window)
            RELIABILITY_WINDOW="$2"
            RELIABILITY_WINDOW_EXPLICIT=true
            shift 2
            ;;
        --early-reliability-window)
            EARLY_RELIABILITY_WINDOW="$2"
            EARLY_RELIABILITY_WINDOW_EXPLICIT=true
            shift 2
            ;;
        --early-curriculum-step)
            EARLY_CURRICULUM_STEP="$2"
            shift 2
            ;;
        --fast-start-target-max)
            FAST_START_TARGET_MAX="$2"
            shift 2
            ;;
        --near-frontier-gap)
            NEAR_FRONTIER_GAP="$2"
            shift 2
            ;;
        --frontier-activation-buildings)
            FRONTIER_ACTIVATION_BUILDINGS="$2"
            shift 2
            ;;
        --early-target-lead)
            EARLY_TARGET_LEAD="$2"
            shift 2
            ;;
        --curriculum-band)
            CURRICULUM_BAND="$2"
            shift 2
            ;;
        --helper-activation-target)
            HELPER_ACTIVATION_TARGET="$2"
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
        --frontier-extra-episodes)
            FRONTIER_EXTRA_EPISODES="$2"
            shift 2
            ;;
        --frontier-entropy-multiplier)
            FRONTIER_ENTROPY_MULTIPLIER="$2"
            shift 2
            ;;
        --entropy-boost-threshold)
            ENTROPY_BOOST_THRESHOLD="$2"
            shift 2
            ;;
        --curriculum-excess-bonus)
            CURRICULUM_EXCESS_BONUS="$2"
            shift 2
            ;;
        --curriculum-meet-bonus)
            CURRICULUM_MEET_BONUS="$2"
            shift 2
            ;;
        --curriculum-penalty-scale)
            CURRICULUM_PENALTY_SCALE="$2"
            shift 2
            ;;
        --early-curriculum-excess-bonus)
            EARLY_CURRICULUM_EXCESS_BONUS="$2"
            shift 2
            ;;
        --early-curriculum-meet-bonus)
            EARLY_CURRICULUM_MEET_BONUS="$2"
            shift 2
            ;;
        --early-curriculum-penalty-scale)
            EARLY_CURRICULUM_PENALTY_SCALE="$2"
            shift 2
            ;;
        --near-target-bonus-scale)
            NEAR_TARGET_BONUS_SCALE="$2"
            shift 2
            ;;
        --early-near-target-bonus-scale)
            EARLY_NEAR_TARGET_BONUS_SCALE="$2"
            shift 2
            ;;
        --guided-exploration-prob)
            GUIDED_EXPLORATION_PROB="$2"
            shift 2
            ;;
        --early-guided-exploration-prob)
            EARLY_GUIDED_EXPLORATION_PROB="$2"
            shift 2
            ;;
        --guided-frontier-multiplier)
            GUIDED_FRONTIER_MULTIPLIER="$2"
            shift 2
            ;;
        --min-reference-buildings-for-guided)
            MIN_REFERENCE_BUILDINGS_FOR_GUIDED="$2"
            shift 2
            ;;
        --early-guided-prefix-reserve)
            EARLY_GUIDED_PREFIX_RESERVE="$2"
            shift 2
            ;;
        --early-guided-episode-budget)
            EARLY_GUIDED_EPISODE_BUDGET="$2"
            shift 2
            ;;
        --early-similarity-placement-budget)
            EARLY_SIMILARITY_PLACEMENT_BUDGET="$2"
            shift 2
            ;;
        --early-guidance-decay-floor)
            EARLY_GUIDANCE_DECAY_FLOOR="$2"
            shift 2
            ;;
        --reference-similarity-bonus)
            REFERENCE_SIMILARITY_BONUS="$2"
            shift 2
            ;;
        --early-reference-similarity-bonus)
            EARLY_REFERENCE_SIMILARITY_BONUS="$2"
            shift 2
            ;;
        --efficiency-bonus-scale)
            EFFICIENCY_BONUS_SCALE="$2"
            shift 2
            ;;
        --progressive-bonus-scale)
            PROGRESSIVE_BONUS_SCALE="$2"
            shift 2
            ;;
        --terminal-reward-scale)
            TERMINAL_REWARD_SCALE="$2"
            shift 2
            ;;
        --max-buildings)
            MAX_BUILDINGS="$2"
            shift 2
            ;;
        --scene)
            SCENE="$2"
            shift 2
            ;;
        --max-observation-dim)
            MAX_OBSERVATION_DIM="$2"
            shift 2
            ;;
        --policy-stack)
            POLICY_STACK="$2"
            shift 2
            ;;
        --feature-extractor)
            FEATURE_EXTRACTOR="$2"
            shift 2
            ;;
        --feature-dim)
            FEATURE_DIM="$2"
            shift 2
            ;;
        --policy-hidden-dim)
            POLICY_HIDDEN_DIM="$2"
            shift 2
            ;;
        --no-shadow-projection)
            SHADOW_PROJECTION=false
            shift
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
            echo "  --rollout-profile NAME  Rollout preset: auto, local-default, sample-efficient, throughput"
            echo "                         auto picks 42x48 for 200x200 scenes, 18x32 for large single-GPU runs,"
            echo "                         and 140x32 for large distributed runs"
            echo "  --n-envs N         Parallel environments (default depends on rollout profile)"
            echo "  --n-steps N        Steps per worker per rollout (default depends on rollout profile)"
            echo "  --n-steps-min N    Minimum rollout floor (default: 0)"
            echo "  --batch-size N     Batch size (default: half of rollout buffer)"
            echo "  --lr N             Learning rate (default: 0.0003)"
            echo "  --ent-coef N       Base entropy coefficient (default: 0.02)"
            echo "  --gae-lambda N     GAE lambda (default: 0.95)"
            echo "                     Note: entropy auto-boosts up to 3x when stuck"
            echo "  --n-epochs N       PPO epochs per update (default: 4)"
            echo "  --seed N           Random seed (default: 42)"
            echo "  --worker-gpus IDs  Worker GPU IDs, comma-separated (default: 1,2,3,4,5,6,7)"
            echo "  --single-gpu       Use single GPU mode (GPU 0 only)"
            echo "  --curriculum-threshold N  Success rate to advance (auto/default: 0.7)"
            echo "  --early-curriculum-threshold N  Auto matches the resolved controller profile"
            echo "  --termination-threshold N Success rate to stop (default: 0.95)"
            echo "  --reliability-window N    Episodes window (auto/default: 50)"
            echo "  --early-reliability-window N  Auto matches the resolved controller profile"
            echo "  --early-curriculum-step N  Targets climbed per early graduation (default: 1)"
            echo "  --fast-start-target-max N  Legacy compatibility option (default: 0)"
            echo "  --near-frontier-gap N  Gap to best that switches to conservative mode (default: 0)"
            echo "  --frontier-activation-buildings N  Minimum best before frontier mastery activates (default: 0)"
            echo "  --early-target-lead N  Temporary early lead above best before frontier mode (default: 0)"
            echo "  --curriculum-band N       Closing-band width for shaping/diagnostics (default: 0)"
            echo "  --helper-activation-target N  Legacy compatibility option (default: 1)"
            echo "  --stagnation-threshold N  Episodes with <5% before curriculum rollback (default: 1000)"
            echo "  --stagnation-grace N      Grace period after curriculum advance (default: 200)"
            echo "  --frontier-extra-episodes N  Legacy compatibility option for the disabled frontier tail (default: 0)"
            echo "  --frontier-entropy-multiplier N  Legacy compatibility option for the disabled frontier tail (default: 1.0)"
            echo "  --entropy-boost-threshold N  Episodes without improvement before frontier entropy boost (default: 500)"
            echo "  --curriculum-excess-bonus N  Bonus per building above target (default: 10.0)"
            echo "  --curriculum-meet-bonus N    Bonus for exactly meeting target (default: 2.0)"
            echo "  --curriculum-penalty-scale N Penalty per building below target (default: 1.0)"
            echo "  --early-curriculum-excess-bonus N  Early bonus per building above target (default: 10.0)"
            echo "  --early-curriculum-meet-bonus N  Early bonus for exactly meeting target (default: 2.0)"
            echo "  --early-curriculum-penalty-scale N  Early penalty per building below target (default: 1.0)"
            echo "  --near-target-bonus-scale N Dense closing-band bonus scale (default: 0.0)"
            echo "  --early-near-target-bonus-scale N  Early dense closing-band bonus scale (default: 0.0)"
            echo "  --guided-exploration-prob N  Guided-start probability when reference exists (default: 0.15)"
            echo "  --early-guided-exploration-prob N  Guided-start probability during early catch-up (default: 0.35)"
            echo "  --guided-frontier-multiplier N  Guided-start multiplier at the frontier (default: 2.0)"
            echo "  --min-reference-buildings-for-guided N  Minimum reference size before guided exploration can activate (default: 2)"
            echo "  --early-guided-prefix-reserve N  Buildings the policy must still place itself during early guided starts (default: 1)"
            echo "  --early-guided-episode-budget N  Successful early guided resets before the annealed hint decays to its floor (default: 4)"
            echo "  --early-similarity-placement-budget N  Early similarity-assisted placements before the annealed hint decays to its floor (default: 12)"
            echo "  --early-guidance-decay-floor N  Fraction of the early hint retained after the annealing budget is exhausted (default: 0.25)"
            echo "  --reference-similarity-bonus N  Max similarity bonus for matching reference (default: 0.5)"
            echo "  --early-reference-similarity-bonus N  Early max similarity bonus for matching reference (default: 0.75)"
            echo "  --efficiency-bonus-scale N  Base efficiency bonus scale (default: 1.0)"
            echo "  --progressive-bonus-scale N  Base progressive bonus scale (default: 1.0)"
            echo "  --terminal-reward-scale N  Base terminal count reward scale (default: 1.0)"
            echo "  --max-buildings N  Optional building-count cap for training/evaluation"
            echo "  --scene PATH       Scene YAML file (e.g., scenes/scene0_empty_200/scene.yaml)"
            echo "                     Default: scenes/scene1_large/scene.yaml"
            echo "  --max-observation-dim N  Cap the policy observation grid's longest edge"
            echo "                     Larger scenes are downsampled for the CNN (default: 200)"
            echo "  --feature-extractor NAME  Policy feature extractor: auto, CustomCNN, LightweightCNN, DeepCNN"
            echo "                     Auto slims fresh large-scene runs"
            echo "  --feature-dim N    Feature extractor output width (0 = auto)"
            echo "  --policy-hidden-dim N  Hidden size for policy/value MLP heads (0 = auto/legacy)"
            echo "  --no-shadow-projection  Disable shadow projection (use ray-tracing)"
            echo "                          Shadow projection is enabled by default (~48x faster)"
            echo ""
            echo "Available scenes:"
            echo "  scenes/scene0_empty_200/scene.yaml       - Empty 200x200m validation site"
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

# Activate virtual environment (in parent directory)
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
    echo "Activated virtual environment from parent directory"
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "Activated virtual environment"
fi

PYTHON_BIN="$(command -v python)"
if [ -z "$PYTHON_BIN" ]; then
    echo "Could not locate python in PATH" >&2
    exit 1
fi

resolve_scene_max_dim() {
    if [ -z "$SCENE" ]; then
        echo "Auto rollout profile requires a non-empty --scene path" >&2
        return 1
    fi

    "$PYTHON_BIN" - "$SCENE" <<'PY'
from utils.scene_loader import load_scene
import sys

scene = load_scene(sys.argv[1])
print(max(int(scene.site_width), int(scene.site_height)))
PY
}

visible_cuda_device_count() {
    "$PYTHON_BIN" - <<'PY'
import torch

print(int(torch.cuda.device_count()))
PY
}

apply_rollout_profile() {
    local selected_profile="$ROLLOUT_PROFILE"
    local scene_max_dim="unknown"
    local visible_cuda_devices="0"

    if [ "$selected_profile" = "auto" ]; then
        if scene_max_dim=$(resolve_scene_max_dim); then
            if [ "$scene_max_dim" -le "$AUTO_SMALL_SITE_MAX_DIM" ]; then
                selected_profile="sample-efficient"
                ROLLOUT_PROFILE_REASON="auto-selected small-site profile for ${scene_max_dim}m site"
            elif [ "$SINGLE_GPU" = true ] || [ -z "$WORKER_GPUS" ]; then
                selected_profile="local-default"
                ROLLOUT_PROFILE_REASON="auto-selected local-default profile for ${scene_max_dim}m site"
            else
                visible_cuda_devices=$(visible_cuda_device_count)
                if [ "$visible_cuda_devices" -gt 1 ]; then
                    selected_profile="throughput"
                    ROLLOUT_PROFILE_REASON="auto-selected large-site profile for ${scene_max_dim}m site"
                else
                    selected_profile="local-default"
                    ROLLOUT_PROFILE_REASON="auto-selected local-default profile because only ${visible_cuda_devices} CUDA device is visible"
                fi
            fi
        else
            echo "Failed to auto-select rollout profile. Use a valid --scene path or set --rollout-profile explicitly." >&2
            exit 1
        fi
    else
        ROLLOUT_PROFILE_REASON="requested profile ${selected_profile}"
    fi

    case "$selected_profile" in
        local-default)
            if [ "$N_ENVS_EXPLICIT" = false ]; then
                N_ENVS=$LOCAL_DEFAULT_N_ENVS
            fi
            if [ "$N_STEPS_EXPLICIT" = false ]; then
                N_STEPS=$LOCAL_DEFAULT_N_STEPS
            fi
            if [ "$BATCH_SIZE_EXPLICIT" = false ]; then
                if [ "$N_ENVS_EXPLICIT" = true ] || [ "$N_STEPS_EXPLICIT" = true ]; then
                    BATCH_SIZE=$((N_ENVS * N_STEPS / 2))
                else
                    BATCH_SIZE=$LOCAL_DEFAULT_BATCH_SIZE
                fi
            fi
            if [ "$CURRICULUM_THRESHOLD_EXPLICIT" = false ]; then
                CURRICULUM_THRESHOLD=0.7
            fi
            if [ "$EARLY_CURRICULUM_THRESHOLD_EXPLICIT" = false ]; then
                EARLY_CURRICULUM_THRESHOLD=0.7
            fi
            if [ "$RELIABILITY_WINDOW_EXPLICIT" = false ]; then
                RELIABILITY_WINDOW=50
            fi
            if [ "$EARLY_RELIABILITY_WINDOW_EXPLICIT" = false ]; then
                EARLY_RELIABILITY_WINDOW=50
            fi
            ;;
        sample-efficient)
            if [ "$N_ENVS_EXPLICIT" = false ]; then
                N_ENVS=$SAMPLE_EFFICIENT_N_ENVS
            fi
            if [ "$N_STEPS_EXPLICIT" = false ]; then
                N_STEPS=$SAMPLE_EFFICIENT_N_STEPS
            fi
            if [ "$BATCH_SIZE_EXPLICIT" = false ]; then
                if [ "$N_ENVS_EXPLICIT" = true ] || [ "$N_STEPS_EXPLICIT" = true ]; then
                    BATCH_SIZE=$((N_ENVS * N_STEPS / 2))
                else
                    BATCH_SIZE=$SAMPLE_EFFICIENT_BATCH_SIZE
                fi
            fi
            if [ "$CURRICULUM_THRESHOLD_EXPLICIT" = false ]; then
                CURRICULUM_THRESHOLD=$SAMPLE_EFFICIENT_CURRICULUM_THRESHOLD
            fi
            if [ "$EARLY_CURRICULUM_THRESHOLD_EXPLICIT" = false ]; then
                EARLY_CURRICULUM_THRESHOLD=$SAMPLE_EFFICIENT_EARLY_CURRICULUM_THRESHOLD
            fi
            if [ "$RELIABILITY_WINDOW_EXPLICIT" = false ]; then
                RELIABILITY_WINDOW=$SAMPLE_EFFICIENT_RELIABILITY_WINDOW
            fi
            if [ "$EARLY_RELIABILITY_WINDOW_EXPLICIT" = false ]; then
                EARLY_RELIABILITY_WINDOW=$SAMPLE_EFFICIENT_EARLY_RELIABILITY_WINDOW
            fi
            ;;
        throughput)
            if [ "$N_ENVS_EXPLICIT" = false ]; then
                N_ENVS=$THROUGHPUT_N_ENVS
            fi
            if [ "$N_STEPS_EXPLICIT" = false ]; then
                N_STEPS=$THROUGHPUT_N_STEPS
            fi
            if [ "$BATCH_SIZE_EXPLICIT" = false ]; then
                if [ "$N_ENVS_EXPLICIT" = true ] || [ "$N_STEPS_EXPLICIT" = true ]; then
                    BATCH_SIZE=$((N_ENVS * N_STEPS / 2))
                else
                    BATCH_SIZE=$THROUGHPUT_BATCH_SIZE
                fi
            fi
            if [ "$CURRICULUM_THRESHOLD_EXPLICIT" = false ]; then
                CURRICULUM_THRESHOLD=0.7
            fi
            if [ "$EARLY_CURRICULUM_THRESHOLD_EXPLICIT" = false ]; then
                EARLY_CURRICULUM_THRESHOLD=0.7
            fi
            if [ "$RELIABILITY_WINDOW_EXPLICIT" = false ]; then
                RELIABILITY_WINDOW=50
            fi
            if [ "$EARLY_RELIABILITY_WINDOW_EXPLICIT" = false ]; then
                EARLY_RELIABILITY_WINDOW=50
            fi
            ;;
        *)
            echo "Unknown rollout profile: $selected_profile"
            exit 1
            ;;
    esac

    EFFECTIVE_ROLLOUT_PROFILE="$selected_profile"
}

apply_rollout_profile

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

WORKER_GPU_COUNT=0
if [ -n "$WORKER_GPUS" ]; then
    IFS=',' read -r -a WORKER_GPU_ARRAY <<< "$WORKER_GPUS"
    WORKER_GPU_COUNT=${#WORKER_GPU_ARRAY[@]}
fi

# Thread settings
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# Calculate buffer size
BUFFER_SIZE=$((N_ENVS * N_STEPS))
EPISODES_PER_UPDATE=$((BUFFER_SIZE / 10))  # ~10 steps per episode
if [ "$BATCH_SIZE" -gt "$BUFFER_SIZE" ]; then
    echo "Clamping batch size from $BATCH_SIZE to rollout buffer size $BUFFER_SIZE"
    BATCH_SIZE=$BUFFER_SIZE
fi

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
    echo "Architecture: 1 GPU (learner) + $WORKER_GPU_COUNT GPUs (parallel simulation)"
fi
echo ""
echo "Configuration:"
echo "  - Rollout profile: $EFFECTIVE_ROLLOUT_PROFILE ($ROLLOUT_PROFILE_REASON)"
echo "  - Parallel envs: $N_ENVS"
echo "  - Steps per worker: $N_STEPS"
echo "  - Buffer size: $BUFFER_SIZE samples"
echo "  - Batch size: $BATCH_SIZE ($(( BATCH_SIZE * 100 / BUFFER_SIZE ))% of buffer)"
echo "  - Episodes per update: ~$EPISODES_PER_UPDATE"
echo "  - Learning rate: $LR"
echo "  - Entropy coef: $ENT_COEF (adaptive: up to 3x when stuck)"
echo "  - GAE lambda: $GAE_LAMBDA"
echo "  - Minimum rollout floor: $N_STEPS_MIN"
echo "  - PPO epochs: $N_EPOCHS"
echo "  - Seed: $SEED"
if [ -n "$SCENE" ]; then
    echo "  - Scene: $SCENE"
else
    echo "  - Scene: (empty - no obstacles)"
fi
echo "  - Shadow projection: $SHADOW_PROJECTION"
echo ""
echo "Curriculum Learning:"
echo "  - Advancement threshold: $CURRICULUM_THRESHOLD ($(awk "BEGIN {printf \"%.0f\", $CURRICULUM_THRESHOLD * 100}")% success)"
echo "  - Legacy early threshold: $EARLY_CURRICULUM_THRESHOLD ($(awk "BEGIN {printf \"%.0f\", $EARLY_CURRICULUM_THRESHOLD * 100}")% success)"
echo "  - Termination threshold: $TERMINATION_THRESHOLD ($(awk "BEGIN {printf \"%.0f\", $TERMINATION_THRESHOLD * 100}")% at best)"
echo "  - Reliability window: $RELIABILITY_WINDOW episodes"
echo "  - Legacy early reliability window: $EARLY_RELIABILITY_WINDOW episodes"
echo "  - Early curriculum step: $EARLY_CURRICULUM_STEP"
echo "  - Fast-start target max: $FAST_START_TARGET_MAX (disabled when 0)"
echo "  - Near-frontier gap: $NEAR_FRONTIER_GAP"
echo "  - Frontier activation buildings: $FRONTIER_ACTIVATION_BUILDINGS"
echo "  - Early target lead: $EARLY_TARGET_LEAD"
echo "  - Curriculum band (shaping/diagnostics): $CURRICULUM_BAND"
echo "  - Helper activation target: $HELPER_ACTIVATION_TARGET (legacy compatibility)"
echo "  - Stagnation threshold: $STAGNATION_THRESHOLD episodes (triggers curriculum rollback, NOT termination)"
echo "  - Stagnation grace period: $STAGNATION_GRACE episodes"
echo "  - Frontier extra episodes: $FRONTIER_EXTRA_EPISODES"
echo "  - Frontier entropy multiplier: $FRONTIER_ENTROPY_MULTIPLIER"
echo "  - Entropy boost threshold: $ENTROPY_BOOST_THRESHOLD"
echo "  - Curriculum excess bonus: $CURRICULUM_EXCESS_BONUS"
echo "  - Curriculum meet bonus: $CURRICULUM_MEET_BONUS"
echo "  - Curriculum penalty scale: $CURRICULUM_PENALTY_SCALE"
echo "  - Early curriculum excess bonus: $EARLY_CURRICULUM_EXCESS_BONUS"
echo "  - Early curriculum meet bonus: $EARLY_CURRICULUM_MEET_BONUS"
echo "  - Early curriculum penalty scale: $EARLY_CURRICULUM_PENALTY_SCALE"
echo "  - Near-target bonus scale: $NEAR_TARGET_BONUS_SCALE"
echo "  - Early near-target bonus scale: $EARLY_NEAR_TARGET_BONUS_SCALE"
echo "  - Guided exploration prob: $GUIDED_EXPLORATION_PROB"
echo "  - Early guided exploration prob: $EARLY_GUIDED_EXPLORATION_PROB"
echo "  - Guided frontier multiplier: $GUIDED_FRONTIER_MULTIPLIER"
echo "  - Minimum reference buildings for guided exploration: $MIN_REFERENCE_BUILDINGS_FOR_GUIDED"
echo "  - Early guided prefix reserve: $EARLY_GUIDED_PREFIX_RESERVE"
echo "  - Early guided episode budget: $EARLY_GUIDED_EPISODE_BUDGET"
echo "  - Early similarity placement budget: $EARLY_SIMILARITY_PLACEMENT_BUDGET"
echo "  - Early guidance decay floor: $EARLY_GUIDANCE_DECAY_FLOOR"
echo "  - Max observation dimension: $MAX_OBSERVATION_DIM"
echo "  - Policy stack: $POLICY_STACK"
echo "  - Feature extractor: $FEATURE_EXTRACTOR"
echo "  - Feature dimension: $FEATURE_DIM"
echo "  - Policy hidden dimension: $POLICY_HIDDEN_DIM"
echo "  - Reference similarity bonus: $REFERENCE_SIMILARITY_BONUS"
echo "  - Early reference similarity bonus: $EARLY_REFERENCE_SIMILARITY_BONUS"
echo "  - Base efficiency bonus scale: $EFFICIENCY_BONUS_SCALE"
echo "  - Base progressive bonus scale: $PROGRESSIVE_BONUS_SCALE"
echo "  - Base terminal reward scale: $TERMINAL_REWARD_SCALE"
echo "  - Training runs until: reliability achieved OR manual stop (Ctrl+C)"
echo ""
echo "Anti-Plateau Features:"
echo "  - Checkpoints saved on: curriculum advancement, new best"
echo "  - Layout rendered on: new best discovery"
echo "  - Adaptive entropy: boosts exploration after $ENTROPY_BOOST_THRESHOLD eps without improvement"
echo "  - Exploration bonus: rewards underutilized site quadrants"
echo "  - Hindsight bonus: rewards remaining potential at termination"
echo "  - Frontier tail: disabled in the restored legacy controller"
echo ""
echo "Start: $(date)"
echo "======================================================================"
echo ""

# Build command
CMD="$PYTHON_BIN -m rl.train \
    --batched-simulation \
    --rollout-profile $EFFECTIVE_ROLLOUT_PROFILE \
    --n-envs $N_ENVS \
    --n-steps $N_STEPS \
    --n-steps-min $N_STEPS_MIN \
    --n-epochs $N_EPOCHS \
    --lr $LR \
    --ent-coef $ENT_COEF \
    --gae-lambda $GAE_LAMBDA \
    --batch-size $BATCH_SIZE \
    --seed $SEED \
    --curriculum-threshold $CURRICULUM_THRESHOLD \
    --early-curriculum-threshold $EARLY_CURRICULUM_THRESHOLD \
    --termination-threshold $TERMINATION_THRESHOLD \
    --reliability-window $RELIABILITY_WINDOW \
    --early-reliability-window $EARLY_RELIABILITY_WINDOW \
    --early-curriculum-step $EARLY_CURRICULUM_STEP \
    --fast-start-target-max $FAST_START_TARGET_MAX \
    --near-frontier-gap $NEAR_FRONTIER_GAP \
    --frontier-activation-buildings $FRONTIER_ACTIVATION_BUILDINGS \
    --early-target-lead $EARLY_TARGET_LEAD \
    --curriculum-band $CURRICULUM_BAND \
    --helper-activation-target $HELPER_ACTIVATION_TARGET \
    --frontier-extra-episodes $FRONTIER_EXTRA_EPISODES \
    --frontier-entropy-multiplier $FRONTIER_ENTROPY_MULTIPLIER \
    --entropy-boost-threshold $ENTROPY_BOOST_THRESHOLD \
    --curriculum-excess-bonus $CURRICULUM_EXCESS_BONUS \
    --curriculum-meet-bonus $CURRICULUM_MEET_BONUS \
    --curriculum-penalty-scale $CURRICULUM_PENALTY_SCALE \
    --early-curriculum-excess-bonus $EARLY_CURRICULUM_EXCESS_BONUS \
    --early-curriculum-meet-bonus $EARLY_CURRICULUM_MEET_BONUS \
    --early-curriculum-penalty-scale $EARLY_CURRICULUM_PENALTY_SCALE \
    --near-target-bonus-scale $NEAR_TARGET_BONUS_SCALE \
    --early-near-target-bonus-scale $EARLY_NEAR_TARGET_BONUS_SCALE \
    --guided-exploration-prob $GUIDED_EXPLORATION_PROB \
    --early-guided-exploration-prob $EARLY_GUIDED_EXPLORATION_PROB \
    --guided-frontier-multiplier $GUIDED_FRONTIER_MULTIPLIER \
    --min-reference-buildings-for-guided $MIN_REFERENCE_BUILDINGS_FOR_GUIDED \
    --early-guided-prefix-reserve $EARLY_GUIDED_PREFIX_RESERVE \
    --early-guided-episode-budget $EARLY_GUIDED_EPISODE_BUDGET \
    --early-similarity-placement-budget $EARLY_SIMILARITY_PLACEMENT_BUDGET \
    --early-guidance-decay-floor $EARLY_GUIDANCE_DECAY_FLOOR \
    --policy-stack $POLICY_STACK \
    --max-observation-dim $MAX_OBSERVATION_DIM \
    --feature-extractor $FEATURE_EXTRACTOR \
    --feature-dim $FEATURE_DIM \
    --policy-hidden-dim $POLICY_HIDDEN_DIM \
    --reference-similarity-bonus $REFERENCE_SIMILARITY_BONUS \
    --early-reference-similarity-bonus $EARLY_REFERENCE_SIMILARITY_BONUS \
    --efficiency-bonus-scale $EFFICIENCY_BONUS_SCALE \
    --progressive-bonus-scale $PROGRESSIVE_BONUS_SCALE \
    --terminal-reward-scale $TERMINAL_REWARD_SCALE \
    --stagnation-threshold $STAGNATION_THRESHOLD \
    --stagnation-grace $STAGNATION_GRACE"

# Add worker GPUs for distributed mode
if [ "$SINGLE_GPU" = false ] && [ -n "$WORKER_GPUS" ]; then
    CMD="$CMD --worker-gpus $WORKER_GPUS"
fi

if [ -n "$MAX_BUILDINGS" ]; then
    CMD="$CMD --max-buildings $MAX_BUILDINGS"
fi

if [ -n "$SCENE" ]; then
    CMD="$CMD --scene $SCENE"
fi

if [ "$SHADOW_PROJECTION" = false ]; then
    CMD="$CMD --no-shadow-projection"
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
