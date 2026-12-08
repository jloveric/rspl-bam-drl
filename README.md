# RSPL-BAM-DRL

Code repository for the Building and Environment paper:

**Automated generation of residential site plan layouts via deep reinforcement learning and boundary-adaptive masking**

This repository contains the reinforcement-learning environment, PPO training flow,
scene definitions, visualization utilities, and experiment scripts used for the
residential site plan layout study.

## Paper

Zhenghang Ren, Zikang Li, Hongbin Bian, Jian Zhao, "Automated generation of residential site plan layouts via deep reinforcement learning and boundary-adaptive masking", Building and Environment, Volume 303, 2026, 114930.

DOI: https://doi.org/10.1016/j.buildenv.2026.114930

Keywords: residential site plan layout, combinatorial constrained optimization,
deep reinforcement learning, sunlight simulation, zero-shot transfer.

## Scope

The main training path in this repository follows the cloud training code used for
the paper experiments. The repository also includes utility scripts for:

- training-process metric exporters;
- local inference and full-layout export helpers;
- handwritten rule-based baselines for comparison.

These tools report metrics, export layouts, and run comparison baselines without
changing the core algorithmic training flow reported in the paper.

Large generated artifacts such as logs, checkpoints, rendered layouts, and result
folders are intentionally excluded from the source tree.

## Maintenance

This repository is released as a research artifact accompanying the paper. We do
not plan to actively maintain this codebase, add new features, or provide long-term
compatibility support for future dependency versions. Issues and pull requests may
be reviewed on a best-effort basis.

## Repository Layout

```text
configs/        Training and environment configuration files.
envs/           Building layout environments and vectorized wrappers.
rl/             PPO training, policy networks, evaluation, and RL utilities.
scenes/         Site plan scene definitions, including masked-boundary scenes.
scripts/        Training helpers, inference/export scripts, baselines, and analysis.
simulator/      Sunlight simulation components.
tests/          Focused unit and integration tests.
utils/          Scene loading, visualization, logging, and compatibility helpers.
baselines/      Notes and checklists for rule-baseline experiments.
```

## Installation

Use a CUDA-capable Python environment for training and simulator-backed evaluation.

```bash
python -m venv ../venv
source ../venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For development checks, also install `pytest` if it is not already present.

## Formal Training Flow

The paper-scale training runs were executed on a multi-GPU cloud machine. The
following command records the representative Scene 1 large-layout training flow:

```bash
mkdir -p logs
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256

python -m rl.train \
  --batched-simulation \
  --scene scenes/scene1_large/scene.yaml \
  --policy-stack legacy-cnn \
  --rollout-profile throughput \
  --worker-gpus 1,2,3,4,5,6,7 \
  --n-envs 140 \
  --n-steps 32 \
  --batch-size 2240 \
  --lr 0.0003 \
  --ent-coef 0.02 \
  --gae-lambda 0.95 \
  --seed 42 \
  --curriculum-threshold 0.7 \
  --early-curriculum-threshold 0.7 \
  --termination-threshold 0.95 \
  --reliability-window 50 \
  --early-reliability-window 50 \
  --max-observation-dim 200 \
  --final-inference-episodes 10 \
  --total-timesteps-target 1000000 \
  2>&1 | tee "logs/scene1_legacycnn_8gpu_$(date +%Y%m%d_%H%M%S).log"
```

Training outputs are written under `results/`, with checkpoints, TensorBoard logs,
episode history, configuration snapshots, and rendered layouts stored in each run
directory.

## Metric Export

The metric exporters convert already-generated training outputs into CSV and report
files for paper figures, appendix tables, or experiment reports.

```bash
python scripts/export_training_process_csvs.py \
  --run-dir results/scene1_train_<timestamp> \
  --output-dir results/scene1_training_process_export
```

For retraining runs with richer stdout/TensorBoard artifacts:

```bash
python scripts/export_retrain_training_process_data.py \
  --run-root results/retrain_run \
  --run-dir results/retrain_run/train_output \
  --output-dir results/retrain_run/training_process_export
```

Typical exported files include `episode_history.csv`,
`curriculum_progress.csv`, TensorBoard scalar CSVs, stdout metric tables,
metric coverage summaries, and a Markdown report.

## Inference and Layout Export

Inference helpers load trained checkpoints and export ranked candidate layouts,
coordinates, renders, and aggregate summaries.

### Local layout app

On the CUDA host, launch the browser interface with [uv](https://docs.astral.sh/uv/)
and the repository's existing Python environment:

```bash
./run_layout_app.sh
```

The launcher listens on all IPv4 interfaces. Open
[Site Plan Studio](http://10.9.27.37:8876) from a machine that can reach the CUDA
host. Use `--host` to bind to a specific interface. Draw a site boundary and
cutouts, or import a scene YAML to supply exact coordinates and obstacles.
Choose a candidate count and seed, then generate layouts. Results are saved
in `results/layout_app/` and can be reopened in the Results tab.

The app defaults to the newest local `best_model.zip`. Use `--model` to select
another trusted checkpoint, and `--scene` if its original scene is missing from
the sibling run config. Site geometry must fit the checkpoint's canvas in
meters. For example, a smaller site on a 200 × 200 m canvas is represented by a
boundary mask at its original scale.

### Inference CLI

```bash
python scripts/run_local_inference.py \
  --model results/scene1_train_<timestamp>/models/best_model.zip \
  --scene scenes/scene1_large/scene.yaml \
  --output-dir results/scene1_inference
```

Masked-scene generalization and full candidate export are available through:

```bash
python scripts/run_generalized_mask_inference.py --help
python scripts/run_full_inference_export.py --help
```

## Rule-Based Baselines

`scripts/run_rule_baselines.py` implements simple handwritten baselines for
comparison. Supported strategies include:

- `random_valid`;
- `row_sweep`;
- `maxmin_distance`;
- `daylight_greedy`.

Example:

```bash
python scripts/run_rule_baselines.py \
  --scene scenes/scene1_large/scene.yaml \
  --algorithms all \
  --attempt-count 100 \
  --output-dir results/rule_baselines_scene1
```

The baseline script writes ranked layout renders, coordinate JSON files,
`rule_baseline_summary.json`, `rule_baseline_suite_summary.json`, and
`rule_baseline_report.md`. For simulator-backed comparisons, run these baselines
on the same class of experiment machine used for model evaluation.

## Validation

Lightweight source checks:

```bash
python -m py_compile \
  rl/train.py \
  scripts/export_training_process_csvs.py \
  scripts/export_retrain_training_process_data.py \
  scripts/run_rule_baselines.py

python -m pytest \
  tests/test_retrain_training_process_export.py \
  tests/test_episode_monitor_info.py \
  tests/test_training_status.py \
  -q
```

Tests that execute rollouts, simulator replays, or baseline attempts should be run
on an appropriate experiment host rather than on a local documentation/editing
machine.

## Citation

```bibtex
@article{ren2026rsplbamdrl,
  title = {Automated generation of residential site plan layouts via deep reinforcement learning and boundary-adaptive masking},
  author = {Ren, Zhenghang and Li, Zikang and Bian, Hongbin and Zhao, Jian},
  journal = {Building and Environment},
  volume = {303},
  pages = {114930},
  year = {2026},
  issn = {0360-1323},
  doi = {10.1016/j.buildenv.2026.114930}
}
```
