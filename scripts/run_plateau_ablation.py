#!/usr/bin/env python3
"""
Run long-form plateau ablations and aggregate their training artifacts.

This driver is intended for reproducible multi-GPU comparison runs where each
variant receives the same timestep budget. It writes:

- a driver log with launch/completion events
- one raw console log per training run
- a manifest.json with commands, environment metadata, and parsed summaries
- a summary.csv for quick spreadsheet-style comparison

Author: Building Sunlight Team
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from utils.scene_loader import load_scene


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_WORKER_GPUS = "1,2,3,4,5,6,7"
DEFAULT_VARIANTS = ("baseline", "wiring", "rescue")
SUPPORTED_VARIANTS = ("baseline", "wiring", "rescue", "replay")
DEFAULT_TOTAL_TIMESTEPS_TARGET = 2_000_000
DEFAULT_ROLLOUT_PROFILE = "throughput"
DEFAULT_POLICY_STACK = "legacy-cnn"
MAX_TIMEOUT_GRACE_SECONDS = 300.0
SMALL_SITE_MAX_DIM = 200
SUMMARY_FIELDNAMES = (
    "variant",
    "seed",
    "scene",
    "exit_code",
    "timed_out",
    "status",
    "completion_reason",
    "objective_achieved",
    "best_buildings",
    "curriculum_target",
    "total_episodes",
    "history_truncated",
    "history_entries_retained",
    "total_timesteps",
    "total_timesteps_target",
    "training_time_minutes",
    "timesteps_per_second",
    "last_curriculum_success_pct",
    "last_best_success_pct",
    "last_near_target_curriculum_pct",
    "last_near_target_best_pct",
    "plateau_rescue_active",
    "rescue_start_count",
    "curriculum_advance_count_log",
    "first_best_episode",
    "last_best_episode",
    "episodes_since_last_best",
    "first_episode_meeting_final_target",
    "last_episode_meeting_final_target",
    "episodes_since_last_target_hit",
    "last_curriculum_advance_episode",
    "episodes_since_last_curriculum_advance",
    "max_logged_curriculum_success_pct",
    "max_logged_best_success_pct",
    "max_logged_near_target_pct",
    "result_dir",
    "log_path",
)

RUN_OUTPUT_RE = re.compile(r"^Output:\s+(?P<path>.+)$")
NEW_RECORD_RE = re.compile(
    r"NEW RECORD! Episode (?P<episode>\d+): (?P<buildings>\d+) buildings"
)
CURRICULUM_ADVANCED_RE = re.compile(
    r"CURRICULUM ADVANCED! Episode (?P<episode>\d+): Target (?P<old>\d+) → (?P<new>\d+)"
)
PERIODIC_STATUS_RE = re.compile(
    r"Episode (?P<episode>\d+): (?P<buildings>\d+) buildings "
    r"\(target: (?P<target>\d+), curriculum: (?P<curriculum_pct>[0-9.]+)%, "
    r"best: (?P<best>\d+), best_rate: (?P<best_pct>[0-9.]+)%, "
    r"near: (?P<near_pct>[0-9.]+)%"
)
RESCUE_START_RE = re.compile(r"PLATEAU RESCUE STARTED")

STANDARD_CONTROLLER_FLAGS: Tuple[Tuple[str, str], ...] = (
    ("curriculum-threshold", "0.7"),
    ("early-curriculum-threshold", "0.7"),
    ("reliability-window", "50"),
    ("early-reliability-window", "50"),
)
SAMPLE_EFFICIENT_CONTROLLER_FLAGS: Tuple[Tuple[str, str], ...] = (
    ("curriculum-threshold", "0.7"),
    ("early-curriculum-threshold", "0.7"),
    ("reliability-window", "50"),
    ("early-reliability-window", "50"),
)
COMMON_TRAIN_FLAGS: Tuple[Tuple[str, str], ...] = (
    ("termination-threshold", "0.95"),
    ("early-curriculum-step", "1"),
    ("fast-start-target-max", "0"),
    ("near-frontier-gap", "0"),
    ("frontier-activation-buildings", "0"),
    ("early-target-lead", "0"),
    ("curriculum-band", "0"),
    ("helper-activation-target", "1"),
    ("stagnation-threshold", "1000"),
    ("stagnation-grace", "200"),
    ("frontier-extra-episodes", "0"),
    ("frontier-entropy-multiplier", "1.0"),
    ("entropy-boost-threshold", "500"),
    ("curriculum-excess-bonus", "10.0"),
    ("curriculum-meet-bonus", "2.0"),
    ("curriculum-penalty-scale", "1.0"),
    ("early-curriculum-excess-bonus", "10.0"),
    ("early-curriculum-meet-bonus", "2.0"),
    ("early-curriculum-penalty-scale", "1.0"),
    ("near-target-bonus-scale", "0.0"),
    ("early-near-target-bonus-scale", "0.0"),
    ("guided-exploration-prob", "0.15"),
    ("early-guided-exploration-prob", "0.35"),
    ("guided-frontier-multiplier", "2.0"),
    ("min-reference-buildings-for-guided", "2"),
    ("early-guided-prefix-reserve", "1"),
    ("early-guided-episode-budget", "4"),
    ("early-similarity-placement-budget", "12"),
    ("early-guidance-decay-floor", "0.25"),
    ("reference-similarity-bonus", "0.5"),
    ("early-reference-similarity-bonus", "0.75"),
    ("efficiency-bonus-scale", "1.0"),
    ("progressive-bonus-scale", "1.0"),
    ("terminal-reward-scale", "1.0"),
    ("plateau-rescue-trigger-episodes", "0"),
    ("plateau-rescue-duration", "0"),
    ("plateau-rescue-curriculum-success-max", "0.0"),
    ("plateau-rescue-near-target-min", "0.0"),
    ("plateau-rescue-entropy-multiplier", "1.0"),
    ("plateau-rescue-guided-exploration-prob", "0.0"),
    ("plateau-rescue-guided-frontier-multiplier", "0.0"),
    ("plateau-rescue-reference-similarity-bonus", "0.0"),
    ("plateau-rescue-near-target-bonus-scale", "0.0"),
    ("plateau-rescue-replay-candidates", "0"),
)


@dataclass(frozen=True)
class RolloutProfile:
    """Describe one rollout geometry preset."""

    name: str
    description: str
    n_envs: int
    n_steps: int
    batch_size: int

    def default_batch_size(self) -> int:
        """Return the default PPO batch size for this rollout preset."""
        return int(self.batch_size)


@dataclass(frozen=True)
class VariantDefinition:
    """Describe one plateau-ablation variant."""

    name: str
    description: str
    overrides: Tuple[Tuple[str, str], ...]


def build_rollout_profiles() -> Dict[str, RolloutProfile]:
    """Return the supported rollout geometry presets."""

    return {
        "sample-efficient": RolloutProfile(
            name="sample-efficient",
            description=(
                "Restored small-site rollout geometry from the fast March 26 "
                "scene0 frontier run."
            ),
            n_envs=42,
            n_steps=48,
            batch_size=1008,
        ),
        "local-default": RolloutProfile(
            name="local-default",
            description="Conservative single-node rollout geometry for large scenes.",
            n_envs=18,
            n_steps=32,
            batch_size=256,
        ),
        "throughput": RolloutProfile(
            name="throughput",
            description=(
                "High-throughput distributed rollout geometry for larger scenes "
                "where simulator saturation matters more."
            ),
            n_envs=140,
            n_steps=32,
            batch_size=2240,
        ),
    }


class DriverLogger:
    """Write high-level driver messages to both stdout and a file."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.log_path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        timestamp = datetime.now().isoformat(timespec="seconds")
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def build_variant_definitions() -> Dict[str, VariantDefinition]:
    """Return the supported ablation variants."""

    return {
        "baseline": VariantDefinition(
            name="baseline",
            description="Current fast distributed pipeline with plateau features disabled.",
            overrides=(),
        ),
        "wiring": VariantDefinition(
            name="wiring",
            description="Phase 1 only: activate dormant near-target and frontier wiring.",
            overrides=(
                ("curriculum-band", "2"),
                ("early-curriculum-threshold", "0.7"),
                ("early-curriculum-step", "2"),
                ("near-target-bonus-scale", "0.35"),
                ("early-near-target-bonus-scale", "0.45"),
                ("fast-start-target-max", "4"),
                ("near-frontier-gap", "1"),
                ("frontier-activation-buildings", "1"),
                ("frontier-extra-episodes", "20"),
                ("frontier-entropy-multiplier", "1.25"),
            ),
        ),
        "rescue": VariantDefinition(
            name="rescue",
            description="Phase 1 + Phase 2: bounded plateau rescue without near-miss replay.",
            overrides=(
                ("curriculum-band", "2"),
                ("early-curriculum-threshold", "0.7"),
                ("early-curriculum-step", "2"),
                ("near-target-bonus-scale", "0.35"),
                ("early-near-target-bonus-scale", "0.45"),
                ("fast-start-target-max", "4"),
                ("near-frontier-gap", "1"),
                ("frontier-activation-buildings", "1"),
                ("frontier-extra-episodes", "20"),
                ("frontier-entropy-multiplier", "1.25"),
                ("plateau-rescue-trigger-episodes", "80"),
                ("plateau-rescue-duration", "80"),
                ("plateau-rescue-curriculum-success-max", "0.35"),
                ("plateau-rescue-near-target-min", "0.4"),
                ("plateau-rescue-entropy-multiplier", "1.5"),
                ("plateau-rescue-guided-exploration-prob", "0.3"),
                ("plateau-rescue-guided-frontier-multiplier", "3.0"),
                ("plateau-rescue-reference-similarity-bonus", "0.9"),
                ("plateau-rescue-near-target-bonus-scale", "0.5"),
                ("plateau-rescue-replay-candidates", "0"),
            ),
        ),
        "replay": VariantDefinition(
            name="replay",
            description="Phase 1 + Phase 2 + Phase 3 near-miss replay.",
            overrides=(
                ("curriculum-band", "2"),
                ("early-curriculum-threshold", "0.7"),
                ("early-curriculum-step", "2"),
                ("near-target-bonus-scale", "0.35"),
                ("early-near-target-bonus-scale", "0.45"),
                ("fast-start-target-max", "4"),
                ("near-frontier-gap", "1"),
                ("frontier-activation-buildings", "1"),
                ("frontier-extra-episodes", "20"),
                ("frontier-entropy-multiplier", "1.25"),
                ("plateau-rescue-trigger-episodes", "80"),
                ("plateau-rescue-duration", "80"),
                ("plateau-rescue-curriculum-success-max", "0.35"),
                ("plateau-rescue-near-target-min", "0.4"),
                ("plateau-rescue-entropy-multiplier", "1.5"),
                ("plateau-rescue-guided-exploration-prob", "0.3"),
                ("plateau-rescue-guided-frontier-multiplier", "3.0"),
                ("plateau-rescue-reference-similarity-bonus", "0.9"),
                ("plateau-rescue-near-target-bonus-scale", "0.5"),
                ("plateau-rescue-replay-candidates", "3"),
            ),
        ),
    }


def iso_now() -> str:
    """Return the current timestamp in ISO format."""

    return datetime.now().isoformat(timespec="seconds")


def sanitize_label(value: str) -> str:
    """Normalize a string for safe filesystem naming."""

    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return normalized.strip("._") or "unnamed"


def scene_tag(scene_path: str) -> str:
    """Build a short tag from the scene path."""

    scene = Path(scene_path)
    if scene.parent.name:
        return sanitize_label(scene.parent.name)
    return sanitize_label(scene.stem)


def parse_csv_values(raw_value: str) -> List[str]:
    """Parse a comma-separated list, dropping empty entries."""

    return [part.strip() for part in raw_value.split(",") if part.strip()]


def parse_seed_values(raw_value: str) -> List[int]:
    """Parse a comma-separated seed list into integers."""

    seeds = [int(value) for value in parse_csv_values(raw_value)]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def parse_variant_values(raw_value: str) -> List[str]:
    """Parse and validate the requested variant names."""

    variants = parse_csv_values(raw_value)
    if not variants:
        raise ValueError("At least one variant is required.")
    invalid = [name for name in variants if name not in SUPPORTED_VARIANTS]
    if invalid:
        supported = ", ".join(SUPPORTED_VARIANTS)
        raise ValueError(f"Unsupported variants: {invalid}. Supported: {supported}")
    return variants


def merge_flag_values(
    base_flags: Sequence[Tuple[str, str]],
    overrides: Sequence[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Override existing flag values while preserving deterministic order."""

    merged = list(base_flags)
    index_by_name = {name: index for index, (name, _) in enumerate(merged)}
    for name, value in overrides:
        if name in index_by_name:
            merged[index_by_name[name]] = (name, value)
        else:
            index_by_name[name] = len(merged)
            merged.append((name, value))
    return merged


def flatten_flags(flags: Sequence[Tuple[str, str]]) -> List[str]:
    """Convert name/value flag pairs into CLI arguments."""

    flattened: List[str] = []
    for name, value in flags:
        flattened.extend((f"--{name}", value))
    return flattened


def run_text_command(command: Sequence[str], cwd: Path) -> Tuple[int, str]:
    """Run a short shell command and capture its combined output."""

    completed = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    return completed.returncode, completed.stdout.strip()


def collect_git_metadata(project_root: Path) -> Dict[str, Any]:
    """Collect git metadata for reproducibility when available."""

    inside_repo_code, inside_repo = run_text_command(
        ("git", "rev-parse", "--is-inside-work-tree"),
        cwd=project_root,
    )
    if inside_repo_code != 0 or inside_repo != "true":
        return {"available": False}

    branch_code, branch = run_text_command(
        ("git", "rev-parse", "--abbrev-ref", "HEAD"),
        cwd=project_root,
    )
    commit_code, commit = run_text_command(
        ("git", "rev-parse", "HEAD"),
        cwd=project_root,
    )
    status_code, status_output = run_text_command(
        ("git", "status", "--short"),
        cwd=project_root,
    )
    return {
        "available": True,
        "branch": branch if branch_code == 0 else None,
        "commit": commit if commit_code == 0 else None,
        "dirty": bool(status_output) if status_code == 0 else None,
        "status_short": status_output.splitlines() if status_output else [],
    }


def get_scene_max_dimension(scene_path: str) -> int:
    """Return the longest site edge for the requested scene."""

    scene = load_scene(scene_path)
    return max(int(scene.site_width), int(scene.site_height))


def resolve_rollout_settings(args: argparse.Namespace) -> None:
    """Resolve scene-aware rollout defaults before launching experiments."""

    rollout_profiles = build_rollout_profiles()
    scene_max_dimension = get_scene_max_dimension(args.scene)
    requested_profile = args.rollout_profile

    if requested_profile == "auto":
        if scene_max_dimension <= SMALL_SITE_MAX_DIM:
            profile = rollout_profiles["sample-efficient"]
            rollout_profile_reason = (
                f"scene max dimension {scene_max_dimension} <= {SMALL_SITE_MAX_DIM}"
            )
        elif args.single_gpu or not args.worker_gpus:
            profile = rollout_profiles["local-default"]
            rollout_profile_reason = (
                f"large-scene run without distributed worker GPUs keeps local defaults ({scene_max_dimension}m)"
            )
        else:
            if torch.cuda.device_count() > 1:
                profile = rollout_profiles["throughput"]
                rollout_profile_reason = (
                    f"scene max dimension {scene_max_dimension} > {SMALL_SITE_MAX_DIM}"
                )
            else:
                profile = rollout_profiles["local-default"]
                rollout_profile_reason = (
                    "large-scene run fell back to local defaults because only one CUDA "
                    "device is visible despite worker GPU hints"
                )
    else:
        profile = rollout_profiles[requested_profile]
        rollout_profile_reason = f"requested `{requested_profile}`"

    explicit_n_envs = args.n_envs is not None
    explicit_n_steps = args.n_steps is not None
    resolved_n_envs = args.n_envs if explicit_n_envs else profile.n_envs
    resolved_n_steps = args.n_steps if explicit_n_steps else profile.n_steps
    resolved_batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (
            profile.default_batch_size()
            if not explicit_n_envs and not explicit_n_steps
            else max(1, (resolved_n_envs * resolved_n_steps) // 2)
        )
    )

    args.n_envs = resolved_n_envs
    args.n_steps = resolved_n_steps
    args.batch_size = resolved_batch_size
    args.scene_max_dimension = scene_max_dimension
    args.resolved_rollout_profile = profile.name
    args.rollout_profile_description = profile.description
    args.rollout_profile_reason = rollout_profile_reason


def build_base_flags(args: argparse.Namespace, seed: int) -> List[Tuple[str, str]]:
    """Build the common `rl.train` flags for one run."""

    controller_flags = (
        SAMPLE_EFFICIENT_CONTROLLER_FLAGS
        if args.resolved_rollout_profile == "sample-efficient"
        else STANDARD_CONTROLLER_FLAGS
    )
    base_flags: List[Tuple[str, str]] = [
        ("scene", args.scene),
        ("rollout-profile", args.resolved_rollout_profile),
        ("n-envs", str(args.n_envs)),
        ("n-steps", str(args.n_steps)),
        ("batch-size", str(args.batch_size)),
        ("n-epochs", str(args.n_epochs)),
        ("lr", str(args.lr)),
        ("ent-coef", str(args.ent_coef)),
        ("gae-lambda", str(args.gae_lambda)),
        ("seed", str(seed)),
        ("policy-stack", args.policy_stack),
        ("max-observation-dim", str(args.max_observation_dim)),
        ("feature-extractor", args.feature_extractor),
        ("feature-dim", str(args.feature_dim)),
        ("policy-hidden-dim", str(args.policy_hidden_dim)),
        ("total-timesteps-target", str(args.total_timesteps_target)),
    ]
    if not args.single_gpu and args.worker_gpus:
        base_flags.append(("worker-gpus", args.worker_gpus))
    return merge_flag_values(
        merge_flag_values(base_flags, controller_flags),
        COMMON_TRAIN_FLAGS,
    )


def build_train_command(
    args: argparse.Namespace,
    seed: int,
    variant: VariantDefinition,
) -> List[str]:
    """Build the full `rl.train` command for one experiment cell."""

    if not hasattr(args, "resolved_rollout_profile"):
        resolve_rollout_settings(args)
    merged_flags = merge_flag_values(build_base_flags(args, seed), variant.overrides)
    command: List[str] = [args.python_executable, "-m", "rl.train", "--batched-simulation"]
    command.extend(flatten_flags(merged_flags))
    if not args.shadow_projection:
        command.append("--no-shadow-projection")
    if args.extra_train_args:
        command.extend(shlex.split(args.extra_train_args))
    return command


def build_run_environment(args: argparse.Namespace) -> Dict[str, str]:
    """Prepare environment variables for the training subprocess."""

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True,max_split_size_mb:256",
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    if args.single_gpu or not args.worker_gpus:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        env["CUDA_VISIBLE_DEVICES"] = f"0,{args.worker_gpus}"
    return env


def parse_training_log(log_path: Path) -> Dict[str, Any]:
    """Extract key training events from a raw console log."""

    output_dir: Optional[str] = None
    rescue_start_count = 0
    new_record_events: List[Dict[str, int]] = []
    curriculum_advance_events: List[Dict[str, int]] = []
    last_periodic_status: Optional[Dict[str, Any]] = None
    max_curriculum_success_pct = 0.0
    max_best_success_pct = 0.0
    max_near_target_pct = 0.0

    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if output_dir is None:
            output_match = RUN_OUTPUT_RE.search(line)
            if output_match:
                output_dir = output_match.group("path").strip()
        record_match = NEW_RECORD_RE.search(line)
        if record_match:
            new_record_events.append(
                {
                    "episode": int(record_match.group("episode")),
                    "buildings": int(record_match.group("buildings")),
                }
            )
        advance_match = CURRICULUM_ADVANCED_RE.search(line)
        if advance_match:
            curriculum_advance_events.append(
                {
                    "episode": int(advance_match.group("episode")),
                    "old_target": int(advance_match.group("old")),
                    "new_target": int(advance_match.group("new")),
                }
            )
        periodic_match = PERIODIC_STATUS_RE.search(line)
        if periodic_match:
            last_periodic_status = {
                "episode": int(periodic_match.group("episode")),
                "buildings": int(periodic_match.group("buildings")),
                "target": int(periodic_match.group("target")),
                "curriculum_success_pct": float(
                    periodic_match.group("curriculum_pct")
                ),
                "best": int(periodic_match.group("best")),
                "best_success_pct": float(periodic_match.group("best_pct")),
                "near_target_pct": float(periodic_match.group("near_pct")),
            }
            max_curriculum_success_pct = max(
                max_curriculum_success_pct,
                last_periodic_status["curriculum_success_pct"],
            )
            max_best_success_pct = max(
                max_best_success_pct,
                last_periodic_status["best_success_pct"],
            )
            max_near_target_pct = max(
                max_near_target_pct,
                last_periodic_status["near_target_pct"],
            )
        if RESCUE_START_RE.search(line):
            rescue_start_count += 1

    return {
        "output_dir": output_dir,
        "rescue_start_count": rescue_start_count,
        "new_record_events": new_record_events,
        "curriculum_advance_events": curriculum_advance_events,
        "curriculum_advance_count_log": len(curriculum_advance_events),
        "last_periodic_status": last_periodic_status,
        "max_logged_curriculum_success_pct": max_curriculum_success_pct,
        "max_logged_best_success_pct": max_best_success_pct,
        "max_logged_near_target_pct": max_near_target_pct,
    }


def analyze_episode_history(history_path: Path, summary: Dict[str, Any]) -> Dict[str, Any]:
    """Compute derived plateau metrics from the saved episode history."""

    history_payload = json.loads(history_path.read_text(encoding="utf-8"))
    history_entries = history_payload.get("history", [])
    total_episodes = int(history_payload.get("total_episodes", 0))
    history_truncated = bool(history_payload.get("history_truncated", False))
    history_entries_retained = len(history_entries)
    final_best = int(summary.get("best_buildings", 0))
    final_target = int(summary.get("curriculum_target", 0))

    first_best_episode: Optional[int] = None
    last_best_episode: Optional[int] = None
    first_episode_meeting_final_target: Optional[int] = None
    last_episode_meeting_final_target: Optional[int] = None
    last_curriculum_target: Optional[int] = None
    curriculum_advance_episodes: List[int] = []

    for entry in history_entries:
        episode = int(entry["episode"])
        buildings = int(entry["buildings"])
        curriculum_target = int(entry["curriculum_target"])
        if buildings >= final_best:
            if first_best_episode is None:
                first_best_episode = episode
            last_best_episode = episode
        if buildings >= final_target:
            if first_episode_meeting_final_target is None:
                first_episode_meeting_final_target = episode
            last_episode_meeting_final_target = episode
        if last_curriculum_target is None:
            last_curriculum_target = curriculum_target
        elif curriculum_target != last_curriculum_target:
            curriculum_advance_episodes.append(episode)
            last_curriculum_target = curriculum_target

    last_curriculum_advance_episode = (
        curriculum_advance_episodes[-1] if curriculum_advance_episodes else None
    )
    return {
        "history_truncated": history_truncated,
        "history_entries_retained": history_entries_retained,
        "first_best_episode": None if history_truncated else first_best_episode,
        "last_best_episode": last_best_episode,
        "episodes_since_last_best": (
            total_episodes - last_best_episode
            if last_best_episode is not None
            else None
        ),
        "first_episode_meeting_final_target": (
            None if history_truncated else first_episode_meeting_final_target
        ),
        "last_episode_meeting_final_target": last_episode_meeting_final_target,
        "episodes_since_last_target_hit": (
            total_episodes - last_episode_meeting_final_target
            if last_episode_meeting_final_target is not None
            else None
        ),
        "last_curriculum_advance_episode": last_curriculum_advance_episode,
        "episodes_since_last_curriculum_advance": (
            total_episodes - last_curriculum_advance_episode
            if last_curriculum_advance_episode is not None
            else None
        ),
    }


def safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Load JSON when the file exists."""

    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def copy_training_summary(
    summary_path: Path,
    destination_dir: Path,
    variant_name: str,
    seed: int,
) -> Optional[Path]:
    """Copy the training summary into the experiment bundle."""

    if not summary_path.exists():
        return None
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_path = destination_dir / f"{variant_name}_seed{seed}.json"
    shutil.copy2(summary_path, destination_path)
    return destination_path


def write_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    """Persist the full experiment manifest."""

    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False),
        encoding="utf-8",
    )


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    """Append one JSON object to a jsonl file."""

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def compute_timesteps_per_second(summary: Optional[Dict[str, Any]]) -> Optional[float]:
    """Compute throughput from the persisted summary."""

    if not summary:
        return None
    training_minutes = summary.get("training_time_minutes")
    total_timesteps = summary.get("total_timesteps")
    if training_minutes in (None, 0) or total_timesteps is None:
        return None
    seconds = float(training_minutes) * 60.0
    if seconds <= 0:
        return None
    return float(total_timesteps) / seconds


def build_summary_row(run_record: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one run record into a CSV-friendly row."""

    summary = run_record.get("training_summary") or {}
    log_metrics = run_record.get("log_metrics") or {}
    history_metrics = run_record.get("history_metrics") or {}
    return {
        "variant": run_record["variant"],
        "seed": run_record["seed"],
        "scene": run_record["scene"],
        "exit_code": run_record.get("exit_code"),
        "timed_out": run_record.get("timed_out"),
        "status": summary.get("status"),
        "completion_reason": summary.get("completion_reason"),
        "objective_achieved": summary.get("objective_achieved"),
        "best_buildings": summary.get("best_buildings"),
        "curriculum_target": summary.get("curriculum_target"),
        "total_episodes": summary.get("total_episodes"),
        "history_truncated": history_metrics.get("history_truncated"),
        "history_entries_retained": history_metrics.get("history_entries_retained"),
        "total_timesteps": summary.get("total_timesteps"),
        "total_timesteps_target": summary.get("total_timesteps_target"),
        "training_time_minutes": summary.get("training_time_minutes"),
        "timesteps_per_second": compute_timesteps_per_second(summary),
        "last_curriculum_success_pct": summary.get("last_curriculum_success_pct"),
        "last_best_success_pct": summary.get("last_best_success_pct"),
        "last_near_target_curriculum_pct": summary.get(
            "last_near_target_curriculum_pct"
        ),
        "last_near_target_best_pct": summary.get("last_near_target_best_pct"),
        "plateau_rescue_active": summary.get("plateau_rescue_active"),
        "rescue_start_count": log_metrics.get("rescue_start_count"),
        "curriculum_advance_count_log": log_metrics.get(
            "curriculum_advance_count_log"
        ),
        "first_best_episode": history_metrics.get("first_best_episode"),
        "last_best_episode": history_metrics.get("last_best_episode"),
        "episodes_since_last_best": history_metrics.get("episodes_since_last_best"),
        "first_episode_meeting_final_target": history_metrics.get(
            "first_episode_meeting_final_target"
        ),
        "last_episode_meeting_final_target": history_metrics.get(
            "last_episode_meeting_final_target"
        ),
        "episodes_since_last_target_hit": history_metrics.get(
            "episodes_since_last_target_hit"
        ),
        "last_curriculum_advance_episode": history_metrics.get(
            "last_curriculum_advance_episode"
        ),
        "episodes_since_last_curriculum_advance": history_metrics.get(
            "episodes_since_last_curriculum_advance"
        ),
        "max_logged_curriculum_success_pct": log_metrics.get(
            "max_logged_curriculum_success_pct"
        ),
        "max_logged_best_success_pct": log_metrics.get(
            "max_logged_best_success_pct"
        ),
        "max_logged_near_target_pct": log_metrics.get("max_logged_near_target_pct"),
        "result_dir": run_record.get("result_dir"),
        "log_path": run_record.get("log_path"),
    }


def write_summary_csv(summary_csv_path: Path, run_records: Sequence[Dict[str, Any]]) -> None:
    """Write the flat experiment comparison table."""

    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDNAMES))
        writer.writeheader()
        for run_record in run_records:
            writer.writerow(build_summary_row(run_record))


def stream_subprocess_output(
    command: Sequence[str],
    env: Dict[str, str],
    log_path: Path,
    max_runtime_hours: float,
    driver_logger: DriverLogger,
) -> Dict[str, Any]:
    """Run one training command while streaming stdout to both console and file."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    timeout_seconds = (
        max_runtime_hours * 3600.0 if max_runtime_hours and max_runtime_hours > 0 else 0.0
    )
    timed_out = False
    sigterm_sent_at: Optional[float] = None
    started_at = time.time()
    started_iso = iso_now()

    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"# started_at: {started_iso}\n")
        log_handle.write(f"# command: {shlex.join(command)}\n")
        log_handle.flush()

        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        try:
            while True:
                if timeout_seconds > 0 and not timed_out:
                    elapsed = time.time() - started_at
                    if elapsed >= timeout_seconds and process.poll() is None:
                        driver_logger.log(
                            f"Budgeted wall-clock timeout hit for `{log_path.stem}`. "
                            "Sending SIGTERM to training process."
                        )
                        process.send_signal(signal.SIGTERM)
                        timed_out = True
                        sigterm_sent_at = time.time()

                line = ""
                stdout_handle = process.stdout
                if stdout_handle is not None:
                    ready, _, _ = select.select([stdout_handle], [], [], 0.1)
                    if ready:
                        line = stdout_handle.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_handle.write(line)
                    log_handle.flush()
                elif process.poll() is not None:
                    break
                else:
                    time.sleep(0.1)

                if (
                    timed_out
                    and sigterm_sent_at is not None
                    and process.poll() is None
                    and (time.time() - sigterm_sent_at) >= MAX_TIMEOUT_GRACE_SECONDS
                ):
                    driver_logger.log(
                        f"Grace period exceeded for `{log_path.stem}`. Killing training process."
                    )
                    process.kill()
                    break
        except KeyboardInterrupt:
            driver_logger.log(
                f"KeyboardInterrupt received while `{log_path.stem}` was running. "
                "Forwarding SIGTERM to child process."
            )
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
            raise

        exit_code = process.wait()
        finished_iso = iso_now()
        duration_seconds = time.time() - started_at
        log_handle.write(f"# finished_at: {finished_iso}\n")
        log_handle.write(f"# exit_code: {exit_code}\n")
        log_handle.flush()

    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "started_at": started_iso,
        "finished_at": finished_iso,
        "duration_seconds": duration_seconds,
    }


def build_experiment_root(args: argparse.Namespace) -> Path:
    """Create the experiment output directory."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.experiment_name:
        experiment_name = sanitize_label(args.experiment_name)
    else:
        experiment_name = f"plateau_ablation_{scene_tag(args.scene)}"
    experiment_root = RESULTS_ROOT / f"{experiment_name}_{timestamp}"
    experiment_root.mkdir(parents=True, exist_ok=False)
    return experiment_root


def normalize_rollout_settings(args: argparse.Namespace) -> None:
    """Clamp rollout settings to safe ranges after defaults are resolved."""

    max_batch_size = args.n_envs * args.n_steps
    if args.batch_size > max_batch_size:
        args.batch_size = max_batch_size


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for the ablation driver."""

    parser = argparse.ArgumentParser(
        description="Run long plateau ablation sweeps with fixed timestep budgets."
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="scenes/scene0_empty_200/scene.yaml",
        help="Scene YAML to train on first (default: scene0_empty_200).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional label for the sweep output directory.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated variant names (default: baseline,wiring,rescue).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated random seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--rollout-profile",
        type=str,
        choices=["auto", "local-default", "sample-efficient", "throughput"],
        default=DEFAULT_ROLLOUT_PROFILE,
        help=(
            "Rollout geometry preset. `auto` chooses the March 26 sample-efficient "
            "42x48 layout for 200x200 scenes, keeps 18x32 local defaults for large "
            "single-GPU runs, and uses the 140x32 throughput layout for large "
            "distributed runs."
        ),
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=None,
        help="Optional override for total parallel environments.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Optional override for steps per environment per rollout.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for PPO batch size (defaults to half the rollout buffer).",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=4,
        help="PPO epochs per update (default: 4).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Learning rate (default: 3e-4).",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.02,
        help="Base entropy coefficient (default: 0.02).",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda (default: 0.95).",
    )
    parser.add_argument(
        "--total-timesteps-target",
        type=int,
        default=DEFAULT_TOTAL_TIMESTEPS_TARGET,
        help="Fixed timestep budget for each run (default: 2000000).",
    )
    parser.add_argument(
        "--max-runtime-hours",
        type=float,
        default=0.0,
        help="Optional wall-clock safety timeout per run (0 disables).",
    )
    parser.add_argument(
        "--worker-gpus",
        type=str,
        default=DEFAULT_WORKER_GPUS,
        help="Comma-separated worker GPU IDs for distributed mode (default: 1,2,3,4,5,6,7).",
    )
    parser.add_argument(
        "--single-gpu",
        action="store_true",
        help="Use single-GPU mode instead of learner+workers distributed mode.",
    )
    parser.add_argument(
        "--policy-stack",
        type=str,
        default=DEFAULT_POLICY_STACK,
        choices=["legacy-cnn", "multi-input", "auto"],
        help="Policy/observation stack forwarded to rl.train (default: legacy-cnn).",
    )
    parser.add_argument(
        "--max-observation-dim",
        type=int,
        default=200,
        help="Max policy observation dimension (default: 200).",
    )
    parser.add_argument(
        "--feature-extractor",
        type=str,
        default="auto",
        choices=["auto", "CustomCNN", "LightweightCNN", "DeepCNN"],
        help="Policy feature extractor (default: auto).",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=0,
        help="Feature extractor width (default: 0 uses auto/default).",
    )
    parser.add_argument(
        "--policy-hidden-dim",
        type=int,
        default=0,
        help="Policy/value hidden size (default: 0 uses auto/default).",
    )
    parser.add_argument(
        "--no-shadow-projection",
        dest="shadow_projection",
        action="store_false",
        help="Disable shadow projection and use the slower ray-tracing path.",
    )
    parser.set_defaults(shadow_projection=True)
    parser.add_argument(
        "--python-executable",
        type=str,
        default=sys.executable,
        help="Python interpreter used for child training runs (default: current interpreter).",
    )
    parser.add_argument(
        "--extra-train-args",
        type=str,
        default="",
        help="Extra raw arguments appended to every `python -m rl.train` command.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue remaining runs even if one run exits non-zero or misses its summary.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the experiment manifest and commands without launching training.",
    )
    return parser


def main() -> int:
    """Entrypoint for the plateau ablation driver."""

    parser = build_argument_parser()
    args = parser.parse_args()

    try:
        requested_variants = parse_variant_values(args.variants)
        requested_seeds = parse_seed_values(args.seeds)
    except ValueError as error:
        parser.error(str(error))
    try:
        resolve_rollout_settings(args)
    except Exception as error:
        parser.error(
            f"Failed to resolve rollout settings for scene `{args.scene}`: {error}"
        )

    normalize_rollout_settings(args)
    variant_definitions = build_variant_definitions()
    experiment_root = build_experiment_root(args)
    driver_logger = DriverLogger(experiment_root / "driver.log")
    manifest_path = experiment_root / "manifest.json"
    summary_csv_path = experiment_root / "summary.csv"
    run_records_path = experiment_root / "run_records.jsonl"
    summaries_dir = experiment_root / "summaries"
    logs_dir = experiment_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    git_metadata = collect_git_metadata(PROJECT_ROOT)
    run_environment = build_run_environment(args)
    planned_runs: List[Tuple[str, int]] = [
        (variant_name, seed)
        for variant_name in requested_variants
        for seed in requested_seeds
    ]

    manifest: Dict[str, Any] = {
        "created_at": iso_now(),
        "project_root": str(PROJECT_ROOT),
        "experiment_root": str(experiment_root),
        "scene": args.scene,
        "scene_max_dimension": args.scene_max_dimension,
        "variants": requested_variants,
        "seeds": requested_seeds,
        "rollout_profile_requested": args.rollout_profile,
        "rollout_profile_resolved": args.resolved_rollout_profile,
        "rollout_profile_reason": args.rollout_profile_reason,
        "rollout_profile_description": args.rollout_profile_description,
        "rollout_geometry": {
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
        },
        "rollout_geometry_source": "resolved before applying extra_train_args overrides",
        "single_gpu": args.single_gpu,
        "shadow_projection": args.shadow_projection,
        "python_executable": args.python_executable,
        "git": git_metadata,
        "environment": {
            "CUDA_VISIBLE_DEVICES": run_environment.get("CUDA_VISIBLE_DEVICES"),
            "OMP_NUM_THREADS": run_environment.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": run_environment.get("MKL_NUM_THREADS"),
            "PYTORCH_CUDA_ALLOC_CONF": run_environment.get(
                "PYTORCH_CUDA_ALLOC_CONF"
            ),
            "python_version": sys.version,
            "platform": sys.platform,
        },
        "driver_args": vars(args),
        "planned_runs": [
            {"variant": variant_name, "seed": seed}
            for variant_name, seed in planned_runs
        ],
        "runs": [],
    }

    write_manifest(manifest_path, manifest)
    driver_logger.log(f"Experiment root: {experiment_root}")
    driver_logger.log(f"Scene: {args.scene}")
    driver_logger.log(
        f"Variants: {requested_variants} | Seeds: {requested_seeds} | "
        f"Timestep budget: {args.total_timesteps_target}"
    )
    driver_logger.log(
        "Rollout profile: "
        f"{args.resolved_rollout_profile} "
        f"({args.n_envs} envs x {args.n_steps} steps, batch={args.batch_size}) "
        f"[{args.rollout_profile_reason}]"
    )
    if args.extra_train_args:
        driver_logger.log(f"Extra train args: {args.extra_train_args}")
        driver_logger.log(
            "Rollout geometry note: extra train args may override the logged defaults."
        )
    if git_metadata.get("available"):
        driver_logger.log(
            f"Git commit: {git_metadata.get('commit')} "
            f"(dirty={git_metadata.get('dirty')})"
        )

    run_records: List[Dict[str, Any]] = []
    had_failures = False
    try:
        for variant_name, seed in planned_runs:
            variant = variant_definitions[variant_name]
            command = build_train_command(args, seed, variant)
            log_path = logs_dir / f"{variant_name}_seed{seed}.log"
            run_record: Dict[str, Any] = {
                "variant": variant_name,
                "description": variant.description,
                "seed": seed,
                "scene": args.scene,
                "command": command,
                "command_shell": shlex.join(command),
                "log_path": str(log_path),
                "started_at": None,
                "finished_at": None,
                "duration_seconds": None,
                "exit_code": None,
                "timed_out": False,
                "result_dir": None,
                "training_summary_path": None,
                "episode_history_path": None,
                "copied_summary_path": None,
                "training_summary": None,
                "log_metrics": None,
                "history_metrics": None,
            }

            driver_logger.log(
                f"Starting variant `{variant_name}` seed {seed}: {variant.description}"
            )
            driver_logger.log(f"Command: {run_record['command_shell']}")

            if args.dry_run:
                run_record["started_at"] = iso_now()
                run_record["finished_at"] = run_record["started_at"]
                run_record["duration_seconds"] = 0.0
                run_records.append(run_record)
                manifest["runs"] = run_records
                write_manifest(manifest_path, manifest)
                continue

            execution = stream_subprocess_output(
                command=command,
                env=run_environment,
                log_path=log_path,
                max_runtime_hours=args.max_runtime_hours,
                driver_logger=driver_logger,
            )
            run_record.update(execution)

            log_metrics = parse_training_log(log_path)
            run_record["log_metrics"] = log_metrics
            output_dir = log_metrics.get("output_dir")
            if output_dir:
                result_dir = (PROJECT_ROOT / output_dir).resolve()
                run_record["result_dir"] = str(result_dir)
                training_summary_path = result_dir / "models" / "training_summary.json"
                episode_history_path = result_dir / "episode_history.json"
                run_record["training_summary_path"] = str(training_summary_path)
                run_record["episode_history_path"] = str(episode_history_path)
                training_summary = safe_read_json(training_summary_path)
                run_record["training_summary"] = training_summary
                copied_summary_path = copy_training_summary(
                    training_summary_path,
                    summaries_dir,
                    variant_name,
                    seed,
                )
                if copied_summary_path is not None:
                    run_record["copied_summary_path"] = str(copied_summary_path)
                if training_summary is not None and episode_history_path.exists():
                    run_record["history_metrics"] = analyze_episode_history(
                        episode_history_path,
                        training_summary,
                    )
            else:
                driver_logger.log(
                    f"No output directory parsed from `{log_path.name}`."
                )

            run_records.append(run_record)
            append_jsonl(run_records_path, run_record)
            manifest["runs"] = run_records
            write_manifest(manifest_path, manifest)
            write_summary_csv(summary_csv_path, run_records)

            summary = run_record.get("training_summary") or {}
            driver_logger.log(
                f"Finished `{variant_name}` seed {seed} with exit={run_record['exit_code']} "
                f"status={summary.get('status')} best={summary.get('best_buildings')} "
                f"target={summary.get('curriculum_target')}"
            )

            summary_missing = run_record.get("training_summary") is None
            failed = run_record.get("exit_code") not in (0, None)
            if summary_missing or failed:
                had_failures = True
            if (summary_missing or failed) and not args.keep_going:
                driver_logger.log(
                    "Stopping early because a run failed or did not produce a summary. "
                    "Use --keep-going to continue the matrix."
                )
                break
    finally:
        write_manifest(manifest_path, manifest)
        if run_records:
            write_summary_csv(summary_csv_path, run_records)
        driver_logger.log("Experiment driver finished.")
        driver_logger.close()

    return 1 if had_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
