import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_plateau_ablation.py"
SPEC = importlib.util.spec_from_file_location("run_plateau_ablation", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def make_args(**overrides):
    args = {
        "scene": "scenes/scene0_empty_200/scene.yaml",
        "rollout_profile": "auto",
        "n_envs": 140,
        "n_steps": 32,
        "batch_size": 2240,
        "n_epochs": 4,
        "lr": 3e-4,
        "ent_coef": 0.02,
        "gae_lambda": 0.95,
        "policy_stack": "legacy-cnn",
        "max_observation_dim": 200,
        "feature_extractor": "auto",
        "feature_dim": 0,
        "policy_hidden_dim": 0,
        "total_timesteps_target": 2_000_000,
        "worker_gpus": "1,2,3,4,5,6,7",
        "single_gpu": False,
        "shadow_projection": True,
        "python_executable": "/usr/bin/python3",
        "extra_train_args": "",
    }
    args.update(overrides)
    return argparse.Namespace(**args)


def test_parse_variant_values_rejects_unknown_name():
    with pytest.raises(ValueError):
        MODULE.parse_variant_values("baseline,unknown")


def test_resolve_rollout_settings_selects_scene0_sample_efficient_profile():
    args = make_args(n_envs=None, n_steps=None, batch_size=None)

    MODULE.resolve_rollout_settings(args)

    assert args.resolved_rollout_profile == "sample-efficient"
    assert args.scene_max_dimension == 200
    assert args.n_envs == 42
    assert args.n_steps == 48
    assert args.batch_size == 1008


def test_resolve_rollout_settings_selects_large_scene_throughput_profile(monkeypatch):
    monkeypatch.setattr(MODULE.torch.cuda, "device_count", lambda: 8)
    args = make_args(
        scene="scenes/scene1_large/scene.yaml",
        n_envs=None,
        n_steps=None,
        batch_size=None,
    )

    MODULE.resolve_rollout_settings(args)

    assert args.resolved_rollout_profile == "throughput"
    assert args.scene_max_dimension == 400
    assert args.n_envs == 140
    assert args.n_steps == 32
    assert args.batch_size == 2240


def test_resolve_rollout_settings_falls_back_when_only_one_gpu_visible(monkeypatch):
    monkeypatch.setattr(MODULE.torch.cuda, "device_count", lambda: 1)
    args = make_args(
        scene="scenes/scene1_large/scene.yaml",
        n_envs=None,
        n_steps=None,
        batch_size=None,
    )

    MODULE.resolve_rollout_settings(args)

    assert args.resolved_rollout_profile == "local-default"
    assert args.n_envs == 18
    assert args.n_steps == 32
    assert args.batch_size == 256


def test_resolve_rollout_settings_selects_large_scene_local_profile_for_single_gpu():
    args = make_args(
        scene="scenes/scene1_large/scene.yaml",
        single_gpu=True,
        n_envs=None,
        n_steps=None,
        batch_size=None,
    )

    MODULE.resolve_rollout_settings(args)

    assert args.resolved_rollout_profile == "local-default"
    assert args.n_envs == 18
    assert args.n_steps == 32
    assert args.batch_size == 256


def test_resolve_rollout_settings_selects_large_scene_local_profile_without_workers():
    args = make_args(
        scene="scenes/scene1_large/scene.yaml",
        worker_gpus="",
        n_envs=None,
        n_steps=None,
        batch_size=None,
    )

    MODULE.resolve_rollout_settings(args)

    assert args.resolved_rollout_profile == "local-default"
    assert args.n_envs == 18
    assert args.n_steps == 32
    assert args.batch_size == 256


def test_resolve_rollout_settings_preserves_explicit_env_override():
    args = make_args(n_envs=64, n_steps=None, batch_size=None)

    MODULE.resolve_rollout_settings(args)

    assert args.resolved_rollout_profile == "sample-efficient"
    assert args.n_envs == 64
    assert args.n_steps == 48
    assert args.batch_size == 1536


def test_build_train_command_applies_rescue_overrides():
    args = make_args(n_envs=None, n_steps=None, batch_size=None)
    rescue_variant = MODULE.build_variant_definitions()["rescue"]

    command = MODULE.build_train_command(args, seed=43, variant=rescue_variant)
    command_text = " ".join(command)

    assert "--batched-simulation" in command
    assert "--rollout-profile auto" not in command_text
    assert "--rollout-profile sample-efficient" in command_text
    assert "--n-envs 42" in command_text
    assert "--n-steps 48" in command_text
    assert "--batch-size 1008" in command_text
    assert "--curriculum-threshold 0.7" in command_text
    assert "--reliability-window 50" in command_text
    assert "--seed 43" in command_text
    assert "--policy-stack legacy-cnn" in command_text
    assert "--worker-gpus 1,2,3,4,5,6,7" in command_text
    assert "--plateau-rescue-duration 80" in command_text
    assert "--plateau-rescue-replay-candidates 0" in command_text
    assert "--total-timesteps-target 2000000" in command_text


def test_parse_training_log_extracts_key_events(tmp_path):
    log_path = tmp_path / "run.log"
    log_path.write_text(
        "\n".join(
            (
                "Output: results/scene0_train_20260327_000000",
                "🎯 NEW RECORD! Episode 50: 10 buildings (was 9)",
                "📈 CURRICULUM ADVANCED! Episode 88: Target 8 → 9 (achieved 80% success rate over 20 episodes)",
                "  Episode 100: 8 buildings (target: 9, curriculum: 25%, best: 10, best_rate: 5%, near: 70%)",
                "🧭 PLATEAU RESCUE STARTED",
                "  Episode 120: 9 buildings (target: 9, curriculum: 45%, best: 10, best_rate: 10%, near: 80%, stagnation: 52, rescue: on)",
            )
        ),
        encoding="utf-8",
    )

    metrics = MODULE.parse_training_log(log_path)

    assert metrics["output_dir"] == "results/scene0_train_20260327_000000"
    assert metrics["rescue_start_count"] == 1
    assert metrics["curriculum_advance_count_log"] == 1
    assert metrics["new_record_events"][0]["episode"] == 50
    assert metrics["max_logged_curriculum_success_pct"] == 45.0
    assert metrics["max_logged_best_success_pct"] == 10.0
    assert metrics["max_logged_near_target_pct"] == 80.0


def test_analyze_episode_history_computes_plateau_metrics(tmp_path):
    history_path = tmp_path / "episode_history.json"
    history_payload = {
        "total_episodes": 6,
        "history": [
            {"episode": 1, "buildings": 7, "curriculum_target": 1},
            {"episode": 2, "buildings": 8, "curriculum_target": 3},
            {"episode": 3, "buildings": 9, "curriculum_target": 5},
            {"episode": 4, "buildings": 10, "curriculum_target": 9},
            {"episode": 5, "buildings": 8, "curriculum_target": 9},
            {"episode": 6, "buildings": 10, "curriculum_target": 9},
        ],
    }
    history_path.write_text(json.dumps(history_payload), encoding="utf-8")
    summary = {"best_buildings": 10, "curriculum_target": 9}

    metrics = MODULE.analyze_episode_history(history_path, summary)

    assert metrics["first_best_episode"] == 4
    assert metrics["last_best_episode"] == 6
    assert metrics["episodes_since_last_best"] == 0
    assert metrics["first_episode_meeting_final_target"] == 3
    assert metrics["last_episode_meeting_final_target"] == 6
    assert metrics["last_curriculum_advance_episode"] == 4
    assert metrics["episodes_since_last_curriculum_advance"] == 2


def test_analyze_episode_history_hides_first_episode_metrics_when_truncated(tmp_path):
    history_path = tmp_path / "episode_history.json"
    history_payload = {
        "total_episodes": 2506,
        "history_truncated": True,
        "history": [
            {"episode": 2501, "buildings": 8, "curriculum_target": 9},
            {"episode": 2502, "buildings": 10, "curriculum_target": 9},
            {"episode": 2503, "buildings": 8, "curriculum_target": 9},
            {"episode": 2504, "buildings": 9, "curriculum_target": 10},
            {"episode": 2505, "buildings": 10, "curriculum_target": 10},
            {"episode": 2506, "buildings": 9, "curriculum_target": 10},
        ],
    }
    history_path.write_text(json.dumps(history_payload), encoding="utf-8")
    summary = {"best_buildings": 10, "curriculum_target": 10}

    metrics = MODULE.analyze_episode_history(history_path, summary)

    assert metrics["history_truncated"] is True
    assert metrics["history_entries_retained"] == 6
    assert metrics["first_best_episode"] is None
    assert metrics["first_episode_meeting_final_target"] is None
    assert metrics["last_best_episode"] == 2505
    assert metrics["episodes_since_last_best"] == 1


def test_stream_subprocess_output_enforces_timeout_without_stdout(tmp_path):
    logger = MODULE.DriverLogger(tmp_path / "driver.log")
    try:
        result = MODULE.stream_subprocess_output(
            command=[
                sys.executable,
                "-c",
                "import time; time.sleep(0.3)",
            ],
            env=os.environ.copy(),
            log_path=tmp_path / "child.log",
            max_runtime_hours=0.00003,
            driver_logger=logger,
        )
    finally:
        logger.close()

    assert result["timed_out"] is True


def test_main_reports_scene_resolution_errors(monkeypatch):
    monkeypatch.setattr(
        MODULE,
        "resolve_rollout_settings",
        lambda args: (_ for _ in ()).throw(FileNotFoundError("missing scene")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_plateau_ablation.py",
            "--scene",
            "scenes/missing.yaml",
            "--variants",
            "baseline",
            "--seeds",
            "42",
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        MODULE.main()

    assert excinfo.value.code == 2


def test_main_returns_nonzero_when_a_run_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, "build_experiment_root", lambda args: tmp_path / "exp")
    monkeypatch.setattr(
        MODULE,
        "collect_git_metadata",
        lambda project_root: {"available": False},
    )
    monkeypatch.setattr(MODULE, "build_run_environment", lambda args: {})
    monkeypatch.setattr(
        MODULE,
        "stream_subprocess_output",
        lambda **kwargs: {
            "exit_code": 1,
            "timed_out": False,
            "started_at": "2026-03-27T00:00:00",
            "finished_at": "2026-03-27T00:00:01",
            "duration_seconds": 1.0,
        },
    )
    monkeypatch.setattr(
        MODULE,
        "parse_training_log",
        lambda log_path: {
            "output_dir": None,
            "rescue_start_count": 0,
            "curriculum_advance_events": [],
            "curriculum_advance_count_log": 0,
            "new_record_events": [],
            "last_periodic_status": None,
            "max_logged_curriculum_success_pct": 0.0,
            "max_logged_best_success_pct": 0.0,
            "max_logged_near_target_pct": 0.0,
        },
    )
    monkeypatch.setattr(MODULE, "append_jsonl", lambda path, payload: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_plateau_ablation.py",
            "--scene",
            "scenes/scene0_empty_200/scene.yaml",
            "--variants",
            "baseline",
            "--seeds",
            "42",
        ],
    )

    assert MODULE.main() == 1
