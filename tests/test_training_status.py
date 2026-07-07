"""Regression tests for final training-status classification and persistence."""

import json
from pathlib import Path
from types import SimpleNamespace

from rl.train import (
    TerminationCallback,
    determine_training_outcome,
    enforce_batch_size_cap,
    resolve_controller_defaults,
    resolve_rollout_profile_defaults,
    save_episode_history,
)


def _make_rollout_args(**overrides):
    args = {
        "scene": "scenes/scene0_empty_200/scene.yaml",
        "rollout_profile": "auto",
        "n_envs": None,
        "n_steps": None,
        "batch_size": None,
        "curriculum_threshold": None,
        "early_curriculum_threshold": None,
        "reliability_window": None,
        "early_reliability_window": None,
        "worker_gpus": None,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


def test_resolve_rollout_profile_defaults_selects_small_scene_profile() -> None:
    """Small validation scenes should recover the fast sample-efficient geometry."""
    args = _make_rollout_args()

    resolve_rollout_profile_defaults(args)
    resolve_controller_defaults(args)

    assert args.rollout_profile_resolved == "sample-efficient"
    assert args.scene_max_dimension == 200
    assert args.n_envs == 42
    assert args.n_steps == 48
    assert args.batch_size == 1008
    assert args.curriculum_threshold == 0.7
    assert args.early_curriculum_threshold == 0.7
    assert args.reliability_window == 50
    assert args.early_reliability_window == 50


def test_resolve_rollout_profile_defaults_keeps_local_large_scene_defaults() -> None:
    """Large scenes without worker GPUs should keep the conservative local defaults."""
    args = _make_rollout_args(scene="scenes/scene1_large/scene.yaml")

    resolve_rollout_profile_defaults(args)
    resolve_controller_defaults(args)

    assert args.rollout_profile_resolved == "local-default"
    assert args.scene_max_dimension == 400
    assert args.n_envs == 18
    assert args.n_steps == 32
    assert args.batch_size == 256
    assert args.curriculum_threshold == 0.7
    assert args.reliability_window == 50


def test_resolve_rollout_profile_defaults_selects_distributed_throughput_profile(
    monkeypatch,
) -> None:
    """Large scenes with worker GPUs should use the distributed throughput preset."""
    monkeypatch.setattr("rl.train.torch.cuda.device_count", lambda: 8)
    args = _make_rollout_args(
        scene="scenes/scene1_large/scene.yaml",
        worker_gpus="1,2,3,4,5,6,7",
    )

    resolve_rollout_profile_defaults(args)
    resolve_controller_defaults(args)

    assert args.rollout_profile_resolved == "throughput"
    assert args.n_envs == 140
    assert args.n_steps == 32
    assert args.batch_size == 2240
    assert args.curriculum_threshold == 0.7
    assert args.reliability_window == 50


def test_resolve_rollout_profile_defaults_falls_back_when_only_one_gpu_visible(
    monkeypatch,
) -> None:
    """Worker GPU hints should not force throughput on effectively single-GPU runs."""
    monkeypatch.setattr("rl.train.torch.cuda.device_count", lambda: 1)
    args = _make_rollout_args(
        scene="scenes/scene1_large/scene.yaml",
        worker_gpus="1,2,3,4,5,6,7",
    )

    resolve_rollout_profile_defaults(args)
    resolve_controller_defaults(args)

    assert args.rollout_profile_resolved == "local-default"
    assert args.n_envs == 18
    assert args.n_steps == 32
    assert args.batch_size == 256
    assert args.curriculum_threshold == 0.7
    assert args.reliability_window == 50


def test_resolve_rollout_profile_defaults_preserves_explicit_overrides() -> None:
    """Explicit rollout geometry flags should win over the selected profile."""
    args = _make_rollout_args(
        n_envs=64,
        n_steps=40,
        batch_size=512,
        curriculum_threshold=0.65,
        early_curriculum_threshold=0.66,
        reliability_window=60,
        early_reliability_window=61,
    )

    resolve_rollout_profile_defaults(args)
    resolve_controller_defaults(args)

    assert args.rollout_profile_resolved == "sample-efficient"
    assert args.n_envs == 64
    assert args.n_steps == 40
    assert args.batch_size == 512
    assert args.curriculum_threshold == 0.65
    assert args.early_curriculum_threshold == 0.66
    assert args.reliability_window == 60
    assert args.early_reliability_window == 61


def test_resolve_rollout_profile_defaults_recomputes_batch_for_partial_overrides() -> None:
    """If geometry changes but batch is omitted, batch should track the actual buffer."""
    args = _make_rollout_args(n_envs=64)

    resolve_rollout_profile_defaults(args)
    resolve_controller_defaults(args)

    assert args.rollout_profile_resolved == "sample-efficient"
    assert args.n_envs == 64
    assert args.n_steps == 48
    assert args.batch_size == 1536


def test_enforce_batch_size_cap_clamps_to_rollout_buffer() -> None:
    """Batch size must never exceed the rollout buffer."""
    adjusted, was_adjusted = enforce_batch_size_cap(4096, n_envs=42, n_steps=48)

    assert was_adjusted is True
    assert adjusted == 2016


def test_training_end_chunk_summary_marks_running(tmp_path: Path) -> None:
    """Chunk-end callback summaries must not claim the run has completed."""

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback.best_buildings = 9
    callback.total_episodes = 123
    callback.best_layout = [(20, 20), (80, 80)]
    callback.model = type(
        "DummyModel",
        (),
        {"save": lambda self, path: Path(path).write_text("model", encoding="utf-8")},
    )()
    callback._render_best_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]

    callback._on_training_end()

    summary = json.loads((tmp_path / "models" / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["final_best_model_saved"] is True
    assert summary["status"] == "running"
    assert summary["completion_reason"] == "learn_chunk_end"
    assert summary["objective_achieved"] is False


def test_training_end_chunk_summary_tracks_save_failure(tmp_path: Path) -> None:
    """Chunk-end summaries should survive save failures without claiming success."""

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback.best_buildings = 13
    callback.total_episodes = 456
    callback.best_layout = [(20, 20), (80, 80)]
    callback.model = type(
        "FailingModel",
        (),
        {"save": lambda self, path: (_ for _ in ()).throw(RuntimeError("save failed"))},
    )()
    callback._render_best_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]

    callback._on_training_end()

    summary = json.loads((tmp_path / "models" / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["final_best_model_saved"] is False
    assert summary["status"] == "running"
    assert summary["completion_reason"] == "learn_chunk_end"
    assert summary["objective_achieved"] is False


def test_determine_training_outcome_marks_failed_run() -> None:
    """Unhandled exceptions must not be labeled as completed training."""

    outcome = determine_training_outcome(
        interrupted=False,
        signal_received=None,
        failure=RuntimeError("boom"),
        termination_triggered=False,
        termination_reason=None,
        num_timesteps=1234,
        total_timesteps_target=100_000,
    )

    assert outcome["banner_status"] == "FAILED"
    assert outcome["status"] == "failed"
    assert outcome["completion_reason"] == "exception"
    assert outcome["objective_achieved"] is False


def test_determine_training_outcome_marks_budget_stop_without_objective() -> None:
    """Hitting the timestep budget without reliability should not be completed."""

    outcome = determine_training_outcome(
        interrupted=False,
        signal_received=None,
        failure=None,
        termination_triggered=False,
        termination_reason=None,
        num_timesteps=100_000,
        total_timesteps_target=100_000,
    )

    assert outcome["banner_status"] == "STOPPED"
    assert outcome["status"] == "stopped"
    assert outcome["completion_reason"] == "timestep_budget_reached"
    assert outcome["objective_achieved"] is False


def test_determine_training_outcome_marks_non_reliability_termination_as_stopped() -> None:
    """Callback-triggered non-reliability exits must not claim success."""

    outcome = determine_training_outcome(
        interrupted=False,
        signal_received=None,
        failure=None,
        termination_triggered=True,
        termination_reason="curriculum_stagnation_minimum_target",
        num_timesteps=12_345,
        total_timesteps_target=100_000,
    )

    assert outcome["banner_status"] == "STOPPED"
    assert outcome["status"] == "stopped"
    assert outcome["completion_reason"] == "curriculum_stagnation_minimum_target"
    assert outcome["objective_achieved"] is False


def test_save_episode_history_persists_explicit_final_status(tmp_path: Path) -> None:
    """Final history saves should record the true end state explicitly."""

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback.total_episodes = 3
    callback.best_buildings = 9
    callback.curriculum_target = 8
    callback.last_curriculum_success_pct = 0.61
    callback.last_best_success_pct = 0.02
    callback.episode_history.extend(
        [
            {"episode": 1, "buildings": 8, "curriculum_target": 8},
            {"episode": 2, "buildings": 9, "curriculum_target": 8},
            {"episode": 3, "buildings": 7, "curriculum_target": 8},
        ]
    )
    model = type("DummyModel", (), {"num_timesteps": 4321})()

    result = save_episode_history(
        str(tmp_path / "results"),
        callback,
        model=model,
        run_status="failed",
        completion_reason="exception",
        objective_achieved=False,
        status_detail="RuntimeError: boom",
    )

    assert result is True
    history = json.loads((tmp_path / "results" / "episode_history.json").read_text(encoding="utf-8"))
    assert history["status"] == "failed"
    assert history["completion_reason"] == "exception"
    assert history["objective_achieved"] is False
    assert history["status_detail"] == "RuntimeError: boom"


def test_training_end_summary_marks_stagnation_stop_without_success(tmp_path: Path) -> None:
    """Chunk-end summaries should preserve non-reliability termination reasons."""

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback.best_buildings = 4
    callback.total_episodes = 77
    callback.best_layout = [(20, 20)]
    callback.termination_triggered = True
    callback.training_stop_reason = "curriculum_stagnation_minimum_target"
    callback.model = type(
        "DummyModel",
        (),
        {"save": lambda self, path: Path(path).write_text("model", encoding="utf-8")},
    )()
    callback._render_best_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]

    callback._on_training_end()

    summary = json.loads((tmp_path / "models" / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "stopped"
    assert summary["completion_reason"] == "curriculum_stagnation_minimum_target"
    assert summary["objective_achieved"] is False
