"""Focused tests for boundary-aware cross-scene evaluation."""

from pathlib import Path

import numpy as np
from gymnasium import spaces

import scripts.evaluate_cross_scene as cross_scene


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _scene_path(scene_name: str) -> str:
    return str(PROJECT_ROOT / "scenes" / scene_name / "scene.yaml")


def test_compute_episode_statistics_handles_empty_results() -> None:
    """Empty episode sets should produce explicit None-valued statistics."""
    stats = cross_scene.compute_episode_statistics([])

    assert stats["reward"]["mean"] is None
    assert stats["buildings"]["max"] is None
    assert stats["quality"]["std"] is None


def test_evaluate_cross_scene_seeds_random_generators(monkeypatch, tmp_path) -> None:
    """Evaluation should seed Python, NumPy, and Torch before stochastic rollout."""
    model_path = tmp_path / "fake_model.zip"
    model_path.write_text("checkpoint", encoding="utf-8")
    output_dir = tmp_path / "cross_scene_seed_output"
    seed_calls = {"python": [], "numpy": [], "torch": [], "cuda": []}

    class FakeModel:
        observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, 400, 400),
            dtype=np.float32,
        )

    class FakeEnv:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def reset(self, seed=None):
            del seed
            return np.zeros((4, 400, 400), dtype=np.float32), {}

        def close(self) -> None:
            return None

    monkeypatch.setattr(cross_scene.random, "seed", lambda value: seed_calls["python"].append(value))
    monkeypatch.setattr(cross_scene.np.random, "seed", lambda value: seed_calls["numpy"].append(value))
    monkeypatch.setattr(cross_scene.torch, "manual_seed", lambda value: seed_calls["torch"].append(value))
    monkeypatch.setattr(cross_scene.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cross_scene.torch.cuda,
        "manual_seed_all",
        lambda value: seed_calls["cuda"].append(value),
    )
    monkeypatch.setattr(cross_scene.MaskablePPO, "load", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(cross_scene, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr(cross_scene, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(
        cross_scene,
        "run_single_episode",
        lambda *args, **kwargs: {
            "total_reward": 1.0,
            "steps": 1,
            "valid_placements": 1,
            "invalid_placements": 0,
            "num_buildings": 1,
            "buildings": [(200, 200)],
            "quality": 0.8,
            "quality_details": {
                "sunlight_score": 0.7,
                "distribution_score": 0.9,
                "combined_score": 0.8,
                "num_buildings": 1,
            },
            "sunlight_grid": None,
            "placements_history": [],
            "termination_reason": "done",
        },
    )
    monkeypatch.setattr(cross_scene, "visualize_layout_with_quality", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cross_scene,
        "annotate_evaluation_results",
        lambda *args, **kwargs: (
            list(kwargs["results"]),
            [],
            list(kwargs["results"]),
        ),
    )

    cross_scene.evaluate_cross_scene(
        model_path=str(model_path),
        scene_path=_scene_path("scene_mask_13"),
        episodes=1,
        output_dir=str(output_dir),
        deterministic=False,
        use_mock=True,
        seed=123,
    )

    assert seed_calls == {
        "python": [123],
        "numpy": [123],
        "torch": [123],
        "cuda": [123],
    }


def test_annotate_evaluation_results_rejects_scene_mask_violation() -> None:
    """Boundary-aware annotation should reject layouts that intrude into cutouts."""
    valid_results, rejected_results, annotated_results = cross_scene.annotate_evaluation_results(
        scene_path=_scene_path("scene_mask_13"),
        policy_observation_mode="spatial",
        max_observation_dim=400,
        results=[
            {"episode": 1, "buildings": [(200, 200)]},
            {"episode": 2, "buildings": [(100, 280)]},
        ],
    )

    assert [result["episode"] for result in valid_results] == [1]
    assert [result["episode"] for result in rejected_results] == [2]
    assert len(annotated_results) == 2
    assert rejected_results[0]["boundary_clearance_reason"] == "scene_mask_violation"


def test_evaluate_cross_scene_uses_best_valid_episode(monkeypatch, tmp_path) -> None:
    """Best episode selection should exclude boundary-invalid episodes."""
    model_path = tmp_path / "fake_model.zip"
    model_path.write_text("checkpoint", encoding="utf-8")
    output_dir = tmp_path / "cross_scene_output"

    class FakeModel:
        observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, 400, 400),
            dtype=np.float32,
        )

    scripted_results = iter(
        [
            {
                "total_reward": 10.0,
                "steps": 1,
                "valid_placements": 1,
                "invalid_placements": 0,
                "num_buildings": 1,
                "buildings": [(100, 280)],
                "quality": 0.95,
                "quality_details": {
                    "sunlight_score": 0.9,
                    "distribution_score": 1.0,
                    "combined_score": 0.95,
                    "num_buildings": 1,
                },
                "sunlight_grid": None,
                "placements_history": [],
                "termination_reason": "done",
            },
            {
                "total_reward": 8.0,
                "steps": 1,
                "valid_placements": 1,
                "invalid_placements": 0,
                "num_buildings": 1,
                "buildings": [(200, 200)],
                "quality": 0.80,
                "quality_details": {
                    "sunlight_score": 0.7,
                    "distribution_score": 0.9,
                    "combined_score": 0.80,
                    "num_buildings": 1,
                },
                "sunlight_grid": None,
                "placements_history": [],
                "termination_reason": "done",
            },
        ]
    )

    monkeypatch.setattr(cross_scene.MaskablePPO, "load", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(
        cross_scene,
        "run_single_episode",
        lambda *args, **kwargs: next(scripted_results),
    )
    monkeypatch.setattr(
        cross_scene,
        "visualize_layout_with_quality",
        lambda *args, **kwargs: None,
    )

    summary = cross_scene.evaluate_cross_scene(
        model_path=str(model_path),
        scene_path=_scene_path("scene_mask_13"),
        episodes=2,
        output_dir=str(output_dir),
        deterministic=False,
        use_mock=True,
    )

    assert summary["validation"]["valid_episode_count"] == 1
    assert summary["validation"]["rejected_episode_count"] == 1
    assert summary["best_episode"]["episode"] == 2
    assert summary["best_episode"]["quality"] == 0.80
    assert summary["rejected_episodes"][0]["episode"] == 1
    assert summary["rejected_episodes"][0]["boundary_clearance_reason"] == "scene_mask_violation"
    assert summary["scene_constraints"]["center_safe_area_pct"] < (
        summary["scene_constraints"]["buildable_area_pct"]
    )


def test_evaluate_cross_scene_reuses_environment_across_episodes(monkeypatch, tmp_path) -> None:
    """Cross-scene evaluation should reuse one env instead of rebuilding each episode."""
    model_path = tmp_path / "fake_model.zip"
    model_path.write_text("checkpoint", encoding="utf-8")
    output_dir = tmp_path / "cross_scene_reuse_output"
    init_counter = {"count": 0}
    reset_seeds = []

    class FakeModel:
        observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, 400, 400),
            dtype=np.float32,
        )

    class FakeEnv:
        def __init__(
            self,
            *,
            max_buildings,
            use_mock_simulation,
            scene_path,
            policy_observation_mode,
            max_observation_dim,
            render_mode=None,
        ) -> None:
            del (
                max_buildings,
                use_mock_simulation,
                render_mode,
                scene_path,
                policy_observation_mode,
                max_observation_dim,
            )
            init_counter["count"] += 1

        def reset(self, seed=None):
            reset_seeds.append(seed)
            return np.zeros((4, 400, 400), dtype=np.float32), {}

        def close(self) -> None:
            return None

    scripted_results = iter(
        [
            {
                "total_reward": 8.0,
                "steps": 1,
                "valid_placements": 1,
                "invalid_placements": 0,
                "num_buildings": 1,
                "buildings": [(200, 200)],
                "quality": 0.80,
                "quality_details": {
                    "sunlight_score": 0.7,
                    "distribution_score": 0.9,
                    "combined_score": 0.80,
                    "num_buildings": 1,
                },
                "sunlight_grid": None,
                "placements_history": [],
                "termination_reason": "done",
            },
            {
                "total_reward": 8.1,
                "steps": 1,
                "valid_placements": 1,
                "invalid_placements": 0,
                "num_buildings": 1,
                "buildings": [(200, 200)],
                "quality": 0.81,
                "quality_details": {
                    "sunlight_score": 0.7,
                    "distribution_score": 0.92,
                    "combined_score": 0.81,
                    "num_buildings": 1,
                },
                "sunlight_grid": None,
                "placements_history": [],
                "termination_reason": "done",
            },
            {
                "total_reward": 8.2,
                "steps": 1,
                "valid_placements": 1,
                "invalid_placements": 0,
                "num_buildings": 1,
                "buildings": [(200, 200)],
                "quality": 0.82,
                "quality_details": {
                    "sunlight_score": 0.7,
                    "distribution_score": 0.94,
                    "combined_score": 0.82,
                    "num_buildings": 1,
                },
                "sunlight_grid": None,
                "placements_history": [],
                "termination_reason": "done",
            },
        ]
    )

    monkeypatch.setattr(cross_scene.MaskablePPO, "load", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(cross_scene, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr(cross_scene, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(
        cross_scene,
        "run_single_episode",
        lambda *args, **kwargs: next(scripted_results),
    )
    monkeypatch.setattr(
        cross_scene,
        "visualize_layout_with_quality",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        cross_scene,
        "annotate_evaluation_results",
        lambda *args, **kwargs: (
            list(kwargs["results"]),
            [],
            list(kwargs["results"]),
        ),
    )

    summary = cross_scene.evaluate_cross_scene(
        model_path=str(model_path),
        scene_path=_scene_path("scene_mask_13"),
        episodes=3,
        output_dir=str(output_dir),
        deterministic=False,
        use_mock=True,
    )

    assert init_counter["count"] == 1
    assert reset_seeds == [42, 43, 44]
    assert summary["validation"]["valid_episode_count"] == 3
