"""Tests for rule-based baseline evaluation."""

import json
from pathlib import Path

import numpy as np

import scripts.run_rule_baselines as rule_baselines


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _scene_path(scene_name: str) -> str:
    return str(PROJECT_ROOT / "scenes" / scene_name / "scene.yaml")


def test_run_rule_baseline_smoke_outputs_valid_summary(tmp_path) -> None:
    """A mock smoke run should save a valid summary and best-layout coordinates."""
    request = rule_baselines.RuleBaselineRequest(
        scene_paths=[Path(_scene_path("scene0_empty_200"))],
        output_dir=tmp_path / "rule_baselines",
        algorithms=["random_valid"],
        attempt_count=2,
        top_k=1,
        seed=7,
        use_mock_simulation=True,
        max_steps=8,
        policy_observation_mode="spatial",
        max_observation_dim=200,
    )

    summary = rule_baselines.run_rule_baseline_suite(request)

    scene_summary = summary["scenes"][0]
    algorithm_summary = scene_summary["algorithms"][0]
    assert algorithm_summary["algorithm"] == "random_valid"
    assert algorithm_summary["attempt_count"] == 2
    assert algorithm_summary["best_num_buildings"] >= 1
    assert algorithm_summary["best_layout_path"]
    assert algorithm_summary["best_layout_coordinates_path"]
    assert Path(algorithm_summary["summary_path"]).exists()

    coordinates_path = Path(algorithm_summary["best_layout_coordinates_path"])
    coordinates = json.loads(coordinates_path.read_text(encoding="utf-8"))
    assert coordinates["algorithm"] == "random_valid"
    assert coordinates["buildings"]
    for building in coordinates["buildings"]:
        assert {"x", "y", "rotation_deg"} <= set(building)


def test_row_sweep_orders_actions_by_direction() -> None:
    """Row sweep variants should produce distinct deterministic action orders."""
    env = rule_baselines.create_baseline_env(
        scene_path=Path(_scene_path("scene0_empty_200")),
        use_mock_simulation=True,
        policy_observation_mode="spatial",
        max_observation_dim=200,
    )
    try:
        env.reset(seed=1)
        mask = env.get_action_mask()
        order_a = rule_baselines.ordered_valid_actions(
            env,
            mask,
            direction="x_asc_y_asc",
            offset=0,
        )
        order_b = rule_baselines.ordered_valid_actions(
            env,
            mask,
            direction="x_desc_y_desc",
            offset=0,
        )
    finally:
        env.close()

    assert len(order_a) == int(np.count_nonzero(mask))
    assert len(order_b) == int(np.count_nonzero(mask))
    assert int(order_a[0]) != int(order_b[0])


def test_rank_results_prefers_buildings_then_quality_then_attempt() -> None:
    """Ranking should match the RL inference comparison metric order."""
    ranked = rule_baselines.rank_baseline_results(
        [
            {"attempt": 4, "num_buildings": 3, "quality": 0.9},
            {"attempt": 1, "num_buildings": 4, "quality": 0.1},
            {"attempt": 2, "num_buildings": 4, "quality": 0.3},
            {"attempt": 3, "num_buildings": 4, "quality": 0.3},
        ]
    )

    assert [entry["attempt"] for entry in ranked] == [2, 3, 1, 4]
