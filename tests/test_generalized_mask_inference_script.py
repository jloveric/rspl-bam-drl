"""Focused tests for the generalized masked-scene inference sweep script."""

import json
from pathlib import Path

import scripts.run_generalized_mask_inference as masked_sweep


def test_discover_masked_scene_paths_sorts_numeric_suffix(tmp_path) -> None:
    """Masked scenes should be discovered in numeric order by suffix."""
    scenes_dir = tmp_path / "scenes"
    for scene_name in ("scene_mask_10", "scene_mask_02", "scene_mask_01", "scene_other"):
        scene_dir = scenes_dir / scene_name
        scene_dir.mkdir(parents=True)
        (scene_dir / "scene.yaml").write_text("name: test\nsite:\n  width: 10\n  height: 10\nobstacles: []\n", encoding="utf-8")

    discovered = masked_sweep.discover_masked_scene_paths(
        scenes_dir,
        scene_glob="scene_mask_*",
    )

    assert [path.parent.name for path in discovered] == [
        "scene_mask_01",
        "scene_mask_02",
        "scene_mask_10",
    ]


def test_compute_best_result_hit_stats_uses_best_placement_count() -> None:
    """Optimal hit rate should track best placement count, not exact layout recurrence."""
    summary = {
        "candidate_layouts": 5,
        "best_num_buildings": 2,
        "best_layout": [[20, 30, 0.0], [10, 15, 0.0]],
        "valid_results": [
            {"num_buildings": 2, "buildings": [[10, 15, 0.0], [20, 30, 0.0]]},
            {"num_buildings": 2, "buildings": [[20, 30, 0.0], [10, 15, 0.0]]},
            {"num_buildings": 2, "buildings": [[20, 30, 0.0], [11, 15, 0.0]]},
        ],
    }

    hit_stats = masked_sweep.compute_best_result_hit_stats(summary)

    assert hit_stats["best_result_hit_count"] == 3
    assert hit_stats["best_result_hit_rate"] == 0.6
    assert hit_stats["best_result_valid_only_hit_rate"] == 1.0
    assert hit_stats["best_result_match_basis"] == "best_num_buildings"
    assert hit_stats["exact_best_layout_hit_count"] == 2
    assert hit_stats["exact_best_layout_hit_rate"] == 0.4
    assert hit_stats["exact_best_layout_valid_only_hit_rate"] == (2.0 / 3.0)


def test_compute_best_result_hit_stats_handles_empty_best_layout() -> None:
    """A valid zero-building best result should still report its hit rate."""
    summary = {
        "candidate_layouts": 4,
        "best_num_buildings": 0,
        "best_layout": [],
        "valid_results": [
            {"num_buildings": 0, "buildings": []},
            {"num_buildings": 0, "buildings": []},
            {"num_buildings": 1, "buildings": [[10, 10, 0.0]]},
        ],
    }

    hit_stats = masked_sweep.compute_best_result_hit_stats(summary)

    assert hit_stats["best_result_hit_count"] == 2
    assert hit_stats["best_result_hit_rate"] == 0.5
    assert hit_stats["best_result_valid_only_hit_rate"] == (2.0 / 3.0)
    assert hit_stats["exact_best_layout_hit_count"] == 2
    assert hit_stats["exact_best_layout_hit_rate"] == 0.5


def test_compute_best_result_hit_stats_prefers_precomputed_summary_fields() -> None:
    """Slim per-scene summaries should reuse precomputed hit-rate fields."""
    summary = {
        "candidate_layouts": 100,
        "best_num_buildings": 34,
        "best_layout": [[10, 10, 0.0]],
        "valid_results": [{"num_buildings": 34}, {"num_buildings": 33}],
        "best_result_hit_count": 18,
        "best_result_hit_rate": 0.18,
        "best_result_valid_only_hit_rate": 0.18,
        "best_result_match_basis": "best_num_buildings",
        "exact_best_layout_hit_count": 1,
        "exact_best_layout_hit_rate": 0.01,
        "exact_best_layout_valid_only_hit_rate": 0.01,
        "exact_best_layout_match_basis": "exact_normalized_layout",
    }

    hit_stats = masked_sweep.compute_best_result_hit_stats(summary)

    assert hit_stats["best_result_hit_count"] == 18
    assert hit_stats["best_result_hit_rate"] == 0.18
    assert hit_stats["exact_best_layout_hit_rate"] == 0.01


def test_compute_best_result_hit_stats_recomputes_exact_rate_when_only_primary_fields_exist() -> None:
    """Partial precomputed summaries should still recover exact-layout repeat from layouts."""
    summary = {
        "candidate_layouts": 5,
        "best_num_buildings": 2,
        "best_layout": [[20, 30, 0.0], [10, 15, 0.0]],
        "valid_results": [
            {"num_buildings": 2, "buildings": [[10, 15, 0.0], [20, 30, 0.0]]},
            {"num_buildings": 2, "buildings": [[20, 30, 0.0], [11, 15, 0.0]]},
            {"num_buildings": 1, "buildings": [[20, 30, 0.0]]},
        ],
        "best_result_hit_count": 2,
        "best_result_hit_rate": 0.4,
        "best_result_valid_only_hit_rate": (2.0 / 3.0),
        "best_result_match_basis": "best_num_buildings",
    }

    hit_stats = masked_sweep.compute_best_result_hit_stats(summary)

    assert hit_stats["best_result_hit_count"] == 2
    assert hit_stats["best_result_hit_rate"] == 0.4
    assert hit_stats["exact_best_layout_hit_count"] == 1
    assert hit_stats["exact_best_layout_hit_rate"] == 0.2
    assert hit_stats["exact_best_layout_valid_only_hit_rate"] == (1.0 / 3.0)


def test_build_scenario_summary_preserves_legacy_best_layout_when_no_coordinate_json() -> None:
    """Legacy per-scene summaries should still expose embedded best-layout coordinates."""
    scenario = masked_sweep.build_scenario_summary(
        scene_path=Path("/tmp/scene_mask_01/scene.yaml"),
        inference_summary={
            "scene_name": "mask_scene_01",
            "candidate_layouts": 10,
            "valid_candidate_layouts": 10,
            "rejected_candidate_layouts": 0,
            "best_quality": 0.8,
            "best_num_buildings": 12,
            "best_layout_episode": 4,
            "best_layout": [[10, 10, 0.0]],
            "best_details": {"combined_score": 0.8},
            "scene_constraints": {},
            "best_layout_path": "/tmp/best_layout.png",
            "summary_path": "/tmp/layouts_summary.json",
            "greedy_probability": 0.2,
            "average_inference_time_per_candidate_seconds": 0.7,
            "elapsed_time_seconds": 7.0,
            "policy_observation_mode": "spatial",
            "max_observation_dim": 200,
            "valid_results": [{"num_buildings": 12, "buildings": [[10, 10, 0.0]]}],
        },
    )

    assert scenario["best_layout_coordinates_path"] is None
    assert scenario["best_layout"] == [[10, 10, 0.0]]


def test_select_overall_best_scenario_prefers_more_buildings_before_quality() -> None:
    """Overall best should prefer placement count before quality."""
    overall_best = masked_sweep.select_overall_best_scenario(
        [
            {
                "scene_name": "mask_scene_a",
                "best_num_buildings": 10,
                "best_quality": 0.95,
                "best_result_hit_rate": 0.5,
            },
            {
                "scene_name": "mask_scene_b",
                "best_num_buildings": 11,
                "best_quality": 0.70,
                "best_result_hit_rate": 0.2,
            },
        ]
    )

    assert overall_best["scene_name"] == "mask_scene_b"


def test_run_masked_generalization_sweep_writes_aggregate_summary(
    tmp_path,
    monkeypatch,
) -> None:
    """The masked sweep should aggregate per-scene summaries and select the overall best."""
    model_path = tmp_path / "best_model.zip"
    model_path.write_text("checkpoint", encoding="utf-8")
    output_dir = tmp_path / "masked_sweep_output"
    scene_paths = []
    for scene_name in ("scene_mask_01", "scene_mask_02"):
        scene_dir = tmp_path / "scenes" / scene_name
        scene_dir.mkdir(parents=True)
        scene_path = scene_dir / "scene.yaml"
        scene_path.write_text(
            "name: test\nsite:\n  width: 10\n  height: 10\nobstacles: []\n",
            encoding="utf-8",
        )
        scene_paths.append(scene_path)

    def fake_run_inference(request: masked_sweep.InferenceRequest) -> dict:
        scene_label = request.scene_path.parent.name
        if scene_label == "scene_mask_01":
            valid_results = [
                {"num_buildings": 12},
                {"num_buildings": 12},
                {"num_buildings": 12},
            ]
            best_quality = 0.81
            best_num_buildings = 12
            best_hit_count = 3
            best_hit_rate = 0.75
            exact_hit_count = 2
            exact_hit_rate = 0.5
        else:
            valid_results = [
                {"num_buildings": 14},
                {"num_buildings": 14},
            ]
            best_quality = 0.9
            best_num_buildings = 14
            best_hit_count = 2
            best_hit_rate = 0.5
            exact_hit_count = 1
            exact_hit_rate = 0.25

        request.output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = request.output_dir / "layouts_summary.json"
        coordinates_path = request.output_dir / "best_layout_coordinates.json"
        summary_path.write_text("{}", encoding="utf-8")
        if scene_label == "scene_mask_01":
            coordinates_payload = {
                "layout_coordinates": [[10, 10]],
                "best_layout_path": str(request.output_dir / "best_layout.png"),
            }
        else:
            coordinates_payload = {
                "layout_coordinates": [[30, 30], [40, 40]],
                "best_layout_path": str(request.output_dir / "best_layout.png"),
            }
        coordinates_path.write_text(json.dumps(coordinates_payload), encoding="utf-8")
        return {
            "scene_name": scene_label,
            "candidate_layouts": request.candidate_count,
            "valid_candidate_layouts": len(valid_results),
            "rejected_candidate_layouts": request.candidate_count - len(valid_results),
            "best_quality": best_quality,
            "best_num_buildings": best_num_buildings,
            "best_layout_episode": 1,
            "best_layout_coordinates_path": str(coordinates_path),
            "best_details": {"combined_score": best_quality, "num_buildings": best_num_buildings},
            "scene_constraints": {"buildable_area_pct": 90.0},
            "best_layout_path": str(request.output_dir / "best_layout.png"),
            "summary_path": str(summary_path),
            "greedy_probability": request.greedy_probability,
            "average_inference_time_per_candidate_seconds": 1.25,
            "elapsed_time_seconds": 5.0,
            "policy_observation_mode": "spatial",
            "max_observation_dim": 200,
            "valid_results": valid_results,
            "best_result_hit_count": best_hit_count,
            "best_result_hit_rate": best_hit_rate,
            "best_result_valid_only_hit_rate": 1.0,
            "best_result_match_basis": "best_num_buildings",
            "exact_best_layout_hit_count": exact_hit_count,
            "exact_best_layout_hit_rate": exact_hit_rate,
            "exact_best_layout_valid_only_hit_rate": exact_hit_rate,
            "exact_best_layout_match_basis": "exact_normalized_layout",
        }

    monkeypatch.setattr(masked_sweep, "run_inference", fake_run_inference)

    request = masked_sweep.MaskedSweepRequest(
        model_path=model_path,
        output_dir=output_dir,
        scene_paths=scene_paths,
        candidate_count=4,
        top_k=1,
        batch_size=2,
        seed=42,
        deterministic=False,
        greedy_probability=0.3,
        device="cpu",
        policy_observation_mode="spatial",
        max_observation_dim=200,
        use_shadow_projection=True,
        max_batch_steps=64,
    )

    summary = masked_sweep.run_masked_generalization_sweep(request)

    assert summary["overall_best_scenario"]["scene_name"] == "scene_mask_02"
    assert summary["overall_best_scenario"]["best_quality"] == 0.9
    assert summary["scenario_results"][0]["best_result_hit_count"] == 3
    assert summary["scenario_results"][0]["best_result_hit_rate"] == 0.75
    assert summary["scenario_results"][0]["exact_best_layout_hit_rate"] == 0.5
    assert summary["scenario_results"][1]["best_result_hit_count"] == 2
    assert summary["scenario_results"][1]["best_result_hit_rate"] == 0.5
    assert summary["scenario_results"][1]["exact_best_layout_hit_rate"] == 0.25
    assert summary["greedy_probability"] == 0.3
    assert summary["policy_observation_mode"] == "spatial"
    assert summary["max_observation_dim"] == 200
    assert summary["best_result_match_basis"] == "best_num_buildings"
    assert summary["exact_best_layout_match_basis"] == "exact_normalized_layout"

    summary_path = Path(summary["summary_path"])
    assert summary_path.exists()
    report_path = Path(summary["report_path"])
    assert report_path.exists()
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["overall_best_scenario"]["scene_name"] == "scene_mask_02"
    assert loaded_summary["scenario_results"][0]["best_result_hit_rate"] == 0.75
    assert loaded_summary["scenario_results"][0]["exact_best_layout_hit_rate"] == 0.5
    assert loaded_summary["summary_path"] == str(summary_path)
    assert loaded_summary["report_path"] == str(report_path)
    report_text = report_path.read_text(encoding="utf-8")
    assert "| Scene | Best Placements | Best Quality |" in report_text
    assert "scene_mask_02" in report_text
    assert "Best-Placement Hit Rate" in report_text
    assert "Exact-layout repeat rate" in report_text
    assert "Best-layout coordinates JSON" in report_text
    assert "Rotation (deg)" not in report_text
    assert "| # | Center X | Center Y |" in report_text
    assert "| 1 | 30 | 30 |" in report_text
