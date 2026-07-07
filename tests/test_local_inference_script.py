"""Focused tests for the dedicated local inference script."""

import json
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes

import envs.building_layout_env as building_layout_module
import scripts.run_local_inference as local_inference
from envs.building_layout_env import BuildingLayoutEnv
from scripts.run_local_inference import (
    InferenceRequest,
    annotate_result_validations,
    compute_scene_constraint_summary,
    get_or_create_candidate_vec_env,
    predict_actions_with_greedy_probability,
    rank_results,
    resolve_model_path,
    resolve_output_dir,
    resolve_scene_path,
    serialize_layout_for_summary,
    validate_layout_boundary_clearance,
    validate_layout_geometry,
)
from utils.scene_loader import load_scene
from utils.visualize import (
    SCENE_MASK_BORDER_COLOR,
    SCENE_MASK_BORDER_WIDTH,
    SCENE_MASK_FILL_COLOR,
    visualize_layout_with_quality,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _scene_path(scene_name: str) -> str:
    return str(PROJECT_ROOT / "scenes" / scene_name / "scene.yaml")


def test_resolve_model_path_prefers_best_model_in_directory(tmp_path) -> None:
    """Model-directory resolution should prefer best_model.zip when present."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    best_model_path = model_dir / "best_model.zip"
    best_model_path.write_text("checkpoint", encoding="utf-8")
    (model_dir / "latest_curriculum_graduation.zip").write_text("other", encoding="utf-8")

    resolved = resolve_model_path(model=None, model_dir=str(model_dir))

    assert resolved == best_model_path


def test_resolve_scene_path_falls_back_to_training_config(tmp_path) -> None:
    """Scene resolution should use saved training config when CLI scene is omitted."""
    scene_path = tmp_path / "scene.yaml"
    scene_path.write_text(
        "\n".join(
            [
                'name: "tmp_scene"',
                "site:",
                "  width: 400",
                "  height: 400",
                "obstacles: []",
            ]
        ),
        encoding="utf-8",
    )

    resolved = resolve_scene_path(scene=None, training_config={"scene": str(scene_path)})

    assert resolved == scene_path


def test_resolve_output_dir_uses_scene_label(tmp_path) -> None:
    """Auto output-dir naming should include the target scene folder name."""
    run_dir = tmp_path / "results" / "demo_run"
    model_dir = run_dir / "models"
    scene_dir = tmp_path / "scenes" / "scene_mask_13"
    model_dir.mkdir(parents=True)
    scene_dir.mkdir(parents=True)
    model_path = model_dir / "best_model.zip"
    scene_path = scene_dir / "scene.yaml"
    model_path.write_text("checkpoint", encoding="utf-8")
    scene_path.write_text("name: test\nsite:\n  width: 400\n  height: 400\nobstacles: []\n", encoding="utf-8")

    output_dir = resolve_output_dir(None, model_path=model_path, scene_path=scene_path)

    assert output_dir.parent == run_dir
    assert "scene_mask_13" in output_dir.name


def test_rank_results_orders_by_buildings_then_quality_then_episode() -> None:
    """Ranking should sort by building count first, then score, then episode number."""
    ranked = rank_results(
        [
            {"episode": 9, "quality": 0.73, "num_buildings": 42},
            {"episode": 3, "quality": 0.75, "num_buildings": 39},
            {"episode": 4, "quality": 0.75, "num_buildings": 41},
            {"episode": 2, "quality": 0.75, "num_buildings": 41},
        ]
    )

    assert [entry["episode"] for entry in ranked] == [9, 2, 4, 3]


def test_save_ranked_outputs_uses_best_layout_as_canonical_render(
    tmp_path,
    monkeypatch,
) -> None:
    """Rank-1 output should reuse the canonical best render instead of a duplicate layout_01."""
    request = InferenceRequest(
        model_path=tmp_path / "model.zip",
        scene_path=tmp_path / "scene.yaml",
        output_dir=tmp_path / "outputs",
        candidate_count=2,
        top_k=2,
        batch_size=2,
        seed=42,
        deterministic=True,
        greedy_probability=1.0,
        device="cpu",
        policy_observation_mode="spatial",
        max_observation_dim=400,
        use_shadow_projection=True,
        max_batch_steps=64,
    )
    request.output_dir.mkdir(parents=True, exist_ok=True)
    (request.output_dir / "layout_01.png").write_text("stale", encoding="utf-8")
    (request.output_dir / "final_inference_layout.png").write_text("stale", encoding="utf-8")

    class FakeScene:
        name = "fake_scene"
        obstacles = []
        site_width = 400
        site_height = 400

        def has_boundary(self) -> bool:
            return False

        def has_cutouts(self) -> bool:
            return False

        def get_buildable_mask(self):
            return None

    render_calls = []

    def fake_visualize_layout_with_quality(
        *,
        buildings,
        quality_details,
        sunlight_map,
        obstacles,
        scene_mask,
        save_path,
        title,
        show,
        site_width,
        site_height,
    ) -> None:
        del (
            buildings,
            quality_details,
            sunlight_map,
            obstacles,
            scene_mask,
            title,
            show,
            site_width,
            site_height,
        )
        render_calls.append(Path(save_path).name)
        Path(save_path).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(
        local_inference,
        "compute_scene_constraint_summary",
        lambda scene: {
            "buildable_area_pct": 100.0,
            "center_safe_area_pct": 100.0,
            "boundary_constraint_mode": "none",
        },
    )
    monkeypatch.setattr(
        local_inference,
        "annotate_result_validations",
        lambda request_arg, results_arg: (list(results_arg), []),
    )
    monkeypatch.setattr(
        local_inference,
        "visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )

    results = [
        {
            "episode": 2,
            "buildings": [(20, 20, 0.0)],
            "num_buildings": 1,
            "quality": 0.91,
            "details": {
                "sunlight_score": 0.80,
                "distribution_score": 0.99,
                "combined_score": 0.91,
                "num_buildings": 1,
            },
            "sunlight_grid": np.zeros((4, 4), dtype=np.float32),
            "steps": 1,
            "elapsed_seconds": 0.5,
        },
        {
            "episode": 3,
            "buildings": [(10, 10, 0.0), (50, 50, 0.0)],
            "num_buildings": 2,
            "quality": 0.82,
            "details": {
                "sunlight_score": 0.70,
                "distribution_score": 0.94,
                "combined_score": 0.82,
                "num_buildings": 2,
            },
            "sunlight_grid": np.zeros((4, 4), dtype=np.float32),
            "steps": 2,
            "elapsed_seconds": 1.0,
        },
    ]

    summary = local_inference.save_ranked_outputs(
        request=request,
        scene=FakeScene(),
        results=results,
        elapsed_time_seconds=2.5,
    )

    assert render_calls == ["best_layout.png", "layout_02.png"]
    assert summary["best_layout_episode"] == 3
    assert "best_layout" not in summary
    assert summary["best_layout_path"] == str(request.output_dir / "best_layout.png")
    assert summary["best_layout_coordinates_path"] == str(
        request.output_dir / "best_layout_coordinates.json"
    )
    assert summary["final_layout_path"] == str(request.output_dir / "best_layout.png")
    assert summary["best_result_hit_count"] == 1
    assert summary["best_result_hit_rate"] == 0.5
    assert summary["exact_best_layout_hit_rate"] == 0.5
    assert summary["top_results"][0]["render_path"] == str(request.output_dir / "best_layout.png")
    assert summary["top_results"][1]["render_path"] == str(request.output_dir / "layout_02.png")
    assert "buildings" not in summary["top_results"][0]
    assert "buildings" not in summary["top_results"][1]
    assert all("buildings" not in result for result in summary["all_results"])
    assert all("buildings" not in result for result in summary["valid_results"])
    assert not (request.output_dir / "layout_01.png").exists()
    assert not (request.output_dir / "final_inference_layout.png").exists()
    assert (request.output_dir / "best_layout.png").exists()
    coordinates_payload = json.loads(
        (request.output_dir / "best_layout_coordinates.json").read_text(encoding="utf-8")
    )
    assert coordinates_payload["best_layout_episode"] == 3
    assert coordinates_payload["best_layout_path"] == str(request.output_dir / "best_layout.png")
    assert coordinates_payload["layout_coordinates"] == [[10, 10], [50, 50]]
    assert (request.output_dir / "layout_02.png").exists()


def test_predict_actions_with_greedy_probability_mixes_action_sources(monkeypatch) -> None:
    """Mixed greedy inference should select per-env actions from both policy modes."""
    calls = []

    class FakeModel:
        def predict(self, observations, deterministic, action_masks):
            del observations, action_masks
            calls.append(deterministic)
            if deterministic:
                return np.array([10, 20, 30]), None
            return np.array([1, 2, 3]), None

    monkeypatch.setattr(local_inference.np.random, "random", lambda size: np.array([0.1, 0.9, 0.2]))

    actions = predict_actions_with_greedy_probability(
        FakeModel(),
        observations=np.zeros((3, 4, 4, 4), dtype=np.float32),
        action_masks=np.ones((3, 5), dtype=bool),
        greedy_probability=0.5,
    )

    assert calls == [True, False]
    assert np.array_equal(actions, np.array([10, 2, 30]))


def test_serialize_layout_for_summary_preserves_rotation() -> None:
    """Summary serialization should preserve rotation when a layout uses it."""
    serialized = serialize_layout_for_summary([(10, 20), (30, 40, 90.0)])

    assert serialized == [[10, 20], [30, 40, 90.0]]


def test_serialize_result_omits_candidate_coordinates_when_requested() -> None:
    """Slim summaries should drop non-best candidate coordinates while keeping diagnostics."""
    payload = local_inference.serialize_result(
        {
            "episode": 7,
            "buildings": [(10, 20, 0.0), (30, 40, 90.0)],
            "num_buildings": 2,
            "quality": 0.88,
            "details": {"combined_score": 0.88},
            "steps": 2,
            "elapsed_seconds": 1.25,
            "boundary_clearance_valid": False,
            "boundary_clearance_reason": "scene_mask_violation",
            "boundary_failing_building_index": 2,
            "boundary_failing_building": [30, 40, 90.0],
            "geometry_valid": False,
            "geometry_validation_reason": "overlap",
            "geometry_failing_building_index": 2,
            "geometry_failing_building": [30, 40, 90.0],
        },
        include_layout_coordinates=False,
    )

    assert "buildings" not in payload
    assert "boundary_failing_building" not in payload
    assert "geometry_failing_building" not in payload
    assert payload["boundary_failing_building_index"] == 2
    assert payload["geometry_failing_building_index"] == 2


def test_scene_mask_static_geometry_cache_reuses_exact_mask_across_envs(
    monkeypatch,
) -> None:
    """Fresh masked-scene envs should share the exact static geometry cache."""
    cache = building_layout_module._SCENE_MASK_STATIC_GEOMETRY_CACHE
    cache.clear()
    call_counter = {"count": 0}

    def fake_check(self, x, y, rotation_deg):
        del self, rotation_deg
        call_counter["count"] += 1
        return ((x + y) % 2 == 0), None

    monkeypatch.setattr(
        building_layout_module.BuildingLayoutEnv,
        "_check_placement_validity",
        fake_check,
    )

    env_a = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=_scene_path("scene_mask_13"),
    )
    env_b = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=_scene_path("scene_mask_13"),
    )
    try:
        mask_a = env_a._compute_rotation_static_geometric_mask_with_scene_mask()
        first_call_count = call_counter["count"]
        mask_b = env_b._compute_rotation_static_geometric_mask_with_scene_mask()
    finally:
        env_a.close()
        env_b.close()
        cache.clear()

    assert first_call_count > 0
    assert call_counter["count"] == first_call_count
    assert np.array_equal(mask_a, mask_b)


def test_get_or_create_candidate_vec_env_reuses_runner_for_same_batch_size(tmp_path, monkeypatch) -> None:
    """Inference batching should reuse the same VecEnv for repeated full-size batches."""
    request = InferenceRequest(
        model_path=tmp_path / "model.zip",
        scene_path=Path(_scene_path("scene_mask_13")),
        output_dir=tmp_path / "out",
        candidate_count=5,
        top_k=2,
        batch_size=2,
        seed=42,
        deterministic=False,
        greedy_probability=0.0,
        device="cpu",
        policy_observation_mode="spatial",
        max_observation_dim=400,
        use_shadow_projection=True,
        max_batch_steps=64,
    )
    created = []

    class FakeVecEnv:
        def __init__(self, env_count: int) -> None:
            self.env_count = env_count

    def fake_create_candidate_vec_env(
        request_arg,
        *,
        env_count: int,
        candidate_offset: int,
        run_started_at: float,
    ):
        del request_arg, candidate_offset, run_started_at
        vec_env = FakeVecEnv(env_count)
        created.append(vec_env)
        return vec_env

    monkeypatch.setattr(
        local_inference,
        "create_candidate_vec_env",
        fake_create_candidate_vec_env,
    )

    vec_env_pool = {}
    vec_env_a = get_or_create_candidate_vec_env(
        vec_env_pool,
        request,
        env_count=2,
        candidate_offset=0,
        run_started_at=1.0,
    )
    vec_env_b = get_or_create_candidate_vec_env(
        vec_env_pool,
        request,
        env_count=2,
        candidate_offset=2,
        run_started_at=2.0,
    )
    vec_env_c = get_or_create_candidate_vec_env(
        vec_env_pool,
        request,
        env_count=1,
        candidate_offset=4,
        run_started_at=3.0,
    )

    assert vec_env_a is vec_env_b
    assert vec_env_c is not vec_env_a
    assert [vec_env.env_count for vec_env in created] == [2, 1]


def test_compute_scene_constraint_summary_reports_reduced_center_safe_area() -> None:
    """Masked scenes should report a stricter center-safe area than raw buildable area."""
    scene = load_scene(_scene_path("scene_mask_13"))

    summary = compute_scene_constraint_summary(scene)

    assert summary["buildable_area_pct"] < 100.0
    assert summary["center_safe_area_pct"] < summary["buildable_area_pct"]
    assert summary["boundary_constraint_mode"] == "full_footprint_must_stay_inside_scene_mask"


def test_validate_layout_boundary_clearance_rejects_cutout_overlap() -> None:
    """Boundary validation should reject footprints that intrude into cutout regions."""
    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=_scene_path("scene_mask_13"),
    )
    try:
        validation = validate_layout_boundary_clearance(env, [(100, 280)])
    finally:
        env.close()

    assert validation["valid"] is False
    assert validation["reason"] == "scene_mask_violation"


def test_validate_layout_geometry_accepts_valid_masked_scene_layout() -> None:
    """Geometry validation should accept a footprint that stays inside the masked scene."""
    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=_scene_path("scene_mask_13"),
    )
    try:
        validation = validate_layout_geometry(env, [(200, 200)])
    finally:
        env.close()

    assert validation["valid"] is True
    assert validation["reason"] is None


def test_annotate_result_validations_splits_valid_and_rejected(tmp_path) -> None:
    """Candidate validation should separate valid layouts from boundary-violating ones."""
    request = InferenceRequest(
        model_path=tmp_path / "model.zip",
        scene_path=Path(_scene_path("scene_mask_13")),
        output_dir=tmp_path / "out",
        candidate_count=2,
        top_k=2,
        batch_size=1,
        seed=42,
        deterministic=False,
        greedy_probability=0.0,
        device="cpu",
        policy_observation_mode="spatial",
        max_observation_dim=400,
        use_shadow_projection=True,
        max_batch_steps=64,
    )
    base_result = {
        "quality": 0.5,
        "details": {"combined_score": 0.5},
        "sunlight_grid": None,
        "steps": 1,
        "elapsed_seconds": 0.1,
    }

    valid_results, rejected_results = annotate_result_validations(
        request,
        [
            {"episode": 1, "buildings": [(200, 200)], "num_buildings": 1, **base_result},
            {"episode": 2, "buildings": [(100, 280)], "num_buildings": 1, **base_result},
        ],
    )

    assert [result["episode"] for result in valid_results] == [1]
    assert [result["episode"] for result in rejected_results] == [2]
    assert rejected_results[0]["boundary_clearance_reason"] == "scene_mask_violation"


def test_visualize_layout_with_quality_accepts_scene_mask(tmp_path, monkeypatch) -> None:
    """Masked regions should render as gray overlays with a visible border."""
    scene_mask = np.ones((8, 8), dtype=bool)
    scene_mask[1:3, 1:3] = False
    save_path = tmp_path / "masked_layout.png"
    overlay_calls = []
    contour_calls = []
    original_imshow = Axes.imshow
    original_contour = Axes.contour

    def tracking_imshow(self, image, *args, **kwargs):
        image_array = np.asarray(image)
        if image_array.shape == (8, 8, 4):
            overlay_calls.append(image_array.copy())
        return original_imshow(self, image, *args, **kwargs)

    def tracking_contour(self, *args, **kwargs):
        if args:
            contour_array = np.asarray(args[0])
            if contour_array.shape == (8, 8):
                contour_calls.append(
                    {
                        "array": contour_array.copy(),
                        "levels": kwargs.get("levels"),
                        "colors": kwargs.get("colors"),
                        "linewidths": kwargs.get("linewidths"),
                    }
                )
        return original_contour(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "imshow", tracking_imshow)
    monkeypatch.setattr(Axes, "contour", tracking_contour)

    visualize_layout_with_quality(
        buildings=[(5, 5)],
        quality_details={
            "sunlight_score": 0.8,
            "distribution_score": 0.7,
            "combined_score": 0.75,
            "num_buildings": 1,
        },
        sunlight_map=np.ones((8, 8), dtype=np.float32),
        scene_mask=scene_mask,
        save_path=str(save_path),
        show=False,
        site_width=8,
        site_height=8,
    )

    assert save_path.exists()
    assert len(overlay_calls) == 1
    expected_fill_rgba = np.array(
        mcolors.to_rgba(SCENE_MASK_FILL_COLOR, alpha=1.0),
        dtype=np.float32,
    )
    assert np.allclose(overlay_calls[0][1, 1], expected_fill_rgba)
    assert np.allclose(overlay_calls[0][5, 5], np.zeros(4, dtype=np.float32))
    assert len(contour_calls) == 1
    assert np.array_equal(contour_calls[0]["array"], (~scene_mask).astype(np.float32))
    assert contour_calls[0]["levels"] == [0.5]
    assert contour_calls[0]["colors"] == [SCENE_MASK_BORDER_COLOR]
    assert contour_calls[0]["linewidths"] == SCENE_MASK_BORDER_WIDTH
