"""Focused tests for subtractive cutout polygons in 400x400 scene masks."""

from pathlib import Path

from envs.building_layout_env import BuildingLayoutEnv
from utils.scene_loader import Scene, load_scene


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _scene_path(scene_name: str) -> str:
    return str(PROJECT_ROOT / "scenes" / scene_name / "scene.yaml")


def test_single_cutout_scene_masks_removed_center() -> None:
    scene = load_scene(_scene_path("scene_mask_11"))

    assert not scene.has_boundary()
    assert scene.has_cutouts()

    mask = scene.get_buildable_mask()
    assert bool(mask[50, 50])
    assert not bool(mask[200, 200])


def test_single_cutout_scene_env_rejects_removed_center() -> None:
    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=_scene_path("scene_mask_11"),
    )
    try:
        env.reset(seed=11)
        is_valid, reason = env._check_placement_validity(
            200,
            200,
            env.rotation_default_deg,
        )
        assert not is_valid
        assert reason == "scene_mask_violation"

        corner_valid, corner_reason = env._check_placement_validity(
            env.valid_x_min,
            env.valid_y_min,
            env.rotation_default_deg,
        )
        assert corner_valid, corner_reason
    finally:
        env.close()


def test_dual_cutout_scene_blocks_both_holes() -> None:
    scene = load_scene(_scene_path("scene_mask_13"))
    mask = scene.get_buildable_mask()

    assert not bool(mask[280, 100])
    assert not bool(mask[100, 280])
    assert bool(mask[200, 200])


def test_large_single_cutout_scene_masks_larger_removed_center() -> None:
    scene = load_scene(_scene_path("scene_mask_12"))
    mask = scene.get_buildable_mask()

    assert bool(mask[100, 100])
    assert not bool(mask[200, 200])
    assert not bool(mask[150, 150])


def test_diagonal_cutout_scene_blocks_slanted_strip() -> None:
    scene = load_scene(_scene_path("scene_mask_14"))
    mask = scene.get_buildable_mask()

    assert not bool(mask[200, 200])
    assert bool(mask[200, 80])


def test_horizontal_diagonal_cutout_scene_blocks_slanted_strip() -> None:
    scene = load_scene(_scene_path("scene_mask_15"))
    mask = scene.get_buildable_mask()

    assert not bool(mask[200, 200])
    assert bool(mask[80, 80])


def test_boundary_and_cutout_masks_combine_correctly() -> None:
    scene = Scene(
        name="combined_mask",
        site_width=400,
        site_height=400,
        boundary=[
            [0.0, 0.0],
            [250.0, 0.0],
            [250.0, 150.0],
            [400.0, 150.0],
            [400.0, 400.0],
            [0.0, 400.0],
        ],
        cutouts=[
            [
                [150.0, 150.0],
                [250.0, 150.0],
                [250.0, 250.0],
                [150.0, 250.0],
            ]
        ],
    )
    mask = scene.get_buildable_mask()

    assert bool(mask[100, 100])
    assert not bool(mask[50, 350])
    assert not bool(mask[200, 200])
