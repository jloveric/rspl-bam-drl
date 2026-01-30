"""
Tests for optional rotation action support.
"""
from typing import Tuple

import numpy as np

from envs.building_layout_env import (
    BuildingLayoutEnv,
    BUILDING_WIDTH,
    BUILDING_DEPTH,
    MIN_SPACING_CORNER,
    MIN_SPACING_EW,
    MIN_SPACING_NS,
)


def _make_env(rotation_enabled: bool) -> BuildingLayoutEnv:
    return BuildingLayoutEnv(
        use_mock_simulation=True,
        rotation_enabled=rotation_enabled,
        rotation_min_deg=-45.0,
        rotation_max_deg=45.0,
        rotation_step_deg=5.0,
        rotation_default_deg=0.0,
    )


def _first_valid_action_for_rotation(
    env: BuildingLayoutEnv,
    rotation_idx: int,
) -> Tuple[int, int, int]:
    start = rotation_idx * env.num_positions
    end = start + env.num_positions
    rotation_mask = env.action_mask_1d[start:end]
    valid_positions = np.where(rotation_mask)[0]
    if valid_positions.size == 0:
        raise AssertionError("No valid actions for selected rotation")
    position_idx = int(valid_positions[0])
    action = start + position_idx
    return action, start, position_idx


def test_rotation_disabled_masks_non_default_angles():
    env = _make_env(rotation_enabled=False)
    env.reset(seed=0)

    default_idx = env.default_rotation_index
    for rotation_idx in range(env.num_rotations):
        start = rotation_idx * env.num_positions
        end = start + env.num_positions
        slice_mask = env.action_mask_1d[start:end]
        if rotation_idx == default_idx:
            assert slice_mask.any(), "Default rotation slice should have valid actions"
        else:
            assert not slice_mask.any(), "Non-default rotation slices should be masked"


def test_action_roundtrip_with_rotation():
    env = _make_env(rotation_enabled=True)
    env.reset(seed=1)

    rotation = env.rotation_angles[-1]
    x = env.valid_x_min
    y = env.valid_y_min

    action = env._coords_to_action(x, y, rotation)
    rx, ry, rrot = env._action_to_coords(action)

    assert (rx, ry, rrot) == (x, y, rotation)


def test_rotated_action_updates_buildings_and_grid():
    env = _make_env(rotation_enabled=True)
    env.reset(seed=2)

    rotation_idx = len(env.rotation_angles) - 1
    action, _, _ = _first_valid_action_for_rotation(env, rotation_idx)

    x, y, rotation = env._action_to_coords(action)
    env._place_building(x, y, rotation)

    assert env.buildings[-1] == (x, y, rotation)
    assert env.occupancy_grid[y, x] == 1.0


def test_rotated_ns_spacing_band_rejects_overlap():
    env = _make_env(rotation_enabled=True)
    env.reset(seed=3)

    ex, ey, er = 100, 60, 30.0
    env._place_building(ex, ey, er)
    existing_corners = env._get_rotated_corners(ex, ey, er)
    north_chain, _south_chain = env._get_north_south_chains(existing_corners)
    candidate_center = np.mean(north_chain, axis=0) + np.array(
        [0.0, 0.5 * MIN_SPACING_NS],
        dtype=np.float32,
    )
    cx, cy = int(round(candidate_center[0])), int(round(candidate_center[1]))

    is_valid, reason = env._check_placement_validity(cx, cy, 0.0)
    assert not is_valid
    assert reason == 'insufficient_ns_spacing'


def test_rotated_ew_spacing_band_rejects_overlap():
    env = _make_env(rotation_enabled=True)
    env.reset(seed=4)

    ex, ey, er = 60, 100, -25.0
    env._place_building(ex, ey, er)
    existing_corners = env._get_rotated_corners(ex, ey, er)
    east_chain, _west_chain = env._get_east_west_chains(existing_corners)
    base_center = np.mean(east_chain, axis=0)
    target_center = base_center + np.array([0.5 * MIN_SPACING_EW, 0.0], dtype=np.float32)
    cx, cy = int(round(target_center[0])), int(round(target_center[1]))
    found_spacing_violation = False
    for delta in np.linspace(5.0, MIN_SPACING_EW - 1.0, 6):
        cx = int(round(target_center[0] + delta - (MIN_SPACING_EW / 2.0)))
        cy = int(round(target_center[1]))
        is_valid, reason = env._check_placement_validity(cx, cy, 0.0)
        if not is_valid and reason == 'insufficient_ew_spacing':
            found_spacing_violation = True
            break
    assert found_spacing_violation


def test_rotated_corner_distance_rejects_near_diagonal():
    env = _make_env(rotation_enabled=True)
    env.reset(seed=5)

    ex, ey = 100, 100
    env._place_building(ex, ey, 0.0)

    existing_corners = env._get_rotated_corners(ex, ey, 0.0)
    ne_corner = existing_corners[2]
    offset = 8.0
    candidate_sw = ne_corner + np.array([offset, offset], dtype=np.float32)
    cx = int(round(candidate_sw[0] + (BUILDING_WIDTH / 2.0)))
    cy = int(round(candidate_sw[1] + (BUILDING_DEPTH / 2.0)))

    is_valid, reason = env._check_placement_validity(cx, cy, 0.0)
    assert not is_valid
    assert reason == 'insufficient_corner_spacing'
    assert MIN_SPACING_CORNER > 0.0
