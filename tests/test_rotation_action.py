"""Tests for the fixed zero-degree action semantics."""

import pytest

from envs.building_layout_env import BuildingLayoutEnv


def _make_env() -> BuildingLayoutEnv:
    return BuildingLayoutEnv(use_mock_simulation=True)


def test_action_space_uses_single_zero_degree_rotation() -> None:
    env = _make_env()
    try:
        env.reset(seed=0)
        assert env.rotation_angles == [0.0]
        assert env.num_rotations == 1
        assert env.default_rotation_index == 0
        assert env.total_actions == env.num_positions
        assert env.rotation_allowed_mask.shape == (env.total_actions,)
        assert env.rotation_allowed_mask.all()
    finally:
        env.close()


def test_action_roundtrip_uses_zero_degree_rotation() -> None:
    env = _make_env()
    try:
        env.reset(seed=1)
        x = env.valid_x_min
        y = env.valid_y_min
        action = env._coords_to_action(x, y, 0.0)
        rx, ry, rotation = env._action_to_coords(action)
        assert (rx, ry, rotation) == (x, y, 0.0)
    finally:
        env.close()


def test_nonzero_rotation_is_rejected() -> None:
    env = _make_env()
    try:
        env.reset(seed=2)
        with pytest.raises(ValueError, match="Rotation angle"):
            env._coords_to_action(env.valid_x_min, env.valid_y_min, 5.0)
    finally:
        env.close()
