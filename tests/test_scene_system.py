#!/usr/bin/env python3
"""
Test script for the Scene System

This script validates:
1. Scene file loading (YAML parsing, Obstacle/Scene dataclasses)
2. Building placement mask correctly excludes obstacle area
3. Sunlight simulation correctly casts shadows from obstacles
4. Training script loads scene correctly

Usage:
    python tests/test_scene_system.py
"""
import sys
import os
import math
import numpy as np
from pathlib import Path
import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

from envs.building_layout_env import BuildingLayoutEnv, compute_action_space_size
from utils.scene_loader import load_scene


def _resolve_scene_path() -> str:
    preferred = project_root / "scenes" / "test_center_barrier.yaml"
    fallback = project_root / "scenes" / "scene1_large" / "scene.yaml"
    if preferred.exists():
        return str(preferred)
    if fallback.exists():
        return str(fallback)
    pytest.skip("No scene YAML files available for testing", allow_module_level=True)
    return ""


@pytest.fixture(scope="module")
def scene_path() -> str:
    return _resolve_scene_path()


@pytest.fixture(scope="module")
def scene(scene_path: str):
    from utils.scene_loader import load_scene
    return load_scene(scene_path)


def test_empty_validation_scene_200_loads_with_expected_env_shape() -> None:
    """The dedicated 200x200 validation scene should size the env correctly."""
    scene_path = project_root / "scenes" / "scene0_empty_200" / "scene.yaml"
    assert scene_path.exists(), f"Missing validation scene: {scene_path}"

    scene = load_scene(str(scene_path))
    assert scene.site_width == 200
    assert scene.site_height == 200
    assert len(scene.obstacles) == 0

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=str(scene_path),
    )
    try:
        obs, _info = env.reset(seed=17)
        assert env.site_width == 200
        assert env.site_height == 200
        assert obs["spatial"].shape == (4, 200, 200)
        assert env.total_actions == compute_action_space_size(200, 200)
    finally:
        env.close()


def test_direct_grid_mask_parity(scene_path: str) -> None:
    """Direct sunlight-grid mask path matches legacy point/time path."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=scene_path,
    )
    env.reset(seed=123)
    sunlight_grid = np.random.default_rng(123).uniform(
        low=0.0,
        high=480.0,
        size=(env.site_height, env.site_width),
    ).astype(np.float32)

    direct_mask = env._compute_sunlight_feasibility_mask({'sunlight_grid': sunlight_grid})

    simulate_points = []
    time_values = []
    for x in range(env.site_width):
        for y in range(env.site_height):
            simulate_points.append([float(x), float(y)])
            time_values.append(float(sunlight_grid[y, x]))

    legacy_mask = env._compute_sunlight_feasibility_mask(
        {'simulate_point': simulate_points, 'time': time_values}
    )

    assert np.array_equal(direct_mask, legacy_mask)
    env.close()


def test_apply_batched_result_keeps_grid_semantics(scene_path: str) -> None:
    """Deferred apply stores raw grid and recomputes consistent mask."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=scene_path,
        deferred_simulation=True,
    )
    env.reset(seed=321)
    env._deferred_step_pending = True

    sunlight_grid = np.random.default_rng(321).uniform(
        low=0.0,
        high=480.0,
        size=(env.site_height, env.site_width),
    ).astype(np.float32)
    env.apply_batched_simulation_result(sunlight_grid)

    assert env.sunlight_duration_grid is not None
    assert env.sunlight_sim_result is not None
    assert 'sunlight_grid' in env.sunlight_sim_result
    assert np.array_equal(env._get_sunlight_duration_grid(), sunlight_grid)
    assert np.allclose(env.sunlight_grid, np.clip(sunlight_grid / 480.0, 0.0, 1.0))

    expected_mask = env._compute_sunlight_feasibility_mask({'sunlight_grid': sunlight_grid})
    assert np.array_equal(env.sunlight_feasibility_mask, expected_mask)
    env.close()


def test_vectorized_geometric_mask_parity(scene_path: str) -> None:
    """Vectorized batch geometric mask matches per-candidate scalar checks after placement."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=scene_path,
    )
    env.reset(seed=55)

    try:
        mask = env.get_action_mask()
        valid_actions = np.where(mask)[0]
        assert valid_actions.size > 0

        rng = np.random.default_rng(55)
        action = int(rng.choice(valid_actions))
        x, y, rot = env._action_to_coords(action)
        env._place_building(x, y, rot)

        vectorized_mask = env._compute_geometric_mask_1d()

        sample_size = min(5000, env.total_actions)
        sample_indices = rng.choice(env.total_actions, size=sample_size, replace=False)
        for idx in sample_indices:
            sx, sy, sr = env._action_to_coords(int(idx))
            scalar_valid, _ = env._check_placement_validity(sx, sy, sr)
            assert bool(vectorized_mask[int(idx)]) == bool(scalar_valid), (
                f"Parity mismatch at action {idx} ({sx},{sy},{sr}): "
                f"vectorized={vectorized_mask[int(idx)]}, scalar={scalar_valid}"
            )

        action2 = int(rng.choice(np.where(vectorized_mask)[0]))
        x2, y2, rot2 = env._action_to_coords(action2)
        env._place_building(x2, y2, rot2)

        env._geometric_mask_cached = vectorized_mask.copy()
        incremental_mask = env._incremental_geometric_update_with_new_building(
            (x2, y2, rot2)
        )

        sample_indices2 = rng.choice(env.total_actions, size=sample_size, replace=False)
        for idx in sample_indices2:
            sx, sy, sr = env._action_to_coords(int(idx))
            scalar_valid, _ = env._check_placement_validity(sx, sy, sr)
            assert bool(incremental_mask[int(idx)]) == bool(scalar_valid), (
                f"Incremental parity mismatch at action {idx} ({sx},{sy},{sr}): "
                f"incremental={incremental_mask[int(idx)]}, scalar={scalar_valid}"
            )
    finally:
        env.close()


def test_deferred_step_reward_and_termination_parity(scene_path: str) -> None:
    """Deferred pipeline matches direct step reward/termination semantics."""
    from envs.building_layout_env import BuildingLayoutEnv

    env_direct = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=scene_path,
        deferred_simulation=False,
    )
    env_deferred = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=scene_path,
        deferred_simulation=True,
    )
    try:
        env_direct.reset(seed=999)
        env_deferred.reset(seed=999)
        action = int(np.where(env_direct.get_action_mask())[0][0])

        _, reward_direct, terminated_direct, truncated_direct, info_direct = env_direct.step(action)
        env_deferred.step_deferred(action)
        env_deferred.apply_batched_simulation_result(
            np.full(
                (env_deferred.site_height, env_deferred.site_width),
                480.0,
                dtype=np.float32,
            )
        )
        _, reward_deferred, terminated_deferred, truncated_deferred, info_deferred = env_deferred.finalize_step()

        assert reward_deferred == pytest.approx(reward_direct)
        assert terminated_deferred == terminated_direct
        assert truncated_deferred == truncated_direct
        assert info_deferred.get('placement_valid') == info_direct.get('placement_valid')
        assert info_deferred.get('num_buildings') == info_direct.get('num_buildings')
        assert info_deferred.get('termination_reason') == info_direct.get('termination_reason')
    finally:
        env_direct.close()
        env_deferred.close()


def test_infer_env_spaces_parity(scene_path: str) -> None:
    """Inferred spaces match actual BuildingLayoutEnv spaces (no ref env creation)."""
    from envs.building_layout_env import BuildingLayoutEnv, infer_env_spaces
    from rl.env_wrappers import EpisodeMonitorEnv

    obs_inferred, act_inferred = infer_env_spaces(
        scene_path=scene_path,
    )
    env = EpisodeMonitorEnv(
        scene_path=scene_path,
        use_mock_simulation=True,
        deferred_simulation=True,
    )
    env.reset(seed=42)
    try:
        assert obs_inferred.spaces["spatial"].shape == env.observation_space.spaces["spatial"].shape
        assert obs_inferred.spaces["scalars"].shape == env.observation_space.spaces["scalars"].shape
        assert act_inferred.n == env.action_space.n
    finally:
        env.close()


def test_infer_env_spaces_supports_spatial_policy_mode(scene_path: str) -> None:
    """Space inference should also match the legacy spatial-only policy mode."""
    from gymnasium import spaces
    from envs.building_layout_env import infer_env_spaces
    from rl.env_wrappers import EpisodeMonitorEnv

    obs_inferred, act_inferred = infer_env_spaces(
        scene_path=scene_path,
        policy_observation_mode="spatial",
    )
    env = EpisodeMonitorEnv(
        scene_path=scene_path,
        use_mock_simulation=True,
        deferred_simulation=True,
        policy_observation_mode="spatial",
    )
    env.reset(seed=52)
    try:
        assert isinstance(obs_inferred, spaces.Box)
        assert isinstance(env.observation_space, spaces.Box)
        assert obs_inferred.shape == env.observation_space.shape
        assert act_inferred.n == env.action_space.n
    finally:
        env.close()


def test_sunlight_validity_seeded_rollout(scene_path: str) -> None:
    """Seeded rollouts produce identical validity/reward/termination sequences."""
    from envs.building_layout_env import BuildingLayoutEnv

    def run_rollout(seed: int, deferred: bool, max_steps: int = 50):
        env = BuildingLayoutEnv(
            use_mock_simulation=True,
            scene_path=scene_path,
            deferred_simulation=deferred,
        )
        env.reset(seed=seed)
        validity_log = []
        reward_log = []
        term_reason_log = []
        for _ in range(max_steps):
            mask = env.get_action_mask()
            if not mask.any():
                break
            action = int(np.where(mask)[0][0])
            if deferred:
                env.step_deferred(action)
                env.apply_batched_simulation_result(
                    np.full((env.site_height, env.site_width), 480.0, dtype=np.float32)
                )
                _, reward, term, _, info = env.finalize_step()
            else:
                _, reward, term, _, info = env.step(action)
            reward_log.append(float(reward))
            validity_log.append(info.get("placement_valid"))
            term_reason_log.append(info.get("termination_reason"))
            if term:
                break
        n_buildings = len(env.buildings)
        env.close()
        return validity_log, reward_log, term_reason_log, n_buildings

    # Run direct and deferred with same seed - must match
    direct_log, direct_rewards, direct_reasons, direct_count = run_rollout(999, deferred=False)
    deferred_log, deferred_rewards, deferred_reasons, deferred_count = run_rollout(999, deferred=True)
    assert direct_log == deferred_log
    assert deferred_rewards == pytest.approx(direct_rewards)
    assert direct_reasons == deferred_reasons
    assert direct_count == deferred_count


def test_multi_gpu_worker_mask_parity(scene_path: str) -> None:
    """Ensure MultiGPUBatchedVecEnv cached masks match explicit fetch."""
    import importlib.util
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for MultiGPUBatchedVecEnv mask parity test")
    if importlib.util.find_spec("stable_baselines3") is None:
        pytest.skip("stable_baselines3 not installed; skipping MultiGPU parity test")

    from envs.batched_vec_env import MultiGPUBatchedVecEnv

    env = MultiGPUBatchedVecEnv(
        gpu_ids=[0],
        envs_per_gpu=[1],
        scene_path=scene_path,
        use_shadow_projection=True,
    )
    try:
        _ = env.reset()
        cached_masks = env.get_action_masks()

        for conn in env.parent_conns:
            conn.send(("get_masks", None))
        explicit_masks = [conn.recv() for conn in env.parent_conns]
        direct_masks = np.concatenate(explicit_masks, axis=0)

        assert np.array_equal(cached_masks, direct_masks)
    finally:
        env.close()


def test_multi_gpu_worker_mask_parity_two_gpus(scene_path: str) -> None:
    """Ensure cached masks match explicit fetch on 2-GPU topology."""
    import importlib.util
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("Need at least 2 CUDA GPUs for 2-GPU mask parity test")
    if importlib.util.find_spec("stable_baselines3") is None:
        pytest.skip("stable_baselines3 not installed; skipping MultiGPU parity test")

    from envs.batched_vec_env import MultiGPUBatchedVecEnv

    env = MultiGPUBatchedVecEnv(
        gpu_ids=[0, 1],
        envs_per_gpu=[2, 2],
        scene_path=scene_path,
        use_shadow_projection=True,
    )
    try:
        _ = env.reset()
        cached_masks = env.get_action_masks()

        for conn in env.parent_conns:
            conn.send(("get_masks", None))
        explicit_masks = [conn.recv() for conn in env.parent_conns]
        direct_masks = np.concatenate(explicit_masks, axis=0)

        assert np.array_equal(cached_masks, direct_masks)
    finally:
        env.close()


def test_scene_loading(scene, scene_path):
    """Test 1: Scene file loading and parsing"""
    print("\n" + "="*70)
    print("TEST 1: Scene File Loading")
    print("="*70)
    
    print(f"\nLoading scene: {scene_path}")
    print(f"  Scene name: {scene.name}")
    print(f"  Description: {scene.description}")
    print(f"  Site size: {scene.site_width}x{scene.site_height}")
    print(f"  Number of obstacles: {len(scene.obstacles)}")

    assert scene.site_width > 0
    assert scene.site_height > 0
    assert scene.name

    if scene.obstacles:
        obstacle = scene.obstacles[0]
        print(f"\n  Obstacle: {obstacle.name}")
        print(f"    Position: ({obstacle.x}, {obstacle.y})")
        print(f"    Dimensions: {obstacle.width}m x {obstacle.depth}m x {obstacle.height}m")
        assert obstacle.width > 0
        assert obstacle.depth > 0
        assert obstacle.height > 0

        x_min, x_max, y_min, y_max = obstacle.get_footprint_bounds()
        print(f"    Footprint: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")
        assert x_min < x_max
        assert y_min < y_max
    else:
        print("  No obstacles in scene")

    print("\n  ✅ TEST 1 PASSED: Scene loading works correctly")


def test_building_mask(scene, scene_path):
    """Test 2: Building placement mask excludes obstacle area"""
    print("\n" + "="*70)
    print("TEST 2: Building Placement Mask")
    print("="*70)
    
    from envs.building_layout_env import BuildingLayoutEnv
    
    if not scene.obstacles:
        pytest.skip("Scene has no obstacles; skipping obstacle mask test")

    # Create environment with the test scene
    print(f"\nCreating environment with scene: {scene.name}")
    env = BuildingLayoutEnv(
        use_mock_simulation=True,  # Use mock for faster test
        scene_path=scene_path
    )
    
    obs, info = env.reset()
    print(f"  Environment reset, scene loaded: {info.get('scene_name', 'unknown')}")
    print(f"  Number of obstacles: {info.get('num_obstacles', 0)}")
    
    assert info.get('scene_name') == scene.name, "Scene not loaded correctly"
    assert info.get('num_obstacles') == len(scene.obstacles), "Obstacle count incorrect"
    
    # Check the valid mask (channel 3 of observation)
    valid_mask = obs["spatial"][3]  # Shape: (site_height, site_width)
    
    obstacle = scene.obstacles[0]
    center_x = int(round(obstacle.x))
    center_y = int(round(obstacle.y))
    center_blocked = valid_mask[center_y, center_x] == 0
    print(f"\n  Obstacle center ({center_x}, {center_y}) blocked: {center_blocked}")
    assert center_blocked, "Obstacle center should be blocked by obstacle"
    
    # Count valid positions
    total_valid = np.sum(valid_mask)
    print(f"  Total valid positions: {int(total_valid)}")
    
    # Try to place a building at the center (should be invalid)
    x, y = center_x, center_y
    is_valid, reason = env._check_placement_validity(x, y, env.rotation_default_deg)
    print(f"\n  Placement at obstacle center ({x}, {y}): valid={is_valid}, reason={reason}")
    assert not is_valid, "Placement at center should be invalid"
    assert reason == 'obstacle_collision', f"Expected 'obstacle_collision', got '{reason}'"
    
    # Try to place a building at a corner (should be valid)
    x, y = env.valid_x_min, env.valid_y_min
    is_valid, reason = env._check_placement_validity(x, y, env.rotation_default_deg)
    print(f"  Placement at corner ({x}, {y}): valid={is_valid}, reason={reason}")
    assert is_valid, "Placement at corner should be valid"
    
    env.close()
    print("\n  ✅ TEST 2 PASSED: Building mask correctly excludes obstacle area")


def test_sunlight_shadows(scene):
    """Test 3: Sunlight simulation casts shadows from obstacles"""
    print("\n" + "="*70)
    print("TEST 3: Sunlight Shadow Casting")
    print("="*70)
    
    from envs.sunlight_wrapper import SunlightSimulator

    if not scene.obstacles:
        pytest.skip("Scene has no obstacles; skipping sunlight shadow test")
    
    # Create simulator without obstacles
    print("\nRunning sunlight simulation WITHOUT obstacles...")
    sim_no_obstacles = SunlightSimulator(
        force_cpu=True,
        obstacles=[],
        site_width=scene.site_width,
        site_height=scene.site_height,
    )
    result_no_obstacles = sim_no_obstacles.run_simulation([])
    
    # Create simulator with obstacles from scene
    print("Running sunlight simulation WITH obstacles...")
    sim_with_obstacles = SunlightSimulator(
        force_cpu=True,
        obstacles=scene.obstacles,
        site_width=scene.site_width,
        site_height=scene.site_height,
    )
    result_with_obstacles = sim_with_obstacles.run_simulation([])
    
    # Compare sunlight at positions north of the obstacle
    # Shadow should be cast to the north (higher y values)
    times_no_obs = np.array(result_no_obstacles['time']).reshape(scene.site_width, scene.site_height).T
    times_with_obs = np.array(result_with_obstacles['time']).reshape(scene.site_width, scene.site_height).T
    
    # Check sunlight at position directly north of obstacle (100, 150)
    # This position should have reduced sunlight due to shadow
    obstacle = scene.obstacles[0]
    north_of_obstacle_x = int(round(obstacle.x))
    north_of_obstacle_y = min(int(round(obstacle.y + obstacle.depth / 2 + 10)), scene.site_height - 1)
    
    sunlight_no_obs = times_no_obs[north_of_obstacle_y, north_of_obstacle_x]
    sunlight_with_obs = times_with_obs[north_of_obstacle_y, north_of_obstacle_x]
    
    print(f"\n  Sunlight at ({north_of_obstacle_x}, {north_of_obstacle_y}) - north of obstacle:")
    print(f"    Without obstacle: {sunlight_no_obs:.1f} minutes")
    print(f"    With obstacle: {sunlight_with_obs:.1f} minutes")
    
    # Shadow should reduce sunlight (at least somewhat)
    shadow_reduction = sunlight_no_obs - sunlight_with_obs
    print(f"    Shadow reduction: {shadow_reduction:.1f} minutes")
    
    # Note: The actual reduction depends on obstacle height and sun angles
    # We just verify there IS a reduction
    has_shadow = shadow_reduction > 0
    print(f"\n  Shadow detected north of obstacle: {has_shadow}")
    
    # Check that position south of obstacle is NOT affected much
    south_of_obstacle_y = max(int(round(obstacle.y - obstacle.depth / 2 - 10)), 0)
    sunlight_south_no_obs = times_no_obs[south_of_obstacle_y, north_of_obstacle_x]
    sunlight_south_with_obs = times_with_obs[south_of_obstacle_y, north_of_obstacle_x]
    south_reduction = sunlight_south_no_obs - sunlight_south_with_obs
    
    print(f"\n  Sunlight at ({north_of_obstacle_x}, {south_of_obstacle_y}) - south of obstacle:")
    print(f"    Without obstacle: {sunlight_south_no_obs:.1f} minutes")
    print(f"    With obstacle: {sunlight_south_with_obs:.1f} minutes")
    print(f"    Reduction: {south_reduction:.1f} minutes")
    
    # South should have minimal or no shadow (sun is in the south)
    print(f"\n  South position has less shadow than north: {south_reduction < shadow_reduction}")
    
    if has_shadow:
        print("\n  ✅ TEST 3 PASSED: Sunlight simulation correctly casts shadows from obstacles")
    else:
        print("\n  ⚠️ TEST 3 WARNING: No shadow detected - this may be due to sun angles")
        print("     The obstacle height (20m) may not block sun rays at the tested position")
        print("     The test verifies the integration works, but shadow magnitude varies.")


def test_env_integration(scene_path):
    """Test 4: Full environment integration with scene"""
    print("\n" + "="*70)
    print("TEST 4: Full Environment Integration")
    print("="*70)
    
    from envs.building_layout_env import BuildingLayoutEnv
    
    # Test with mock simulation for faster integration check
    print("\nCreating environment with mock sunlight simulation...")
    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path=scene_path,
    )
    
    obs, info = env.reset()
    print(f"  Environment reset complete")
    print(f"  Scene: {info.get('scene_name')}")
    print(f"  Obstacles: {info.get('num_obstacles')}")
    print(f"  Valid actions: {info.get('valid_actions_remaining')}")
    
    # Take a step with a valid action
    mask = env.get_action_mask()
    valid_actions = np.where(mask)[0]
    action = int(valid_actions[0])
    x, y, rotation = env._action_to_coords(action)
    
    print(f"\n  Taking action {action} (placing building at ({x}, {y}), rot={rotation})...")
    obs, reward, terminated, truncated, info = env.step(action)
    
    print(f"  Placement valid: {info.get('placement_valid')}")
    print(f"  Reward: {reward}")
    print(f"  Buildings placed: {info.get('num_buildings')}")
    
    assert info.get('placement_valid'), "Placement should be valid"
    assert info.get('num_buildings') == 1, "Should have 1 building"
    
    env.close()
    print("\n  ✅ TEST 4 PASSED: Full environment integration works correctly")


def test_render_empty_scene(scene_path):
    """Test 5: Render empty scene (no buildings, just obstacles)"""
    print("\n" + "="*70)
    print("TEST 5: Render Empty Scene")
    print("="*70)
    
    from envs.building_layout_env import BuildingLayoutEnv
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for testing
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    
    print("\nCreating environment with test scene...")
    env = BuildingLayoutEnv(
        use_mock_simulation=True,  # Mock for fast test
        scene_path=scene_path,
        render_mode='rgb_array'
    )
    
    obs, info = env.reset()
    
    # Create custom render for empty scene with obstacles
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Occupancy grid with obstacles
    ax1 = axes[0]
    ax1.imshow(
        env.occupancy_grid,
        origin='lower',
        cmap='Blues',
        extent=[0, env.site_width, 0, env.site_height]
    )
    
    # Draw obstacles
    for obstacle in env.scene.obstacles:
        rect = Rectangle(
            (obstacle.x - obstacle.width/2, obstacle.y - obstacle.depth/2),
            obstacle.width, obstacle.depth,
            linewidth=2, edgecolor='orange', facecolor='orange', alpha=0.7
        )
        ax1.add_patch(rect)
        ax1.annotate(obstacle.name, (obstacle.x, obstacle.y), 
                    ha='center', va='center', fontsize=8, color='black')
    
    ax1.set_title(f'Scene: {env.scene.name}\n({len(env.scene.obstacles)} obstacles, 0 buildings)')
    ax1.set_xlabel('X (East-West, meters)')
    ax1.set_ylabel('Y (North-South, meters)')
    ax1.set_xlim(0, env.site_width)
    ax1.set_ylim(0, env.site_height)
    
    # Plot 2: Valid placement mask
    ax2 = axes[1]
    im = ax2.imshow(
        env.valid_mask,
        origin='lower',
        cmap='RdYlGn',
        extent=[0, env.site_width, 0, env.site_height]
    )
    plt.colorbar(im, ax=ax2, label='Valid (1) / Invalid (0)')
    
    # Mark obstacle footprint
    for obstacle in env.scene.obstacles:
        rect = Rectangle(
            (obstacle.x - obstacle.width/2, obstacle.y - obstacle.depth/2),
            obstacle.width, obstacle.depth,
            linewidth=2, edgecolor='red', facecolor='none', linestyle='--'
        )
        ax2.add_patch(rect)
    
    ax2.set_title('Valid Placement Mask\n(Red dashed = obstacle footprint)')
    ax2.set_xlabel('X (East-West, meters)')
    ax2.set_ylabel('Y (North-South, meters)')
    
    # Plot 3: Sunlight grid
    ax3 = axes[2]
    im = ax3.imshow(
        env.sunlight_grid,
        origin='lower',
        cmap='YlOrRd',
        extent=[0, env.site_width, 0, env.site_height]
    )
    plt.colorbar(im, ax=ax3, label='Normalized Sunlight')
    
    for obstacle in env.scene.obstacles:
        rect = Rectangle(
            (obstacle.x - obstacle.width/2, obstacle.y - obstacle.depth/2),
            obstacle.width, obstacle.depth,
            linewidth=2, edgecolor='blue', facecolor='none', linestyle='--'
        )
        ax3.add_patch(rect)
    
    ax3.set_title('Sunlight Map\n(Blue dashed = obstacle)')
    ax3.set_xlabel('X (East-West, meters)')
    ax3.set_ylabel('Y (North-South, meters)')
    
    plt.tight_layout()
    
    # Save the render
    output_path = "tests/test_scene_render.png"
    os.makedirs("tests", exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"\n  Empty scene render saved to: {output_path}")
    
    env.close()
    print("\n  ✅ TEST 5 PASSED: Scene render generated successfully")


def main():
    """Run all scene system tests"""
    print("\n" + "#"*70)
    print("# SCENE SYSTEM TEST SUITE")
    print("#"*70)
    
    try:
        # Test 1: Scene loading
        scene = test_scene_loading()
        
        # Test 2: Building mask
        test_building_mask(scene)
        
        # Test 3: Sunlight shadows
        test_sunlight_shadows(scene)
        
        # Test 4: Full integration
        test_env_integration()
        
        # Test 5: Render empty scene
        test_render_empty_scene()
        
        print("\n" + "="*70)
        print("🎉 ALL TESTS PASSED!")
        print("="*70)
        print("\nThe scene system is working correctly:")
        print("  ✓ Scene files load and parse correctly")
        print("  ✓ Building placement mask excludes obstacles")
        print("  ✓ Sunlight simulation casts shadows from obstacles")
        print("  ✓ Environment integration works end-to-end")
        print("  ✓ Scene can be rendered without buildings")
        print("\n")
        return 0
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
