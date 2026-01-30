"""
Test script for Building Layout RL System - Phase 1

Tests environment initialization, action space, constraint validation,
and basic step functionality.
"""
import sys
import numpy as np
import pytest

# Add project root to path
sys.path.insert(0, '.')

print("=" * 60)
print("Building Layout RL System - Phase 1 Tests")
print("=" * 60)

# Test 1: Import modules
print("\n[Test 1] Importing modules...")
try:
    from envs.building_layout_env import (
        BuildingLayoutEnv,
        BUILDING_WIDTH, BUILDING_DEPTH, BUILDING_HEIGHT,
        DEFAULT_SITE_WIDTH, DEFAULT_SITE_HEIGHT,
        compute_valid_x_min, compute_valid_x_max,
        compute_valid_y_min, compute_valid_y_max,
        compute_action_space_size,
        MIN_SPACING_EW, MIN_SPACING_NS, MIN_SPACING_CORNER,
    )
    from envs.sunlight_wrapper import SunlightSimulator
    from rl.networks import CustomCNN, LightweightCNN, get_feature_extractor
    print("  [PASS] All modules imported successfully")
except Exception as e:
    print(f"  [FAIL] Import error: {e}")
    if "stable_baselines3" in str(e):
        pytest.skip("stable_baselines3 not installed", allow_module_level=True)
    sys.exit(1)

# Test 2: Verify fixed constants
print("\n[Test 2] Verifying fixed physical constants...")
constants_ok = True
if BUILDING_WIDTH != 35:
    print(f"  [FAIL] BUILDING_WIDTH should be 35, got {BUILDING_WIDTH}")
    constants_ok = False
if BUILDING_DEPTH != 16:
    print(f"  [FAIL] BUILDING_DEPTH should be 16, got {BUILDING_DEPTH}")
    constants_ok = False
if BUILDING_HEIGHT != 54:
    print(f"  [FAIL] BUILDING_HEIGHT should be 54, got {BUILDING_HEIGHT}")
    constants_ok = False
if DEFAULT_SITE_WIDTH != 200:
    print(f"  [FAIL] DEFAULT_SITE_WIDTH should be 200, got {DEFAULT_SITE_WIDTH}")
    constants_ok = False
if DEFAULT_SITE_HEIGHT != 200:
    print(f"  [FAIL] DEFAULT_SITE_HEIGHT should be 200, got {DEFAULT_SITE_HEIGHT}")
    constants_ok = False

if constants_ok:
    print("  [PASS] All fixed constants verified")
    print(f"         Building: {BUILDING_WIDTH}m x {BUILDING_DEPTH}m x {BUILDING_HEIGHT}m")
    print(f"         Default Site: {DEFAULT_SITE_WIDTH}m x {DEFAULT_SITE_HEIGHT}m")

# Test 3: Verify action space dimensions (using helper functions)
print("\n[Test 3] Verifying action space dimensions...")
# For default 200x200 site with building 35m x 16m:
# valid_x_min = 35 // 2 = 17
# valid_x_max = 200 - 17 = 183
# valid_y_min = (16 + 1) // 2 = 8
# valid_y_max = 200 - 8 = 192
VALID_X_MIN = compute_valid_x_min()  # 17
VALID_X_MAX = compute_valid_x_max(DEFAULT_SITE_WIDTH)  # 183
VALID_Y_MIN = compute_valid_y_min()  # 8
VALID_Y_MAX = compute_valid_y_max(DEFAULT_SITE_HEIGHT)  # 192
NUM_VALID_X = VALID_X_MAX - VALID_X_MIN + 1  # 167
NUM_VALID_Y = VALID_Y_MAX - VALID_Y_MIN + 1  # 185
TOTAL_ACTIONS = compute_action_space_size(DEFAULT_SITE_WIDTH, DEFAULT_SITE_HEIGHT)

expected_x_range = 167  # [17, 183] inclusive
expected_y_range = 185  # [8, 192] inclusive
expected_actions = expected_x_range * expected_y_range  # 30,895

if NUM_VALID_X == expected_x_range and NUM_VALID_Y == expected_y_range:
    print(f"  [PASS] Valid X range: {NUM_VALID_X} positions [{VALID_X_MIN}, {VALID_X_MAX}]")
    print(f"  [PASS] Valid Y range: {NUM_VALID_Y} positions [{VALID_Y_MIN}, {VALID_Y_MAX}]")
    print(f"  [PASS] Total actions: {TOTAL_ACTIONS}")
else:
    print(f"  [FAIL] Expected {expected_x_range}x{expected_y_range}={expected_actions} actions")
    print(f"         Got {NUM_VALID_X}x{NUM_VALID_Y}={TOTAL_ACTIONS}")

# Also verify for 400x400 site
# valid_x_max = 400 - 17 = 383
# valid_y_max = 400 - 8 = 392
VALID_X_MAX_400 = compute_valid_x_max(400)  # 383
VALID_Y_MAX_400 = compute_valid_y_max(400)  # 392
NUM_VALID_X_400 = VALID_X_MAX_400 - VALID_X_MIN + 1  # 367
NUM_VALID_Y_400 = VALID_Y_MAX_400 - VALID_Y_MIN + 1  # 385
TOTAL_ACTIONS_400 = compute_action_space_size(400, 400)
expected_actions_400 = 367 * 385  # 141,295

if TOTAL_ACTIONS_400 == expected_actions_400:
    print(f"  [PASS] 400x400 site: {TOTAL_ACTIONS_400} actions (expected {expected_actions_400})")
else:
    print(f"  [FAIL] 400x400 site: expected {expected_actions_400}, got {TOTAL_ACTIONS_400}")

# Test 4: Verify spacing constraints
print("\n[Test 4] Verifying spacing constraints...")
# MIN_SPACING_EW = BUILDING_WIDTH = 35m (side-by-side constraint)
# MIN_SPACING_NS = BUILDING_HEIGHT * 1.2 = 54 * 1.2 = 64.8m (stacked constraint)
# MIN_SPACING_CORNER = 13m (diagonal/corner constraint)
if MIN_SPACING_EW == 35:
    print(f"  [PASS] East-West spacing: {MIN_SPACING_EW}m (building width)")
else:
    print(f"  [FAIL] E-W spacing should be 35m (building width), got {MIN_SPACING_EW}m")

if MIN_SPACING_NS == 64.8:
    print(f"  [PASS] North-South spacing: {MIN_SPACING_NS}m (height * 1.2)")
else:
    print(f"  [FAIL] N-S spacing should be 64.8m (height * 1.2), got {MIN_SPACING_NS}m")

if MIN_SPACING_CORNER == 13:
    print(f"  [PASS] Corner spacing: {MIN_SPACING_CORNER}m (diagonal minimum)")
else:
    print(f"  [FAIL] Corner spacing should be 13m, got {MIN_SPACING_CORNER}m")

# Test 5: Initialize environment with mock simulation
print("\n[Test 5] Initializing environment (mock simulation)...")
try:
    env = BuildingLayoutEnv(
        max_buildings=10,
        min_daylight=120.0,
        use_mock_simulation=True,
    )
    print("  [PASS] Environment created")
    print(f"         Observation space: {env.observation_space.shape}")
    print(f"         Action space: Discrete({env.action_space.n})")
except Exception as e:
    print(f"  [FAIL] Environment creation failed: {e}")
    sys.exit(1)

# Test 6: Reset environment
print("\n[Test 6] Testing environment reset...")
try:
    obs, info = env.reset(seed=42)
    print(f"  [PASS] Reset successful")
    print(f"         Observation shape: {obs.shape}")
    print(f"         Info: {info}")
    # Observation shape should match environment's site dimensions
    expected_shape = (4, env.site_height, env.site_width)
    assert obs.shape == expected_shape, f"Wrong observation shape: {obs.shape}, expected {expected_shape}"
except Exception as e:
    print(f"  [FAIL] Reset failed: {e}")

# Test 7: Test action-to-coordinate mapping
print("\n[Test 7] Testing action-to-coordinate mapping...")
# Use environment's total_actions for last action test
# With BUILDING_WIDTH=35: valid_x_min=17, valid_x_max=183, num_valid_x=167
env_total_actions = env.total_actions
default_rotation = env.rotation_default_deg
default_rotation_idx = env.default_rotation_index
base_action = default_rotation_idx * env.num_positions
test_cases = [
    (base_action + 0, (17, 8, default_rotation)),  # First action (default rotation)
    (base_action + (env.num_valid_x - 1), (183, 8, default_rotation)),
    (base_action + env.num_valid_x, (17, 9, default_rotation)),
    (base_action + (env.num_positions - 1), (env.valid_x_max, env.valid_y_max, default_rotation)),
    (env_total_actions - 1, (env.valid_x_max, env.valid_y_max, env.rotation_angles[-1])),
]
mapping_ok = True
for action, expected_coord in test_cases:
    x, y, rotation = env._action_to_coords(action)
    if (x, y, rotation) != expected_coord:
        print(f"  [FAIL] Action {action}: expected {expected_coord}, got ({x}, {y}, {rotation})")
        mapping_ok = False
if mapping_ok:
    print("  [PASS] Action-to-coordinate mapping correct")

# Test 8: Test coordinate-to-action reverse mapping
print("\n[Test 8] Testing coordinate-to-action reverse mapping...")
reverse_ok = True
for original_action, (x, y, rotation) in test_cases:
    recovered_action = env._coords_to_action(x, y, rotation)
    if recovered_action != original_action:
        print(f"  [FAIL] Coord ({x},{y}): expected action {original_action}, got {recovered_action}")
        reverse_ok = False
if reverse_ok:
    print("  [PASS] Coordinate-to-action reverse mapping correct")

# Test 9: Test constraint validation - boundary
print("\n[Test 9] Testing boundary constraint validation...")
# With BUILDING_WIDTH=35, BUILDING_DEPTH=16:
# valid_x_min=17, valid_x_max=183, valid_y_min=8, valid_y_max=192
boundary_tests = [
    ((100, 100), True, "center of site"),
    ((17, 8), True, "min valid corner"),
    ((183, 192), True, "max valid corner"),
    ((16, 100), False, "x too small"),
    ((184, 100), False, "x too large"),
    ((100, 7), False, "y too small"),
    ((100, 193), False, "y too large"),
]
boundary_ok = True
for (x, y), expected_valid, desc in boundary_tests:
    is_valid, reason = env._check_placement_validity(x, y, default_rotation)
    if is_valid != expected_valid:
        print(f"  [FAIL] ({x},{y}) {desc}: expected {expected_valid}, got {is_valid}")
        boundary_ok = False
if boundary_ok:
    print("  [PASS] Boundary constraint validation correct")

# Test 10: Test spacing constraint validation
print("\n[Test 10] Testing spacing constraint validation...")
# First, place a building at (100, 100)
env.reset(seed=42)
env.buildings = [(100, 100)]  # Manually add a building for testing

# Spacing constraints (from building_layout_env.py):
# - E-W: When buildings are side-by-side (N-S projections overlap), 
#   E-W spacing >= MIN_SPACING_EW = 35m (building width)
#   center_distance >= BUILDING_WIDTH + MIN_SPACING_EW = 35 + 35 = 70m
# - N-S: When buildings are stacked (E-W projections overlap),
#   N-S spacing >= MIN_SPACING_NS = 64.8m
#   center_distance >= BUILDING_DEPTH + MIN_SPACING_NS = 16 + 64.8 = 80.8m
# - Corner: When diagonal (no axis overlap),
#   Euclidean distance between nearest corners >= MIN_SPACING_CORNER = 13m
#   corner_distance = sqrt(spacing_ew^2 + spacing_ns^2) >= 13m

spacing_tests = [
    # (new_center, expected_valid, description)
    # E-W tests (same y-level, testing E-W spacing)
    ((100 + 70, 100), True, "exactly E-W min center distance (70m apart)"),
    ((100 + 69, 100), False, "slightly less than E-W min center distance"),
    # N-S tests (same x-level, testing N-S spacing)
    ((100, 100 + 81), True, "N-S center distance 81m (> 80.8m required)"),
    ((100, 100 + 80), False, "N-S center distance 80m (< 80.8m required)"),
    # Diagonal/corner cases (Euclidean distance between corners)
    ((100 + 50, 100 + 50), True, "diagonal - corner dist sqrt(15^2+34^2)=37.2m >= 13m"),
    ((100 + 45, 100 + 26), True, "diagonal - corner dist sqrt(10^2+10^2)=14.1m >= 13m"),
    ((100 + 40, 100 + 20), False, "diagonal - corner dist sqrt(5^2+4^2)=6.4m < 13m"),
    ((100 + 38, 100 + 19), False, "diagonal - corner dist sqrt(3^2+3^2)=4.2m < 13m"),
    # Overlap cases
    ((100 + 10, 100 + 10), False, "overlapping buildings"),
]
spacing_ok = True
for (x, y), expected_valid, desc in spacing_tests:
    # Skip if coordinates are out of valid range
    if not (VALID_X_MIN <= x <= VALID_X_MAX and VALID_Y_MIN <= y <= VALID_Y_MAX):
        print(f"  [SKIP] ({x},{y}) {desc}: out of valid range")
        continue
    is_valid, reason = env._check_placement_validity(int(x), int(y), default_rotation)
    if is_valid != expected_valid:
        print(f"  [FAIL] ({x},{y}) {desc}: expected {expected_valid}, got {is_valid} (reason: {reason})")
        spacing_ok = False
if spacing_ok:
    print("  [PASS] Spacing constraint validation correct")

# Test 11: Test environment step
print("\n[Test 11] Testing environment step...")
env.reset(seed=42)
try:
    # Take a valid action (center of site)
    action = env._coords_to_action(100, 100, default_rotation)
    obs, reward, terminated, truncated, info = env.step(action)
    
    print(f"  Action: place building at (100, 100)")
    print(f"  Reward: {reward}")
    print(f"  Placement valid: {info.get('placement_valid')}")
    print(f"  Num buildings: {info.get('num_buildings')}")
    print(f"  Terminated: {terminated}")
    
    if info.get('placement_valid') and reward > 0:
        print("  [PASS] Valid placement received positive reward")
    else:
        print("  [WARN] Placement might have failed (check simulation)")
except Exception as e:
    print(f"  [FAIL] Step failed: {e}")

# Test 12: Test multiple placements respecting constraints
print("\n[Test 12] Testing multiple valid placements...")
env.reset(seed=42)
valid_placements = 0
invalid_placements = 0

# Try to place buildings that should satisfy spacing constraints
# E-W spacing: When side-by-side (N-S overlap), center distance >= 60m
# N-S spacing: When stacked (E-W overlap), center distance >= 80m (79.8 rounded up)
test_positions = [
    (50, 50),    # First building
    (150, 50),   # 100m east (satisfies 60m E-W spacing)
    (50, 130),   # 80m north (satisfies 79.8m N-S spacing)
    (150, 130),  # Should work - diagonal to first two
]

for x, y in test_positions:
    action = env._coords_to_action(x, y, default_rotation)
    obs, reward, terminated, truncated, info = env.step(action)
    if info.get('placement_valid'):
        valid_placements += 1
    else:
        invalid_placements += 1
        print(f"  Placement at ({x},{y}) failed: {info.get('failure_reason')}")

print(f"  Valid placements: {valid_placements}/{len(test_positions)}")
print(f"  Final building count: {len(env.buildings)}")
print(f"  Building positions: {env.buildings}")

if valid_placements >= 3:
    print("  [PASS] Multiple placements work correctly")
else:
    print("  [WARN] Some placements failed - check constraint logic")

# Test 13: Test CNN feature extractor
print("\n[Test 13] Testing CNN feature extractor...")
try:
    import torch
    
    # Create a dummy observation matching the environment's observation space
    dummy_obs = torch.zeros(1, *env.observation_space.shape)  # (1, 4, site_height, site_width)
    
    # Test CustomCNN
    cnn = CustomCNN(env.observation_space, features_dim=256)
    output = cnn(dummy_obs)
    print(f"  CustomCNN output shape: {output.shape}")
    assert output.shape == (1, 256), f"Wrong output shape: {output.shape}"
    
    # Test LightweightCNN
    light_cnn = LightweightCNN(env.observation_space, features_dim=128)
    output = light_cnn(dummy_obs)
    print(f"  LightweightCNN output shape: {output.shape}")
    assert output.shape == (1, 128), f"Wrong output shape: {output.shape}"
    
    print("  [PASS] CNN feature extractors work correctly")
except Exception as e:
    print(f"  [FAIL] CNN test failed: {e}")

# Test 14: Test action mask generation
print("\n[Test 14] Testing action mask generation...")
env.reset(seed=42)
try:
    # Initial state - all valid positions should be available
    mask = env.get_action_mask()
    initial_valid = np.sum(mask)
    print(f"  Initial valid actions: {initial_valid}")
    
    # Place a building and check mask updates
    action = env._coords_to_action(100, 100, default_rotation)
    env.step(action)
    mask_after = env.get_action_mask()
    valid_after = np.sum(mask_after)
    print(f"  Valid actions after 1 building: {valid_after}")
    
    if valid_after < initial_valid:
        print("  [PASS] Action mask updates after placement")
    else:
        print("  [WARN] Action mask may not be updating correctly")
except Exception as e:
    print(f"  [FAIL] Action mask test failed: {e}")

# Test 15: Test periodic evaluation visualization
print("\n[Test 15] Testing periodic evaluation visualization (5 episodes)...")
print("  NOTE: Using MOCK simulation. For real sunlight data, run with Grasshopper.")
try:
    from utils.visualize import visualize_placement_with_sunlight
    import os
    
    # Create output directory for test renders
    test_render_dir = "test_eval_renders/"
    os.makedirs(test_render_dir, exist_ok=True)
    
    # Run 5 episodes and visualize after each
    for episode in range(1, 6):
        print(f"\n  --- Episode {episode}/5 ---")
        env.reset(seed=42 + episode)
        
        episode_reward = 0.0
        steps = 0
        done = False
        
        # Run episode with random valid actions
        while not done and steps < 20:  # Limit steps for testing
            # Get valid action mask
            mask = env.get_action_mask()
            valid_actions = np.where(mask)[0]
            
            if len(valid_actions) == 0:
                print(f"    No valid actions remaining at step {steps}")
                break
            
            # Select random valid action
            action = np.random.choice(valid_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
        
        # Get final state
        buildings = list(env.buildings)
        num_buildings = len(buildings)
        
        # Get raw sunlight values (0-480 minutes) for visualization
        # In mock mode, create synthetic pattern; in real mode, get from simulator
        if env.use_mock_simulation:
            # Mock: create synthetic sunlight grid showing full sunlight (480 min)
            # with simple shadow approximation north of buildings
            sunlight_grid = np.full((200, 200), 480.0, dtype=np.float32)
            # Add simple shadow effect north of each building (for visual testing)
            for (bx, by) in buildings:
                # Shadow extends north from building
                shadow_length = 54 * 1.2  # ~65m shadow based on building height
                x_start = max(0, int(bx - 15))
                x_end = min(200, int(bx + 15))
                y_start = int(by + 7.5)  # North edge of building
                y_end = min(200, int(by + 7.5 + shadow_length))
                # Gradient shadow: stronger near building, weaker far away
                for y in range(y_start, y_end):
                    shadow_factor = 1.0 - (y - y_start) / max(shadow_length, 1)
                    reduction = shadow_factor * 360  # Max reduction of 360 minutes
                    sunlight_grid[y, x_start:x_end] = np.minimum(
                        sunlight_grid[y, x_start:x_end],
                        480 - reduction
                    )
        else:
            # Real simulation: get raw matrix from simulator
            sunlight_grid = env.simulator.get_sunlight_matrix(buildings)
        
        # Print episode summary
        print(f"    Total Reward: {episode_reward:.2f}")
        print(f"    Steps: {steps}")
        print(f"    Buildings Placed: {num_buildings}")
        if buildings:
            print(f"    Building Centers: {buildings}")
        
        # Visualize and save
        save_path = os.path.join(test_render_dir, f"test_episode_{episode:02d}.png")
        visualize_placement_with_sunlight(
            buildings=buildings,
            sunlight_grid=sunlight_grid,
            episode_num=episode,
            save_path=save_path,
            show=False,
        )
        print(f"    Visualization saved: {save_path}")
    
    print("\n  [PASS] Periodic evaluation visualization test completed")
    print(f"  Images saved to: {test_render_dir}")
    
except Exception as e:
    print(f"  [FAIL] Periodic evaluation test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 16: Test environment with 400x400 scene (per-scene configurable map size)
print("\n[Test 16] Testing 400x400 scene (per-scene configurable map size)...")
try:
    from pathlib import Path
    
    # Find the scene file
    scene_path = Path("scenes/scene1_large/scene.yaml")
    if not scene_path.exists():
        # Try relative to project root
        scene_path = Path(__file__).parent.parent / "scenes/scene1_large/scene.yaml"
    
    if scene_path.exists():
        env_400 = BuildingLayoutEnv(
            max_buildings=20,
            min_daylight=120.0,
            use_mock_simulation=True,
            scene_path=str(scene_path),
        )
        
        obs_400, info_400 = env_400.reset(seed=42)
        
        # Verify dimensions
        assert env_400.site_width == 400, f"Expected site_width=400, got {env_400.site_width}"
        assert env_400.site_height == 400, f"Expected site_height=400, got {env_400.site_height}"
        assert obs_400.shape == (4, 400, 400), f"Expected obs shape (4, 400, 400), got {obs_400.shape}"
        
        # Verify action space
        # With BUILDING_WIDTH=35: valid_x_max=383, num_valid_x=367
        expected_actions_400 = 367 * 385  # 141,295
        assert env_400.total_actions == expected_actions_400, \
            f"Expected {expected_actions_400} actions, got {env_400.total_actions}"
        assert env_400.action_space.n == expected_actions_400, \
            f"Action space mismatch: {env_400.action_space.n}"
        
        # Test that CNN works with 400x400 input
        import torch
        dummy_obs_400 = torch.zeros(1, 4, 400, 400)
        cnn_400 = CustomCNN(env_400.observation_space, features_dim=256)
        output_400 = cnn_400(dummy_obs_400)
        assert output_400.shape == (1, 256), f"CNN output wrong shape: {output_400.shape}"
        
        print(f"  [PASS] 400x400 environment created successfully")
        print(f"         Site dimensions: {env_400.site_width}m x {env_400.site_height}m")
        print(f"         Observation shape: {obs_400.shape}")
        print(f"         Action space: {env_400.action_space.n} actions")
        print(f"         CNN output shape: {output_400.shape}")
        
        env_400.close()
    else:
        print(f"  [SKIP] Scene file not found: {scene_path}")
except Exception as e:
    print(f"  [FAIL] 400x400 scene test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 17: Test visualization with REAL Grasshopper simulation (if available)
print("\n[Test 17] Testing real simulation visualization...")
print("  This test requires Grasshopper to be running with simulate.gh")
print("  Skipping by default. To run manually:")
print("    1. Start Grasshopper with simulate.gh")
print("    2. Run: python -c \"from test_rl_system import test_real_simulation; test_real_simulation()\"")

def test_real_simulation():
    """Test visualization with real Grasshopper simulation."""
    from envs.building_layout_env import BuildingLayoutEnv
    from utils.visualize import visualize_placement_with_sunlight
    import os
    
    print("Creating environment with REAL simulation...")
    env = BuildingLayoutEnv(
        max_buildings=10,
        min_daylight=120.0,
        use_mock_simulation=False,  # Use real Grasshopper simulation
    )
    
    test_render_dir = "test_eval_renders_real/"
    os.makedirs(test_render_dir, exist_ok=True)
    
    # Test with a specific building configuration
    env.reset(seed=42)
    
    # Place buildings in a pattern similar to reference image
    test_buildings = [
        (30, 180), (80, 180), (130, 180), (180, 180),  # Top row
        (30, 20), (80, 20), (130, 20), (180, 20),      # Bottom row
    ]
    
    for i, (x, y) in enumerate(test_buildings):
        action = env._coords_to_action(x, y, default_rotation)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  Placed building {i+1} at ({x}, {y}): valid={info.get('placement_valid')}")
        if terminated:
            break
    
    # Get real sunlight data
    buildings = list(env.buildings)
    sunlight_grid = env.simulator.get_sunlight_matrix(buildings)
    
    print(f"\n  Sunlight grid shape: {sunlight_grid.shape}")
    print(f"  Sunlight range: {sunlight_grid.min():.1f} - {sunlight_grid.max():.1f} minutes")
    
    # Save visualization
    save_path = os.path.join(test_render_dir, "real_simulation_test.png")
    visualize_placement_with_sunlight(
        buildings=buildings,
        sunlight_grid=sunlight_grid,
        episode_num=0,
        save_path=save_path,
        show=True,
    )
    print(f"  Visualization saved: {save_path}")
    
    env.close()


def run_real_training_5_episodes():
    """Run 5 episodes with REAL Grasshopper simulation and visualize each."""
    from envs.building_layout_env import BuildingLayoutEnv
    from utils.visualize import visualize_placement_with_sunlight
    import os
    import numpy as np
    
    print("=" * 70)
    print("REAL SIMULATION TEST - 5 Episodes")
    print("Coordinate system: (0,0) = Southwest corner")
    print("=" * 70)
    
    test_render_dir = "test_eval_renders_real/"
    os.makedirs(test_render_dir, exist_ok=True)
    
    for episode in range(1, 6):
        print(f"\n{'='*70}")
        print(f"EPISODE {episode}/5")
        print(f"{'='*70}")
        
        # Create fresh environment with REAL simulation
        env = BuildingLayoutEnv(
            max_buildings=10,
            min_daylight=120.0,
            use_mock_simulation=False,  # REAL Grasshopper simulation
        )
        
        env.reset(seed=42 + episode)
        
        episode_reward = 0.0
        steps = 0
        done = False
        
        # Run episode with random valid actions
        while not done and steps < 15:
            # Get valid action mask
            mask = env.get_action_mask()
            valid_actions = np.where(mask)[0]
            
            if len(valid_actions) == 0:
                print(f"  No valid actions remaining at step {steps}")
                break
            
            # Select random valid action
            action = np.random.choice(valid_actions)
            x, y, _rotation = env._action_to_coords(action)
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
            
            valid_str = "VALID" if info.get('placement_valid') else f"INVALID ({info.get('failure_reason')})"
            print(f"  Step {steps}: Building at ({x}, {y}) - {valid_str}, Reward: {reward:.2f}")
        
        # Get final state
        buildings = list(env.buildings)
        num_buildings = len(buildings)
        
        # Get real sunlight data from Grasshopper
        print(f"\n  Getting sunlight data from Grasshopper...")
        sunlight_grid = env.simulator.get_sunlight_matrix(buildings)
        
        # Print summary
        print(f"\n  --- Episode {episode} Summary ---")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Total Steps: {steps}")
        print(f"  Buildings Placed: {num_buildings}")
        print(f"  Sunlight Grid Shape: {sunlight_grid.shape}")
        print(f"  Sunlight Range: {sunlight_grid.min():.1f} - {sunlight_grid.max():.1f} minutes")
        
        if buildings:
            print(f"  Building Centers:")
            for i, (bx, by) in enumerate(buildings):
                print(f"    B{i+1}: ({bx}, {by})")
        
        # Visualize and save
        save_path = os.path.join(test_render_dir, f"real_episode_{episode:02d}.png")
        visualize_placement_with_sunlight(
            buildings=buildings,
            sunlight_grid=sunlight_grid,
            episode_num=episode,
            save_path=save_path,
            show=False,
        )
        print(f"  Visualization saved: {save_path}")
        
        env.close()
    
    print(f"\n{'='*70}")
    print("REAL SIMULATION TEST COMPLETED")
    print(f"Images saved to: {test_render_dir}")
    print(f"{'='*70}")


# Run real training if this script is executed directly with --real flag
if __name__ == "__main__":
    import sys
    if "--real" in sys.argv:
        run_real_training_5_episodes()

# Summary
print("\n" + "=" * 60)
print("Test Summary")
print("=" * 60)
print("All core functionality tests completed.")
print("\nTo run training with mock simulation:")
print("  python scripts/train_ppo.py --mock --timesteps 10000")
print("\nTo run with real Grasshopper simulation:")
print("  1. Start Grasshopper with simulate.gh")
print("  2. python scripts/train_ppo.py --timesteps 100000")
print("=" * 60)

env.close()


