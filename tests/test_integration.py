#!/usr/bin/env python3
"""
Integration test for the new simulator with the RL environment.

Tests that:
1. The new simulator initializes correctly
2. The RL environment can use the new simulator
3. Basic simulation and stepping works
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

import numpy as np


def test_simulator():
    """Test the new GPU-accelerated simulator."""
    print("=" * 60)
    print("Testing New Simulator")
    print("=" * 60)
    
    from simulator.sunlight_analysis import SunlightAnalyzer
    from pathlib import Path
    
    # Change to simulator directory for config loading
    simulator_dir = project_root / "simulator"
    original_cwd = os.getcwd()
    
    try:
        os.chdir(simulator_dir)
        analyzer = SunlightAnalyzer("config.yaml")
        print(f"✓ Simulator initialized")
        print(f"  - Grid size: {analyzer.grid_size}x{analyzer.grid_size}")
        print(f"  - Number of rays: {analyzer.num_rays}")
        print(f"  - Device: {analyzer.device}")
        print(f"  - Building dimensions: {analyzer.building_width_ew}x{analyzer.building_depth_ns}x{analyzer.building_height}m (WxDxH)")
        
        # Test with no buildings
        print("\nTesting simulation with no buildings...")
        visible_counts = analyzer.analyze([], quiet=True)
        print(f"✓ Empty simulation: {len(visible_counts)} grid points")
        print(f"  - All visible rays: {max(visible_counts)}")
        
        # Test with one building
        print("\nTesting simulation with 1 building at (100, 100)...")
        visible_counts = analyzer.analyze([(100, 100)], quiet=True)
        covered_points = visible_counts.count(0)
        print(f"✓ Single building simulation complete")
        print(f"  - Covered points: {covered_points}")
        print(f"  - Min visible rays: {min(visible_counts)}")
        print(f"  - Max visible rays: {max(visible_counts)}")
        
        # Test with multiple buildings
        print("\nTesting simulation with 3 buildings...")
        buildings = [(50, 50), (100, 120), (150, 50)]
        visible_counts = analyzer.analyze(buildings, quiet=True)
        print(f"✓ Multi-building simulation complete")
        print(f"  - Min visible rays: {min(visible_counts)}")
        print(f"  - Max visible rays: {max(visible_counts)}")
        
    finally:
        os.chdir(original_cwd)
    
    return True


def test_sunlight_wrapper():
    """Test the sunlight wrapper that interfaces with RL environment."""
    print("\n" + "=" * 60)
    print("Testing Sunlight Wrapper")
    print("=" * 60)
    
    from envs.sunlight_wrapper import SunlightSimulator
    
    simulator = SunlightSimulator()
    print(f"✓ SunlightSimulator wrapper initialized")
    print(f"  - Max duration: {simulator.max_duration} minutes")
    print(f"  - Num rays: {simulator.num_rays}")
    
    # Test run_simulation
    print("\nTesting run_simulation with no buildings...")
    result = simulator.run_simulation([])
    print(f"✓ Simulation result keys: {list(result.keys())}")
    print(f"  - simulate_point count: {len(result['simulate_point'])}")
    print(f"  - time values count: {len(result['time'])}")
    if result['time']:
        print(f"  - Time range: {min(result['time']):.1f} - {max(result['time']):.1f} minutes")
    
    # Test with buildings
    print("\nTesting with 2 buildings...")
    buildings = [(100, 100), (100, 180)]
    result = simulator.run_simulation(buildings)
    print(f"✓ Simulation complete")
    print(f"  - Southern edge daylight: {list(result['southern_edge_daylight'].keys())}")
    
    # Test check_sunlight_requirement
    print("\nTesting check_sunlight_requirement...")
    is_valid, min_values = simulator.check_sunlight_requirement(buildings, min_daylight=120.0)
    print(f"✓ Sunlight check: valid={is_valid}")
    for idx, val in min_values.items():
        print(f"  - Building {idx}: min daylight = {val:.1f} minutes")
    
    # Test get_sunlight_matrix
    print("\nTesting get_sunlight_matrix...")
    matrix = simulator.get_sunlight_matrix(buildings)
    print(f"✓ Sunlight matrix shape: {matrix.shape}")
    print(f"  - Value range: {matrix.min():.1f} - {matrix.max():.1f} minutes")
    
    return True


def test_environment():
    """Test the RL environment with the new simulator."""
    print("\n" + "=" * 60)
    print("Testing RL Environment")
    print("=" * 60)
    
    from envs.building_layout_env import BuildingLayoutEnv
    
    # Test with mock simulation first (faster)
    print("\nTesting with mock simulation...")
    env = BuildingLayoutEnv(use_mock_simulation=True, max_buildings=5)
    obs, info = env.reset()
    print(f"✓ Environment reset (mock mode)")
    obs_shape = obs.shape if hasattr(obs, 'shape') else str(type(obs))
    print(f"  - Observation shape: {obs_shape}")
    print(f"  - Valid actions: {info['valid_actions_remaining']}")
    
    for i in range(3):
        action_mask = env.get_action_mask()
        valid_actions = np.where(action_mask)[0]
        if len(valid_actions) == 0:
            break
        action = np.random.choice(valid_actions)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  - Step {i+1}: action={action}, reward={reward:.2f}, buildings={info['num_buildings']}")
        if terminated:
            break
    
    print(f"✓ Mock environment stepping works")
    
    # Test with real simulation
    print("\nTesting with real simulation (GPU)...")
    env = BuildingLayoutEnv(use_mock_simulation=False, max_buildings=3)
    
    try:
        obs, info = env.reset()
        print(f"✓ Environment reset (real simulation)")
        print(f"  - Observation shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        print(f"  - Valid actions: {info['valid_actions_remaining']}")
        
        # Take one step
        action_mask = env.get_action_mask()
        valid_actions = np.where(action_mask)[0]
        if len(valid_actions) > 0:
            action = valid_actions[len(valid_actions) // 2]  # Pick middle action
            obs, reward, terminated, truncated, info = env.step(action)
            x, y = env._action_to_coords(action)
            print(f"✓ Step completed: placed building at ({x}, {y})")
            print(f"  - Reward: {reward:.2f}")
            print(f"  - Buildings: {info['num_buildings']}")
            print(f"  - Valid actions remaining: {info['valid_actions_remaining']}")
    except Exception as e:
        print(f"✗ Real simulation error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    env.close()
    return True


def main():
    """Run all integration tests."""
    print("\n" + "=" * 60)
    print("INTEGRATION TEST: New Simulator + RL Environment")
    print("=" * 60 + "\n")
    
    results = {}
    
    # Test 1: Simulator
    try:
        results['simulator'] = test_simulator()
    except Exception as e:
        print(f"✗ Simulator test failed: {e}")
        import traceback
        traceback.print_exc()
        results['simulator'] = False
    
    # Test 2: Wrapper
    try:
        results['wrapper'] = test_sunlight_wrapper()
    except Exception as e:
        print(f"✗ Wrapper test failed: {e}")
        import traceback
        traceback.print_exc()
        results['wrapper'] = False
    
    # Test 3: Environment
    try:
        results['environment'] = test_environment()
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        results['environment'] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("All tests passed! Integration is working.")
    else:
        print("Some tests failed. Please check the errors above.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

