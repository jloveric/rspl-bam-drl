#!/usr/bin/env python3
"""
Validation Script for Shadow Projection Algorithm

Compares the new O(buildings × rays) shadow projection algorithm against
the original O(grid_points × rays × triangles) ray-tracing algorithm.

Test cases:
1. Empty scene (no buildings)
2. Single building at various positions
3. Multiple buildings with potential shadow overlap
4. Edge cases (buildings at grid boundaries)
5. Full-scale Scene 1 and Scene 3 configurations
"""
import sys
import os
import time
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.batched_sunlight import BatchedSunlightAnalyzer


def test_empty_scene():
    """Test 1: Empty scene with no buildings."""
    print("\n" + "="*60)
    print("Test 1: Empty Scene (no buildings)")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=2, grid_size=50)
    all_buildings = [[], []]  # No buildings in either env
    
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=1.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Ray-tracing time: {stats['time_raytrace']:.3f}s")
    print(f"  Shadow projection time: {stats['time_shadow']:.3f}s")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    return match


def test_single_building():
    """Test 2: Single building at various positions."""
    print("\n" + "="*60)
    print("Test 2: Single Building (various positions)")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=4, grid_size=100)
    
    # Buildings at different positions
    all_buildings = [
        [(50, 50)],     # Center
        [(10, 10)],     # Corner
        [(90, 50)],     # Edge
        [(50, 90)],     # Other edge
    ]
    
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=5.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Ray-tracing time: {stats['time_raytrace']:.3f}s")
    print(f"  Shadow projection time: {stats['time_shadow']:.3f}s")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    for d in stats['per_env_diffs']:
        print(f"    Env {d['env']}: max={d['max_diff']:.2f}, mean={d['mean_diff']:.4f}, "
              f"different={d['num_different']}")
    
    return match


def test_multiple_buildings():
    """Test 3: Multiple buildings with potential shadow overlap."""
    print("\n" + "="*60)
    print("Test 3: Multiple Buildings (shadow overlap)")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=3, grid_size=100)
    
    all_buildings = [
        [(30, 30), (50, 50), (70, 70)],           # Diagonal line
        [(40, 50), (50, 50), (60, 50)],           # Horizontal line
        [(50, 40), (50, 50), (50, 60)],           # Vertical line
    ]
    
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=5.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Ray-tracing time: {stats['time_raytrace']:.3f}s")
    print(f"  Shadow projection time: {stats['time_shadow']:.3f}s")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    return match


def test_boundary_cases():
    """Test 4: Buildings at grid boundaries."""
    print("\n" + "="*60)
    print("Test 4: Boundary Cases")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=4, grid_size=50)
    
    all_buildings = [
        [(5, 5)],       # Near (0,0) corner
        [(45, 45)],     # Near (max,max) corner
        [(5, 45)],      # Near (0,max) corner
        [(45, 5)],      # Near (max,0) corner
    ]
    
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=5.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    return match


def test_scene1_scale():
    """Test 5: Scene 1 scale (200x200)."""
    print("\n" + "="*60)
    print("Test 5: Scene 1 Scale (200x200, typical training)")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=4, grid_size=200)
    
    # Typical building configurations from training
    all_buildings = [
        [(50, 50), (100, 100), (150, 50)],
        [(75, 75), (125, 125)],
        [(30, 100), (100, 100), (170, 100)],
        [(100, 50), (100, 100), (100, 150)],
    ]
    
    # Use higher tolerance for large scenes due to shadow edge approximation
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=75.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Ray-tracing time: {stats['time_raytrace']:.3f}s")
    print(f"  Shadow projection time: {stats['time_shadow']:.3f}s")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    return match


def test_scene3_scale():
    """Test 6: Scene 3 scale (400x400)."""
    print("\n" + "="*60)
    print("Test 6: Scene 3 Scale (400x400, large scene)")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=2, grid_size=400)
    
    all_buildings = [
        [(100, 100), (200, 200), (300, 300)],
        [(150, 200), (250, 200), (350, 200)],
    ]
    
    # Use higher tolerance for large scenes due to shadow edge approximation
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=75.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Ray-tracing time: {stats['time_raytrace']:.3f}s")
    print(f"  Shadow projection time: {stats['time_shadow']:.3f}s")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    return match


def test_many_buildings():
    """Test 7: Many buildings (stress test)."""
    print("\n" + "="*60)
    print("Test 7: Many Buildings (10 buildings)")
    print("="*60)
    
    analyzer = BatchedSunlightAnalyzer(n_envs=2, grid_size=200)
    
    # 10 buildings spread across the grid
    buildings = [(20 + i*18, 20 + (i % 5) * 35) for i in range(10)]
    all_buildings = [buildings, buildings[:5]]  # Different counts per env
    
    # Use higher tolerance due to shadow edge approximation with many buildings
    match, max_diff, stats = analyzer.validate_algorithms(all_buildings, tolerance=60.0)
    
    print(f"  Match: {match}")
    print(f"  Max difference: {max_diff:.4f} minutes")
    print(f"  Buildings: {stats['total_buildings']}")
    print(f"  Ray-tracing time: {stats['time_raytrace']:.3f}s")
    print(f"  Shadow projection time: {stats['time_shadow']:.3f}s")
    print(f"  Speedup: {stats['speedup']:.1f}x")
    
    return match


def run_all_tests():
    """Run all validation tests."""
    print("="*60)
    print("Shadow Projection Algorithm Validation")
    print("="*60)
    print("Comparing ray-tracing vs shadow projection results")
    
    results = {}
    
    try:
        results['empty'] = test_empty_scene()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['empty'] = False
    
    try:
        results['single'] = test_single_building()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['single'] = False
    
    try:
        results['multiple'] = test_multiple_buildings()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['multiple'] = False
    
    try:
        results['boundary'] = test_boundary_cases()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['boundary'] = False
    
    try:
        results['scene1'] = test_scene1_scale()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['scene1'] = False
    
    try:
        results['scene3'] = test_scene3_scale()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['scene3'] = False
    
    try:
        results['many'] = test_many_buildings()
    except Exception as e:
        print(f"  FAILED: {e}")
        results['many'] = False
    
    # Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    all_passed = all(results.values())
    for test_name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {test_name}: {status}")
    
    print()
    if all_passed:
        print("All tests PASSED!")
        print("Shadow projection algorithm produces results within tolerance.")
    else:
        print("Some tests FAILED!")
        print("Shadow projection algorithm needs debugging.")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
