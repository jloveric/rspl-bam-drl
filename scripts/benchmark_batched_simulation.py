#!/usr/bin/env python3
"""
Benchmark Script for Batched GPU Sunlight Simulation

This script verifies correctness and measures performance improvement of the
batched simulation approach compared to sequential simulation.

Tests:
1. Correctness: Verify batched results match sequential results
2. Performance: Measure SPS (Steps Per Second) with different environment counts
3. Memory: Monitor GPU memory usage

Usage:
    python scripts/benchmark_batched_simulation.py [--n-envs 8] [--steps 50] [--scene path/to/scene.yaml]
"""
import os
import sys
import time
import argparse
import numpy as np
import torch

# Configure PyTorch CUDA memory allocator
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# Add project root to path
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

from envs.building_layout_env import BuildingLayoutEnv
from envs.batched_vec_env import BatchedSunlightVecEnv
from simulator.batched_sunlight import BatchedSunlightAnalyzer
from simulator.sunlight_analysis import SunlightAnalyzer


def get_gpu_memory_mb():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def benchmark_sequential(n_envs: int, n_steps: int, scene_path: str = None):
    """
    Benchmark sequential simulation (one environment at a time).
    
    This represents the CURRENT approach where each environment runs its
    own simulation independently.
    """
    print("\n" + "=" * 60)
    print(f"Sequential Benchmark: {n_envs} environments, {n_steps} steps")
    print("=" * 60)
    
    # Create environments
    print("Creating environments...")
    envs = []
    for i in range(n_envs):
        env = BuildingLayoutEnv(
            scene_path=scene_path,
            use_mock_simulation=False,
            force_cpu=False,
        )
        env.reset(seed=42 + i)
        envs.append(env)
    
    initial_memory = get_gpu_memory_mb()
    print(f"  GPU memory after env creation: {initial_memory:.1f} MB")
    
    # Benchmark
    print("Running benchmark...")
    total_steps = 0
    start_time = time.time()
    
    for step in range(n_steps):
        for env in envs:
            # Get valid action
            mask = env.get_action_mask()
            valid_actions = np.where(mask)[0]
            if len(valid_actions) > 0:
                action = np.random.choice(valid_actions)
            else:
                action = 0
            
            # Step
            _, _, terminated, _, _ = env.step(action)
            total_steps += 1
            
            if terminated:
                env.reset()
    
    elapsed = time.time() - start_time
    sps = total_steps / elapsed
    
    peak_memory = get_gpu_memory_mb()
    
    print(f"\nResults:")
    print(f"  Total steps: {total_steps}")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  SPS: {sps:.2f}")
    print(f"  GPU memory: {peak_memory:.1f} MB")
    
    # Cleanup
    for env in envs:
        env.close()
    
    return {
        'total_steps': total_steps,
        'time': elapsed,
        'sps': sps,
        'memory_mb': peak_memory,
    }


def benchmark_batched(n_envs: int, n_steps: int, scene_path: str = None):
    """
    Benchmark batched simulation (all environments in one GPU call).
    
    This represents the NEW approach where all environments' simulations
    are batched into a single GPU kernel call.
    """
    print("\n" + "=" * 60)
    print(f"Batched Benchmark: {n_envs} environments, {n_steps} steps")
    print("=" * 60)
    
    # Create environments with deferred simulation
    print("Creating environments with deferred simulation...")
    envs = []
    for i in range(n_envs):
        env = BuildingLayoutEnv(
            scene_path=scene_path,
            use_mock_simulation=False,
            force_cpu=False,
            deferred_simulation=True,
        )
        env.reset(seed=42 + i)
        envs.append(env)
    
    # Create batched vec env
    print("Creating BatchedSunlightVecEnv...")
    vec_env = BatchedSunlightVecEnv(envs, device='cuda')
    
    initial_memory = get_gpu_memory_mb()
    print(f"  GPU memory after env creation: {initial_memory:.1f} MB")
    
    # Benchmark
    print("Running benchmark...")
    total_steps = 0
    start_time = time.time()
    
    for step in range(n_steps):
        # Get valid actions for all environments
        masks = vec_env.get_action_masks()
        actions = []
        for i in range(n_envs):
            valid_actions = np.where(masks[i])[0]
            if len(valid_actions) > 0:
                action = np.random.choice(valid_actions)
            else:
                action = 0
            actions.append(action)
        actions = np.array(actions)
        
        # Step all environments
        obs, rewards, dones, infos = vec_env.step(actions)
        total_steps += n_envs
        
        # Reset any terminated environments
        for i, done in enumerate(dones):
            if done:
                vec_env.envs[i].reset()
    
    elapsed = time.time() - start_time
    sps = total_steps / elapsed
    
    peak_memory = get_gpu_memory_mb()
    
    print(f"\nResults:")
    print(f"  Total steps: {total_steps}")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  SPS: {sps:.2f}")
    print(f"  GPU memory: {peak_memory:.1f} MB")
    
    # Cleanup
    vec_env.close()
    
    return {
        'total_steps': total_steps,
        'time': elapsed,
        'sps': sps,
        'memory_mb': peak_memory,
    }


def verify_correctness(scene_path: str = None):
    """
    Verify that batched simulation produces the same results as sequential.
    
    This ensures the batched implementation is correct before relying on
    its performance benefits.
    """
    print("\n" + "=" * 60)
    print("Correctness Verification")
    print("=" * 60)
    
    # Test building configurations
    test_buildings_list = [
        [(50, 50), (100, 100)],
        [(75, 75)],
        [(30, 30), (60, 60), (90, 90)],
        [],
    ]
    n_envs = len(test_buildings_list)
    
    # Get site dimensions (use default or from scene)
    if scene_path:
        from utils.scene_loader import load_scene
        scene = load_scene(scene_path)
        grid_size = max(scene.site_width, scene.site_height)
        obstacles = scene.obstacles
    else:
        grid_size = 200
        obstacles = []
    
    print(f"Testing with {n_envs} configurations, grid size {grid_size}x{grid_size}")
    
    # Run sequential simulation for each configuration
    print("\nRunning sequential simulations...")
    sequential_results = []
    
    # Change to simulator directory for relative path resolution
    original_cwd = os.getcwd()
    simulator_dir = project_root / "simulator"
    os.chdir(simulator_dir)
    try:
        analyzer = SunlightAnalyzer(
            "config.yaml",
            force_cpu=False,
            grid_size_override=grid_size,
        )
    finally:
        os.chdir(original_cwd)
    
    for buildings in test_buildings_list:
        if buildings:
            visible_counts = analyzer.analyze(buildings, obstacles=obstacles, quiet=True)
            # Convert to grid and duration
            grid = np.array(visible_counts).reshape(grid_size, grid_size).T
            time_per_ray = 480.0 / analyzer.num_rays
            duration_grid = grid * time_per_ray
        else:
            # No buildings - full sunlight
            duration_grid = np.full((grid_size, grid_size), 480.0)
        sequential_results.append(duration_grid)
    
    # Run batched simulation
    print("Running batched simulation...")
    batched_analyzer = BatchedSunlightAnalyzer(
        n_envs=n_envs,
        grid_size=grid_size,
        device='cuda',
        obstacles=obstacles,
    )
    batched_results = batched_analyzer.analyze_batched(test_buildings_list)
    
    # Compare results
    print("\nComparing results...")
    all_match = True
    tolerance = 1.0  # Allow 1 minute tolerance due to floating point differences
    
    for i, (seq, bat) in enumerate(zip(sequential_results, batched_results)):
        max_diff = np.max(np.abs(seq - bat))
        mean_diff = np.mean(np.abs(seq - bat))
        
        if max_diff > tolerance:
            print(f"  Config {i}: MISMATCH - max diff = {max_diff:.2f}, mean diff = {mean_diff:.2f}")
            all_match = False
        else:
            print(f"  Config {i}: MATCH - max diff = {max_diff:.4f}, mean diff = {mean_diff:.4f}")
    
    if all_match:
        print("\n✓ All configurations match within tolerance!")
    else:
        print("\n✗ Some configurations have significant differences!")
    
    return all_match


def run_scaling_test(max_envs: int, steps: int, scene_path: str = None):
    """
    Run scaling test to measure how SPS changes with environment count.
    """
    print("\n" + "=" * 60)
    print("Scaling Test: SPS vs Number of Environments")
    print("=" * 60)
    
    env_counts = [1, 2, 4, 8]
    if max_envs > 8:
        env_counts.extend([16, 32, max_envs])
    env_counts = [n for n in env_counts if n <= max_envs]
    
    sequential_results = []
    batched_results = []
    
    for n_envs in env_counts:
        print(f"\n--- Testing with {n_envs} environments ---")
        
        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Run sequential benchmark
        seq_result = benchmark_sequential(n_envs, steps // n_envs, scene_path)
        sequential_results.append(seq_result)
        
        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Run batched benchmark
        bat_result = benchmark_batched(n_envs, steps // n_envs, scene_path)
        batched_results.append(bat_result)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Summary: SPS Comparison")
    print("=" * 60)
    print(f"{'Envs':>6} | {'Sequential':>12} | {'Batched':>12} | {'Speedup':>10}")
    print("-" * 50)
    
    for i, n_envs in enumerate(env_counts):
        seq_sps = sequential_results[i]['sps']
        bat_sps = batched_results[i]['sps']
        speedup = bat_sps / seq_sps if seq_sps > 0 else 0
        print(f"{n_envs:>6} | {seq_sps:>10.2f} | {bat_sps:>10.2f} | {speedup:>8.2f}x")
    
    return sequential_results, batched_results


def main():
    parser = argparse.ArgumentParser(description='Benchmark Batched Sunlight Simulation')
    parser.add_argument('--n-envs', type=int, default=8,
                        help='Number of environments to benchmark (default: 8)')
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of steps per environment (default: 50)')
    parser.add_argument('--scene', type=str, default=None,
                        help='Path to scene YAML file (default: empty scene)')
    parser.add_argument('--skip-correctness', action='store_true',
                        help='Skip correctness verification')
    parser.add_argument('--skip-scaling', action='store_true',
                        help='Skip scaling test')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Batched GPU Sunlight Simulation Benchmark")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("WARNING: No GPU available - benchmark will run on CPU")
    
    # 1. Verify correctness
    if not args.skip_correctness:
        correct = verify_correctness(args.scene)
        if not correct:
            print("\nWARNING: Correctness check failed. Results may be unreliable.")
    
    # 2. Run scaling test
    if not args.skip_scaling:
        run_scaling_test(args.n_envs, args.steps * args.n_envs, args.scene)
    
    # 3. Single benchmark comparison
    print("\n" + "=" * 60)
    print(f"Direct Comparison: {args.n_envs} environments, {args.steps} steps")
    print("=" * 60)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    seq_result = benchmark_sequential(args.n_envs, args.steps, args.scene)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    bat_result = benchmark_batched(args.n_envs, args.steps, args.scene)
    
    # Final summary
    print("\n" + "=" * 60)
    print("Final Summary")
    print("=" * 60)
    print(f"Sequential SPS: {seq_result['sps']:.2f}")
    print(f"Batched SPS:    {bat_result['sps']:.2f}")
    speedup = bat_result['sps'] / seq_result['sps'] if seq_result['sps'] > 0 else 0
    print(f"Speedup:        {speedup:.2f}x")
    print(f"\nMemory Usage:")
    print(f"  Sequential: {seq_result['memory_mb']:.1f} MB")
    print(f"  Batched:    {bat_result['memory_mb']:.1f} MB")


if __name__ == "__main__":
    main()
