#!/usr/bin/env python3
"""
Cross-Scene Evaluation Script

Evaluate a trained model on a different scene than it was trained on.
This is useful for testing generalization capabilities of the learned policy.

Example Usage:
    # Evaluate scene1 model on scene2
    python scripts/evaluate_cross_scene.py \
        --model results/phase1_20260108_150940/models/best_model.zip \
        --scene scenes/scene2_center_barrier/scene.yaml \
        --episodes 20 \
        --output-dir results/cross_scene_eval

    # With custom settings
    python scripts/evaluate_cross_scene.py \
        --model results/phase1_20260108_150940/models/best_model.zip \
        --scene scenes/scene2_center_barrier/scene.yaml \
        --episodes 50 \
        --max-buildings 15 \
        --seed 123 \
        --output-dir results/scene1_on_scene2_eval
"""
import argparse
import os
import sys
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from envs.building_layout_env import BuildingLayoutEnv
from envs.sunlight_wrapper import SunlightSimulator
from utils.visualize import visualize_layout_with_quality
from utils.scene_loader import load_scene, Scene


def mask_fn(env):
    """Action mask function for ActionMasker wrapper."""
    return env.get_action_mask()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate a trained model on a different scene (cross-scene evaluation)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic cross-scene evaluation (scene1 model on scene2)
  python scripts/evaluate_cross_scene.py \\
      --model results/phase1_20260108_150940/models/best_model.zip \\
      --scene scenes/scene2_center_barrier/scene.yaml

  # Full evaluation with all options
  python scripts/evaluate_cross_scene.py \\
      --model results/phase1_20260108_150940/models/best_model.zip \\
      --scene scenes/scene2_center_barrier/scene.yaml \\
      --episodes 50 \\
      --max-buildings 15 \\
      --seed 42 \\
      --output-dir results/cross_scene_eval \\
      --save-all-layouts
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help='Path to trained model (.zip file)'
    )
    
    parser.add_argument(
        '--scene', '-s',
        type=str,
        required=True,
        help='Path to target scene YAML file for evaluation (e.g., scenes/scene2_center_barrier/scene.yaml)'
    )
    
    # Optional arguments
    parser.add_argument(
        '--episodes', '-e',
        type=int,
        default=20,
        help='Number of evaluation episodes (default: 20)'
    )
    
    parser.add_argument(
        '--max-buildings',
        type=int,
        default=None,
        help='Maximum buildings per episode (default: no limit)'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='Directory to save evaluation results (default: auto-generated based on timestamp)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--deterministic',
        action='store_true',
        default=True,
        help='Use deterministic policy (default: True)'
    )
    
    parser.add_argument(
        '--stochastic',
        action='store_true',
        help='Use stochastic policy instead of deterministic'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Run BOTH deterministic and stochastic evaluation and compare results'
    )
    
    parser.add_argument(
        '--save-all-layouts',
        action='store_true',
        help='Save visualization for ALL episodes (not just best)'
    )
    
    parser.add_argument(
        '--use-mock',
        action='store_true',
        help='Use mock simulation instead of real sunlight simulation'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )
    
    return parser.parse_args()


def run_single_episode(
    env: BuildingLayoutEnv,
    model: MaskablePPO,
    deterministic: bool = True,
    verbose: bool = False,
    obs_info: tuple = None,
) -> Dict[str, Any]:
    """
    Run a single evaluation episode with action masking.
    
    Args:
        env: The environment (should be wrapped with ActionMasker)
        model: The trained MaskablePPO model
        deterministic: Whether to use deterministic policy
        verbose: Whether to print detailed step info
        obs_info: Optional (obs, info) tuple from a prior reset. If provided,
                  skip reset to preserve seeded state from caller.
    
    Returns:
        Dictionary with episode statistics and results
    """
    # BUG FIX: Use pre-reset obs_info if provided to preserve seed reproducibility
    if obs_info is not None:
        obs, info = obs_info
    else:
        obs, info = env.reset()
    done = False
    
    total_reward = 0.0
    steps = 0
    valid_placements = 0
    invalid_placements = 0
    placements_history = []
    
    while not done:
        # Get action mask from base environment
        base_env = env
        while hasattr(base_env, 'env'):
            base_env = base_env.env
        action_masks = base_env.get_action_mask()
        
        # Check if any valid actions remain
        if not np.any(action_masks):
            if verbose:
                print(f"    No valid actions at step {steps}")
            break
        
        # Get action from model with action masking
        action, _ = model.predict(
            obs,
            deterministic=deterministic,
            action_masks=action_masks
        )
        
        # Take step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        total_reward += reward
        steps += 1
        
        # Track placements
        if info.get('placement_valid', False):
            valid_placements += 1
            placements_history.append({
                'step': steps,
                'center': info.get('building_center'),
                'valid': True,
            })
        else:
            invalid_placements += 1
            placements_history.append({
                'step': steps,
                'reason': info.get('failure_reason'),
                'valid': False,
            })
        
        if verbose:
            print(f"    Step {steps}: action={action}, reward={reward:.3f}, valid={info.get('placement_valid', False)}")
    
    # Get final state from base environment
    base_env = env
    while hasattr(base_env, 'env'):
        base_env = base_env.env
    
    # Get building list
    buildings = list(base_env.buildings)
    
    # Compute layout quality
    quality, quality_details = base_env.compute_layout_quality()
    
    # Get sunlight grid for visualization
    sunlight_grid = None
    if hasattr(base_env, 'sunlight_grid') and base_env.sunlight_grid is not None:
        sunlight_grid = base_env.sunlight_grid.copy()
    
    return {
        'total_reward': float(total_reward),
        'steps': steps,
        'valid_placements': valid_placements,
        'invalid_placements': invalid_placements,
        'num_buildings': len(buildings),
        'buildings': buildings,
        'quality': float(quality),
        'quality_details': quality_details,
        'sunlight_grid': sunlight_grid,
        'placements_history': placements_history,
        'termination_reason': info.get('termination_reason', 'unknown'),
    }


def evaluate_cross_scene(
    model_path: str,
    scene_path: str,
    episodes: int = 20,
    max_buildings: Optional[int] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
    deterministic: bool = True,
    save_all_layouts: bool = False,
    use_mock: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a trained model on a different scene.
    
    Args:
        model_path: Path to trained model (.zip file)
        scene_path: Path to target scene YAML file
        episodes: Number of evaluation episodes
        max_buildings: Maximum buildings per episode (None = no limit)
        output_dir: Directory to save results
        seed: Random seed
        deterministic: Whether to use deterministic policy
        save_all_layouts: Whether to save visualizations for all episodes
        use_mock: Whether to use mock simulation
        verbose: Whether to print detailed output
    
    Returns:
        Dictionary with evaluation results and statistics
    """
    # Validate inputs
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not os.path.exists(scene_path):
        raise FileNotFoundError(f"Scene file not found: {scene_path}")
    
    # Load scene info
    scene = load_scene(scene_path)
    
    # Create output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = Path(model_path).stem
        scene_name = scene.name
        output_dir = f"results/cross_scene_{model_name}_on_{scene_name}_{timestamp}"
    
    os.makedirs(output_dir, exist_ok=True)
    layouts_dir = os.path.join(output_dir, "layouts")
    os.makedirs(layouts_dir, exist_ok=True)
    
    # Print configuration
    print("=" * 70)
    print("CROSS-SCENE EVALUATION")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Target Scene: {scene_path}")
    print(f"  Scene Name: {scene.name}")
    print(f"  Description: {scene.description}")
    print(f"  Obstacles: {len(scene.obstacles)}")
    for obs in scene.obstacles:
        print(f"    - {obs.name}: ({obs.x}, {obs.y}), {obs.width}x{obs.depth}x{obs.height}m")
    print("-" * 70)
    print(f"Episodes: {episodes}")
    print(f"Max buildings: {max_buildings or 'no limit'}")
    print(f"Policy mode: {'deterministic' if deterministic else 'stochastic'}")
    print(f"Simulation: {'mock' if use_mock else 'real sunlight'}")
    print(f"Seed: {seed}")
    print(f"Output: {output_dir}")
    print("=" * 70 + "\n")
    
    # Load model
    print("Loading model...")
    model = MaskablePPO.load(model_path)
    print(f"Model loaded successfully.\n")
    
    # Run evaluation episodes
    print(f"Running {episodes} evaluation episodes...\n")
    
    all_results = []
    best_quality = -float('inf')
    best_result = None
    best_idx = 0
    
    start_time = time.time()
    
    for ep in range(episodes):
        # Create fresh environment for each episode
        base_env = BuildingLayoutEnv(
            max_buildings=max_buildings,
            use_mock_simulation=use_mock,
            render_mode='rgb_array',
            scene_path=scene_path,
        )
        env = ActionMasker(base_env, mask_fn)
        
        # Set seed for reproducibility
        # BUG FIX: Removed redundant np.random.seed() - env.reset(seed=...) handles seeding
        # The environment's internal np_random generator is properly seeded by reset()
        obs_info = env.reset(seed=seed + ep)
        
        # Run episode (pass obs_info to avoid double reset which loses seed)
        result = run_single_episode(
            env=env,
            model=model,
            deterministic=deterministic,
            verbose=verbose,
            obs_info=obs_info,
        )
        
        result['episode'] = ep + 1
        all_results.append(result)
        
        # Track best
        if result['quality'] > best_quality:
            best_quality = result['quality']
            best_result = result
            best_idx = ep
        
        # Print episode summary
        quality_str = f"Quality={result['quality']:.4f}"
        details = result['quality_details']
        sunlight_str = f"Sun={details.get('sunlight_score', 0):.3f}"
        dist_str = f"Dist={details.get('distribution_score', 0):.3f}"
        
        print(f"Episode {ep + 1:3d}/{episodes}: "
              f"Buildings={result['num_buildings']:2d}, "
              f"{quality_str}, {sunlight_str}, {dist_str}, "
              f"Reward={result['total_reward']:.2f}, "
              f"Steps={result['steps']:3d}")
        
        # Save layout visualization if requested or if best so far
        if save_all_layouts or result['quality'] == best_quality:
            save_path = os.path.join(layouts_dir, f'layout_{ep + 1:02d}.png')
            visualize_layout_with_quality(
                buildings=result['buildings'],
                quality_details=result['quality_details'],
                sunlight_map=result['sunlight_grid'],
                obstacles=scene.obstacles,
                save_path=save_path,
                title=f'Episode {ep + 1}: {result["num_buildings"]} buildings, Quality={result["quality"]:.4f}',
                show=False,
            )
        
        # Cleanup
        base_env.close()
    
    elapsed_time = time.time() - start_time
    
    # Save best layout
    if best_result is not None:
        best_save_path = os.path.join(layouts_dir, 'best_layout.png')
        visualize_layout_with_quality(
            buildings=best_result['buildings'],
            quality_details=best_result['quality_details'],
            sunlight_map=best_result['sunlight_grid'],
            obstacles=scene.obstacles,
            save_path=best_save_path,
            title=f'BEST Layout (Episode {best_idx + 1}): {best_result["num_buildings"]} buildings, Quality={best_result["quality"]:.4f}',
            show=False,
        )
    
    # Compute aggregate statistics
    rewards = [r['total_reward'] for r in all_results]
    buildings = [r['num_buildings'] for r in all_results]
    qualities = [r['quality'] for r in all_results]
    sunlight_scores = [r['quality_details'].get('sunlight_score', 0) for r in all_results]
    dist_scores = [r['quality_details'].get('distribution_score', 0) for r in all_results]
    valid_pcts = [r['valid_placements'] / max(r['steps'], 1) * 100 for r in all_results]
    
    # Summary statistics
    summary = {
        'config': {
            'model_path': model_path,
            'scene_path': scene_path,
            'scene_name': scene.name,
            'episodes': episodes,
            'max_buildings': max_buildings,
            'deterministic': deterministic,
            'use_mock': use_mock,
            'seed': seed,
        },
        'statistics': {
            'reward': {
                'mean': float(np.mean(rewards)),
                'std': float(np.std(rewards)),
                'min': float(np.min(rewards)),
                'max': float(np.max(rewards)),
            },
            'buildings': {
                'mean': float(np.mean(buildings)),
                'std': float(np.std(buildings)),
                'min': int(np.min(buildings)),
                'max': int(np.max(buildings)),
            },
            'quality': {
                'mean': float(np.mean(qualities)),
                'std': float(np.std(qualities)),
                'min': float(np.min(qualities)),
                'max': float(np.max(qualities)),
            },
            'sunlight_score': {
                'mean': float(np.mean(sunlight_scores)),
                'std': float(np.std(sunlight_scores)),
            },
            'distribution_score': {
                'mean': float(np.mean(dist_scores)),
                'std': float(np.std(dist_scores)),
            },
            'valid_placement_rate': {
                'mean': float(np.mean(valid_pcts)),
                'std': float(np.std(valid_pcts)),
            },
        },
        'best_episode': {
            'episode': best_idx + 1,
            'num_buildings': best_result['num_buildings'],
            'quality': best_result['quality'],
            'quality_details': {k: float(v) if isinstance(v, (float, np.floating)) else v 
                               for k, v in best_result['quality_details'].items()},
            'buildings': [(int(x), int(y)) for x, y in best_result['buildings']],
            'total_reward': best_result['total_reward'],
        },
        'all_episodes': [
            {
                'episode': r['episode'],
                'num_buildings': r['num_buildings'],
                'quality': r['quality'],
                'total_reward': r['total_reward'],
                'buildings': [(int(x), int(y)) for x, y in r['buildings']],
            }
            for r in all_results
        ],
        'elapsed_time_seconds': elapsed_time,
        'timestamp': datetime.now().isoformat(),
    }
    
    # Save summary JSON
    summary_path = os.path.join(output_dir, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Episodes evaluated: {episodes}")
    print(f"Elapsed time: {elapsed_time:.1f} seconds ({elapsed_time/episodes:.2f}s per episode)")
    print("-" * 70)
    print(f"Buildings placed:")
    print(f"  Mean: {np.mean(buildings):.1f} +/- {np.std(buildings):.1f}")
    print(f"  Range: [{np.min(buildings)}, {np.max(buildings)}]")
    print(f"Quality scores:")
    print(f"  Mean: {np.mean(qualities):.4f} +/- {np.std(qualities):.4f}")
    print(f"  Range: [{np.min(qualities):.4f}, {np.max(qualities):.4f}]")
    print(f"Sunlight score: {np.mean(sunlight_scores):.4f} +/- {np.std(sunlight_scores):.4f}")
    print(f"Distribution score: {np.mean(dist_scores):.4f} +/- {np.std(dist_scores):.4f}")
    print(f"Valid placement rate: {np.mean(valid_pcts):.1f}% +/- {np.std(valid_pcts):.1f}%")
    print("-" * 70)
    print(f"Best episode: #{best_idx + 1}")
    print(f"  Buildings: {best_result['num_buildings']}")
    print(f"  Quality: {best_result['quality']:.4f}")
    print(f"  Layout: {best_result['buildings']}")
    print("=" * 70)
    print(f"\nResults saved to: {output_dir}/")
    print(f"  - evaluation_summary.json")
    print(f"  - layouts/best_layout.png")
    if save_all_layouts:
        print(f"  - layouts/layout_*.png (all episodes)")
    print("=" * 70)
    
    return summary


def compare_evaluation_modes(
    model_path: str,
    scene_path: str,
    episodes: int = 20,
    max_buildings: Optional[int] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
    save_all_layouts: bool = False,
    use_mock: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run both deterministic and stochastic evaluation and compare results.
    
    This helps understand the gap between the model's "confident" strategy
    (deterministic) and its exploratory potential (stochastic).
    """
    # Create output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = Path(model_path).stem
        scene = load_scene(scene_path)
        scene_name = scene.name
        output_dir = f"results/compare_{model_name}_on_{scene_name}_{timestamp}"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("COMPARISON MODE: Deterministic vs Stochastic Evaluation")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Scene: {scene_path}")
    print(f"Episodes per mode: {episodes}")
    print("=" * 70 + "\n")
    
    # Run deterministic evaluation
    print("\n" + "-" * 70)
    print("PHASE 1: DETERMINISTIC EVALUATION")
    print("-" * 70)
    det_output = os.path.join(output_dir, "deterministic")
    det_summary = evaluate_cross_scene(
        model_path=model_path,
        scene_path=scene_path,
        episodes=episodes,
        max_buildings=max_buildings,
        output_dir=det_output,
        seed=seed,
        deterministic=True,
        save_all_layouts=save_all_layouts,
        use_mock=use_mock,
        verbose=verbose,
    )
    
    # Run stochastic evaluation
    print("\n" + "-" * 70)
    print("PHASE 2: STOCHASTIC EVALUATION (Exploratory)")
    print("-" * 70)
    stoch_output = os.path.join(output_dir, "stochastic")
    stoch_summary = evaluate_cross_scene(
        model_path=model_path,
        scene_path=scene_path,
        episodes=episodes,
        max_buildings=max_buildings,
        output_dir=stoch_output,
        seed=seed,
        deterministic=False,
        save_all_layouts=save_all_layouts,
        use_mock=use_mock,
        verbose=verbose,
    )
    
    # Compare results
    det_stats = det_summary['statistics']
    stoch_stats = stoch_summary['statistics']
    
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY: Deterministic vs Stochastic")
    print("=" * 70)
    print(f"{'Metric':<25} {'Deterministic':>15} {'Stochastic':>15} {'Δ':>10}")
    print("-" * 70)
    
    # Buildings comparison
    det_buildings = det_stats['buildings']
    stoch_buildings = stoch_stats['buildings']
    print(f"{'Buildings (mean)':<25} {det_buildings['mean']:>15.1f} {stoch_buildings['mean']:>15.1f} {stoch_buildings['mean'] - det_buildings['mean']:>+10.1f}")
    print(f"{'Buildings (max)':<25} {det_buildings['max']:>15d} {stoch_buildings['max']:>15d} {stoch_buildings['max'] - det_buildings['max']:>+10d}")
    print(f"{'Buildings (min)':<25} {det_buildings['min']:>15d} {stoch_buildings['min']:>15d} {stoch_buildings['min'] - det_buildings['min']:>+10d}")
    print(f"{'Buildings (std)':<25} {det_buildings['std']:>15.2f} {stoch_buildings['std']:>15.2f} {stoch_buildings['std'] - det_buildings['std']:>+10.2f}")
    
    # Quality comparison
    det_quality = det_stats['quality']
    stoch_quality = stoch_stats['quality']
    print(f"{'Quality (mean)':<25} {det_quality['mean']:>15.4f} {stoch_quality['mean']:>15.4f} {stoch_quality['mean'] - det_quality['mean']:>+10.4f}")
    print(f"{'Quality (max)':<25} {det_quality['max']:>15.4f} {stoch_quality['max']:>15.4f} {stoch_quality['max'] - det_quality['max']:>+10.4f}")
    
    # Best episodes
    det_best = det_summary['best_episode']
    stoch_best = stoch_summary['best_episode']
    print("-" * 70)
    print(f"{'Best Episode Buildings':<25} {det_best['num_buildings']:>15d} {stoch_best['num_buildings']:>15d}")
    print(f"{'Best Episode Quality':<25} {det_best['quality']:>15.4f} {stoch_best['quality']:>15.4f}")
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    building_gap = stoch_buildings['max'] - det_buildings['max']
    if building_gap > 0:
        print(f"✓ Stochastic exploration found {building_gap} MORE buildings than deterministic!")
        print(f"  → The model has untapped potential that exploration can unlock.")
    elif building_gap < 0:
        print(f"✗ Deterministic achieved {-building_gap} more buildings than stochastic max.")
        print(f"  → The model's learned policy is already optimal.")
    else:
        print(f"= Both modes achieved the same maximum building count.")
    
    variance_ratio = stoch_buildings['std'] / max(det_buildings['std'], 0.001)
    if variance_ratio > 2:
        print(f"⚠ Stochastic has {variance_ratio:.1f}x higher variance - results are inconsistent.")
    elif det_buildings['std'] < 0.1:
        print(f"! Deterministic has near-zero variance - policy is fully converged.")
    
    print("=" * 70)
    
    # Save comparison summary
    comparison = {
        'model_path': model_path,
        'scene_path': scene_path,
        'episodes_per_mode': episodes,
        'deterministic': det_summary,
        'stochastic': stoch_summary,
        'comparison': {
            'building_gap': int(stoch_buildings['max'] - det_buildings['max']),
            'mean_building_diff': float(stoch_buildings['mean'] - det_buildings['mean']),
            'quality_gap': float(stoch_quality['max'] - det_quality['max']),
            'stochastic_variance': float(stoch_buildings['std']),
            'deterministic_variance': float(det_buildings['std']),
        },
        'timestamp': datetime.now().isoformat(),
    }
    
    comparison_path = os.path.join(output_dir, 'comparison_summary.json')
    with open(comparison_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\nComparison saved to: {comparison_path}")
    print(f"Deterministic results: {det_output}/")
    print(f"Stochastic results: {stoch_output}/")
    
    return comparison


def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        if args.compare:
            # Run comparison mode
            summary = compare_evaluation_modes(
                model_path=args.model,
                scene_path=args.scene,
                episodes=args.episodes,
                max_buildings=args.max_buildings,
                output_dir=args.output_dir,
                seed=args.seed,
                save_all_layouts=args.save_all_layouts,
                use_mock=args.use_mock,
                verbose=args.verbose,
            )
        else:
            # Single mode evaluation
            deterministic = not args.stochastic
            summary = evaluate_cross_scene(
                model_path=args.model,
                scene_path=args.scene,
                episodes=args.episodes,
                max_buildings=args.max_buildings,
                output_dir=args.output_dir,
                seed=args.seed,
                deterministic=deterministic,
                save_all_layouts=args.save_all_layouts,
                use_mock=args.use_mock,
                verbose=args.verbose,
            )
        
        return 0
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        return 1
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
