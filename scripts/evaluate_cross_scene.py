#!/usr/bin/env python3
"""
Cross-Scene Evaluation Script

Evaluate a trained model on a different scene than it was trained on.
This is useful for testing generalization capabilities of the learned policy.

Example Usage:
    # Evaluate model on scene1_large (400x400)
    python scripts/evaluate_cross_scene.py \
        --model results/scene1_train_20260108_150940/models/best_model.zip \
        --scene scenes/scene1_large/scene.yaml \
        --episodes 20 \
        --output-dir results/cross_scene_eval

    # With custom settings
    python scripts/evaluate_cross_scene.py \
        --model results/scene1_train_20260108_150940/models/best_model.zip \
        --scene scenes/scene1_large/scene.yaml \
        --episodes 50 \
        --max-buildings 15 \
        --seed 123 \
        --output-dir results/eval_large_scene
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from envs.building_layout_env import BuildingLayoutEnv, clear_static_scene_geometry_cache
from scripts.run_local_inference import (
    compute_scene_constraint_summary,
    rank_results,
    resolve_model_observation_spec,
    serialize_layout_for_summary,
    validate_layout_boundary_clearance,
    validate_layout_geometry,
)
from utils.sb3_compat import ensure_maskable_categorical_simplex_patch
from utils.visualize import visualize_layout_with_quality
from utils.scene_loader import load_scene, Scene

ensure_maskable_categorical_simplex_patch()


def mask_fn(env: BuildingLayoutEnv) -> np.ndarray:
    """Action mask function for ActionMasker wrapper."""
    return env.get_action_mask()


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate a trained model on a different scene (cross-scene evaluation)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic evaluation on scene1_large (400x400)
  python scripts/evaluate_cross_scene.py \\
      --model results/scene1_train_20260108_150940/models/best_model.zip \\
      --scene scenes/scene1_large/scene.yaml

  # Full evaluation with all options
  python scripts/evaluate_cross_scene.py \\
      --model results/scene1_train_20260108_150940/models/best_model.zip \\
      --scene scenes/scene1_large/scene.yaml \\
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
        help='Path to target scene YAML file for evaluation (e.g., scenes/scene1_large/scene.yaml)'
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
    
    policy_group = parser.add_mutually_exclusive_group()
    policy_group.add_argument(
        '--deterministic',
        action='store_true',
        help='Use deterministic policy actions'
    )
    policy_group.add_argument(
        '--stochastic',
        action='store_true',
        help='Use stochastic policy actions'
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
    
    args = parser.parse_args()
    if not args.deterministic and not args.stochastic:
        args.deterministic = True
    return args


def run_single_episode(
    env: BuildingLayoutEnv,
    model: MaskablePPO,
    deterministic: bool = True,
    verbose: bool = False,
    obs_info: Optional[Tuple[Any, Dict[str, Any]]] = None,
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
    termination_reason = info.get('termination_reason', 'unknown')
    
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
            termination_reason = 'no_valid_actions'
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
        termination_reason = info.get('termination_reason', termination_reason)
    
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
        'termination_reason': termination_reason,
    }


def compute_episode_statistics(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute aggregate metrics for a set of evaluation episodes."""
    if not results:
        return {
            'reward': {'mean': None, 'std': None, 'min': None, 'max': None},
            'buildings': {'mean': None, 'std': None, 'min': None, 'max': None},
            'quality': {'mean': None, 'std': None, 'min': None, 'max': None},
            'sunlight_score': {'mean': None, 'std': None},
            'distribution_score': {'mean': None, 'std': None},
            'valid_placement_rate': {'mean': None, 'std': None},
        }

    rewards = [float(result['total_reward']) for result in results]
    buildings = [int(result['num_buildings']) for result in results]
    qualities = [float(result['quality']) for result in results]
    sunlight_scores = [
        float(result['quality_details'].get('sunlight_score', 0.0))
        for result in results
    ]
    dist_scores = [
        float(result['quality_details'].get('distribution_score', 0.0))
        for result in results
    ]
    valid_pcts = [
        float(result['valid_placements']) / max(int(result['steps']), 1) * 100.0
        for result in results
    ]

    return {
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
    }


def serialize_evaluation_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize one evaluation episode into a JSON-safe payload."""
    serialized = {
        'episode': int(result['episode']),
        'num_buildings': int(result['num_buildings']),
        'quality': float(result['quality']),
        'quality_details': {
            key: float(value) if isinstance(value, (float, np.floating)) else value
            for key, value in result['quality_details'].items()
        },
        'total_reward': float(result['total_reward']),
        'steps': int(result['steps']),
        'valid_placements': int(result['valid_placements']),
        'invalid_placements': int(result['invalid_placements']),
        'termination_reason': result.get('termination_reason'),
        'buildings': serialize_layout_for_summary(result['buildings']),
        'boundary_clearance_valid': bool(result.get('boundary_clearance_valid', True)),
        'boundary_clearance_reason': result.get('boundary_clearance_reason'),
        'geometry_valid': bool(result.get('geometry_valid', True)),
        'geometry_validation_reason': result.get('geometry_validation_reason'),
    }
    if result.get('boundary_failing_building_index') is not None:
        serialized['boundary_failing_building_index'] = int(
            result['boundary_failing_building_index']
        )
    if result.get('boundary_failing_building') is not None:
        serialized['boundary_failing_building'] = list(result['boundary_failing_building'])
    if result.get('geometry_failing_building_index') is not None:
        serialized['geometry_failing_building_index'] = int(
            result['geometry_failing_building_index']
        )
    if result.get('geometry_failing_building') is not None:
        serialized['geometry_failing_building'] = list(result['geometry_failing_building'])
    return serialized


def build_best_episode_payload(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the persisted best-episode payload, handling empty valid sets."""
    if result is None:
        return {
            'episode': None,
            'num_buildings': None,
            'quality': None,
            'quality_details': None,
            'buildings': None,
            'total_reward': None,
        }
    return {
        'episode': int(result['episode']),
        'num_buildings': int(result['num_buildings']),
        'quality': float(result['quality']),
        'quality_details': {
            key: float(value) if isinstance(value, (float, np.floating)) else value
            for key, value in result['quality_details'].items()
        },
        'buildings': serialize_layout_for_summary(result['buildings']),
        'total_reward': float(result['total_reward']),
    }


def annotate_evaluation_results(
    scene_path: str,
    policy_observation_mode: str,
    max_observation_dim: Optional[int],
    results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate evaluation layouts against scene boundaries and geometry rules."""
    validation_env = BuildingLayoutEnv(
        use_mock_simulation=True,
        max_buildings=None,
        max_observation_dim=max_observation_dim,
        policy_observation_mode=policy_observation_mode,
        scene_path=scene_path,
    )
    try:
        valid_results: List[Dict[str, Any]] = []
        rejected_results: List[Dict[str, Any]] = []
        annotated_results: List[Dict[str, Any]] = []
        for result in results:
            annotated_result = dict(result)
            boundary_validation = validate_layout_boundary_clearance(
                validation_env,
                annotated_result['buildings'],
            )
            geometry_validation = validate_layout_geometry(
                validation_env,
                annotated_result['buildings'],
            )
            annotated_result['boundary_clearance_valid'] = bool(boundary_validation['valid'])
            annotated_result['boundary_clearance_reason'] = boundary_validation['reason']
            annotated_result['boundary_failing_building_index'] = boundary_validation[
                'failing_building_index'
            ]
            annotated_result['boundary_failing_building'] = boundary_validation[
                'failing_building'
            ]
            annotated_result['geometry_valid'] = bool(geometry_validation['valid'])
            annotated_result['geometry_validation_reason'] = geometry_validation['reason']
            annotated_result['geometry_failing_building_index'] = geometry_validation[
                'failing_building_index'
            ]
            annotated_result['geometry_failing_building'] = geometry_validation[
                'failing_building'
            ]
            annotated_results.append(annotated_result)
            if (
                annotated_result['boundary_clearance_valid']
                and annotated_result['geometry_valid']
            ):
                valid_results.append(annotated_result)
            else:
                rejected_results.append(annotated_result)
        return valid_results, rejected_results, annotated_results
    finally:
        validation_env.close()


def format_optional_number(value: Optional[float], spec: str) -> str:
    """Format one optional number for console reporting."""
    if value is None:
        return 'N/A'
    return format(value, spec)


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
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(scene_path):
        raise FileNotFoundError(f"Scene file not found: {scene_path}")

    scene = load_scene(scene_path)
    scene_mask = scene.get_buildable_mask() if (scene.has_boundary() or scene.has_cutouts()) else None
    scene_constraint_summary = compute_scene_constraint_summary(scene)

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = Path(model_path).stem
        scene_name = scene.name
        output_dir = f"results/cross_scene_{model_name}_on_{scene_name}_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)
    layouts_dir = os.path.join(output_dir, "layouts")
    os.makedirs(layouts_dir, exist_ok=True)

    print("=" * 70)
    print("CROSS-SCENE EVALUATION")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Target Scene: {scene_path}")
    print(f"  Scene Name: {scene.name}")
    print(f"  Description: {scene.description}")
    print(f"  Obstacles: {len(scene.obstacles)}")
    for obs in scene.obstacles:
        print(
            f"    - {obs.name}: ({obs.x}, {obs.y}), "
            f"{obs.width}x{obs.depth}x{obs.height}m"
        )
    print(
        f"  Boundary-aware area: raw buildable "
        f"{scene_constraint_summary['buildable_area_pct']:.1f}% | "
        f"footprint-safe centers {scene_constraint_summary['center_safe_area_pct']:.1f}%"
    )
    print("-" * 70)
    print(f"Episodes: {episodes}")
    print(f"Max buildings: {max_buildings or 'no limit'}")
    print(f"Policy mode: {'deterministic' if deterministic else 'stochastic'}")
    print(f"Simulation: {'mock' if use_mock else 'real sunlight'}")
    print(f"Seed: {seed}")
    print(f"Output: {output_dir}")
    print("=" * 70 + "\n")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("Loading model...")
    model_device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MaskablePPO.load(model_path, device=model_device)
    resolved_policy_observation_mode, resolved_max_observation_dim = resolve_model_observation_spec(
        model=model,
        requested_policy_observation_mode="spatial",
        requested_max_observation_dim=None,
    )
    print(
        "Resolved policy observation mode: "
        f"{resolved_policy_observation_mode} "
        f"(max_observation_dim={resolved_max_observation_dim})"
    )
    print(f"Model device: {model_device}")
    print("Model loaded successfully.\n")

    print(f"Running {episodes} evaluation episodes...\n")
    all_results: List[Dict[str, Any]] = []
    start_time = time.time()
    base_env = BuildingLayoutEnv(
        max_buildings=max_buildings,
        use_mock_simulation=use_mock,
        render_mode='rgb_array',
        scene_path=scene_path,
        policy_observation_mode=resolved_policy_observation_mode,
        max_observation_dim=resolved_max_observation_dim,
    )
    env = ActionMasker(base_env, mask_fn)
    try:
        for ep in range(episodes):
            obs_info = env.reset(seed=seed + ep)
            result = run_single_episode(
                env=env,
                model=model,
                deterministic=deterministic,
                verbose=verbose,
                obs_info=obs_info,
            )
            result['episode'] = ep + 1
            all_results.append(result)

            details = result['quality_details']
            print(
                f"Episode {ep + 1:3d}/{episodes}: "
                f"Buildings={result['num_buildings']:2d}, "
                f"Quality={result['quality']:.4f}, "
                f"Sun={details.get('sunlight_score', 0):.3f}, "
                f"Dist={details.get('distribution_score', 0):.3f}, "
                f"Reward={result['total_reward']:.2f}, "
                f"Steps={result['steps']:3d}"
            )
    finally:
        env.close()
        if model_device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        clear_static_scene_geometry_cache()

    elapsed_time = time.time() - start_time
    valid_results, rejected_results, annotated_results = annotate_evaluation_results(
        scene_path=scene_path,
        policy_observation_mode=resolved_policy_observation_mode,
        max_observation_dim=resolved_max_observation_dim,
        results=all_results,
    )
    ranked_valid_results = rank_results(valid_results)
    best_result = ranked_valid_results[0] if ranked_valid_results else None

    if save_all_layouts:
        for result in annotated_results:
            save_path = os.path.join(layouts_dir, f"layout_{result['episode']:02d}.png")
            status_label = (
                "VALID"
                if result['boundary_clearance_valid'] and result['geometry_valid']
                else f"REJECTED: {result.get('geometry_validation_reason') or result.get('boundary_clearance_reason')}"
            )
            visualize_layout_with_quality(
                buildings=result['buildings'],
                quality_details=result['quality_details'],
                sunlight_map=result['sunlight_grid'],
                obstacles=scene.obstacles,
                scene_mask=scene_mask,
                save_path=save_path,
                title=(
                    f"Episode {result['episode']}: {result['num_buildings']} buildings, "
                    f"Quality={result['quality']:.4f}, {status_label}"
                ),
                show=False,
                site_width=scene.site_width,
                site_height=scene.site_height,
            )

    best_save_path: Optional[str] = None
    if best_result is not None:
        best_save_path = os.path.join(layouts_dir, 'best_layout.png')
        visualize_layout_with_quality(
            buildings=best_result['buildings'],
            quality_details=best_result['quality_details'],
            sunlight_map=best_result['sunlight_grid'],
            obstacles=scene.obstacles,
            scene_mask=scene_mask,
            save_path=best_save_path,
            title=(
                f"BEST Layout (Episode {best_result['episode']}): "
                f"{best_result['num_buildings']} buildings, "
                f"Quality={best_result['quality']:.4f}"
            ),
            show=False,
            site_width=scene.site_width,
            site_height=scene.site_height,
        )

    valid_stats = compute_episode_statistics(valid_results)
    all_stats = compute_episode_statistics(all_results)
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
            'policy_observation_mode': resolved_policy_observation_mode,
            'max_observation_dim': resolved_max_observation_dim,
        },
        'scene_constraints': scene_constraint_summary,
        'validation': {
            'valid_episode_count': len(valid_results),
            'rejected_episode_count': len(rejected_results),
        },
        'statistics_scope': 'valid_episodes_only_after_boundary_and_geometry_validation',
        'statistics': valid_stats,
        'all_episode_statistics_scope': 'all_evaluated_episodes_before_post_validation_filtering',
        'all_episode_statistics': all_stats,
        'best_episode': build_best_episode_payload(best_result),
        'best_layout_path': best_save_path,
        'all_episodes': [serialize_evaluation_result(result) for result in annotated_results],
        'valid_episodes': [serialize_evaluation_result(result) for result in valid_results],
        'rejected_episodes': [
            serialize_evaluation_result(result) for result in rejected_results
        ],
        'elapsed_time_seconds': elapsed_time,
        'timestamp': datetime.now().isoformat(),
    }

    summary_path = os.path.join(output_dir, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Episodes evaluated: {episodes}")
    print(
        f"Elapsed time: {elapsed_time:.1f} seconds "
        f"({elapsed_time / max(episodes, 1):.2f}s per episode)"
    )
    print(
        f"Boundary-valid episodes: {len(valid_results)}/{episodes} | "
        f"Rejected: {len(rejected_results)}"
    )
    print("-" * 70)
    if valid_stats['buildings']['mean'] is not None:
        print("Valid episodes only:")
        print(
            f"  Buildings mean: {format_optional_number(valid_stats['buildings']['mean'], '.1f')} +/- "
            f"{format_optional_number(valid_stats['buildings']['std'], '.1f')}"
        )
        print(
            f"  Quality mean: {format_optional_number(valid_stats['quality']['mean'], '.4f')} +/- "
            f"{format_optional_number(valid_stats['quality']['std'], '.4f')}"
        )
        print(
            f"  Sunlight score: {format_optional_number(valid_stats['sunlight_score']['mean'], '.4f')} +/- "
            f"{format_optional_number(valid_stats['sunlight_score']['std'], '.4f')}"
        )
        print(
            f"  Distribution score: "
            f"{format_optional_number(valid_stats['distribution_score']['mean'], '.4f')} +/- "
            f"{format_optional_number(valid_stats['distribution_score']['std'], '.4f')}"
        )
    else:
        print("No boundary-valid episodes remained after validation.")
    print("-" * 70)
    if best_result is not None:
        print(f"Best valid episode: #{best_result['episode']}")
        print(f"  Buildings: {best_result['num_buildings']}")
        print(f"  Quality: {best_result['quality']:.4f}")
        print(f"  Layout: {best_result['buildings']}")
    else:
        print("Best valid episode: none")
    print("=" * 70)
    print(f"\nResults saved to: {output_dir}/")
    print("  - evaluation_summary.json")
    if best_save_path is not None:
        print("  - layouts/best_layout.png")
    if save_all_layouts:
        print("  - layouts/layout_*.png (all episodes)")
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
    
    det_stats = det_summary['statistics']
    stoch_stats = stoch_summary['statistics']

    def stat_value(stats: Dict[str, Dict[str, Optional[float]]], key: str, field: str) -> Optional[float]:
        """Fetch one nested statistic value."""
        return stats[key][field]

    def diff_or_none(lhs: Optional[float], rhs: Optional[float]) -> Optional[float]:
        """Return the numeric difference when both inputs are available."""
        if lhs is None or rhs is None:
            return None
        return lhs - rhs
    
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY: Deterministic vs Stochastic")
    print("=" * 70)
    print(f"{'Metric':<25} {'Deterministic':>15} {'Stochastic':>15} {'Δ':>10}")
    print("-" * 70)
    
    # Buildings comparison
    det_buildings = det_stats['buildings']
    stoch_buildings = stoch_stats['buildings']
    print(
        f"{'Buildings (mean)':<25} "
        f"{format_optional_number(det_buildings['mean'], '.1f'):>15} "
        f"{format_optional_number(stoch_buildings['mean'], '.1f'):>15} "
        f"{format_optional_number(diff_or_none(stoch_buildings['mean'], det_buildings['mean']), '+.1f'):>10}"
    )
    print(
        f"{'Buildings (max)':<25} "
        f"{format_optional_number(det_buildings['max'], '.0f'):>15} "
        f"{format_optional_number(stoch_buildings['max'], '.0f'):>15} "
        f"{format_optional_number(diff_or_none(stoch_buildings['max'], det_buildings['max']), '+.0f'):>10}"
    )
    print(
        f"{'Buildings (min)':<25} "
        f"{format_optional_number(det_buildings['min'], '.0f'):>15} "
        f"{format_optional_number(stoch_buildings['min'], '.0f'):>15} "
        f"{format_optional_number(diff_or_none(stoch_buildings['min'], det_buildings['min']), '+.0f'):>10}"
    )
    print(
        f"{'Buildings (std)':<25} "
        f"{format_optional_number(det_buildings['std'], '.2f'):>15} "
        f"{format_optional_number(stoch_buildings['std'], '.2f'):>15} "
        f"{format_optional_number(diff_or_none(stoch_buildings['std'], det_buildings['std']), '+.2f'):>10}"
    )
    
    # Quality comparison
    det_quality = det_stats['quality']
    stoch_quality = stoch_stats['quality']
    print(
        f"{'Quality (mean)':<25} "
        f"{format_optional_number(det_quality['mean'], '.4f'):>15} "
        f"{format_optional_number(stoch_quality['mean'], '.4f'):>15} "
        f"{format_optional_number(diff_or_none(stoch_quality['mean'], det_quality['mean']), '+.4f'):>10}"
    )
    print(
        f"{'Quality (max)':<25} "
        f"{format_optional_number(det_quality['max'], '.4f'):>15} "
        f"{format_optional_number(stoch_quality['max'], '.4f'):>15} "
        f"{format_optional_number(diff_or_none(stoch_quality['max'], det_quality['max']), '+.4f'):>10}"
    )
    
    # Best episodes
    det_best = det_summary['best_episode']
    stoch_best = stoch_summary['best_episode']
    print("-" * 70)
    print(
        f"{'Best Episode Buildings':<25} "
        f"{format_optional_number(det_best['num_buildings'], '.0f'):>15} "
        f"{format_optional_number(stoch_best['num_buildings'], '.0f'):>15}"
    )
    print(
        f"{'Best Episode Quality':<25} "
        f"{format_optional_number(det_best['quality'], '.4f'):>15} "
        f"{format_optional_number(stoch_best['quality'], '.4f'):>15}"
    )
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    building_gap = diff_or_none(stoch_buildings['max'], det_buildings['max'])
    if building_gap is None:
        print("Comparison gap unavailable because at least one mode had no valid episodes.")
    elif building_gap > 0:
        print(f"✓ Stochastic exploration found {int(building_gap)} MORE buildings than deterministic!")
        print(f"  → The model has untapped potential that exploration can unlock.")
    elif building_gap < 0:
        print(f"✗ Deterministic achieved {int(-building_gap)} more buildings than stochastic max.")
        print(f"  → The model's learned policy is already optimal.")
    else:
        print(f"= Both modes achieved the same maximum building count.")
    
    det_std = det_buildings['std']
    stoch_std = stoch_buildings['std']
    if det_std is not None and stoch_std is not None:
        variance_ratio = stoch_std / max(det_std, 0.001)
        if variance_ratio > 2:
            print(f"⚠ Stochastic has {variance_ratio:.1f}x higher variance - results are inconsistent.")
        elif det_std < 0.1:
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
            'building_gap': diff_or_none(stoch_buildings['max'], det_buildings['max']),
            'mean_building_diff': diff_or_none(stoch_buildings['mean'], det_buildings['mean']),
            'quality_gap': diff_or_none(stoch_quality['max'], det_quality['max']),
            'stochastic_variance': stat_value(stoch_stats, 'buildings', 'std'),
            'deterministic_variance': stat_value(det_stats, 'buildings', 'std'),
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


def main() -> int:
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
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
