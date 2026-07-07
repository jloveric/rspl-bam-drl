"""
Policy Evaluation Script

Evaluate a trained PPO policy and visualize the generated layouts.

Usage:
    python -m rl.evaluate --model models/best_model.zip
    python -m rl.evaluate --model models/best_model.zip --episodes 20 --render
"""
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)  # Ensure working directory is project root

import numpy as np

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from envs.building_layout_env import BuildingLayoutEnv
from utils.sb3_compat import ensure_maskable_categorical_simplex_patch
from utils.visualize import (
    visualize_layout,
    visualize_episode,
    create_layout_animation,
)

ensure_maskable_categorical_simplex_patch()


def mask_fn(env):
    """Action mask function for ActionMasker wrapper."""
    return env.get_action_mask()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate trained PPO policy on BuildingLayoutEnv'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (.zip file)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/train_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=10,
        help='Number of evaluation episodes'
    )
    
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render episodes during evaluation'
    )
    
    parser.add_argument(
        '--save-layouts',
        action='store_true',
        help='Save layout visualizations'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='experiments/evaluation/',
        help='Directory to save evaluation results'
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
        help='Use stochastic policy'
    )
    
    parser.add_argument(
        '--mock',
        action='store_true',
        help='Use mock simulation'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    return parser.parse_args()


def run_episode(
    env: BuildingLayoutEnv,
    model: MaskablePPO,
    deterministic: bool = True,
    render: bool = False,
    obs_info: tuple = None,
) -> dict:
    """
    Run a single evaluation episode with action masking.
    
    Args:
        env: The environment (should be wrapped with ActionMasker)
        model: The trained MaskablePPO model
        deterministic: Whether to use deterministic policy
        render: Whether to render each step
        obs_info: Optional (obs, info) tuple from a prior reset. If provided,
                  skip reset to preserve seeded state from caller.
    
    Returns:
        Dictionary with episode statistics and building placements
    """
    if obs_info is not None:
        obs, info = obs_info
    else:
        obs, info = env.reset()
    done = False
    
    total_reward = 0
    steps = 0
    valid_placements = 0
    invalid_placements = 0
    placements_history = []
    
    while not done:
        # Get action mask from environment
        # Navigate through wrappers to get the base environment
        base_env = env
        while hasattr(base_env, 'env'):
            base_env = base_env.env
        action_masks = base_env.get_action_mask()
        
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
        
        if render:
            env.render()
    
    # Get building list from base environment
    base_env = env
    while hasattr(base_env, 'env'):
        base_env = base_env.env
    
    return {
        'total_reward': total_reward,
        'steps': steps,
        'valid_placements': valid_placements,
        'invalid_placements': invalid_placements,
        'num_buildings': len(base_env.buildings),
        'buildings': list(base_env.buildings),
        'placements_history': placements_history,
        'termination_reason': info.get('termination_reason', 'unknown'),
    }


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Check model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    # Create output directory
    if args.save_layouts:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine if using deterministic policy
    deterministic = not args.stochastic
    
    # Load model directly with MaskablePPO
    print(f"Loading model from {args.model}...")
    model = MaskablePPO.load(args.model, device="cpu")
    
    # Create evaluation environment with ActionMasker wrapper
    base_env = BuildingLayoutEnv(
        max_buildings=None,  # No limit during evaluation
        use_mock_simulation=args.mock,
        render_mode='human' if args.render else None,
    )
    env = ActionMasker(base_env, mask_fn)
    
    print(f"\nRunning {args.episodes} evaluation episodes...")
    print(f"Policy mode: {'deterministic' if deterministic else 'stochastic'}")
    print(f"Mock simulation: {args.mock}")
    print("-" * 60)
    
    # Run evaluation episodes
    all_results = []
    
    for ep in range(args.episodes):
        # BUG FIX: Removed redundant np.random.seed() - env.reset(seed=...) handles seeding
        obs_info = env.reset(seed=args.seed + ep)
        
        result = run_episode(
            env=env,
            model=model,
            deterministic=deterministic,
            render=args.render,
            obs_info=obs_info,
        )
        
        all_results.append(result)
        
        print(f"Episode {ep + 1:3d}: "
              f"Reward={result['total_reward']:7.2f}, "
              f"Buildings={result['num_buildings']:2d}, "
              f"Steps={result['steps']:3d}, "
              f"Valid={result['valid_placements']:2d}, "
              f"Invalid={result['invalid_placements']:2d}, "
              f"Termination={result['termination_reason']}")
        
        # Save layout visualization
        if args.save_layouts:
            save_path = os.path.join(args.output_dir, f'layout_episode_{ep + 1}.png')
            visualize_layout(
                buildings=result['buildings'],
                save_path=save_path,
                title=f"Episode {ep + 1}: {result['num_buildings']} buildings, "
                      f"Reward={result['total_reward']:.2f}",
                show=False,
            )
    
    # Compute aggregate statistics
    rewards = [r['total_reward'] for r in all_results]
    buildings = [r['num_buildings'] for r in all_results]
    valid = [r['valid_placements'] for r in all_results]
    
    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"Episodes: {args.episodes}")
    print(f"Mean reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    print(f"Mean buildings: {np.mean(buildings):.1f} +/- {np.std(buildings):.1f}")
    print(f"Max buildings: {np.max(buildings)}")
    print(f"Mean valid placements: {np.mean(valid):.1f}")
    print(f"Success rate: {np.mean(valid) / np.mean([r['steps'] for r in all_results]) * 100:.1f}%")
    print("=" * 60)
    
    # Find best episode
    best_idx = np.argmax(rewards)
    best_result = all_results[best_idx]
    
    print(f"\nBest episode: #{best_idx + 1}")
    print(f"  Reward: {best_result['total_reward']:.2f}")
    print(f"  Buildings: {best_result['num_buildings']}")
    print(f"  Building centers: {best_result['buildings']}")
    
    # Save best layout
    if args.save_layouts:
        best_path = os.path.join(args.output_dir, 'best_layout.png')
        visualize_layout(
            buildings=best_result['buildings'],
            save_path=best_path,
            title=f"Best Layout: {best_result['num_buildings']} buildings, "
                  f"Reward={best_result['total_reward']:.2f}",
            show=False,
        )
        print(f"\nBest layout saved to {best_path}")
    
    # Cleanup
    base_env.close()


if __name__ == '__main__':
    main()

