"""
Policy Evaluation Script

Evaluate a trained PPO policy and visualize the generated layouts.

Usage:
    python scripts/eval_policy.py --model models/best_model.zip
    python scripts/eval_policy.py --model models/best_model.zip --episodes 20 --render
"""
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from rl.ppo_agent import PPOAgent
from envs.building_layout_env import BuildingLayoutEnv
from utils.visualize import (
    visualize_layout,
    visualize_episode,
    create_layout_animation,
)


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
        default='evaluation_results/',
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
    agent: PPOAgent,
    deterministic: bool = True,
    render: bool = False,
) -> dict:
    """
    Run a single evaluation episode.
    
    Args:
        env: The environment
        agent: The trained agent
        deterministic: Whether to use deterministic policy
        render: Whether to render each step
    
    Returns:
        Dictionary with episode statistics and building placements
    """
    obs, info = env.reset()
    done = False
    
    total_reward = 0
    steps = 0
    valid_placements = 0
    invalid_placements = 0
    placements_history = []
    
    while not done:
        # Get action from agent
        action, _ = agent.predict(np.expand_dims(obs, 0), deterministic=deterministic)
        action = action[0]
        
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
    
    return {
        'total_reward': total_reward,
        'steps': steps,
        'valid_placements': valid_placements,
        'invalid_placements': invalid_placements,
        'num_buildings': len(env.buildings),
        'buildings': list(env.buildings),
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
    
    # Load config
    config_path = args.config if os.path.exists(args.config) else None
    agent = PPOAgent(config_path=config_path)
    
    # Override config for evaluation
    agent.config['environment']['use_mock_simulation'] = args.mock
    agent.config['training']['seed'] = args.seed
    
    # Setup and load model
    print(f"Loading model from {args.model}...")
    agent.setup_envs(n_envs=1)
    agent.load(args.model)
    
    # Create evaluation environment
    env = BuildingLayoutEnv(
        max_buildings=agent.config['environment'].get('max_buildings', 10),
        use_mock_simulation=args.mock,
        render_mode='human' if args.render else None,
    )
    
    print(f"\nRunning {args.episodes} evaluation episodes...")
    print(f"Policy mode: {'deterministic' if deterministic else 'stochastic'}")
    print(f"Mock simulation: {args.mock}")
    print("-" * 60)
    
    # Run evaluation episodes
    all_results = []
    
    for ep in range(args.episodes):
        np.random.seed(args.seed + ep)
        env.reset(seed=args.seed + ep)
        
        result = run_episode(
            env=env,
            agent=agent,
            deterministic=deterministic,
            render=args.render,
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
        )
        print(f"\nBest layout saved to {best_path}")
    
    env.close()
    agent.close()


if __name__ == '__main__':
    main()

