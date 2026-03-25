"""
PPO Training Script

Train a PPO agent on the BuildingLayoutEnv.

Usage:
    python scripts/train_ppo.py
    python scripts/train_ppo.py --config configs/train_config.yaml
    python scripts/train_ppo.py --timesteps 500000 --mock
"""
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rl.ppo_agent import PPOAgent


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train PPO agent on BuildingLayoutEnv'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/train_config.yaml',
        help='Path to training configuration file'
    )
    
    parser.add_argument(
        '--timesteps',
        type=int,
        default=None,
        help='Total training timesteps (overrides config)'
    )
    
    parser.add_argument(
        '--n-envs',
        type=int,
        default=4,
        help='Number of parallel environments'
    )
    
    parser.add_argument(
        '--mock',
        action='store_true',
        help='Use mock simulation (no Grasshopper required)'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to model to resume training from'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='models/',
        help='Directory to save models'
    )
    
    parser.add_argument(
        '--log-dir',
        type=str,
        default='logs/',
        help='Directory for TensorBoard logs'
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Ensure output directories exist
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Load config file if it exists
    config_path = args.config if os.path.exists(args.config) else None
    
    # Create agent
    agent = PPOAgent(config_path=config_path)
    
    # Override config with command line arguments
    if args.mock:
        agent.config['environment']['use_mock_simulation'] = True
    
    if args.timesteps:
        agent.config['training']['total_timesteps'] = args.timesteps
    
    agent.config['training']['n_envs'] = args.n_envs
    agent.config['training']['seed'] = args.seed
    agent.config['paths']['model_dir'] = args.output_dir
    agent.config['paths']['log_dir'] = args.log_dir
    
    # Setup environments
    print(f"Setting up {args.n_envs} parallel environments...")
    agent.setup_envs(n_envs=args.n_envs)
    
    # Initialize or resume model
    if args.resume:
        print(f"Resuming training from {args.resume}...")
        agent.initialize_model(pretrained_path=args.resume)
        reset_timesteps = False
    else:
        print("Initializing new model...")
        agent.initialize_model()
        reset_timesteps = True
    
    # Print training configuration
    total_timesteps = agent.config['training']['total_timesteps']
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Parallel environments: {args.n_envs}")
    print(f"Mock simulation: {agent.config['environment']['use_mock_simulation']}")
    print(f"Output directory: {args.output_dir}")
    print(f"Log directory: {args.log_dir}")
    print(f"Seed: {args.seed}")
    print("=" * 60 + "\n")
    
    # Train
    print("Starting training...")
    try:
        agent.train(
            total_timesteps=total_timesteps,
            reset_num_timesteps=reset_timesteps,
        )
        print("\nTraining completed successfully!")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        # Save interrupted model
        interrupted_path = os.path.join(args.output_dir, 'interrupted_model.zip')
        agent.save(interrupted_path)
        print(f"Saved interrupted model to {interrupted_path}")
    
    finally:
        agent.close()
    
    # Final evaluation
    print("\nRunning final evaluation...")
    agent.setup_envs(n_envs=1)
    agent.initialize_model(pretrained_path=os.path.join(args.output_dir, 'final_model.zip'))
    
    results = agent.evaluate(n_episodes=10, deterministic=True)
    
    print("\n" + "=" * 60)
    print("Final Evaluation Results")
    print("=" * 60)
    print(f"Mean reward: {results['mean_reward']:.2f} +/- {results['std_reward']:.2f}")
    print(f"Mean episode length: {results['mean_length']:.1f}")
    print(f"Mean buildings placed: {results['mean_buildings']:.1f}")
    print("=" * 60)
    
    agent.close()


if __name__ == '__main__':
    main()

