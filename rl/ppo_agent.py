"""
PPO Agent Wrapper with Action Masking

Provides a high-level interface for training and evaluating MaskablePPO agents
on the BuildingLayoutEnv with action masking for hard constraints.
"""
import os
import yaml
from pathlib import Path
from typing import Optional, Dict, Any, Callable, Type, Union

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from envs.building_layout_env import BuildingLayoutEnv
from rl.networks import CustomCNN, get_feature_extractor
from utils.visualize import visualize_placement_with_sunlight


def mask_fn(env: BuildingLayoutEnv) -> np.ndarray:
    """
    Action mask function for use with ActionMasker wrapper.
    
    Returns the current valid action mask from the environment.
    """
    return env.get_action_mask()


class PeriodicEvalCallback(BaseCallback):
    """
    Callback for periodic evaluation and visualization during training.
    
    Tracks episode completions and triggers visualization every X episodes,
    saving both building placement layout and sunlight heatmap.
    """
    
    def __init__(
        self,
        eval_env: VecEnv,
        episode_interval: int = 100,
        output_dir: str = "eval_renders/",
        verbose: int = 1,
    ):
        """
        Initialize the periodic evaluation callback.
        
        Args:
            eval_env: Environment for running evaluation episodes
            episode_interval: Run evaluation every X episodes
            output_dir: Directory to save rendered images
            verbose: Verbosity level (0=silent, 1=print summaries)
        """
        super().__init__(verbose)
        self.eval_env = eval_env
        self.episode_interval = episode_interval
        self.output_dir = output_dir
        
        # Tracking state
        self.episode_count = 0
        self.last_eval_episode = 0
        
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
    
    def _on_step(self) -> bool:
        """
        Called after each step. Tracks episode completions and triggers evaluation.
        
        Returns:
            True to continue training
        """
        # Check for episode completions in all parallel environments
        # 'dones' is available in self.locals after each step
        dones = self.locals.get('dones', [])
        
        # Count completed episodes
        for done in dones:
            if done:
                self.episode_count += 1
                
                # Check if it's time for periodic evaluation
                if self.episode_count - self.last_eval_episode >= self.episode_interval:
                    self._run_periodic_eval()
                    self.last_eval_episode = self.episode_count
        
        return True
    
    def _run_periodic_eval(self) -> None:
        """Run a deterministic evaluation episode and visualize results."""
        # Run a single evaluation episode
        obs = self.eval_env.reset()
        total_reward = 0.0
        steps = 0
        
        # BUG FIX: VecEnv returns arrays, properly handle done as array
        while True:
            # Get action masks
            action_masks = get_action_masks(self.eval_env)
            
            # Predict action deterministically
            action, _ = self.model.predict(
                obs,
                deterministic=True,
                action_masks=action_masks,
            )
            
            obs, reward, dones, info = self.eval_env.step(action)
            total_reward += float(reward[0])
            steps += 1
            
            # Check if episode is done (extract scalar from VecEnv array)
            if dones[0]:
                break
        
        # Extract final state from the underlying environment
        # Navigate through wrappers: VecEnv -> Monitor -> ActionMasker -> BuildingLayoutEnv
        base_env = self._get_base_env(self.eval_env)
        
        if base_env is not None:
            buildings = list(base_env.buildings)
            num_buildings = len(buildings)
            
            # Get raw sunlight duration values (0-480 minutes) for visualization
            # Always try to compute real sunlight for visualization, even in mock mode
            sunlight_grid = None
            if hasattr(base_env, 'simulator') and buildings:
                # Get raw sunlight matrix from simulator (0-480 minute range)
                try:
                    sunlight_grid = base_env.simulator.get_sunlight_matrix(buildings)
                except Exception:
                    pass  # Will fallback below
            
            # Get site dimensions from environment (for per-scene support)
            site_width = getattr(base_env, 'site_width', 200)
            site_height = getattr(base_env, 'site_height', 200)
            
            if sunlight_grid is None:
                # Fallback: try to create a new simulator for visualization
                try:
                    from envs.sunlight_wrapper import SunlightSimulator
                    temp_simulator = SunlightSimulator(
                        site_width=site_width,
                        site_height=site_height
                    )
                    sunlight_grid = temp_simulator.get_sunlight_matrix(buildings)
                except Exception:
                    # Final fallback to full sunlight (no shadows)
                    sunlight_grid = np.full((site_height, site_width), 480.0, dtype=np.float32)
        else:
            # Fallback if we can't access the base environment
            buildings = []
            site_width = 200
            site_height = 200
            sunlight_grid = np.full((site_height, site_width), 480.0, dtype=np.float32)
            num_buildings = info[0].get('num_buildings', 0) if info else 0
        
        # Print text summary
        if self.verbose > 0:
            print("\n" + "=" * 70)
            print(f"PERIODIC EVALUATION - Episode {self.episode_count}")
            print("=" * 70)
            print(f"  Total Reward: {total_reward:.2f}")
            print(f"  Steps: {steps}")
            print(f"  Buildings Placed: {num_buildings}")
            if buildings:
                print(f"  Building Centers:")
                for i, (x, y) in enumerate(buildings):
                    print(f"    B{i+1}: ({x}, {y})")
            print("=" * 70 + "\n")
        
        # Save visualization
        save_path = os.path.join(
            self.output_dir,
            f"eval_episode_{self.episode_count:06d}.png"
        )
        
        visualize_placement_with_sunlight(
            buildings=buildings,
            sunlight_grid=sunlight_grid,
            episode_num=self.episode_count,
            save_path=save_path,
            show=False,
            site_width=site_width,
            site_height=site_height,
        )
        
        if self.verbose > 0:
            print(f"  Visualization saved: {save_path}")
    
    def _get_base_env(self, vec_env: VecEnv) -> Optional[BuildingLayoutEnv]:
        """
        Navigate through wrappers to get the base BuildingLayoutEnv.
        
        Args:
            vec_env: Vectorized environment
        
        Returns:
            The underlying BuildingLayoutEnv or None if not found
        """
        try:
            # For DummyVecEnv, access the first environment
            if hasattr(vec_env, 'envs') and len(vec_env.envs) > 0:
                env = vec_env.envs[0]
                
                # Unwrap through Monitor and ActionMasker
                while hasattr(env, 'env'):
                    if isinstance(env, BuildingLayoutEnv):
                        return env
                    env = env.env
                
                if isinstance(env, BuildingLayoutEnv):
                    return env
        except Exception:
            pass
        
        return None


class PPOAgent:
    """
    High-level wrapper for training and evaluating MaskablePPO agents.
    
    Uses action masking to enforce hard constraints (boundary, overlap, spacing).
    Sunlight violations are handled via dynamic penalty in the environment.
    
    Handles:
    - Configuration loading
    - Environment setup with vectorization and action masking
    - Model initialization and training
    - Checkpointing and evaluation callbacks
    - Model saving and loading
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the PPO agent with action masking support.
        
        Args:
            config_path: Path to training config YAML file
            config: Configuration dictionary (overrides config_path)
        """
        # Load configuration
        if config is not None:
            self.config = config
        elif config_path is not None:
            self.config = self._load_config(config_path)
        else:
            self.config = self._get_default_config()
        
        # Initialize attributes
        self.model: Optional[MaskablePPO] = None
        self.env: Optional[VecEnv] = None
        self.eval_env: Optional[VecEnv] = None
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'policy': {
                'type': 'CnnPolicy',
                'features_extractor': {
                    'class': 'CustomCNN',
                    'features_dim': 256,
                }
            },
            'ppo': {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01,
                'vf_coef': 0.5,
                'max_grad_norm': 0.5,
            },
            'training': {
                'total_timesteps': 1000000,
                'n_envs': 4,
                'log_interval': 10,
                'eval_freq': 10000,
                'n_eval_episodes': 5,
                'save_freq': 50000,
                'seed': 42,
            },
            'environment': {
                'use_mock_simulation': True,
                'max_buildings': 10,
                'render_mode': None,
            },
            'penalty': {
                'window_k': 50,       # Window size for invalid_rate calculation
                'alpha': 1.0,         # Weight for invalid_rate^2 term
                'gamma': 0.1,         # Weight for 1/remain term
                'epsilon': 0.05,      # Base penalty floor
                'remain_threshold': 0.001,  # Episode termination threshold
            },
            'paths': {
                'model_dir': 'outputs/models/',
                'log_dir': 'outputs/logs/',
                'best_model_path': 'outputs/models/best_model.zip',
                'final_model_path': 'outputs/models/final_model.zip',
                'experiments_dir': 'outputs/experiments/',
            },
            'callbacks': {
                'tensorboard': True,
                'checkpoint': True,
                'eval_callback': True,
                'periodic_eval': {
                    'enabled': True,
                    'episode_interval': 100,
                    'output_dir': 'eval_renders/',
                },
            }
        }
    
    def _make_env(self, rank: int = 0, seed: int = 0) -> Callable[[], BuildingLayoutEnv]:
        """
        Create an environment factory function with action masking.
        
        Args:
            rank: Environment rank (for parallel envs)
            seed: Random seed
        
        Returns:
            Factory function that creates an environment wrapped with ActionMasker
        """
        env_config = self.config.get('environment', {})
        penalty_config = self.config.get('penalty', {})
        
        def _init():
            env = BuildingLayoutEnv(
                max_buildings=env_config.get('max_buildings', 10),
                use_mock_simulation=env_config.get('use_mock_simulation', True),
                render_mode=env_config.get('render_mode', None),
                # Dynamic penalty hyperparameters
                penalty_window_k=penalty_config.get('window_k', 50),
                penalty_alpha=penalty_config.get('alpha', 1.0),
                penalty_gamma=penalty_config.get('gamma', 0.1),
                penalty_epsilon=penalty_config.get('epsilon', 0.05),
                remain_threshold=penalty_config.get('remain_threshold', 0.001),
            )
            # Wrap with ActionMasker for MaskablePPO compatibility
            env = ActionMasker(env, mask_fn)
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        
        return _init
    
    def setup_envs(
        self,
        n_envs: int = 4,
        use_subprocess: bool = False,
    ) -> None:
        """
        Set up training and evaluation environments.
        
        Args:
            n_envs: Number of parallel training environments
            use_subprocess: If True, use SubprocVecEnv for parallel envs
        """
        seed = self.config.get('training', {}).get('seed', 42)
        
        # Create training environments
        env_fns = [self._make_env(rank=i, seed=seed) for i in range(n_envs)]
        
        if use_subprocess and n_envs > 1:
            self.env = SubprocVecEnv(env_fns)
        else:
            self.env = DummyVecEnv(env_fns)
        
        # Create evaluation environment (single)
        self.eval_env = DummyVecEnv([self._make_env(rank=0, seed=seed + 1000)])
    
    def _get_policy_kwargs(self) -> Dict[str, Any]:
        """Get policy keyword arguments from config."""
        policy_config = self.config.get('policy', {})
        features_config = policy_config.get('features_extractor', {})
        
        # Get feature extractor class
        extractor_name = features_config.get('class', 'CustomCNN')
        extractor_class = get_feature_extractor(extractor_name)
        features_dim = features_config.get('features_dim', 256)
        
        return {
            'features_extractor_class': extractor_class,
            'features_extractor_kwargs': {
                'features_dim': features_dim,
            },
        }
    
    def _get_ppo_kwargs(self) -> Dict[str, Any]:
        """Get PPO hyperparameters from config."""
        ppo_config = self.config.get('ppo', {})
        
        return {
            'learning_rate': ppo_config.get('learning_rate', 3e-4),
            'n_steps': ppo_config.get('n_steps', 2048),
            'batch_size': ppo_config.get('batch_size', 64),
            'n_epochs': ppo_config.get('n_epochs', 10),
            'gamma': ppo_config.get('gamma', 0.99),
            'gae_lambda': ppo_config.get('gae_lambda', 0.95),
            'clip_range': ppo_config.get('clip_range', 0.2),
            'clip_range_vf': ppo_config.get('clip_range_vf', None),
            'normalize_advantage': ppo_config.get('normalize_advantage', True),
            'ent_coef': ppo_config.get('ent_coef', 0.01),
            'vf_coef': ppo_config.get('vf_coef', 0.5),
            'max_grad_norm': ppo_config.get('max_grad_norm', 0.5),
        }
    
    def _setup_callbacks(self) -> CallbackList:
        """Set up training callbacks."""
        callbacks = []
        callback_config = self.config.get('callbacks', {})
        paths_config = self.config.get('paths', {})
        training_config = self.config.get('training', {})
        
        # Ensure directories exist
        model_dir = paths_config.get('model_dir', 'outputs/models/')
        log_dir = paths_config.get('log_dir', 'outputs/logs/')
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Checkpoint callback
        if callback_config.get('checkpoint', True):
            checkpoint_callback = CheckpointCallback(
                save_freq=training_config.get('save_freq', 50000),
                save_path=model_dir,
                name_prefix='ppo_building_layout',
                save_replay_buffer=False,
                save_vecnormalize=False,
            )
            callbacks.append(checkpoint_callback)
        
        # Evaluation callback
        if callback_config.get('eval_callback', True) and self.eval_env is not None:
            eval_callback = EvalCallback(
                self.eval_env,
                best_model_save_path=model_dir,
                log_path=log_dir,
                eval_freq=training_config.get('eval_freq', 10000),
                n_eval_episodes=training_config.get('n_eval_episodes', 5),
                deterministic=True,
                render=False,
            )
            callbacks.append(eval_callback)
        
        # Periodic evaluation callback (renders placement every X episodes)
        periodic_eval_config = callback_config.get('periodic_eval', {})
        if periodic_eval_config.get('enabled', False) and self.eval_env is not None:
            periodic_eval_callback = PeriodicEvalCallback(
                eval_env=self.eval_env,
                episode_interval=periodic_eval_config.get('episode_interval', 100),
                output_dir=periodic_eval_config.get('output_dir', 'eval_renders/'),
                verbose=1,
            )
            callbacks.append(periodic_eval_callback)
        
        return CallbackList(callbacks)
    
    def initialize_model(self, pretrained_path: Optional[str] = None) -> None:
        """
        Initialize the MaskablePPO model with action masking support.
        
        Args:
            pretrained_path: Path to a pretrained model to load (optional)
        """
        if self.env is None:
            n_envs = self.config.get('training', {}).get('n_envs', 4)
            self.setup_envs(n_envs=n_envs)
        
        paths_config = self.config.get('paths', {})
        log_dir = paths_config.get('log_dir', 'outputs/logs/')
        
        if pretrained_path is not None and os.path.exists(pretrained_path):
            # Load pretrained model
            self.model = MaskablePPO.load(
                pretrained_path,
                env=self.env,
                tensorboard_log=log_dir,
            )
        else:
            # Create new model with action masking
            policy_kwargs = self._get_policy_kwargs()
            ppo_kwargs = self._get_ppo_kwargs()
            
            self.model = MaskablePPO(
                policy='CnnPolicy',
                env=self.env,
                policy_kwargs=policy_kwargs,
                tensorboard_log=log_dir,
                verbose=1,
                seed=self.config.get('training', {}).get('seed', 42),
                **ppo_kwargs,
            )
    
    def train(
        self,
        total_timesteps: Optional[int] = None,
        callback: Optional[BaseCallback] = None,
        reset_num_timesteps: bool = True,
    ) -> None:
        """
        Train the PPO model.
        
        Args:
            total_timesteps: Total timesteps to train (overrides config)
            callback: Additional callback to use
            reset_num_timesteps: Whether to reset timestep counter
        """
        if self.model is None:
            self.initialize_model()
        
        # Get training parameters
        training_config = self.config.get('training', {})
        if total_timesteps is None:
            total_timesteps = training_config.get('total_timesteps', 1000000)
        
        log_interval = training_config.get('log_interval', 10)
        
        # Setup callbacks
        callbacks = self._setup_callbacks()
        if callback is not None:
            callbacks = CallbackList([callbacks, callback])
        
        # Train
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            log_interval=log_interval,
            reset_num_timesteps=reset_num_timesteps,
        )
        
        # Save final model
        paths_config = self.config.get('paths', {})
        final_path = paths_config.get('final_model_path', 'outputs/models/final_model.zip')
        self.save(final_path)
    
    def save(self, path: str) -> None:
        """
        Save the model to disk.
        
        Args:
            path: Path to save the model
        """
        if self.model is None:
            raise RuntimeError("No model to save. Initialize or train first.")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        self.model.save(path)
    
    def load(self, path: str) -> None:
        """
        Load a MaskablePPO model from disk.
        
        Args:
            path: Path to the saved model
        """
        if self.env is None:
            n_envs = self.config.get('training', {}).get('n_envs', 4)
            self.setup_envs(n_envs=n_envs)
        
        self.model = MaskablePPO.load(path, env=self.env)
    
    def predict(
        self,
        observation: np.ndarray,
        action_masks: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> tuple:
        """
        Predict action for given observation with optional action masking.
        
        Args:
            observation: Environment observation
            action_masks: Optional action mask (1D boolean array)
            deterministic: If True, use deterministic policy
        
        Returns:
            (action, state) tuple
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Train or load first.")
        
        return self.model.predict(
            observation,
            deterministic=deterministic,
            action_masks=action_masks,
        )
    
    def evaluate(
        self,
        n_episodes: int = 10,
        deterministic: bool = True,
        render: bool = False,
    ) -> Dict[str, float]:
        """
        Evaluate the current policy with action masking.
        
        Args:
            n_episodes: Number of episodes to evaluate
            deterministic: If True, use deterministic policy
            render: If True, render during evaluation
        
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise RuntimeError("No model to evaluate. Train or load first.")
        
        if self.eval_env is None:
            self.setup_envs(n_envs=1)
        
        episode_rewards = []
        episode_lengths = []
        episode_buildings = []
        episode_sunlight_violations = []
        
        for _ in range(n_episodes):
            obs = self.eval_env.reset()
            episode_reward = 0
            episode_length = 0
            sunlight_violations = 0
            
            while True:
                # Get action masks from the vectorized environment
                action_masks = get_action_masks(self.eval_env)
                
                # Predict with action masking
                action, _ = self.model.predict(
                    obs, 
                    deterministic=deterministic,
                    action_masks=action_masks,
                )
                obs, reward, dones, info = self.eval_env.step(action)
                episode_reward += float(reward[0])
                episode_length += 1
                
                # Track sunlight violations
                if info and not info[0].get('placement_valid', True):
                    if info[0].get('failure_reason') == 'insufficient_sunlight':
                        sunlight_violations += 1
                
                if render:
                    self.eval_env.render()
                
                # Check if episode is done (extract scalar from VecEnv array)
                if dones[0]:
                    break
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_sunlight_violations.append(sunlight_violations)
            
            # Get number of buildings placed
            if info and 'num_buildings' in info[0]:
                episode_buildings.append(info[0]['num_buildings'])
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'mean_buildings': np.mean(episode_buildings) if episode_buildings else 0,
            'mean_sunlight_violations': np.mean(episode_sunlight_violations),
            'n_episodes': n_episodes,
        }
    
    def close(self) -> None:
        """Clean up environments."""
        if self.env is not None:
            self.env.close()
        if self.eval_env is not None:
            self.eval_env.close()

