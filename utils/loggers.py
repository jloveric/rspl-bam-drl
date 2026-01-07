"""
Logging Utilities

Custom loggers for training monitoring and experiment tracking.
"""
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional, List

import numpy as np


class TensorBoardLogger:
    """
    Custom TensorBoard logger for additional metrics.
    
    Supplements the default SB3 TensorBoard logging with custom metrics
    specific to the building layout problem.
    """
    
    def __init__(self, log_dir: str):
        """
        Initialize the TensorBoard logger.
        
        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self._writer = None
        self._step = 0
    
    @property
    def writer(self):
        """Lazy initialization of SummaryWriter."""
        if self._writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._writer = SummaryWriter(self.log_dir)
            except ImportError:
                print("TensorBoard not available. Install with: pip install tensorboard")
                self._writer = None
        return self._writer
    
    def log_scalar(self, tag: str, value: float, step: Optional[int] = None) -> None:
        """
        Log a scalar value.
        
        Args:
            tag: Metric name
            value: Metric value
            step: Training step (uses internal counter if None)
        """
        if self.writer is None:
            return
        
        if step is None:
            step = self._step
        
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log multiple scalars.
        
        Args:
            main_tag: Main category name
            tag_scalar_dict: Dictionary of {tag: value}
            step: Training step
        """
        if self.writer is None:
            return
        
        if step is None:
            step = self._step
        
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_histogram(self, tag: str, values: np.ndarray, step: Optional[int] = None) -> None:
        """
        Log a histogram of values.
        
        Args:
            tag: Metric name
            values: Array of values
            step: Training step
        """
        if self.writer is None:
            return
        
        if step is None:
            step = self._step
        
        self.writer.add_histogram(tag, values, step)
    
    def log_layout_metrics(
        self,
        num_buildings: int,
        valid_placements: int,
        invalid_placements: int,
        episode_reward: float,
        step: Optional[int] = None,
    ) -> None:
        """
        Log building layout specific metrics.
        
        Args:
            num_buildings: Number of buildings placed
            valid_placements: Number of valid placement attempts
            invalid_placements: Number of invalid placement attempts
            episode_reward: Total episode reward
            step: Training step
        """
        if step is None:
            step = self._step
        
        total_attempts = valid_placements + invalid_placements
        success_rate = valid_placements / total_attempts if total_attempts > 0 else 0
        
        self.log_scalar('layout/num_buildings', num_buildings, step)
        self.log_scalar('layout/valid_placements', valid_placements, step)
        self.log_scalar('layout/invalid_placements', invalid_placements, step)
        self.log_scalar('layout/success_rate', success_rate, step)
        self.log_scalar('layout/episode_reward', episode_reward, step)
    
    def log_constraint_violations(
        self,
        boundary_violations: int,
        overlap_violations: int,
        spacing_violations: int,
        sunlight_violations: int,
        step: Optional[int] = None,
    ) -> None:
        """
        Log constraint violation counts.
        
        Args:
            boundary_violations: Number of boundary constraint violations
            overlap_violations: Number of overlap violations
            spacing_violations: Number of spacing constraint violations
            sunlight_violations: Number of sunlight requirement violations
            step: Training step
        """
        if step is None:
            step = self._step
        
        self.log_scalars('violations', {
            'boundary': boundary_violations,
            'overlap': overlap_violations,
            'spacing': spacing_violations,
            'sunlight': sunlight_violations,
        }, step)
    
    def increment_step(self) -> None:
        """Increment the internal step counter."""
        self._step += 1
    
    def set_step(self, step: int) -> None:
        """Set the internal step counter."""
        self._step = step
    
    def close(self) -> None:
        """Close the TensorBoard writer."""
        if self._writer is not None:
            self._writer.close()


class ExperimentLogger:
    """
    Logger for experiment tracking and result saving.
    
    Saves experiment configurations, results, and metrics to JSON files.
    """
    
    def __init__(self, experiment_dir: str, experiment_name: Optional[str] = None):
        """
        Initialize the experiment logger.
        
        Args:
            experiment_dir: Directory for experiment logs
            experiment_name: Name for this experiment (auto-generated if None)
        """
        if experiment_name is None:
            experiment_name = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        self.experiment_name = experiment_name
        self.experiment_dir = os.path.join(experiment_dir, experiment_name)
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        self.config: Dict[str, Any] = {}
        self.metrics: List[Dict[str, Any]] = []
        self.results: Dict[str, Any] = {}
    
    def log_config(self, config: Dict[str, Any]) -> None:
        """
        Log experiment configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        config_path = os.path.join(self.experiment_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
    
    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """
        Log training metrics.
        
        Args:
            metrics: Dictionary of metric values
            step: Training step
        """
        entry = {'step': step, **metrics}
        self.metrics.append(entry)
    
    def log_episode(
        self,
        episode: int,
        reward: float,
        num_buildings: int,
        buildings: List[tuple],
        **kwargs,
    ) -> None:
        """
        Log episode results.
        
        Args:
            episode: Episode number
            reward: Episode reward
            num_buildings: Number of buildings placed
            buildings: List of building center coordinates
            **kwargs: Additional metrics
        """
        entry = {
            'episode': episode,
            'reward': reward,
            'num_buildings': num_buildings,
            'buildings': buildings,
            **kwargs,
        }
        self.metrics.append(entry)
    
    def log_results(self, results: Dict[str, Any]) -> None:
        """
        Log final experiment results.
        
        Args:
            results: Dictionary of result values
        """
        self.results = results
        results_path = os.path.join(self.experiment_dir, 'results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def save(self) -> None:
        """Save all logged data to files."""
        # Save metrics
        if self.metrics:
            metrics_path = os.path.join(self.experiment_dir, 'metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(self.metrics, f, indent=2, default=str)
        
        # Save results
        if self.results:
            results_path = os.path.join(self.experiment_dir, 'results.json')
            with open(results_path, 'w') as f:
                json.dump(self.results, f, indent=2, default=str)
    
    def get_experiment_path(self) -> str:
        """Get the experiment directory path."""
        return self.experiment_dir


class ConsoleLogger:
    """Simple console logger with formatting."""
    
    def __init__(self, name: str = "BuildingLayoutRL"):
        """
        Initialize console logger.
        
        Args:
            name: Logger name
        """
        self.name = name
    
    def info(self, message: str) -> None:
        """Log info message."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[{timestamp}] [{self.name}] INFO: {message}")
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[{timestamp}] [{self.name}] WARNING: {message}")
    
    def error(self, message: str) -> None:
        """Log error message."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[{timestamp}] [{self.name}] ERROR: {message}")
    
    def progress(self, current: int, total: int, prefix: str = "", suffix: str = "") -> None:
        """
        Log progress bar.
        
        Args:
            current: Current progress value
            total: Total progress value
            prefix: Prefix string
            suffix: Suffix string
        """
        percent = current / total * 100
        bar_length = 30
        filled = int(bar_length * current / total)
        bar = '=' * filled + '-' * (bar_length - filled)
        print(f"\r{prefix} [{bar}] {percent:.1f}% {suffix}", end='', flush=True)
        if current == total:
            print()

