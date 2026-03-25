#!/usr/bin/env python3
"""
Production Training Script for Building Layout Optimization.

Two-Phase Training:
- Phase 1: Find the highest reliably repeatable building count using strict reliability windows
- Phase 2: Optimize layout quality with fixed building count

TERMINATION CONDITION (Phase 1):
- Monitor every training episode
- Track the best building count achieved
- Stop when the recent reliability window repeatedly reaches the current best building count or higher

TERMINATION CONDITION (Phase 2):
- Track layout quality score instead of building count
- Only episodes that reach max_buildings are counted
- Stop after N episodes without quality improvement
"""
import os
import sys
import time
import json
import math
import signal
import numpy as np
from collections import deque
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

# Configure PyTorch CUDA memory allocator to avoid fragmentation
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from torch.utils.tensorboard import SummaryWriter

from envs.building_layout_env import BuildingLayoutEnv
from envs.batched_vec_env import BatchedSunlightVecEnv, MultiGPUBatchedVecEnv, make_batched_vec_env
# Import environment wrappers from separate module (required for SubprocVecEnv pickling)
from rl.env_wrappers import EpisodeMonitorEnv, Phase2MonitorEnv, mask_fn
from rl.networks import get_feature_extractor
from utils.scene_loader import load_scene

import warnings
warnings.filterwarnings('ignore')


class EnvFactory:
    """Picklable environment factory for SubprocVecEnv with multi-GPU support."""
    
    def __init__(
        self,
        seed,
        use_mock=True,
        phase2=False,
        max_buildings=None,
        force_cpu=False,
        gpu_id=None,
        scene_path=None,
        max_observation_dim=200,
        phase1_efficiency_bonus_scale=0.0,
        phase1_progressive_bonus_scale=0.0,
        phase1_terminal_reward_scale=0.0,
    ):
        self.seed = seed
        self.use_mock = use_mock
        self.phase2 = phase2
        self.max_buildings = max_buildings
        self.force_cpu = force_cpu
        self.gpu_id = gpu_id
        self.scene_path = scene_path
        self.max_observation_dim = max_observation_dim
        self.phase1_efficiency_bonus_scale = phase1_efficiency_bonus_scale
        self.phase1_progressive_bonus_scale = phase1_progressive_bonus_scale
        self.phase1_terminal_reward_scale = phase1_terminal_reward_scale
    
    def __call__(self):
        """Create the environment - called in the worker process."""
        import os
        import torch
        
        # Set CUDA device for this worker BEFORE creating environment
        if self.gpu_id is not None and not self.force_cpu:
            # Use CUDA_VISIBLE_DEVICES to isolate this process to one GPU
            # This must be set before PyTorch initializes CUDA
            os.environ['CUDA_VISIBLE_DEVICES'] = str(self.gpu_id)
            # Force PyTorch to re-initialize with the new device
            if torch.cuda.is_available():
                torch.cuda.init()
                torch.cuda.set_device(0)  # Device 0 is now the only visible GPU
        
        # Import from the separate module (required for SubprocVecEnv pickling)
        # Classes defined in __main__ can't be pickled with 'spawn' start method
        from rl.env_wrappers import EpisodeMonitorEnv, Phase2MonitorEnv, mask_fn
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor
        
        if self.phase2:
            env = Phase2MonitorEnv(
                use_mock_simulation=self.use_mock,
                max_buildings=self.max_buildings,
                remain_threshold=0.001,
                force_cpu=self.force_cpu,
                scene_path=self.scene_path,
                max_observation_dim=self.max_observation_dim,
                phase1_efficiency_bonus_scale=self.phase1_efficiency_bonus_scale,
                phase1_progressive_bonus_scale=self.phase1_progressive_bonus_scale,
                phase1_terminal_reward_scale=self.phase1_terminal_reward_scale,
            )
        else:
            env = EpisodeMonitorEnv(
                use_mock_simulation=self.use_mock,
                max_buildings=None,
                remain_threshold=0.001,
                force_cpu=self.force_cpu,
                scene_path=self.scene_path,
                max_observation_dim=self.max_observation_dim,
                phase1_efficiency_bonus_scale=self.phase1_efficiency_bonus_scale,
                phase1_progressive_bonus_scale=self.phase1_progressive_bonus_scale,
                phase1_terminal_reward_scale=self.phase1_terminal_reward_scale,
            )
        env = ActionMasker(env, mask_fn)
        env = Monitor(env)
        env.reset(seed=self.seed)
        return env


def make_env(
    seed,
    use_mock=True,
    phase2=False,
    max_buildings=None,
    force_cpu=False,
    gpu_id=None,
    scene_path=None,
    max_observation_dim=200,
    phase1_efficiency_bonus_scale=0.0,
    phase1_progressive_bonus_scale=0.0,
    phase1_terminal_reward_scale=0.0,
):
    """Create a wrapped environment factory."""
    return EnvFactory(
        seed,
        use_mock,
        phase2,
        max_buildings,
        force_cpu,
        gpu_id,
        scene_path,
        max_observation_dim,
        phase1_efficiency_bonus_scale,
        phase1_progressive_bonus_scale,
        phase1_terminal_reward_scale,
    )


def resolve_policy_kwargs(args: Any) -> Tuple[Dict[str, Any], str, int, Optional[int]]:
    """Resolve policy architecture, preserving legacy compatibility for model loads."""
    feature_extractor_name = args.feature_extractor
    if feature_extractor_name == "auto":
        use_large_scene_fast_policy = False
        if args.load_model is None and args.scene is not None and args.max_observation_dim > 0:
            scene = load_scene(args.scene)
            use_large_scene_fast_policy = (
                max(scene.site_width, scene.site_height) > args.max_observation_dim
            )
        feature_extractor_name = "LightweightCNN" if use_large_scene_fast_policy else "CustomCNN"

    if args.feature_dim > 0:
        feature_dim = args.feature_dim
    elif feature_extractor_name == "LightweightCNN":
        feature_dim = 128
    else:
        feature_dim = 256

    policy_hidden_dim: Optional[int]
    if args.policy_hidden_dim > 0:
        policy_hidden_dim = args.policy_hidden_dim
    elif args.feature_extractor == "auto" and feature_extractor_name == "LightweightCNN":
        policy_hidden_dim = 64
    else:
        policy_hidden_dim = None

    policy_kwargs: Dict[str, Any] = {
        "features_extractor_class": get_feature_extractor(feature_extractor_name),
        "features_extractor_kwargs": {"features_dim": feature_dim},
        "normalize_images": False,
    }
    if policy_hidden_dim is not None:
        policy_kwargs["net_arch"] = {"pi": [policy_hidden_dim], "vf": [policy_hidden_dim]}

    return policy_kwargs, feature_extractor_name, feature_dim, policy_hidden_dim


class TerminationCallback(BaseCallback):
    """
    Callback that aggregates episode results from all workers and checks termination.
    Works with both DummyVecEnv and SubprocVecEnv by reading from info dicts.
    
    Adaptive Entropy:
    - Increases entropy coefficient when stuck at a plateau
    - Decreases when making progress to exploit learned behavior
    
    Curriculum Stagnation Detection:
    - Detects when curriculum target is at physical limit
    - If success rate at new target stays at 0% for too long, either:
      1. Roll back curriculum (if never succeeded at new target)
      2. Continue training with extra exploration after logging the plateau
    
    Experience-Guided Exploration:
    - Stores successful record-breaking layouts
    - Broadcasts them to workers for guided exploration
    - Workers can occasionally start from partial successful layouts
    
    Incremental Saving:
    - Periodically saves episode history to prevent data loss on interruption
    - Uses atomic writes to prevent corruption
    """
    
    def __init__(self, save_dir="models", layouts_dir="layouts", save_freq=10000, tb_writer=None, verbose=1,
                 output_dir=None, is_phase2=False, history_save_freq=500, scene_path=None):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.layouts_dir = layouts_dir
        self.save_freq = save_freq
        self.last_saved_best = 0
        self.tb_writer = tb_writer
        
        # Scene configuration for obstacle rendering and site dimensions
        self.scene_path = scene_path
        self._cached_obstacles = None  # Loaded on first use
        self._cached_site_width = 200   # Default, updated when scene is loaded
        self._cached_site_height = 200  # Default, updated when scene is loaded
        self._render_simulator = None  # Cached simulator for rendering (to avoid repeated instantiation)
        
        # For incremental episode history saving
        self.output_dir = output_dir
        self.is_phase2 = is_phase2
        self.history_save_freq = history_save_freq  # Save history every N episodes
        self._last_history_save_episode = 0
        
        # Centralized tracking (main process only)
        self.total_episodes = 0
        self.best_buildings = 0
        self.best_layout = []  # Store actual building positions of best layout
        self.curriculum_target = 1
        # Use deque with maxlen for automatic memory management (no manual trimming needed)
        self.recent_building_counts = deque(maxlen=200)
        self.episode_history = deque(maxlen=2000)
        self.termination_triggered = False
        
        # Thresholds (will be set from args)
        self.reliability_window = 100
        self.curriculum_threshold = 0.8
        self.termination_threshold = 0.95
        self.early_reliability_window = 100
        self.early_curriculum_threshold = 0.8
        self.early_curriculum_step = 1
        self.fast_start_target_max = 0
        self.near_frontier_gap = 0
        self.frontier_activation_buildings = 0
        self.early_target_lead = 0
        self.curriculum_band = 0
        self.near_target_bonus_scale = 0.0
        self.last_curriculum_success_pct = 0.0
        self.last_best_success_pct = 0.0
        self.last_near_target_curriculum_pct = 0.0
        self.last_near_target_best_pct = 0.0
        self.last_curriculum_window = self.reliability_window
        self.last_phase1_regime = "standard"
        
        # Adaptive entropy parameters
        self.base_ent_coef = 0.01  # Will be set from args
        self.current_ent_coef = 0.01
        self.episodes_since_improvement = 0
        self.entropy_boost_threshold = 500  # Episodes without improvement before boost
        self.max_entropy_multiplier = 3.0  # Max entropy boost factor
        
        # Curriculum stagnation detection parameters
        self.episodes_since_curriculum_advance = 0  # Counter since last curriculum advance
        self.curriculum_stagnation_threshold = 1000  # Episodes with 0% success before action
        self.curriculum_grace_period = 200  # Grace period after curriculum advance
        self.successes_at_current_target = 0  # Track successes at current curriculum target
        self.curriculum_advanced_at_episode = 0  # When curriculum last advanced
        self.frontier_extra_episodes = 0
        self.frontier_entropy_multiplier = 1.0
        self.frontier_extension_active = False
        self.frontier_extension_target = 0
        self.frontier_extension_started_at_episode = 0
        
        # Experience-guided exploration: store successful layouts by building count
        # Key: building count, Value: list of layouts (each layout is list of (x,y) tuples)
        self.successful_layouts: Dict[int, List[List[tuple]]] = {}
        self.max_stored_layouts = 10  # Max layouts to store per building count
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(layouts_dir, exist_ok=True)

    def _get_recent_window(self, window_size: int) -> List[int]:
        """Return the most recent completed episode counts for the requested window."""
        if window_size <= 0 or len(self.recent_building_counts) < window_size:
            return []
        recent_counts = list(self.recent_building_counts)
        return recent_counts[-window_size:]

    def _get_recent_reliability_window(self) -> List[int]:
        """Return the strict frontier-mastery window used for termination."""
        return self._get_recent_window(self.reliability_window)

    def _is_frontier_mastery_active(self) -> bool:
        """Return True once the run has reached the strict frontier stage."""
        return self.best_buildings >= self.frontier_activation_buildings

    def _get_curriculum_gap(self) -> int:
        """Return how far the current target still lags the discovered best."""
        if self.best_buildings <= 0:
            return 0
        return self.best_buildings - self.curriculum_target

    def _get_phase1_regime(self) -> str:
        """Legacy algorithm uses a single standard curriculum regime."""
        return "standard"

    def _get_active_curriculum_window(self) -> int:
        """Return the standard strict window for curriculum graduation."""
        return self.reliability_window

    def _get_active_curriculum_threshold(self) -> float:
        """Return the standard strict threshold for curriculum graduation."""
        return self.curriculum_threshold

    def _get_active_curriculum_step(self) -> int:
        """Return how many targets can be climbed on the next strict graduation."""
        return 1

    def _get_curriculum_target_ceiling(self) -> int:
        """Return the highest curriculum target allowed in the current regime."""
        if self._is_frontier_mastery_active():
            return max(self.best_buildings, self.curriculum_target)
        return max(self.best_buildings + self.early_target_lead, self.curriculum_target)

    def _compute_strict_success_metrics(self, target: int, window_size: int) -> Tuple[float, int]:
        """Compute strict success rate/count for a target over the requested window."""
        recent_window = self._get_recent_window(window_size)
        if not recent_window:
            return 0.0, 0

        success_count = sum(1 for count in recent_window if self._is_strict_success(count, target))
        return success_count / window_size, success_count

    def _compute_near_target_progress_metrics(
        self,
        target: int,
        window_size: int,
    ) -> Tuple[float, int]:
        """Compute near-target progress rate/count for a target over the requested window."""
        recent_window = self._get_recent_window(window_size)
        if not recent_window:
            return 0.0, 0

        progress_count = sum(
            1 for count in recent_window if self._is_near_target_progress(count, target)
        )
        return progress_count / window_size, progress_count

    def _get_band_success_floor(self, target: int) -> int:
        """Return the minimum building count considered successful for a target band."""
        if target <= 0:
            return 0
        return max(target - self.curriculum_band, 1)

    def _is_strict_success(self, count: int, target: int) -> bool:
        """Return True when an episode truly reaches the target or better."""
        if target <= 0:
            return True
        return count >= target

    def _is_near_target_progress(self, count: int, target: int) -> bool:
        """Return True when an episode lands in the near-target band below mastery."""
        if target <= 0 or self.curriculum_band <= 0:
            return False
        success_floor = self._get_band_success_floor(target)
        return success_floor <= count < target

    def _format_strict_success_label(self, target: int) -> str:
        """Describe the strict mastery gate used for curriculum control."""
        if target <= 0:
            return "0 buildings"
        return f"{target}+ buildings"

    def _compute_reliability_metrics(self) -> Tuple[float, float, int, int]:
        """Compute strict curriculum and best mastery rates for their active windows."""
        curriculum_window = self._get_active_curriculum_window()
        curriculum_success_pct, curriculum_success_count = self._compute_strict_success_metrics(
            self.curriculum_target,
            curriculum_window,
        )
        best_success_pct = 0.0
        best_success_count = 0
        if self.best_buildings > 0:
            best_success_pct, best_success_count = self._compute_strict_success_metrics(
                self.best_buildings,
                self.reliability_window,
            )
        return (
            curriculum_success_pct,
            best_success_pct,
            curriculum_success_count,
            best_success_count,
        )

    def _compute_near_target_metrics(self) -> Tuple[float, float, int, int]:
        """Compute auxiliary near-target rates for curriculum and frontier windows."""
        curriculum_window = self._get_active_curriculum_window()
        near_target_curriculum_pct, near_target_curriculum_count = (
            self._compute_near_target_progress_metrics(
                self.curriculum_target,
                curriculum_window,
            )
        )
        near_target_best_pct = 0.0
        near_target_best_count = 0
        if self.best_buildings > 0:
            near_target_best_pct, near_target_best_count = (
                self._compute_near_target_progress_metrics(
                    self.best_buildings,
                    self.reliability_window,
                )
            )
        return (
            near_target_curriculum_pct,
            near_target_best_pct,
            near_target_curriculum_count,
            near_target_best_count,
        )

    def _save_best_model(self, reason: str) -> bool:
        """Persist only a single best-model artifact (overwrite in place)."""
        best_model_path = os.path.join(self.save_dir, "best_model.zip")
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            self.model.save(best_model_path)
            print(f"  💾 Best model saved ({reason}): {best_model_path}")
            return True
        except Exception as e:
            print(f"  ❌ BEST MODEL SAVE FAILED ({reason}): {e}")
            print(f"     Attempted path: {best_model_path}")
            return False

    def _save_latest_curriculum_graduation_model(self, reason: str) -> bool:
        """Persist only the latest curriculum-graduation model (overwrite in place)."""
        graduation_model_path = os.path.join(
            self.save_dir, "latest_curriculum_graduation.zip"
        )
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            self.model.save(graduation_model_path)
            print(
                "  💾 Latest curriculum graduation model saved "
                f"({reason}): {graduation_model_path}"
            )
            return True
        except Exception as e:
            print(f"  ❌ CURRICULUM MODEL SAVE FAILED ({reason}): {e}")
            print(f"     Attempted path: {graduation_model_path}")
            return False

    def _mark_phase1_complete(
        self,
        best_success_count: int,
        best_success_pct: float,
    ) -> None:
        """Freeze Phase 1 at the reliable best count and mark termination."""
        if self.termination_triggered:
            return

        self.frontier_extension_active = False
        if self.curriculum_target != self.best_buildings:
            self.curriculum_target = self.best_buildings
            EpisodeMonitorEnv.curriculum_target = self.curriculum_target

        self.termination_triggered = True
        print(f"\n{'='*70}")
        print("🏆 PHASE 1 COMPLETE - RELIABILITY ACHIEVED!")
        print(
            f"   {best_success_count}/{self.reliability_window} episodes "
            f"({best_success_pct*100:.0f}%) reached {self._format_strict_success_label(self.best_buildings)}"
        )
        print(f"   Best discovery remains: {self.best_buildings} buildings")
        print(f"   Total episodes: {self.total_episodes}")
        print(f"{'='*70}\n")

    def _is_learning_frontier(self) -> bool:
        """Return True once the curriculum target has truly caught the best known count."""
        return self._get_phase1_regime() == "frontier_mastery"

    def _start_frontier_extension(
        self,
        best_success_count: int,
        best_success_pct: float,
    ) -> bool:
        """Start a bounded exploration tail after the frontier is mastered."""
        if self.frontier_extra_episodes <= 0 or self.best_buildings <= 0:
            return False
        if self.frontier_extension_active:
            return False

        self.frontier_extension_active = True
        self.frontier_extension_target = self.best_buildings
        self.frontier_extension_started_at_episode = self.total_episodes

        if self.curriculum_target != self.best_buildings:
            self.curriculum_target = self.best_buildings
            EpisodeMonitorEnv.curriculum_target = self.curriculum_target
            self._sync_curriculum_to_workers(critical=True, verify=True)

        boosted_ent_coef = self.base_ent_coef * self.frontier_entropy_multiplier
        if boosted_ent_coef > self.current_ent_coef:
            self.current_ent_coef = boosted_ent_coef
            self._set_model_entropy(boosted_ent_coef)

        print(f"\n{'='*70}")
        print("🔍 FRONTIER EXTENSION STARTED")
        print(
            f"   Reliable frontier: {best_success_count}/{self.reliability_window} episodes "
            f"({best_success_pct*100:.0f}%) reached {self._format_strict_success_label(self.best_buildings)}"
        )
        print(f"   Extra frontier episodes: {self.frontier_extra_episodes}")
        print(f"   Curriculum target remains anchored at {self.curriculum_target}")
        print(f"{'='*70}\n")
        return True

    def _stop_frontier_extension(self) -> None:
        """Stop the active frontier extension tail."""
        self.frontier_extension_active = False
        self.frontier_extension_target = 0
        self.frontier_extension_started_at_episode = 0
    
    def _on_step(self) -> bool:
        global _shutdown_event
        
        # Check for graceful shutdown request from signal handler (thread-safe)
        if _shutdown_event.is_set():
            print("\n⚠️ Shutdown requested - saving state and terminating...")
            self._save_incremental_history(interrupted=True)
            self._save_best_model(reason="interrupted")
            return False  # Stop training
        
        # Check infos from all environments for completed episodes
        infos = self.locals.get('infos') or []
        if not isinstance(infos, (list, tuple)):
            infos = []
        
        for info in infos:
            if self.termination_triggered:
                break
            if info.get('episode_complete', False):
                if 'episode_buildings' not in info:
                    print("  ⚠️ Warning: episode_complete info missing episode_buildings")
                    continue
                num_buildings = info['episode_buildings']
                building_positions = info.get('building_positions', [])
                self._record_episode_result(num_buildings, building_positions)
        
        # Check if we should terminate
        if self.termination_triggered:
            self._save_best_model(reason="termination")
            return False
        
        # Periodically save best model
        if self.n_calls % self.save_freq == 0:
            if self.best_buildings > self.last_saved_best:
                self._save_best_model(reason=f"periodic_best_{self.best_buildings}b")
                self.last_saved_best = self.best_buildings
        
        # INCREMENTAL HISTORY SAVE: Save episode history periodically to prevent data loss
        if (self.output_dir and 
            self.total_episodes > 0 and 
            self.total_episodes - self._last_history_save_episode >= self.history_save_freq):
            self._save_incremental_history(interrupted=False)
            self._last_history_save_episode = self.total_episodes
        
        # Periodic GPU memory cleanup (reduced frequency to avoid performance impact)
        # Note: empty_cache() is expensive due to GPU sync, only call rarely
        if self.n_calls % 50000 == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Note: episode_history now uses deque(maxlen=2000) for automatic trimming
            
            # Aggressively cleanup successful_layouts - keep only recent and useful
            if self.best_buildings > 2:
                keys_to_remove = [k for k in self.successful_layouts.keys() 
                                  if k < self.best_buildings - 2]
                for k in keys_to_remove:
                    del self.successful_layouts[k]
        
        return True
    
    def _save_incremental_history(self, interrupted: bool = False) -> None:
        """Save episode history incrementally to prevent data loss."""
        if not self.output_dir:
            return
        try:
            save_episode_history(
                self.output_dir, self, self.is_phase2, 
                model=self.model, interrupted=interrupted
            )
        except Exception as e:
            print(f"  Warning: Incremental history save failed: {e}")
    
    def _save_checkpoint(self, reason: str, suffix: str) -> None:
        """
        Compatibility wrapper with strict retention:
        - Keep only latest curriculum-graduation model.
        - Do not write per-event checkpoint files.
        """
        _ = suffix  # intentionally unused: no per-checkpoint files
        if reason.startswith("curriculum_phase_"):
            self._save_latest_curriculum_graduation_model(reason=reason)

    def _get_worker_curriculum_config(self) -> Dict[str, Any]:
        """Build the curriculum/reward config that must be mirrored to workers."""
        return {
            "reliability_window": self.reliability_window,
            "curriculum_threshold": self.curriculum_threshold,
            "termination_threshold": self.termination_threshold,
            "early_reliability_window": self.early_reliability_window,
            "early_curriculum_threshold": self.early_curriculum_threshold,
            "early_curriculum_step": self.early_curriculum_step,
            "fast_start_target_max": self.fast_start_target_max,
            "near_frontier_gap": self.near_frontier_gap,
            "frontier_activation_buildings": self.frontier_activation_buildings,
            "early_target_lead": self.early_target_lead,
            "curriculum_band": self.curriculum_band,
            "helper_activation_target": EpisodeMonitorEnv.helper_activation_target,
            "curriculum_excess_bonus": EpisodeMonitorEnv.curriculum_excess_bonus,
            "curriculum_meet_bonus": EpisodeMonitorEnv.curriculum_meet_bonus,
            "curriculum_penalty_scale": EpisodeMonitorEnv.curriculum_penalty_scale,
            "early_curriculum_excess_bonus": EpisodeMonitorEnv.early_curriculum_excess_bonus,
            "early_curriculum_meet_bonus": EpisodeMonitorEnv.early_curriculum_meet_bonus,
            "early_curriculum_penalty_scale": EpisodeMonitorEnv.early_curriculum_penalty_scale,
            "near_target_bonus_scale": self.near_target_bonus_scale,
            "early_near_target_bonus_scale": EpisodeMonitorEnv.early_near_target_bonus_scale,
            "guided_exploration_prob": EpisodeMonitorEnv.guided_exploration_prob,
            "early_guided_exploration_prob": EpisodeMonitorEnv.early_guided_exploration_prob,
            "guided_frontier_multiplier": EpisodeMonitorEnv.guided_frontier_multiplier,
            "reference_similarity_bonus": EpisodeMonitorEnv.reference_similarity_bonus,
            "early_reference_similarity_bonus": EpisodeMonitorEnv.early_reference_similarity_bonus,
            "min_reference_buildings_for_guided": EpisodeMonitorEnv.min_reference_buildings_for_guided,
            "early_guided_prefix_reserve": EpisodeMonitorEnv.early_guided_prefix_reserve,
            "early_guided_episode_budget": EpisodeMonitorEnv.early_guided_episode_budget,
            "early_similarity_placement_budget": (
                EpisodeMonitorEnv.early_similarity_placement_budget
            ),
            "early_guidance_decay_floor": EpisodeMonitorEnv.early_guidance_decay_floor,
        }

    def _verify_worker_curriculum_sync(
        self,
        vec_env: Any,
        sync_config: Dict[str, Any],
    ) -> None:
        """Confirm that workers received both curriculum state and reward config."""
        synced_values = vec_env.env_method('get_synced_curriculum_state')
        if synced_values and len(synced_values) > 0:
            for worker_idx, worker_state in enumerate(synced_values):
                if worker_state is None:
                    continue
                synced_target, synced_best = worker_state
                if synced_target != self.curriculum_target or synced_best != self.best_buildings:
                    raise ValueError(
                        f"Sync verification failed on worker {worker_idx}: "
                        f"expected ({self.curriculum_target}, {self.best_buildings}), "
                        f"got ({synced_target}, {synced_best})"
                    )

        synced_configs = vec_env.env_method('get_synced_curriculum_config')
        if synced_configs and len(synced_configs) > 0:
            for worker_idx, worker_config in enumerate(synced_configs):
                if worker_config is None:
                    continue
                for key, expected_value in sync_config.items():
                    actual_value = worker_config.get(key)
                    if (
                        actual_value is not None
                        and expected_value is not None
                        and (
                            isinstance(expected_value, (float, np.floating))
                            or isinstance(actual_value, (float, np.floating))
                        )
                    ):
                        values_match = math.isclose(
                            float(actual_value),
                            float(expected_value),
                            rel_tol=1e-9,
                            abs_tol=1e-9,
                        )
                    elif isinstance(expected_value, (float, np.floating)) or isinstance(
                        actual_value, (float, np.floating)
                    ):
                        values_match = False
                    else:
                        values_match = actual_value == expected_value
                    if not values_match:
                        raise ValueError(
                            f"Config sync verification failed on worker {worker_idx}: "
                            f"{key} expected {expected_value}, got {actual_value}"
                        )
    
    def _sync_curriculum_to_workers(self, max_retries: int = 3, critical: bool = False, verify: bool = True):
        """
        Sync curriculum state to all worker environments with robust error handling.
        
        This is necessary because SubprocVecEnv workers are separate processes
        and don't see updates to class-level variables in the main process.
        
        For DummyVecEnv, all environments share the same process, so class-level
        variable updates are visible to all environments without explicit sync.
        We still call sync for consistency, but it's optional.
        
        ROBUSTNESS IMPROVEMENTS:
        1. Track consecutive failures to detect systematic issues
        2. Log detailed error information for debugging
        3. Option to make sync critical (fatal on failure)
        4. Record sync state for monitoring
        5. VERIFICATION: Read back synced values to confirm success
        
        Args:
            max_retries: Number of retry attempts if sync fails
            critical: If True, raise exception on failure (use for important updates)
            verify: If True, verify sync succeeded by reading back values
        """
        # Initialize sync tracking if not exists
        if not hasattr(self, '_sync_failure_count'):
            self._sync_failure_count = 0
            self._sync_success_count = 0
            self._last_sync_error = None
            self._is_dummy_vec_env = None  # Cache for env type check
        
        vec_env = self.model.get_env()
        if vec_env is None:
            error_msg = "Cannot sync curriculum - no environment found"
            self._sync_failure_count += 1
            self._last_sync_error = error_msg
            if critical:
                raise RuntimeError(f"CRITICAL SYNC FAILURE: {error_msg}")
            print(f"  ⚠️ Warning: {error_msg}")
            return False
        
        # Check if we're using DummyVecEnv (cache the result for performance)
        if self._is_dummy_vec_env is None:
            self._is_dummy_vec_env = isinstance(vec_env, DummyVecEnv)
        
        # For DummyVecEnv, class variables are shared across all environments
        # in the same process, so explicit sync is not strictly necessary.
        # We still update the class variable directly for consistency.
        # 
        # NOTE ON ATOMICITY: Setting class variables and calling env_method are
        # not atomic operations. However, for DummyVecEnv this is acceptable because:
        # 1. All environments run sequentially in the same thread
        # 2. No environment step can occur between these two operations
        # 3. Both class and instance variables are updated before any env interaction
        if self._is_dummy_vec_env:
            # Update class variable directly (all DummyVecEnv workers will see this)
            EpisodeMonitorEnv.curriculum_target = self.curriculum_target
            EpisodeMonitorEnv.best_buildings = self.best_buildings
            sync_config = self._get_worker_curriculum_config()
            # Also sync instance variables for environments that use them
            # This ensures consistency even if some code paths use instance variables
            try:
                vec_env.env_method(
                    'sync_curriculum_state',
                    self.curriculum_target,
                    self.best_buildings,
                    sync_config,
                )
                if verify:
                    self._verify_worker_curriculum_sync(vec_env, sync_config)
            except Exception as e:
                self._sync_failure_count += 1
                self._last_sync_error = str(e)
                if critical:
                    raise RuntimeError(
                        "CRITICAL SYNC FAILURE: DummyVecEnv curriculum sync failed"
                    ) from e
                print("  ⚠️ Warning: DummyVecEnv curriculum sync failed.")
                return False
            self._sync_failure_count = 0
            self._last_sync_error = None
            self._sync_success_count += 1
            return True
        
        # For SubprocVecEnv, we need to explicitly sync via env_method
        last_error = None
        for attempt in range(max_retries):
            try:
                sync_config = self._get_worker_curriculum_config()
                # Call sync method on all environments
                # This works for both DummyVecEnv and SubprocVecEnv
                vec_env.env_method(
                    'sync_curriculum_state',
                    self.curriculum_target,
                    self.best_buildings,
                    sync_config,
                )
                
                # VERIFICATION: Read back values from ALL workers to confirm sync
                if verify:
                    self._verify_worker_curriculum_sync(vec_env, sync_config)
                
                # Success - reset failure tracking
                self._sync_success_count += 1
                if self._sync_failure_count > 0:
                    # Recovered from previous failures
                    print(f"  ✓ Curriculum sync recovered (was failing, now working)")
                self._sync_failure_count = 0
                self._last_sync_error = None
                return True
                
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    time.sleep(0.1 * (attempt + 1))  # Exponential backoff
        
        # All retries failed
        self._sync_failure_count += 1
        self._last_sync_error = str(last_error)
        
        # Log with severity based on failure count
        if self._sync_failure_count >= 5:
            severity = "CRITICAL"
            print(f"\n  🚨🚨 {severity}: CURRICULUM SYNC REPEATEDLY FAILING ({self._sync_failure_count} times) 🚨🚨")
            print(f"     This is causing training instability!")
            print(f"     Consider switching to DummyVecEnv or investigating worker health.")
        elif self._sync_failure_count >= 2:
            severity = "WARNING"
            print(f"\n  ⚠️⚠️ {severity}: Curriculum sync failed ({self._sync_failure_count} consecutive failures)")
        else:
            severity = "INFO"
            print(f"\n  ⚠️ Curriculum sync failed (attempt {self._sync_failure_count})")
        
        print(f"     Error: {last_error}")
        print(f"     Workers may have stale curriculum_target={self.curriculum_target}, best={self.best_buildings}")
        
        # Log to TensorBoard for monitoring
        if self.tb_writer is not None:
            self.tb_writer.add_scalar('debug/sync_failures', self._sync_failure_count, self.total_episodes)
        
        if critical:
            raise RuntimeError(f"CRITICAL SYNC FAILURE after {max_retries} retries: {last_error}")
        
        return False
    
    def _normalize_building_positions(self, positions: List[tuple]) -> List[Tuple[int, int]]:
        """Normalize building positions to `(x, y)` tuples."""
        normalized: List[Tuple[int, int]] = []
        for pos in positions:
            if pos is None:
                continue
            x, y = pos[0], pos[1]
            normalized.append((int(x), int(y)))
        return normalized
    
    def _store_successful_layout(self, num_buildings: int, positions: List[tuple]):
        """Store a successful layout for experience-guided exploration."""
        if num_buildings not in self.successful_layouts:
            self.successful_layouts[num_buildings] = []
        
        positions_native = self._normalize_building_positions(positions)
        
        # Avoid storing duplicates (check if layout already exists)
        layout_tuple = tuple(sorted(positions_native))
        existing_tuples = [tuple(sorted(l)) for l in self.successful_layouts[num_buildings]]
        if layout_tuple not in existing_tuples:
            self.successful_layouts[num_buildings].append(list(positions_native))
            
            # Keep only the most recent layouts per building count
            if len(self.successful_layouts[num_buildings]) > self.max_stored_layouts:
                self.successful_layouts[num_buildings].pop(0)
        
        # Cleanup old layouts that are no longer relevant (more than 2 below best)
        # This prevents unbounded memory growth
        if self.best_buildings > 2:
            keys_to_remove = [k for k in self.successful_layouts.keys() if k < self.best_buildings - 2]
            for k in keys_to_remove:
                del self.successful_layouts[k]
    
    def _broadcast_successful_layout(self, num_buildings: int, positions: List[tuple]):
        """
        Broadcast a successful layout to worker environments for guided exploration.
        
        Workers can use this to occasionally start from partial layouts, helping
        the model learn the specific placement sequences that lead to high counts.
        """
        if not positions:
            print(f"  ⚠️ Cannot broadcast empty layout for {num_buildings} buildings")
            return
            
        try:
            vec_env = self.model.get_env()
            if vec_env is None:
                print(f"  ⚠️ Cannot broadcast layout - no environment found")
                return
            
            positions_native = self._normalize_building_positions(positions)
            
            # Convert positions to a picklable format (list of lists instead of tuples)
            # This ensures compatibility across process boundaries
            positions_list = [[int(x), int(y)] for x, y in positions_native]
            
            # Broadcast to all environments
            # Note: This goes through Monitor → ActionMasker → EpisodeMonitorEnv
            # The wrappers use __getattr__ to proxy method calls to the wrapped env
            vec_env.env_method(
                'set_reference_layout',
                positions_list,
                num_buildings
            )
            
            if self.verbose > 0:
                print(f"  📤 Broadcast {num_buildings}-building layout to workers for guided exploration")
        except AttributeError as e:
            # Method might not exist on all env wrappers
            print(f"  ⚠️ Layout broadcast failed (method not found): {e}")
            print(f"     Guided exploration will not work for this layout.")
        except Exception as e:
            # Other errors (e.g., pickling issues with SubprocVecEnv)
            print(f"  ⚠️ Layout broadcast failed: {e}")
            print(f"     Guided exploration will not work for this layout.")
    
    def _render_best_layout(self, num_buildings: int, episode: int):
        """Render and save the actual best layout that was discovered."""
        # Use the actual stored layout (not a new evaluation episode)
        buildings = self.best_layout
        
        if not buildings:
            print(f"  ⚠️ No layout stored to render")
            return
        
        # Save building positions to JSON FIRST (before render which might fail)
        json_path = os.path.join(self.layouts_dir, f"best_{num_buildings}b_ep{episode}.json")
        positions_native = self._normalize_building_positions(buildings)
        layout_data = {
            'episode': episode,
            'num_buildings': len(buildings),
            'buildings': [
                {'x': int(x), 'y': int(y)}
                for x, y in positions_native
            ],
        }
        try:
            with open(json_path, 'w') as f:
                json.dump(layout_data, f, indent=2)
        except Exception as e:
            print(f"  ⚠️ Failed to save layout JSON: {e}")
        
        # Then try visualization (which has more failure modes)
        try:
            from utils.visualize import visualize_layout_with_quality
            
            # Get obstacles for rendering (cached)
            obstacles = self._get_scene_obstacles()
            
            # Use cached simulator to get sunlight data (avoids repeated instantiation)
            # Force CPU to avoid GPU memory conflicts with training
            simulator = self._get_render_simulator(obstacles)
            
            # Get sunlight grid for visualization
            sunlight_grid = None
            try:
                sunlight_matrix = simulator.get_sunlight_matrix(buildings)
                # Normalize to 0-1 (max 480 minutes from config)
                sunlight_grid = np.clip(sunlight_matrix / 480.0, 0.0, 1.0)
            except Exception as e:
                print(f"  ⚠️ Could not compute sunlight grid: {e}")
            
            # Compute basic quality metrics
            # Distribution score (quadrant balance)
            # Use cached site dimensions (default to 200 if not loaded yet)
            half_w = self._cached_site_width // 2
            half_h = self._cached_site_height // 2
            quadrant_counts = [0, 0, 0, 0]
            for bx, by in self._normalize_building_positions(buildings):
                qx = 1 if bx >= half_w else 0
                qy = 1 if by >= half_h else 0
                quadrant_counts[qx + 2 * qy] += 1
            
            mean_count = len(buildings) / 4
            variance = sum((c - mean_count) ** 2 for c in quadrant_counts) / 4
            max_variance = (len(buildings) - mean_count) ** 2 * 0.75 + mean_count ** 2 * 0.25
            distribution_score = 1.0 - (variance / max_variance) if max_variance > 0 else 1.0
            
            details = {
                'distribution_score': distribution_score,
                'sunlight_score': 0.5,  # Placeholder
                'combined_score': 0.5 * distribution_score + 0.25,
                'num_buildings': len(buildings),
            }
            
            # Update JSON with quality details
            layout_data['quality_details'] = {k: float(v) if isinstance(v, (float, np.floating)) else v 
                                              for k, v in details.items()}
            try:
                with open(json_path, 'w') as f:
                    json.dump(layout_data, f, indent=2)
            except Exception:
                pass  # Already saved basic data, quality details are optional
            
            # Save visualization with correct site dimensions
            save_path = os.path.join(self.layouts_dir, f"best_{num_buildings}b_ep{episode}.png")
            visualize_layout_with_quality(
                buildings=buildings,
                quality_details=details,
                sunlight_map=sunlight_grid,
                obstacles=obstacles,
                save_path=save_path,
                title=f'NEW BEST: {len(buildings)} buildings (Episode {episode})',
                show=False,
                site_width=self._cached_site_width,
                site_height=self._cached_site_height,
            )
            print(f"  🎨 Layout rendered: {save_path}")
            
        except Exception as e:
            print(f"  ⚠️ Failed to render layout: {e}")
    
    def _get_scene_obstacles(self):
        """Load and cache obstacles and site dimensions from scene file."""
        if self._cached_obstacles is not None:
            return self._cached_obstacles
        
        if self.scene_path:
            try:
                from utils.scene_loader import load_scene
                scene = load_scene(self.scene_path)
                self._cached_obstacles = scene.obstacles
                self._cached_site_width = scene.site_width
                self._cached_site_height = scene.site_height
            except Exception as e:
                print(f"  ⚠️ Could not load scene: {e}")
                self._cached_obstacles = []
        else:
            self._cached_obstacles = []
        
        return self._cached_obstacles
    
    def _get_render_simulator(self, obstacles):
        """
        Get or create a cached simulator for rendering.
        
        Avoids creating a new SunlightSimulator instance each time
        _render_best_layout is called, which saves time loading
        ray directions and GPU initialization.
        """
        # Check if we need to create or recreate the simulator
        if self._render_simulator is None:
            from envs.sunlight_wrapper import SunlightSimulator
            self._render_simulator = SunlightSimulator(
                force_cpu=True, obstacles=obstacles,
                site_width=self._cached_site_width,
                site_height=self._cached_site_height
            )
        elif obstacles != self._cached_obstacles:
            # Obstacles changed - recreate simulator with new obstacles
            from envs.sunlight_wrapper import SunlightSimulator
            self._render_simulator = SunlightSimulator(
                force_cpu=True, obstacles=obstacles,
                site_width=self._cached_site_width,
                site_height=self._cached_site_height
            )
        
        return self._render_simulator
    
    def _adapt_entropy(self):
        """Increase entropy when stuck at a plateau to encourage exploration."""
        if self.episodes_since_improvement > self.entropy_boost_threshold:
            # Calculate entropy multiplier based on how long we've been stuck
            stuck_ratio = (self.episodes_since_improvement - self.entropy_boost_threshold) / 1000
            multiplier = 1.0 + min(stuck_ratio, self.max_entropy_multiplier - 1.0)
            
            new_ent_coef = self.base_ent_coef * multiplier
            
            # Only update if significant change
            if abs(new_ent_coef - self.current_ent_coef) > 0.001:
                self.current_ent_coef = new_ent_coef
                self._set_model_entropy(new_ent_coef)
                
                if self.episodes_since_improvement % 500 == 0:
                    print(f"  📈 Entropy boosted: {self.base_ent_coef:.4f} → {new_ent_coef:.4f} "
                          f"(stuck for {self.episodes_since_improvement} episodes)")
                
                # Log to TensorBoard
                if self.tb_writer is not None:
                    self.tb_writer.add_scalar('training/entropy_coef', new_ent_coef, self.total_episodes)
    
    def _reset_entropy(self):
        """Reset entropy to base value after making progress."""
        if self.current_ent_coef != self.base_ent_coef:
            self.current_ent_coef = self.base_ent_coef
            self._set_model_entropy(self.base_ent_coef)
            print(f"  📉 Entropy reset to base: {self.base_ent_coef:.4f}")
            
            if self.tb_writer is not None:
                self.tb_writer.add_scalar('training/entropy_coef', self.base_ent_coef, self.total_episodes)
    
    def _set_model_entropy(self, ent_coef: float):
        """
        Safely set the model's entropy coefficient.
        
        Handles different sb3/sb3-contrib implementations where ent_coef
        might be a float, tensor, or schedule.
        """
        if not hasattr(self.model, 'ent_coef'):
            return
        
        try:
            # For MaskablePPO, ent_coef is typically stored as a float
            # but the actual coefficient used is self.ent_coef (which could be from schedule)
            if isinstance(self.model.ent_coef, (int, float)):
                self.model.ent_coef = ent_coef
            elif hasattr(self.model.ent_coef, 'fill_'):
                # If it's a tensor, use fill_
                self.model.ent_coef.fill_(ent_coef)
            elif callable(self.model.ent_coef):
                # If it's a schedule, we can't easily modify it
                # Create a constant schedule instead
                self.model.ent_coef = ent_coef
            else:
                # Fallback: try direct assignment
                self.model.ent_coef = ent_coef
        except Exception as e:
            if self.verbose > 0:
                print(f"  Warning: Could not update entropy coefficient: {e}")
    
    def _record_episode_result(
        self,
        num_buildings: int,
        building_positions: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        """Record episode result and check curriculum-based termination."""
        self.total_episodes += 1
        self.episodes_since_curriculum_advance += 1
        
        # Update rolling building counts (deque handles maxlen automatically)
        self.recent_building_counts.append(num_buildings)
        
        # Track successes at current curriculum target
        if self._is_strict_success(num_buildings, self.curriculum_target):
            self.successes_at_current_target += 1
        
        # Track absolute best - save checkpoint and render on new record
        if num_buildings > self.best_buildings:
            old_best = self.best_buildings
            self.best_buildings = num_buildings
            if self.frontier_extension_active and num_buildings > self.frontier_extension_target:
                self._stop_frontier_extension()
            # Store the actual layout that achieved the record
            if building_positions:
                self.best_layout = self._normalize_building_positions(building_positions)
                # Store in successful_layouts for experience-guided exploration
                self._store_successful_layout(num_buildings, building_positions)
            else:
                # Log warning if positions missing - helps debug JSON save issues
                print(f"  ⚠️ Warning: No building positions received for record {num_buildings}")
            # Update class variable for reward calculation (main process only)
            EpisodeMonitorEnv.best_buildings = num_buildings
            print(f"\n🎯 NEW RECORD! Episode {self.total_episodes}: "
                  f"{num_buildings} buildings (was {old_best})")
            
            # Sync to worker processes (critical for SubprocVecEnv)
            # Using critical=True because new records affect reward calculation significantly
            self._sync_curriculum_to_workers(critical=True, verify=True)
            
            # Broadcast successful layout to workers for guided exploration
            self._broadcast_successful_layout(num_buildings, building_positions)
            
            # Reset improvement tracker and entropy
            self.episodes_since_improvement = 0
            self._reset_entropy()
            
            # Save checkpoint immediately on new best
            self._save_checkpoint(
                reason=f"new_best_{num_buildings}b",
                suffix=f"best_{num_buildings}b_ep{self.total_episodes}"
            )
            
            # Render and save the actual best layout
            self._render_best_layout(num_buildings, self.total_episodes)
        else:
            # No improvement - track for entropy adaptation
            self.episodes_since_improvement += 1
            self._adapt_entropy()
            
            # Still store good layouts (within 1 of best) for guided exploration
            if building_positions and num_buildings >= self.best_buildings - 1 and num_buildings > 0:
                self._store_successful_layout(num_buildings, building_positions)
        
        self.episode_history.append({
            'episode': self.total_episodes,
            'buildings': num_buildings,
            'curriculum_target': self.curriculum_target,
        })
        # Note: episode_history now uses deque(maxlen=2000) for automatic trimming
        
        curriculum_success_pct = 0.0
        best_success_pct = 0.0
        curriculum_success_count = 0
        best_success_count = 0

        if len(self.recent_building_counts) >= self.reliability_window:
            recent_window = list(self.recent_building_counts)[-self.reliability_window:]
            curriculum_success_count = sum(
                1 for count in recent_window if count >= self.curriculum_target
            )
            curriculum_success_pct = curriculum_success_count / self.reliability_window

            if self.best_buildings > 0:
                best_success_count = sum(
                    1 for count in recent_window if count >= self.best_buildings
                )
                best_success_pct = best_success_count / self.reliability_window

        self.last_curriculum_success_pct = curriculum_success_pct
        self.last_best_success_pct = best_success_pct
        self.last_near_target_curriculum_pct = 0.0
        self.last_near_target_best_pct = 0.0
        self.last_curriculum_window = self.reliability_window
        self.last_phase1_regime = "standard"

        if (
            len(self.recent_building_counts) >= self.reliability_window
            and curriculum_success_pct >= self.curriculum_threshold
        ):
            old_target = self.curriculum_target
            self.curriculum_target += 1
            EpisodeMonitorEnv.curriculum_target = self.curriculum_target
            print(f"\n📈 CURRICULUM ADVANCED! Episode {self.total_episodes}: "
                  f"Target {old_target} → {self.curriculum_target} "
                  f"(achieved {curriculum_success_pct*100:.0f}% success rate over "
                  f"{self.reliability_window} episodes)")

            self._sync_curriculum_to_workers(critical=True, verify=True)
            self._save_checkpoint(
                reason=f"curriculum_phase_{old_target}_complete",
                suffix=f"curriculum_{old_target}to{self.curriculum_target}_ep{self.total_episodes}"
            )
            self.episodes_since_improvement = 0
            self._reset_entropy()
            self.episodes_since_curriculum_advance = 0
            self.successes_at_current_target = 0
            self.curriculum_advanced_at_episode = self.total_episodes
        
        # =====================================================================
        # CURRICULUM STAGNATION DETECTION
        # If we've been at a curriculum target for too long with very low success,
        # it likely means we've hit the physical limit. Handle appropriately.
        # =====================================================================
        stagnation_detected = False
        if (
            self.episodes_since_curriculum_advance > self.curriculum_grace_period
            and len(self.recent_building_counts) >= self.reliability_window
        ):
            
            # Check if success rate at current target is extremely low (< 5%)
            if curriculum_success_pct < 0.05:
                stagnation_episodes = self.episodes_since_curriculum_advance - self.curriculum_grace_period
                
                if stagnation_episodes >= self.curriculum_stagnation_threshold:
                    stagnation_detected = True
                    
                    # Check if we ever succeeded at the current target
                    if self.successes_at_current_target == 0:
                        # Never succeeded - roll back curriculum (target was too ambitious)
                        # But don't roll back below 1 (minimum valid target)
                        if self.curriculum_target > 1:
                            print(f"\n⚠️ CURRICULUM STAGNATION DETECTED!")
                            print(f"   Target {self.curriculum_target} appears unreachable "
                                  f"(0 strict successes in {self.episodes_since_curriculum_advance} episodes)")
                            print(f"   Rolling back curriculum target to {self.curriculum_target - 1}")
                            
                            self.curriculum_target -= 1
                            EpisodeMonitorEnv.curriculum_target = self.curriculum_target
                            # Sync curriculum rollback to workers
                            self._sync_curriculum_to_workers(critical=True, verify=True)
                        else:
                            # Already at minimum target - cannot roll back further
                            # This is an unusual state, log it and terminate
                            print(f"\n⚠️ CURRICULUM STAGNATION AT MINIMUM TARGET!")
                            print(f"   Target 1 has 0% success rate - this is unusual")
                            print(f"   Best achieved: {self.best_buildings} buildings")
                            self.termination_triggered = True
                        
                        # Reset stagnation tracking
                        self.episodes_since_curriculum_advance = 0
                        self.successes_at_current_target = 0
                    else:
                        # We succeeded at current target before but success rate dropped
                        # DON'T terminate - plateaus are normal in RL
                        # Just log and continue training with increased exploration
                        if stagnation_episodes == self.curriculum_stagnation_threshold:
                            print(f"\n{'='*70}")
                            print(f"📊 PLATEAU DETECTED - CONTINUING TRAINING")
                            print(f"   Target {self.curriculum_target} has {curriculum_success_pct*100:.1f}% success rate")
                            print(f"   Best achieved: {self.best_buildings} buildings")
                            print(f"   Successes at target: {self.successes_at_current_target}")
                            print(f"   (Continuing: plateaus are normal, exploration will help)")
                            print(f"{'='*70}\n")
                        
                        # Reset stagnation counter to prevent repeated messages
                        # but keep successes_at_current_target for tracking
                        self.episodes_since_curriculum_advance = 0
                
                # Log stagnation warning periodically (every 500 episodes during plateau)
                elif stagnation_episodes > 0 and stagnation_episodes % 500 == 0:
                    print(f"\n⚠️ Curriculum stagnation warning: Target {self.curriculum_target}, "
                          f"success rate {curriculum_success_pct*100:.1f}%, "
                          f"stuck for {stagnation_episodes} episodes "
                          f"(threshold: {self.curriculum_stagnation_threshold})")
        
        # Log progress every 20 episodes
        if self.total_episodes % 20 == 0:
            if len(self.recent_building_counts) >= self.reliability_window:
                stag_info = f", stagnation: {self.episodes_since_curriculum_advance}" if self.episodes_since_curriculum_advance > self.curriculum_grace_period else ""
                print(f"  Episode {self.total_episodes}: {num_buildings} buildings "
                      f"(target: {self.curriculum_target}, curriculum: {curriculum_success_pct*100:.0f}%, "
                      f"best: {self.best_buildings}, best_rate: {best_success_pct*100:.0f}%{stag_info})")
            else:
                print(f"  Episode {self.total_episodes}: {num_buildings} buildings "
                      f"(target: {self.curriculum_target}, collecting: {len(self.recent_building_counts)}/{self.reliability_window})")
        
        # TensorBoard logging
        if self.tb_writer is not None:
            ep = self.total_episodes
            self.tb_writer.add_scalar('buildings/per_episode', num_buildings, ep)
            self.tb_writer.add_scalar('buildings/best', self.best_buildings, ep)
            self.tb_writer.add_scalar('buildings/curriculum_target', self.curriculum_target, ep)
            if self.recent_building_counts:
                self.tb_writer.add_scalar('buildings/mean_100', np.mean(self.recent_building_counts), ep)
            self.tb_writer.add_scalar('progress/curriculum_pct', curriculum_success_pct * 100, ep)
            self.tb_writer.add_scalar('progress/best_pct', best_success_pct * 100, ep)
            self.tb_writer.add_scalar('progress/curriculum_stagnation', self.episodes_since_curriculum_advance, ep)

        # Termination check (standard reliability-based).
        if (
            len(self.recent_building_counts) >= self.reliability_window
            and best_success_pct >= self.termination_threshold
        ):
            self._mark_phase1_complete(
                best_success_count=best_success_count,
                best_success_pct=best_success_pct,
            )
            return
        
    
    def _on_training_end(self) -> None:
        """Save summary and best model when training ends."""
        best_model_path = os.path.join(self.save_dir, "best_model.zip")
        self.model.save(best_model_path)
        print(f"Best model saved: {best_model_path}")
        
        summary = {
            'best_buildings': int(self.best_buildings),
            'total_episodes': int(self.total_episodes),
            'total_timesteps': int(self.num_timesteps),
            'termination_triggered': self.termination_triggered,
            'curriculum_target': int(self.curriculum_target),
            'curriculum_band': int(self.curriculum_band),
            'near_target_bonus_scale': float(self.near_target_bonus_scale),
            'early_reliability_window': int(self.early_reliability_window),
            'early_curriculum_threshold': float(self.early_curriculum_threshold),
            'early_curriculum_step': int(self.early_curriculum_step),
            'fast_start_target_max': int(self.fast_start_target_max),
            'near_frontier_gap': int(self.near_frontier_gap),
            'frontier_activation_buildings': int(self.frontier_activation_buildings),
            'early_target_lead': int(self.early_target_lead),
            'last_curriculum_window': int(self.last_curriculum_window),
            'last_phase1_regime': self.last_phase1_regime,
            'curriculum_mastery_definition': 'strict>=target',
            'frontier_mastery_definition': 'strict>=best',
            'last_curriculum_success_pct': float(self.last_curriculum_success_pct),
            'last_best_success_pct': float(self.last_best_success_pct),
            'last_near_target_curriculum_pct': float(self.last_near_target_curriculum_pct),
            'last_near_target_best_pct': float(self.last_near_target_best_pct),
        }
        
        summary_path = os.path.join(self.save_dir, "training_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Training summary saved: {summary_path}")


class Phase2TerminationCallback(BaseCallback):
    """
    Callback for Phase 2 training that tracks layout quality.
    Terminates when quality stops improving.
    
    Properly handles SubprocVecEnv by reading episode data from info dicts
    instead of relying on class variables (which don't sync across processes).
    
    Incremental Saving:
    - Periodically saves episode history to prevent data loss on interruption
    - Uses atomic writes to prevent corruption
    """
    
    def __init__(self, save_dir="models", layouts_dir="layouts", save_freq=10000, tb_writer=None, verbose=1,
                 output_dir=None, is_phase2=True, history_save_freq=500, scene_path=None):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.layouts_dir = layouts_dir
        self.save_freq = save_freq
        self.tb_writer = tb_writer
        self.last_saved_quality = 0.0
        
        # Scene configuration for obstacle rendering and site dimensions
        self.scene_path = scene_path
        self._cached_obstacles = None  # Loaded on first use
        self._cached_site_width = 200   # Default, updated when scene is loaded
        self._cached_site_height = 200  # Default, updated when scene is loaded
        self._render_simulator = None  # Cached simulator for rendering
        
        # For incremental episode history saving
        self.output_dir = output_dir
        self.is_phase2 = is_phase2
        self.history_save_freq = history_save_freq
        self._last_history_save_episode = 0
        
        # Centralized tracking (main process only) - replaces class variables
        self.best_quality = 0.0
        self.best_layout = []
        self.best_quality_details = {}
        self.total_episodes = 0
        self.completed_episodes = 0
        self.consecutive_no_improvement = 0
        self.episodes_since_last_best = 0
        self.termination_triggered = False
        self.patience = 100  # Will be set from Phase2MonitorEnv
        self.max_buildings_target = 10  # Will be set from Phase2MonitorEnv
        self.max_total_episodes = 10000  # Will be set from Phase2MonitorEnv
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(layouts_dir, exist_ok=True)

    def _save_best_model(self, reason: str) -> bool:
        """Persist only a single best-model artifact (overwrite in place)."""
        best_model_path = os.path.join(self.save_dir, "best_model.zip")
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            self.model.save(best_model_path)
            print(f"  💾 Best model saved ({reason}): {best_model_path}")
            return True
        except Exception as e:
            print(f"  ❌ BEST MODEL SAVE FAILED ({reason}): {e}")
            print(f"     Attempted path: {best_model_path}")
            return False
    
    def _on_step(self) -> bool:
        global _shutdown_event
        
        # Check for graceful shutdown request from signal handler (thread-safe)
        if _shutdown_event.is_set():
            print("\n⚠️ Shutdown requested - saving state and terminating...")
            self._save_incremental_history(interrupted=True)
            self._save_best_model(reason="interrupted")
            return False  # Stop training
        
        # Process episode completions from all environments
        infos = self.locals.get('infos', [])
        
        for info in infos:
            if info.get('phase2_episode_complete', False):
                self._record_episode_result(info)
        
        # Check if we should terminate
        if self.termination_triggered:
            self._save_best_model(reason="termination")
            
            # Save best layout
            self._save_best_layout()
            return False  # Stop training
        
        # Periodically save best model (as backup)
        if self.n_calls % self.save_freq == 0:
            if self.best_quality > 0:
                self._save_best_model(reason="periodic_backup")
        
        # INCREMENTAL HISTORY SAVE: Save episode history periodically to prevent data loss
        if (self.output_dir and 
            self.total_episodes > 0 and 
            self.total_episodes - self._last_history_save_episode >= self.history_save_freq):
            self._save_incremental_history(interrupted=False)
            self._last_history_save_episode = self.total_episodes
        
        return True  # Continue training
    
    def _save_incremental_history(self, interrupted: bool = False):
        """Save episode history incrementally to prevent data loss."""
        if not self.output_dir:
            return
        try:
            save_episode_history(
                self.output_dir, self, self.is_phase2, 
                model=self.model, interrupted=interrupted
            )
        except Exception as e:
            print(f"  Warning: Incremental history save failed: {e}")
    
    def _record_episode_result(self, info: dict):
        """Record episode result from info dict (works with SubprocVecEnv)."""
        self.total_episodes += 1
        self.episodes_since_last_best += 1
        
        # Only process episodes that reached max_buildings
        if not info.get('phase2_reached_max', False):
            return
        
        self.completed_episodes += 1
        quality = info.get('phase2_quality', 0.0)
        details = info.get('phase2_details', {})
        layout = info.get('phase2_layout', [])
        
        if quality > self.best_quality:
            # New best quality!
            old_best = self.best_quality
            self.best_quality = quality
            # Explicit type conversion to native Python types
            self.best_layout = [
                (int(pos[0]), int(pos[1]))
                for pos in layout
            ]
            self.best_quality_details = dict(details)
            self.consecutive_no_improvement = 0
            self.episodes_since_last_best = 0
            
            print(f"\n🎯 NEW BEST QUALITY! Episode {self.total_episodes}: "
                  f"Quality={quality:.4f} (was {old_best:.4f})")
            print(f"   Sunlight: {details.get('sunlight_score', 0):.4f}, "
                  f"Distribution: {details.get('distribution_score', 0):.4f}")
            
            self._save_best_model(reason="new_best_quality")
            
            # Save best layout JSON
            self._save_best_layout()
            
            # Render and save the best layout visualization
            self._render_best_layout(quality, self.total_episodes)
        else:
            self.consecutive_no_improvement += 1
            
            # Log every 10 completed episodes without improvement
            if self.consecutive_no_improvement % 10 == 0:
                print(f"  Episode {self.total_episodes}: Quality={quality:.4f} "
                      f"(best: {self.best_quality:.4f}, "
                      f"no improvement: {self.consecutive_no_improvement}/{self.patience})")
        
        # TensorBoard logging
        if self.tb_writer is not None:
            ep = self.completed_episodes
            self.tb_writer.add_scalar('quality/per_episode', quality, ep)
            self.tb_writer.add_scalar('quality/best', self.best_quality, ep)
            self.tb_writer.add_scalar('quality/sunlight', details.get('sunlight_score', 0), ep)
            self.tb_writer.add_scalar('quality/distribution', details.get('distribution_score', 0), ep)
            self.tb_writer.add_scalar('progress/no_improvement', self.consecutive_no_improvement, ep)
            self.tb_writer.add_scalar('progress/total_episodes', self.total_episodes, ep)
        
        # Check termination conditions
        termination_reason = None
        
        if self.consecutive_no_improvement >= self.patience:
            termination_reason = "patience_exhausted"
        elif self.total_episodes >= self.max_total_episodes:
            termination_reason = "max_episodes_reached"
        elif self.episodes_since_last_best >= self.patience * 10:
            termination_reason = "no_progress"
        
        if termination_reason and not self.termination_triggered:
            self.termination_triggered = True
            print(f"\n{'='*70}")
            print(f"🛑 PHASE 2 TERMINATION: {termination_reason}")
            print(f"   Best quality: {self.best_quality:.4f}")
            print(f"   Completed episodes: {self.completed_episodes}")
            print(f"   Total episodes: {self.total_episodes}")
            print(f"{'='*70}\n")
    
    def _save_best_layout(self):
        """Save the best layout to JSON."""
        layout_path = os.path.join(self.save_dir, "..", "best_layout.json")
        # Convert numpy int64 to Python int for JSON serialization
        buildings_native = [
            (int(x), int(y))
            for x, y in self.best_layout
        ]
        details_native = {k: float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v 
                          for k, v in self.best_quality_details.items()}
        layout_data = {
            'buildings': buildings_native,
            'quality': float(self.best_quality),
            'details': details_native,
            'num_buildings': len(self.best_layout),
        }
        with open(layout_path, 'w') as f:
            json.dump(layout_data, f, indent=2)
        
        # Also save JSON alongside PNG
        json_path = os.path.join(self.layouts_dir, f"best_layout.json")
        with open(json_path, 'w') as f:
            json.dump(layout_data, f, indent=2)
    
    def _render_best_layout(self, quality: float, episode: int):
        """Render and save the best layout discovered."""
        try:
            from utils.visualize import visualize_layout_with_quality
            
            buildings = self.best_layout
            details = self.best_quality_details
            
            if not buildings:
                print(f"  ⚠️ No layout stored to render")
                return
            
            # Get obstacles for rendering (cached)
            obstacles = self._get_scene_obstacles()
            
            # Get sunlight grid for visualization using cached simulator
            sunlight_grid = None
            try:
                simulator = self._get_render_simulator(obstacles)
                sunlight_matrix = simulator.get_sunlight_matrix(buildings)
                # Normalize to 0-1 (max 480 minutes from config)
                sunlight_grid = np.clip(sunlight_matrix / 480.0, 0.0, 1.0)
            except Exception as e:
                print(f"  ⚠️ Could not compute sunlight grid: {e}")
            
            # Save visualization with correct site dimensions
            save_path = os.path.join(self.layouts_dir, f"best_q{quality:.4f}_ep{episode}.png")
            visualize_layout_with_quality(
                buildings=buildings,
                quality_details=details,
                sunlight_map=sunlight_grid,
                obstacles=obstacles,
                save_path=save_path,
                title=f'NEW BEST: Quality={quality:.4f} ({len(buildings)} buildings, Episode {episode})',
                show=False,
                site_width=self._cached_site_width,
                site_height=self._cached_site_height,
            )
            print(f"  🎨 Layout rendered: {save_path}")
            
        except Exception as e:
            print(f"  ⚠️ Failed to render layout: {e}")
    
    def _get_render_simulator(self, obstacles):
        """
        Get or create a cached simulator for rendering.
        
        Avoids creating a new SunlightSimulator instance each time
        _render_best_layout is called, which saves time loading
        ray directions and GPU initialization.
        """
        # Check if we need to create or recreate the simulator
        if self._render_simulator is None:
            from envs.sunlight_wrapper import SunlightSimulator
            self._render_simulator = SunlightSimulator(
                force_cpu=True, obstacles=obstacles,
                site_width=self._cached_site_width,
                site_height=self._cached_site_height
            )
        elif obstacles != self._cached_obstacles:
            # Obstacles changed - recreate simulator with new obstacles
            from envs.sunlight_wrapper import SunlightSimulator
            self._render_simulator = SunlightSimulator(
                force_cpu=True, obstacles=obstacles,
                site_width=self._cached_site_width,
                site_height=self._cached_site_height
            )
        
        return self._render_simulator
    
    def _get_scene_obstacles(self):
        """Load and cache obstacles and site dimensions from scene file."""
        if self._cached_obstacles is not None:
            return self._cached_obstacles
        
        if self.scene_path:
            try:
                from utils.scene_loader import load_scene
                scene = load_scene(self.scene_path)
                self._cached_obstacles = scene.obstacles
                self._cached_site_width = scene.site_width
                self._cached_site_height = scene.site_height
            except Exception as e:
                print(f"  ⚠️ Could not load scene: {e}")
                self._cached_obstacles = []
        else:
            self._cached_obstacles = []
        
        return self._cached_obstacles
    
    def _on_training_end(self):
        """Save summary when training ends."""
        # Convert numpy types to native Python types for JSON serialization
        buildings_native = [
            (int(x), int(y))
            for x, y in self.best_layout
        ]
        details_native = {k: float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v 
                          for k, v in self.best_quality_details.items()}
        summary = {
            'phase': 2,
            'best_quality': float(self.best_quality),
            'best_quality_details': details_native,
            'best_layout': buildings_native,
            'total_episodes': int(self.total_episodes),
            'completed_episodes': int(self.completed_episodes),
            'total_timesteps': int(self.num_timesteps),
            'termination_triggered': self.termination_triggered,
            'patience': int(self.patience),
            'max_buildings': int(self.max_buildings_target)
        }
        
        summary_path = os.path.join(self.save_dir, "training_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Save best layout
        self._save_best_layout()
        
        print(f"\nPhase 2 training summary saved: {summary_path}")


def save_episode_history(output_dir: str, callback, is_phase2: bool, model=None, interrupted: bool = False, max_retries: int = 3):
    """
    Save episode history to JSON file using atomic write pattern with retries.
    
    This function is called both at normal termination and when interrupted,
    ensuring training progress is never lost. Uses atomic write (write to temp
    file, then rename) to prevent corruption if interrupted during write.
    
    Args:
        output_dir: Directory to save the history file
        callback: The training callback containing episode data
        is_phase2: Whether this is Phase 2 training
        model: Optional model reference for timestep count
        interrupted: Whether training was interrupted (vs completed normally)
        max_retries: Number of retry attempts on failure
    
    Returns:
        True if save succeeded, False otherwise
    """
    import tempfile
    import shutil
    
    # CRITICAL: Ensure output directory exists before ANY file operations
    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        print(f"ERROR: Could not create output directory {output_dir}: {e}")
        return False
    
    history_path = os.path.join(output_dir, "episode_history.json")
    
    for attempt in range(max_retries):
        try:
            # Common metadata
            common_data = {
                'saved_at': datetime.now().isoformat(),
                'status': 'interrupted' if interrupted else 'completed',
                'total_timesteps': int(model.num_timesteps) if model else 0,
            }
            
            if is_phase2:
                # Convert numpy types to native Python types
                buildings_native = (
                    [(int(x), int(y)) for x, y in callback.best_layout]
                    if callback.best_layout
                    else []
                )
                details_native = {k: float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v 
                                  for k, v in callback.best_quality_details.items()}
                
                history_data = {
                    'phase': 2,
                    'best_quality': float(callback.best_quality),
                    'best_quality_details': details_native,
                    'best_layout': buildings_native,
                    'total_episodes': int(callback.total_episodes),
                    'completed_episodes': int(callback.completed_episodes),
                    'patience': int(callback.patience),
                    **common_data,
                }
            else:
                # episode_history is a deque(maxlen=2000), so it auto-truncates
                # Convert to list for JSON serialization
                history_entries = list(callback.episode_history) if callback.episode_history else []
                # Check if history was truncated by comparing total episodes vs saved entries
                # The deque maxlen is 2000, so if total_episodes > 2000, some history was lost
                history_maxlen = 2000  # Matches deque maxlen in TerminationCallback.__init__
                is_truncated = callback.total_episodes > history_maxlen
                
                history_data = {
                    'phase': 1,
                    'best_buildings': int(callback.best_buildings),
                    'total_episodes': int(callback.total_episodes),
                    'termination_threshold': float(callback.termination_threshold),
                    'curriculum_threshold': float(callback.curriculum_threshold),
                    'early_reliability_window': int(callback.early_reliability_window),
                    'early_curriculum_threshold': float(callback.early_curriculum_threshold),
                    'early_curriculum_step': int(callback.early_curriculum_step),
                    'fast_start_target_max': int(callback.fast_start_target_max),
                    'near_frontier_gap': int(callback.near_frontier_gap),
                    'frontier_activation_buildings': int(callback.frontier_activation_buildings),
                    'early_target_lead': int(callback.early_target_lead),
                    'reliability_window': int(callback.reliability_window),
                    'curriculum_target': int(callback.curriculum_target),
                    'curriculum_band': int(callback.curriculum_band),
                    'near_target_bonus_scale': float(callback.near_target_bonus_scale),
                    'last_curriculum_window': int(callback.last_curriculum_window),
                    'last_phase1_regime': callback.last_phase1_regime,
                    'curriculum_mastery_definition': 'strict>=target',
                    'frontier_mastery_definition': 'strict>=best',
                    'last_curriculum_success_pct': float(callback.last_curriculum_success_pct),
                    'last_best_success_pct': float(callback.last_best_success_pct),
                    'last_near_target_curriculum_pct': float(
                        callback.last_near_target_curriculum_pct
                    ),
                    'last_near_target_best_pct': float(callback.last_near_target_best_pct),
                    'termination_triggered': callback.termination_triggered,
                    'history': history_entries,
                    'history_truncated': is_truncated,
                    'total_history_entries': len(history_entries),
                    **common_data,
                }
            
            # ATOMIC WRITE: Write to temp file first, then rename
            # This prevents corruption if interrupted during write
            temp_fd, temp_path = tempfile.mkstemp(suffix='.json', dir=output_dir)
            try:
                with os.fdopen(temp_fd, 'w') as f:
                    json.dump(history_data, f, indent=2)
                # Atomic rename (on POSIX systems)
                shutil.move(temp_path, history_path)
            except Exception:
                # Clean up temp file if rename fails
                if os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass
                raise
            
            print(f"Episode history saved: {history_path}")
            return True
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"WARNING: Episode history save attempt {attempt + 1} failed: {e}")
                print(f"         Retrying in 0.5 seconds...")
                time.sleep(0.5)
            else:
                print(f"ERROR: Failed to save episode history after {max_retries} attempts: {e}")
                if hasattr(callback, 'best_buildings'):
                    print(f"       Data was: best_buildings={callback.best_buildings}, total_episodes={callback.total_episodes}")
                
                # Last resort: try direct write without atomic pattern
                try:
                    print("       Attempting direct write as fallback...")
                    with open(history_path, 'w') as f:
                        json.dump(history_data, f, indent=2)
                    print(f"       Fallback direct write succeeded: {history_path}")
                    return True
                except Exception as e2:
                    print(f"       Fallback direct write also failed: {e2}")
                    
                    # Final fallback: save to a backup file with timestamp
                    try:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        backup_path = f"{output_dir}/episode_history_backup_{timestamp}.json"
                        print(f"       Attempting backup file write: {backup_path}")
                        with open(backup_path, 'w') as f:
                            json.dump(history_data, f, indent=2)
                        print(f"       Backup file saved successfully!")
                        return True
                    except Exception as e3:
                        print(f"       All save attempts failed. Data may be lost.")
                        print(f"       Final error: {e3}")
                
                return False
    
    return False


# Global shutdown flag for graceful signal handling
# Using a threading Event for thread-safe signaling across callbacks and signal handlers
import threading
_shutdown_event = threading.Event()
_shutdown_signal = None
_training_started = False  # Guard to prevent signal handling before training starts
_history_save_lock = threading.Lock()  # Lock for thread-safe history saving
_shutdown_force_exit_timer: Optional[threading.Timer] = None


def _render_initial_scene(layouts_dir: str, scene_path: Optional[str], seed: int):
    """
    Render the initial scene (no buildings, just obstacles) at the start of training.
    
    Uses the same visualization style as visualize_layout_with_quality for consistency.
    Includes real sunlight simulation to show obstacle shadows.
    
    Args:
        layouts_dir: Directory to save the render
        scene_path: Path to scene YAML file (None for empty scene)
        seed: Random seed for environment
    """
    from utils.visualize import visualize_layout_with_quality
    from envs.building_layout_env import BuildingLayoutEnv
    from envs.sunlight_wrapper import SunlightSimulator
    
    # Load scene configuration (obstacles and site dimensions)
    obstacles = []
    site_width = 200   # Default
    site_height = 200  # Default
    scene_name = "empty"
    if scene_path:
        try:
            from utils.scene_loader import load_scene
            scene = load_scene(scene_path)
            obstacles = scene.obstacles
            site_width = scene.site_width
            site_height = scene.site_height
            scene_name = scene.name
        except Exception:
            pass
    
    # Run real sunlight simulation with obstacles (no buildings)
    sunlight_grid = None
    try:
        simulator = SunlightSimulator(
            force_cpu=True, obstacles=obstacles,
            site_width=site_width, site_height=site_height
        )
        sunlight_matrix = simulator.get_sunlight_matrix([])  # No buildings
        sunlight_grid = np.clip(sunlight_matrix / 480.0, 0.0, 1.0)
    except Exception as e:
        print(f"  Warning: Could not compute initial sunlight: {e}")
    
    # Use the standard visualization function for consistency
    save_path = os.path.join(layouts_dir, "initial_scene.png")
    visualize_layout_with_quality(
        buildings=[],  # No buildings
        quality_details={'distribution_score': 1.0, 'sunlight_score': 1.0, 'combined_score': 1.0, 'num_buildings': 0},
        sunlight_map=sunlight_grid,
        obstacles=obstacles,
        save_path=save_path,
        title=f'Initial Scene: {scene_name} (0 buildings, {len(obstacles)} obstacles)',
        show=False,
        site_width=site_width,
        site_height=site_height,
    )


def evaluate_pretrained_model(
    model_path: str,
    scene_path: Optional[str],
    n_episodes: int = 20,
    reliability_threshold: float = 0.7,
    seed: int = 42,
    curriculum_band: int = 0,
    max_observation_dim: Optional[int] = 200,
) -> Tuple[int, int]:
    """
    Evaluate a pre-trained model on a target scene to determine the initial curriculum target.
    
    This function is used for transfer learning to skip curriculum levels that the
    model has already mastered, enabling faster adaptation to new scenes.
    
    Args:
        model_path: Path to the pre-trained model (.zip file)
        scene_path: Path to the target scene YAML file
        n_episodes: Number of evaluation episodes to run
        reliability_threshold: Success rate threshold to consider a building count reliable (default: 0.7 = 70%)
        seed: Random seed for reproducibility
        curriculum_band: Closing-band width used only for auxiliary near-target diagnostics
    
    Returns:
        Tuple of:
            - Initial curriculum target (highest reliable target with >= reliability_threshold success rate)
            - Highest building count observed during pre-evaluation
    """
    print("\n" + "=" * 70)
    print("TRANSFER LEARNING - Pre-Evaluation")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Target scene: {scene_path or '(empty scene)'}")
    print(f"Evaluation episodes: {n_episodes}")
    print(f"Reliability threshold: {reliability_threshold * 100:.0f}%")
    print(f"Curriculum band (aux diagnostics only): {curriculum_band}")
    print("-" * 70)
    
    # Load model (without environment - we'll create our own)
    model = MaskablePPO.load(model_path, device="cpu")
    
    def mask_fn(env):
        return env.get_action_mask()
    
    # Track building counts per episode
    building_counts = []
    
    print(f"\nRunning {n_episodes} evaluation episodes...")
    
    for ep in range(n_episodes):
        # Create fresh environment for each episode
        env = BuildingLayoutEnv(
            max_buildings=None,  # No limit during evaluation
            use_mock_simulation=False,  # Use real simulation
            render_mode=None,
            scene_path=scene_path,
            max_observation_dim=max_observation_dim,
        )
        env = ActionMasker(env, mask_fn)
        
        obs, info = env.reset(seed=seed + ep)
        done = False
        
        while not done:
            # Get action mask
            base_env = env
            while hasattr(base_env, 'env'):
                base_env = base_env.env
            action_masks = base_env.get_action_mask()
            
            # Check if any valid actions remain
            if not np.any(action_masks):
                break
            
            # Predict action with masking
            action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        
        # Get final building count
        base_env = env
        while hasattr(base_env, 'env'):
            base_env = base_env.env
        num_buildings = len(base_env.buildings)
        building_counts.append(num_buildings)
        
        print(f"  Episode {ep + 1:3d}/{n_episodes}: {num_buildings} buildings")
        
        env.close()
    
    # Compute statistics
    building_counts = np.array(building_counts)
    mean_buildings = np.mean(building_counts)
    max_buildings = np.max(building_counts)
    min_buildings = np.min(building_counts)
    
    # Find the highest building count where success rate >= reliability_threshold
    # "Success" at count N means achieving >= N buildings
    initial_curriculum = 1  # Minimum
    
    for target in range(1, int(max_buildings) + 1):
        success_count = np.sum(building_counts >= target)
        success_rate = success_count / n_episodes
        
        if success_rate >= reliability_threshold:
            initial_curriculum = target
        else:
            break  # Stop at first failure - curriculum is sequential
    
    # Print results
    print("\n" + "-" * 70)
    print("Pre-evaluation results:")
    print(f"  Mean buildings: {mean_buildings:.1f}")
    print(f"  Min buildings: {min_buildings}")
    print(f"  Max buildings: {max_buildings}")
    print(f"  Building count distribution: {dict(zip(*np.unique(building_counts, return_counts=True)))}")
    print()
    
    # Show success rates for each level
    print("  Success rates by target:")
    for target in range(1, int(max_buildings) + 2):
        success_count = np.sum(building_counts >= target)
        success_rate = success_count / n_episodes
        marker = " ✓" if success_rate >= reliability_threshold else ""
        success_label = f">= {target}"
        near_target_rate = 0.0
        if curriculum_band > 0 and target > 1:
            near_floor = max(target - curriculum_band, 1)
            near_target_count = np.sum((building_counts >= near_floor) & (building_counts < target))
            near_target_rate = near_target_count / n_episodes
            near_target_label = (
                f", near-target [{near_floor}, {target - 1}]: {near_target_rate * 100:5.1f}%"
            )
        else:
            near_target_label = ""
        print(
            f"    Target {target:2d}: {success_rate * 100:5.1f}% "
            f"({success_count}/{n_episodes}, {success_label}){near_target_label}{marker}"
        )
        if success_rate == 0 and near_target_rate == 0.0:
            break
    
    print()
    print(f"Initial curriculum target set to: {initial_curriculum}")
    print("=" * 70 + "\n")
    
    return initial_curriculum, int(max_buildings)


def enforce_rollout_length_floor(n_steps: int, n_steps_min: int) -> tuple[int, bool]:
    """Clamp rollout length to a minimum floor for stable PPO updates."""
    if n_steps_min <= 0:
        return n_steps, False
    if n_steps < n_steps_min:
        return n_steps_min, True
    return n_steps, False


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Production PPO Training')
    parser.add_argument('--patience', type=int, default=100,
                        help='Phase 2 only: Stop after N completed episodes without quality improvement (default: 100)')
    parser.add_argument('--n-envs', type=int, default=18,
                        help='Number of parallel environments')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--ent-coef', type=float, default=0.01,
                        help='Entropy coefficient')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--n-steps', type=int, default=32,
                        help='Steps per environment per rollout (default: 32)')
    parser.add_argument('--n-steps-min', type=int, default=0,
                        help='Minimum rollout length floor for stable PPO updates (default: 0)')
    parser.add_argument('--gae-lambda', type=float, default=0.95,
                        help='GAE lambda (default: 0.95)')
    parser.add_argument('--n-epochs', type=int, default=4,
                        help='Number of PPO epochs per update (default: 4)')
    parser.add_argument('--multiproc', action='store_true',
                        help='Use SubprocVecEnv for true multiprocessing (recommended for many envs)')
    parser.add_argument('--batched-simulation', action='store_true',
                        help='Use BatchedSunlightVecEnv for batched GPU simulation (faster than DummyVecEnv)')
    parser.add_argument('--worker-gpus', type=str, default=None,
                        help='Comma-separated GPU IDs for workers (e.g., "1,2,3,4,5,6,7"). Learner uses GPU 0.')
    parser.add_argument('--shadow-projection', action='store_true', default=True,
                        help='Use fast shadow projection algorithm (default: enabled)')
    parser.add_argument('--no-shadow-projection', dest='shadow_projection', action='store_false',
                        help='Disable shadow projection, use ray-tracing instead')
    # Curriculum learning arguments (Phase 1)
    parser.add_argument('--curriculum-threshold', type=float, default=0.8,
                        help='Success rate to advance curriculum (default: 0.8 = 80%%)')
    parser.add_argument('--early-curriculum-threshold', type=float, default=0.8,
                        help='Legacy compatibility option; standard controller also uses 0.8 by default')
    parser.add_argument('--termination-threshold', type=float, default=0.95,
                        help='Success rate at best to terminate (default: 0.95 = 95%%)')
    parser.add_argument('--reliability-window', type=int, default=100,
                        help='Number of episodes to evaluate success rate (default: 100)')
    parser.add_argument('--early-reliability-window', type=int, default=100,
                        help='Legacy compatibility option; standard controller also uses 100 by default')
    parser.add_argument('--early-curriculum-step', type=int, default=1,
                        help='How many curriculum targets to climb per early graduation (default: 1)')
    parser.add_argument('--fast-start-target-max', type=int, default=0,
                        help='Legacy compatibility option; disabled by default in the restored controller')
    parser.add_argument('--near-frontier-gap', type=int, default=0,
                        help='Gap to discovered best where the controller switches to near-frontier behavior (default: 0)')
    parser.add_argument('--frontier-activation-buildings', type=int, default=0,
                        help='Minimum discovered best before strict frontier mastery logic activates (default: 0)')
    parser.add_argument('--early-target-lead', type=int, default=0,
                        help='Temporary curriculum lead above discovered best before frontier logic activates (default: 0)')
    parser.add_argument('--curriculum-band', type=int, default=0,
                        help='Closing-band width for dense shaping and diagnostics (default: 0)')
    parser.add_argument('--helper-activation-target', type=int, default=1,
                        help='Legacy compatibility option; helper shaping is effectively enabled from the start')
    parser.add_argument('--phase1-efficiency-bonus-scale', type=float, default=1.0,
                        help='Scale factor for the base Phase 1 efficiency step bonus (default: 1.0)')
    parser.add_argument('--phase1-progressive-bonus-scale', type=float, default=1.0,
                        help='Scale factor for the base Phase 1 late-building step bonus (default: 1.0)')
    parser.add_argument('--phase1-terminal-reward-scale', type=float, default=1.0,
                        help='Scale factor for the base Phase 1 terminal count reward before wrapper shaping (default: 1.0)')
    parser.add_argument('--frontier-extra-episodes', type=int, default=0,
                        help='Extra exploration episodes after reliable frontier mastery (default: 0)')
    parser.add_argument('--frontier-entropy-multiplier', type=float, default=1.0,
                        help='Entropy multiplier during frontier extension (default: 1.0)')
    parser.add_argument('--entropy-boost-threshold', type=int, default=500,
                        help='Episodes without improvement before entropy boost at the frontier (default: 500)')
    parser.add_argument('--curriculum-excess-bonus', type=float, default=10.0,
                        help='Terminal bonus per building above curriculum target (default: 10.0)')
    parser.add_argument('--curriculum-meet-bonus', type=float, default=2.0,
                        help='Terminal bonus for exactly meeting curriculum target (default: 2.0)')
    parser.add_argument('--curriculum-penalty-scale', type=float, default=1.0,
                        help='Terminal penalty per building below curriculum target (default: 1.0)')
    parser.add_argument('--early-curriculum-excess-bonus', type=float, default=10.0,
                        help='Early catch-up terminal bonus per building above target (default: 10.0)')
    parser.add_argument('--early-curriculum-meet-bonus', type=float, default=2.0,
                        help='Early catch-up terminal bonus for exactly meeting target (default: 2.0)')
    parser.add_argument('--early-curriculum-penalty-scale', type=float, default=1.0,
                        help='Early catch-up terminal penalty per building below target (default: 1.0)')
    parser.add_argument('--near-target-bonus-scale', type=float, default=0.0,
                        help='Dense per-step bonus scale inside the near-target closing band (default: 0.0)')
    parser.add_argument('--early-near-target-bonus-scale', type=float, default=0.0,
                        help='Dense per-step bonus scale inside the closing band during early catch-up (default: 0.0)')
    parser.add_argument('--guided-exploration-prob', type=float, default=0.15,
                        help='Probability of guided-start episodes when a reference layout exists (default: 0.15)')
    parser.add_argument('--early-guided-exploration-prob', type=float, default=0.35,
                        help='Guided-start probability during early catch-up when a reference exists (default: 0.35)')
    parser.add_argument('--guided-frontier-multiplier', type=float, default=2.0,
                        help='Multiplier for guided-start probability at the frontier (default: 2.0)')
    parser.add_argument('--reference-similarity-bonus', type=float, default=0.5,
                        help='Max similarity bonus for matching reference layout positions (default: 0.5)')
    parser.add_argument('--early-reference-similarity-bonus', type=float, default=0.75,
                        help='Max similarity bonus during early catch-up for matching reference positions (default: 0.75)')
    parser.add_argument('--min-reference-buildings-for-guided', type=int, default=2,
                        help='Minimum reference layout size before guided exploration can activate (default: 2)')
    parser.add_argument('--early-guided-prefix-reserve', type=int, default=1,
                        help='How many buildings the policy must still place itself during early guided starts (default: 1)')
    parser.add_argument('--early-guided-episode-budget', type=int, default=4,
                        help='Successful early guided resets before annealed guidance decays to its floor (default: 4)')
    parser.add_argument('--early-similarity-placement-budget', type=int, default=12,
                        help='Early similarity-assisted placements before annealed guidance decays to its floor (default: 12)')
    parser.add_argument('--early-guidance-decay-floor', type=float, default=0.25,
                        help='Fraction of the early teacher boost retained after the annealing budget is exhausted (default: 0.25)')
    # Curriculum stagnation parameters (handles physical limits)
    parser.add_argument('--stagnation-threshold', type=int, default=1000,
                        help='Episodes with <5%% success before stagnation action (default: 1000)')
    parser.add_argument('--stagnation-grace', type=int, default=200,
                        help='Grace period after curriculum advance before checking stagnation (default: 200)')
    # Phase 2 arguments
    parser.add_argument('--phase2', action='store_true',
                        help='Run Phase 2 (layout optimization) instead of Phase 1')
    parser.add_argument('--max-buildings', type=int, default=None,
                        help='Maximum buildings for Phase 2 (required if --phase2)')
    parser.add_argument('--max-episodes', type=int, default=10000,
                        help='Maximum total episodes for Phase 2 only (default: 10000). Phase 1 runs until reliability or manual stop.')
    parser.add_argument('--load-model', type=str, default=None,
                        help='Path to model to load (for Phase 2 continuation)')
    parser.add_argument('--from-scratch', action='store_true',
                        help='Explicitly allow Phase 2 training from scratch without loading a model')
    parser.add_argument('--scene', type=str, default=None,
                        help='Path to scene YAML file (e.g., "scenes/center_fountain.yaml"). If not specified, uses empty scene.')
    parser.add_argument('--max-observation-dim', type=int, default=200,
                        help='Maximum spatial dimension fed to the policy observation grid; larger scenes are downsampled for the CNN (default: 200)')
    parser.add_argument('--feature-extractor', type=str, default='auto',
                        choices=['auto', 'CustomCNN', 'LightweightCNN', 'DeepCNN'],
                        help='Feature extractor for the policy. "auto" keeps legacy settings for loaded models and uses a lighter extractor for fresh large-scene runs (default: auto)')
    parser.add_argument('--feature-dim', type=int, default=0,
                        help='Feature extractor output dimension. 0 uses the extractor default/auto policy (default: 0)')
    parser.add_argument('--policy-hidden-dim', type=int, default=0,
                        help='Hidden dimension for both policy/value MLP heads. 0 keeps legacy default except for auto large-scene slimming (default: 0)')
    # Transfer learning parameters
    parser.add_argument('--initial-curriculum', type=int, default=None,
                        help='Override initial curriculum target for transfer learning (default: auto-detect via pre-evaluation)')
    parser.add_argument('--pre-eval-episodes', type=int, default=20,
                        help='Number of episodes for pre-evaluation when using transfer learning (default: 20)')
    parser.add_argument('--skip-pre-eval', action='store_true',
                        help='Skip pre-evaluation and start curriculum from 1 even when loading a model')
    args = parser.parse_args()

    args.n_steps, n_steps_adjusted = enforce_rollout_length_floor(
        n_steps=args.n_steps,
        n_steps_min=args.n_steps_min,
    )
    if n_steps_adjusted:
        print(
            f"Warning: --n-steps below stability floor; adjusted to {args.n_steps} "
            f"(minimum {args.n_steps_min}).",
            flush=True,
        )
    
    # Validate Phase 2 arguments
    if args.phase2 and args.max_buildings is None:
        parser.error("--phase2 requires --max-buildings")
    
    # Error if running Phase 2 without loading a model (unless explicitly allowed)
    if args.phase2 and not args.load_model and not args.from_scratch:
        parser.error(
            "Phase 2 requires a Phase 1 model. Use --load-model <path> to specify one.\n"
            "If you really want to train from scratch, add --from-scratch flag."
        )
    
    # Warn if running Phase 2 from scratch
    if args.phase2 and not args.load_model:
        print("\n" + "!"*70)
        print("WARNING: Running Phase 2 without loading a Phase 1 model!")
        print("         The model will train from scratch instead of fine-tuning.")
        print("!"*70 + "\n")
    
    # Determine phase
    is_phase2 = args.phase2
    
    if is_phase2:
        # Phase 2: Layout optimization
        Phase2MonitorEnv.patience = args.patience
        Phase2MonitorEnv.max_buildings_target = args.max_buildings
        Phase2MonitorEnv.max_total_episodes = args.max_episodes
        Phase2MonitorEnv.reset_tracking()
    else:
        # Phase 1: Building count optimization with curriculum learning
        # Note: Phase 1 uses reliability-based termination (termination_threshold),
        # not patience-based. Curriculum advances at curriculum_threshold success rate.
        EpisodeMonitorEnv.curriculum_threshold = args.curriculum_threshold
        EpisodeMonitorEnv.termination_threshold = args.termination_threshold
        EpisodeMonitorEnv.reliability_window = args.reliability_window
        EpisodeMonitorEnv.early_reliability_window = args.early_reliability_window
        EpisodeMonitorEnv.early_curriculum_threshold = args.early_curriculum_threshold
        EpisodeMonitorEnv.early_curriculum_step = args.early_curriculum_step
        EpisodeMonitorEnv.fast_start_target_max = args.fast_start_target_max
        EpisodeMonitorEnv.helper_activation_target = args.helper_activation_target
        EpisodeMonitorEnv.near_frontier_gap = args.near_frontier_gap
        EpisodeMonitorEnv.frontier_activation_buildings = args.frontier_activation_buildings
        EpisodeMonitorEnv.early_target_lead = args.early_target_lead
        EpisodeMonitorEnv.curriculum_band = args.curriculum_band
        EpisodeMonitorEnv.curriculum_excess_bonus = args.curriculum_excess_bonus
        EpisodeMonitorEnv.curriculum_meet_bonus = args.curriculum_meet_bonus
        EpisodeMonitorEnv.curriculum_penalty_scale = args.curriculum_penalty_scale
        EpisodeMonitorEnv.early_curriculum_excess_bonus = args.early_curriculum_excess_bonus
        EpisodeMonitorEnv.early_curriculum_meet_bonus = args.early_curriculum_meet_bonus
        EpisodeMonitorEnv.early_curriculum_penalty_scale = args.early_curriculum_penalty_scale
        EpisodeMonitorEnv.near_target_bonus_scale = args.near_target_bonus_scale
        EpisodeMonitorEnv.early_near_target_bonus_scale = args.early_near_target_bonus_scale
        EpisodeMonitorEnv.guided_exploration_prob = args.guided_exploration_prob
        EpisodeMonitorEnv.early_guided_exploration_prob = args.early_guided_exploration_prob
        EpisodeMonitorEnv.guided_frontier_multiplier = args.guided_frontier_multiplier
        EpisodeMonitorEnv.reference_similarity_bonus = args.reference_similarity_bonus
        EpisodeMonitorEnv.early_reference_similarity_bonus = args.early_reference_similarity_bonus
        EpisodeMonitorEnv.min_reference_buildings_for_guided = (
            args.min_reference_buildings_for_guided
        )
        EpisodeMonitorEnv.early_guided_prefix_reserve = args.early_guided_prefix_reserve
        EpisodeMonitorEnv.early_guided_episode_budget = args.early_guided_episode_budget
        EpisodeMonitorEnv.early_similarity_placement_budget = (
            args.early_similarity_placement_budget
        )
        EpisodeMonitorEnv.early_guidance_decay_floor = args.early_guidance_decay_floor
        EpisodeMonitorEnv.reset_tracking()
    
    # Create output directory with scene name prefix
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    phase_name = "phase2" if is_phase2 else "phase1"
    
    # Extract scene name for output directory
    # e.g., "scenes/scene1_large/scene.yaml" -> "scene1"
    if args.scene:
        scene_folder = Path(args.scene).parent.name  # e.g., "scene1_large"
        # Extract short name (e.g., "scene1" from "scene1_large")
        scene_short = scene_folder.split('_')[0] if '_' in scene_folder else scene_folder
    else:
        scene_short = "empty"
    
    output_dir = f"results/{scene_short}_{phase_name}_{timestamp}"
    model_dir = f"{output_dir}/models"
    tb_dir = f"{output_dir}/tensorboard"
    layouts_dir = f"{output_dir}/layouts"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)
    os.makedirs(layouts_dir, exist_ok=True)
    
    # NOTE: TensorBoard writer is set up AFTER SubprocVecEnv creation
    # to avoid pickle issues with thread locks in SummaryWriter
    
    # Print configuration
    print("="*70)
    if is_phase2:
        print("PHASE 2 TRAINING - Layout Quality Optimization")
        print("="*70)
        print(f"Max buildings: {args.max_buildings}")
        print(f"TERMINATION: Stop after {args.patience} completed episodes with no quality improvement")
    else:
        print("PHASE 1 TRAINING - Building Count Optimization")
        print("="*70)
        print(
            f"TERMINATION: Reliability-based - {args.termination_threshold*100:.0f}% of last "
            f"{args.reliability_window} episodes must reach the current best building count or higher"
        )
        print(
            f"CURRICULUM: Advance one target after {args.curriculum_threshold*100:.0f}% success "
            f"over the last {args.reliability_window} episodes"
        )
    print("-"*70)
    print(f"Parallel envs: {args.n_envs}")
    print(f"Learning rate: {args.lr}")
    print(f"Entropy coef: {args.ent_coef}")
    print(f"Rollout n_steps: {args.n_steps}")
    print(f"GAE lambda: {args.gae_lambda}")
    print(f"Batch size: {args.batch_size}")
    print(f"PPO epochs: {args.n_epochs}")
    print(f"Seed: {args.seed}")
    print(f"Output: {output_dir}")
    if args.load_model:
        print(f"Loading model: {args.load_model}")
        if not is_phase2:
            if args.initial_curriculum is not None:
                print(f"Initial curriculum: {args.initial_curriculum} (manual override)")
            elif args.skip_pre_eval:
                print(f"Initial curriculum: 1 (pre-eval skipped)")
            else:
                print(f"Initial curriculum: (auto-detect via pre-evaluation)")
    if args.scene:
        print(f"Scene: {args.scene}")
    else:
        print(f"Scene: (empty - no obstacles)")
    print("="*70 + "\n")
    
    # Create training environments with REAL sunlight simulation
    import sys as _sys  # Use alias to avoid shadowing
    def log_progress(msg):
        """Log with timestamp and immediate flush for debugging."""
        from datetime import datetime as _dt
        timestamp = _dt.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{timestamp}] {msg}")
        _sys.stdout.flush()
    
    log_progress("Starting environment creation...")
    
    if args.batched_simulation:
        # Batched simulation mode: use BatchedSunlightVecEnv for efficient GPU batching
        
        if args.worker_gpus:
            # Multi-GPU batched simulation: each GPU runs its own BatchedSunlightVecEnv
            worker_gpu_ids = [int(g) for g in args.worker_gpus.split(',')]
            n_gpus = len(worker_gpu_ids)
            envs_per_gpu = args.n_envs // n_gpus
            remainder = args.n_envs % n_gpus
            
            log_progress(f"Multi-GPU Batched Simulation: {n_gpus} GPUs, {args.n_envs} total environments")
            log_progress(f"Distribution: {envs_per_gpu} envs/GPU" + 
                         (f" (+1 for first {remainder} GPUs)" if remainder else ""))
            log_progress("Each GPU batches its environments into ONE kernel call!")
            
            # Calculate environments per GPU
            gpu_env_counts = []
            for gpu_idx in range(n_gpus):
                n_envs_this_gpu = envs_per_gpu + (1 if gpu_idx < remainder else 0)
                gpu_env_counts.append(n_envs_this_gpu)
            
            log_progress(f"Creating MultiGPUBatchedVecEnv...")
            vec_env = MultiGPUBatchedVecEnv(
                gpu_ids=worker_gpu_ids,
                envs_per_gpu=gpu_env_counts,
                scene_path=args.scene,
                phase2=is_phase2,
                max_buildings=args.max_buildings,
                base_seed=args.seed,
                use_shadow_projection=args.shadow_projection,
                max_observation_dim=args.max_observation_dim,
                phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                phase1_terminal_reward_scale=args.phase1_terminal_reward_scale,
            )
            log_progress(f"MultiGPUBatchedVecEnv created: {n_gpus} GPUs × ~{envs_per_gpu} envs = {vec_env.num_envs} total")
            log_progress(f"Shadow projection: {'enabled (fast)' if args.shadow_projection else 'disabled (ray-tracing)'}")
            
        else:
            # Single-GPU batched simulation
            log_progress(f"Creating BatchedSunlightVecEnv with {args.n_envs} environments...")
            log_progress("This batches all sunlight simulations into ONE GPU call for efficiency!")
            
            # Create environments with deferred simulation
            def make_deferred_env():
                """Create environment with deferred simulation for batched execution."""
                if is_phase2:
                    env = Phase2MonitorEnv(
                        use_mock_simulation=False,
                        max_buildings=args.max_buildings,
                        remain_threshold=0.001,
                        force_cpu=False,
                        scene_path=args.scene,
                        deferred_simulation=True,
                        max_observation_dim=args.max_observation_dim,
                        phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                        phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                        phase1_terminal_reward_scale=args.phase1_terminal_reward_scale,
                    )
                else:
                    env = EpisodeMonitorEnv(
                        use_mock_simulation=False,
                        max_buildings=None,
                        remain_threshold=0.001,
                        force_cpu=False,
                        scene_path=args.scene,
                        deferred_simulation=True,
                        max_observation_dim=args.max_observation_dim,
                        phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                        phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                        phase1_terminal_reward_scale=args.phase1_terminal_reward_scale,
                    )
                return env
            
            # Create the batched vec env
            envs = [make_deferred_env() for _ in range(args.n_envs)]
            for i, env in enumerate(envs):
                env.reset(seed=args.seed + i)
            
            vec_env = BatchedSunlightVecEnv(envs, device='cuda', use_shadow_projection=args.shadow_projection)
            log_progress(f"BatchedSunlightVecEnv created with {vec_env.num_envs} environments")
            log_progress(f"Shadow projection: {'enabled (fast)' if args.shadow_projection else 'disabled (ray-tracing)'}")
        
    elif args.worker_gpus:
        # Multi-GPU mode: distribute environments across GPUs
        worker_gpu_ids = [int(g) for g in args.worker_gpus.split(',')]
        n_gpus = len(worker_gpu_ids)
        
        if n_gpus == 1:
            # Single GPU: use DummyVecEnv (faster, no IPC overhead)
            log_progress(f"Single GPU mode (GPU {worker_gpu_ids[0]}), using DummyVecEnv")
            log_progress(f"Creating {args.n_envs} GPU-accelerated environments...")
            env_fns = [
                make_env(args.seed + i, use_mock=False, phase2=is_phase2,
                         max_buildings=args.max_buildings, force_cpu=False, gpu_id=None,
                         scene_path=args.scene,
                         max_observation_dim=args.max_observation_dim,
                         phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                         phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                         phase1_terminal_reward_scale=args.phase1_terminal_reward_scale)
                for i in range(args.n_envs)
            ]
            vec_env = DummyVecEnv(env_fns)
            log_progress(f"DummyVecEnv created with {vec_env.num_envs} GPU-accelerated envs")
        else:
            # Multiple GPUs: use SubprocVecEnv with proper GPU isolation
            # - Each worker process is assigned to ONE GPU via CUDA_VISIBLE_DEVICES
            # - This is set BEFORE PyTorch import, ensuring complete isolation
            # - No CUDA tensors cross process boundaries (observations are numpy)
            envs_per_gpu = args.n_envs // n_gpus
            remainder = args.n_envs % n_gpus
            
            log_progress(f"Multi-GPU mode: {n_gpus} GPUs, {args.n_envs} total environments")
            log_progress(f"Distribution: {envs_per_gpu} envs/GPU" + 
                         (f" (+1 for first {remainder} GPUs)" if remainder else ""))
            
            # Create environment factories with GPU assignments (round-robin)
            env_fns = []
            env_idx = 0
            for gpu_idx, gpu_id in enumerate(worker_gpu_ids):
                n_envs_this_gpu = envs_per_gpu + (1 if gpu_idx < remainder else 0)
                for _ in range(n_envs_this_gpu):
                    env_fns.append(
                        make_env(args.seed + env_idx, use_mock=False, phase2=is_phase2,
                                 max_buildings=args.max_buildings, force_cpu=False, gpu_id=gpu_id,
                                 scene_path=args.scene,
                                 max_observation_dim=args.max_observation_dim,
                                 phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                                 phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                                 phase1_terminal_reward_scale=args.phase1_terminal_reward_scale)
                    )
                    env_idx += 1
            
            log_progress(f"Created {len(env_fns)} environment factories across {n_gpus} GPUs")
            
            # Use SubprocVecEnv with 'spawn' for proper CUDA isolation
            log_progress("Creating SubprocVecEnv with spawn (GPU-isolated workers)...")
            try:
                vec_env = SubprocVecEnv(env_fns, start_method='spawn')
                log_progress(f"SubprocVecEnv created with {vec_env.num_envs} GPU-accelerated envs")
            except Exception as e:
                log_progress(f"SubprocVecEnv failed: {e}")
                log_progress("Falling back to DummyVecEnv on GPU 0 only...")
                # Fallback: single GPU DummyVecEnv
                env_fns = [
                    make_env(args.seed + i, use_mock=False, phase2=is_phase2,
                             max_buildings=args.max_buildings, force_cpu=False, gpu_id=None,
                             scene_path=args.scene,
                             max_observation_dim=args.max_observation_dim,
                             phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                             phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                             phase1_terminal_reward_scale=args.phase1_terminal_reward_scale)
                    for i in range(args.n_envs)
                ]
                vec_env = DummyVecEnv(env_fns)
                log_progress(f"DummyVecEnv fallback created with {vec_env.num_envs} envs")
        
    elif args.multiproc and args.n_envs > 1:
        # Multiproc mode with CPU simulation (slower)
        print(f"Using SubprocVecEnv with {args.n_envs} parallel processes (CPU sunlight simulation)...")
        env_fns = [
            make_env(args.seed + i, use_mock=False, phase2=is_phase2,
                     max_buildings=args.max_buildings, force_cpu=True,
                     scene_path=args.scene,
                     phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                     phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                     phase1_terminal_reward_scale=args.phase1_terminal_reward_scale)
            for i in range(args.n_envs)
        ]
        try:
            # Use 'spawn' for safety with any potential CUDA usage
            vec_env = SubprocVecEnv(env_fns, start_method='spawn')
        except Exception as e:
            print(f"spawn failed: {e}, trying forkserver...")
            try:
                vec_env = SubprocVecEnv(env_fns, start_method='forkserver')
            except Exception as e2:
                print(f"forkserver failed: {e2}, falling back to DummyVecEnv...")
                vec_env = DummyVecEnv(env_fns)
    else:
        # Single process with GPU simulation (default)
        log_progress(f"Creating {args.n_envs} environment factories for single-process mode...")
        env_fns = [
            make_env(args.seed + i, use_mock=False, phase2=is_phase2,
                     max_buildings=args.max_buildings, force_cpu=False,
                     scene_path=args.scene,
                     phase1_efficiency_bonus_scale=args.phase1_efficiency_bonus_scale,
                     phase1_progressive_bonus_scale=args.phase1_progressive_bonus_scale,
                     phase1_terminal_reward_scale=args.phase1_terminal_reward_scale)
            for i in range(args.n_envs)
        ]
        log_progress("Creating DummyVecEnv...")
        vec_env = DummyVecEnv(env_fns)
        log_progress(f"DummyVecEnv created with {vec_env.num_envs} envs")
    
    log_progress("Setting up TensorBoard writer...")
    # Set up TensorBoard writer AFTER SubprocVecEnv is created
    # (SummaryWriter has thread locks that can't be pickled)
    tb_writer = SummaryWriter(log_dir=tb_dir)
    # NOTE: Setting tb_writer on class variables only affects the main process.
    # SubprocVecEnv workers won't see this (class variables don't sync across processes).
    # This is intentional - all TensorBoard logging happens in the callback (main process).
    if is_phase2:
        Phase2MonitorEnv.tb_writer = tb_writer
    else:
        EpisodeMonitorEnv.tb_writer = tb_writer
    log_progress("TensorBoard writer set up")
    
    # Create or load model
    log_progress("Creating/loading model...")
    policy_kwargs, resolved_feature_extractor, resolved_feature_dim, resolved_policy_hidden_dim = (
        resolve_policy_kwargs(args)
    )
    log_progress(
        "Policy config: "
        f"extractor={resolved_feature_extractor}, "
        f"feature_dim={resolved_feature_dim}, "
        f"policy_hidden_dim={resolved_policy_hidden_dim or 'legacy-default'}"
    )
    initial_curriculum = 1  # Default starting point
    initial_best_buildings = 0
    is_transfer_learning = False
    
    if args.load_model and os.path.exists(args.load_model):
        log_progress(f"Loading model from {args.load_model}...")
        model = MaskablePPO.load(args.load_model, env=vec_env)
        # Update learning rate if specified
        model.learning_rate = args.lr
        log_progress("Model loaded successfully")
        
        # Transfer learning: determine initial curriculum target
        if not is_phase2:  # Only for Phase 1 training
            is_transfer_learning = True
            
            if args.initial_curriculum is not None:
                # Manual override provided
                initial_curriculum = args.initial_curriculum
                initial_best_buildings = initial_curriculum
                print(f"\nUsing manual initial curriculum target: {initial_curriculum}")
            elif args.skip_pre_eval:
                # Skip pre-evaluation, start from 1
                initial_curriculum = 1
                initial_best_buildings = 0
                print(f"\nSkipping pre-evaluation, starting curriculum from: {initial_curriculum}")
            else:
                # Auto-detect via pre-evaluation
                log_progress("Running pre-evaluation for transfer learning...")
                initial_curriculum, initial_best_buildings = evaluate_pretrained_model(
                    model_path=args.load_model,
                    scene_path=args.scene,
                    n_episodes=args.pre_eval_episodes,
                    reliability_threshold=args.curriculum_threshold,  # Use same threshold as curriculum
                    seed=args.seed,
                    curriculum_band=args.curriculum_band,
                    max_observation_dim=args.max_observation_dim,
                )
                log_progress(
                    "Pre-evaluation complete. "
                    f"Initial curriculum: {initial_curriculum}, "
                    f"best observed: {initial_best_buildings}"
                )
    else:
        log_progress("Creating new MaskablePPO model...")
        model = MaskablePPO(
            'MultiInputPolicy',
            vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,  # FIX: Use configurable n_epochs (default 4)
            gamma=0.99,
            gae_lambda=args.gae_lambda,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            seed=args.seed,
            tensorboard_log=None,
            policy_kwargs=policy_kwargs,
        )
        log_progress("MaskablePPO model created successfully")
    
    # Set initial curriculum target for Phase 1 transfer learning
    if not is_phase2 and initial_curriculum > 1:
        log_progress(f"Setting initial curriculum target to {initial_curriculum}")
        EpisodeMonitorEnv.curriculum_target = initial_curriculum
        EpisodeMonitorEnv.best_buildings = initial_best_buildings
    
    log_progress("Creating training callback...")
    # Create callback with output_dir for incremental history saving
    if is_phase2:
        callback = Phase2TerminationCallback(
            save_dir=model_dir,
            layouts_dir=layouts_dir,
            save_freq=5000,
            tb_writer=tb_writer,
            verbose=1,
            output_dir=output_dir,  # For incremental history saving
            is_phase2=True,
            history_save_freq=100,  # Save history every 100 episodes for Phase 2
            scene_path=args.scene,  # For obstacle rendering
        )
        # Copy settings from environment class
        callback.patience = Phase2MonitorEnv.patience
        callback.max_buildings_target = Phase2MonitorEnv.max_buildings_target
        callback.max_total_episodes = Phase2MonitorEnv.max_total_episodes
    else:
        callback = TerminationCallback(
            save_dir=model_dir,
            layouts_dir=layouts_dir,
            save_freq=5000,
            tb_writer=tb_writer,
            verbose=1,
            output_dir=output_dir,  # For incremental history saving
            is_phase2=False,
            history_save_freq=200,  # Save history every 200 episodes for Phase 1 (more frequent for reliability)
            scene_path=args.scene,  # For obstacle rendering
        )
        # Set thresholds from args
        callback.reliability_window = args.reliability_window
        callback.curriculum_threshold = args.curriculum_threshold
        callback.termination_threshold = args.termination_threshold
        callback.early_reliability_window = args.early_reliability_window
        callback.early_curriculum_threshold = args.early_curriculum_threshold
        callback.early_curriculum_step = args.early_curriculum_step
        callback.fast_start_target_max = args.fast_start_target_max
        callback.near_frontier_gap = args.near_frontier_gap
        callback.frontier_activation_buildings = args.frontier_activation_buildings
        callback.early_target_lead = args.early_target_lead
        callback.curriculum_band = args.curriculum_band
        callback.near_target_bonus_scale = args.near_target_bonus_scale
        callback.base_ent_coef = args.ent_coef
        callback.current_ent_coef = args.ent_coef
        callback.entropy_boost_threshold = args.entropy_boost_threshold
        callback.frontier_extra_episodes = args.frontier_extra_episodes
        callback.frontier_entropy_multiplier = args.frontier_entropy_multiplier
        # Set stagnation parameters (for curriculum rollback, NOT termination)
        callback.curriculum_stagnation_threshold = args.stagnation_threshold
        callback.curriculum_grace_period = args.stagnation_grace
        
        # Set initial curriculum for transfer learning
        if initial_curriculum > 1:
            callback.curriculum_target = initial_curriculum
            callback.best_buildings = initial_best_buildings

        # Ensure worker processes receive the full curriculum/reward config before learning.
        sync_config = callback._get_worker_curriculum_config()
        try:
            vec_env.env_method(
                'sync_curriculum_state',
                callback.curriculum_target,
                callback.best_buildings,
                sync_config,
            )
            callback._verify_worker_curriculum_sync(vec_env, sync_config)
        except Exception as e:
            raise RuntimeError(
                "Initial curriculum config sync failed; refusing to continue with stale worker state."
            ) from e
    
    # Save config with comprehensive metadata INCLUDING ALL DEFAULTS
    # This ensures reproducibility even when defaults change between versions
    config = {
        # Explicitly save ALL hyperparameters with their actual values (not just non-defaults)
        'patience': args.patience,
        'n_envs': args.n_envs,
        'seed': args.seed,
        'lr': args.lr,
        'ent_coef': args.ent_coef,
        'batch_size': args.batch_size,
        'n_steps': args.n_steps,
        'n_steps_min': args.n_steps_min,
        'gae_lambda': args.gae_lambda,
        'n_epochs': args.n_epochs,
        'multiproc': args.multiproc,
        'worker_gpus': args.worker_gpus,
        # Curriculum learning parameters (Phase 1)
        'curriculum_threshold': args.curriculum_threshold,
        'early_curriculum_threshold': args.early_curriculum_threshold,
        'termination_threshold': args.termination_threshold,
        'reliability_window': args.reliability_window,
        'early_reliability_window': args.early_reliability_window,
        'early_curriculum_step': args.early_curriculum_step,
        'fast_start_target_max': args.fast_start_target_max,
        'near_frontier_gap': args.near_frontier_gap,
        'frontier_activation_buildings': args.frontier_activation_buildings,
        'early_target_lead': args.early_target_lead,
        'curriculum_band': args.curriculum_band,
        'helper_activation_target': args.helper_activation_target,
        'curriculum_mastery_definition': 'strict>=target',
        'frontier_mastery_definition': 'strict>=best',
        'frontier_extra_episodes': args.frontier_extra_episodes,
        'frontier_entropy_multiplier': args.frontier_entropy_multiplier,
        'entropy_boost_threshold': args.entropy_boost_threshold,
        'curriculum_excess_bonus': args.curriculum_excess_bonus,
        'curriculum_meet_bonus': args.curriculum_meet_bonus,
        'curriculum_penalty_scale': args.curriculum_penalty_scale,
        'early_curriculum_excess_bonus': args.early_curriculum_excess_bonus,
        'early_curriculum_meet_bonus': args.early_curriculum_meet_bonus,
        'early_curriculum_penalty_scale': args.early_curriculum_penalty_scale,
        'near_target_bonus_scale': args.near_target_bonus_scale,
        'early_near_target_bonus_scale': args.early_near_target_bonus_scale,
        'guided_exploration_prob': args.guided_exploration_prob,
        'early_guided_exploration_prob': args.early_guided_exploration_prob,
        'guided_frontier_multiplier': args.guided_frontier_multiplier,
        'reference_similarity_bonus': args.reference_similarity_bonus,
        'early_reference_similarity_bonus': args.early_reference_similarity_bonus,
        'min_reference_buildings_for_guided': args.min_reference_buildings_for_guided,
        'early_guided_prefix_reserve': args.early_guided_prefix_reserve,
        'early_guided_episode_budget': args.early_guided_episode_budget,
        'early_similarity_placement_budget': args.early_similarity_placement_budget,
        'early_guidance_decay_floor': args.early_guidance_decay_floor,
        'phase1_efficiency_bonus_scale': args.phase1_efficiency_bonus_scale,
        'phase1_progressive_bonus_scale': args.phase1_progressive_bonus_scale,
        'phase1_terminal_reward_scale': args.phase1_terminal_reward_scale,
        # Stagnation parameters - EXPLICITLY SAVE THESE (was missing before)
        'stagnation_threshold': args.stagnation_threshold,
        'stagnation_grace': args.stagnation_grace,
        # Phase 2 parameters
        'phase2': args.phase2,
        'max_buildings': args.max_buildings,
        'max_episodes': args.max_episodes,
        'load_model': args.load_model,
        'from_scratch': args.from_scratch,
        # Scene configuration
        'scene': args.scene,
        'max_observation_dim': args.max_observation_dim,
        'feature_extractor': resolved_feature_extractor,
        'feature_dim': resolved_feature_dim,
        'policy_hidden_dim': resolved_policy_hidden_dim,
        # Transfer learning parameters
        'initial_curriculum': args.initial_curriculum,
        'pre_eval_episodes': args.pre_eval_episodes,
        'skip_pre_eval': args.skip_pre_eval,
        'is_transfer_learning': is_transfer_learning,
        'initial_curriculum_used': initial_curriculum,
        'initial_best_buildings_used': initial_best_buildings,
        # Derived/computed values
        'output_dir': output_dir,
        'phase': 2 if is_phase2 else 1,
    }
    
    if is_phase2:
        config['termination_condition'] = f"{args.patience} completed episodes without quality improvement"
    else:
        config['termination_condition'] = (
            f"Reliability-based: {args.termination_threshold*100:.0f}% of last "
            f"{args.reliability_window} episodes must reach the current best building count or higher"
        )
    
    # Add metadata for reproducibility and debugging
    config['_metadata'] = {
        'timestamp': datetime.now().isoformat(),
        'python_version': sys.version,
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'cuda_device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    
    with open(f"{output_dir}/config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    # =========================================================================
    # RENDER EMPTY SCENE AT START OF TRAINING
    # This visualizes the scene obstacles without any buildings placed
    # =========================================================================
    print("Rendering initial scene (no buildings)...")
    try:
        _render_initial_scene(layouts_dir, args.scene, args.seed)
        print(f"  Initial scene render saved to: {layouts_dir}/initial_scene.png\n")
    except Exception as e:
        print(f"  Warning: Could not render initial scene: {e}\n")
    
    print("Starting training...\n")
    if is_phase2:
        print(f"Optimizing layout quality for {args.max_buildings} buildings.")
        print(f"Only episodes reaching {args.max_buildings} buildings count for convergence.\n")
    else:
        print(
            f"Monitoring every episode. Will stop when {args.termination_threshold*100:.0f}% of last "
            f"{args.reliability_window} episodes reach the current best building count or higher.\n"
        )
    
    start_time = time.time()
    interrupted = False
    history_saved = False  # Flag to prevent duplicate saves of episode history
    signal_received = None  # Track which signal was received (if any)
    
    # Reset global shutdown flags before training starts
    global _shutdown_event, _shutdown_signal, _training_started, _shutdown_force_exit_timer
    _shutdown_event.clear()  # Reset the thread-safe event
    _shutdown_signal = None
    _training_started = False  # Will be set True just before model.learn()
    if _shutdown_force_exit_timer is not None:
        _shutdown_force_exit_timer.cancel()
        _shutdown_force_exit_timer = None
    
    # Cleanup function that can be called from signal handler or atexit
    def emergency_cleanup():
        nonlocal history_saved
        global _history_save_lock
        
        # Use lock to prevent race conditions
        # CRITICAL: Track whether WE acquired the lock to avoid releasing another thread's lock
        # Python's threading.Lock allows any thread to release any lock (not owner-checked)
        lock_acquired = False
        
        try:
            lock_acquired = _history_save_lock.acquire(blocking=False)
            if not lock_acquired:
                # Another thread is saving, wait a moment and check if already saved
                import time
                time.sleep(0.1)
                if history_saved:
                    return True  # Lock NOT acquired, early return
                # Try again with blocking
                lock_acquired = _history_save_lock.acquire(blocking=True)
            
            if history_saved:
                return True  # Already saved successfully
            
            print("\n💾 Emergency cleanup - saving training state...")
            success = True
            
            # Try to save episode history
            try:
                result = save_episode_history(output_dir, callback, is_phase2, model, interrupted=True)
                if result:
                    history_saved = True
                    print("  ✓ Episode history saved successfully")
                else:
                    success = False
                    print("  ✗ Episode history save returned False")
            except Exception as e:
                success = False
                print(f"  ✗ Failed to save episode history: {e}")
                import traceback
                traceback.print_exc()
            
            # Try to save emergency checkpoint
            try:
                best_model_path = os.path.join(model_dir, "best_model.zip")
                model.save(best_model_path)
                print(f"  ✓ Best model snapshot saved: {best_model_path}")
            except Exception as e:
                success = False
                print(f"  ✗ Failed to save best model snapshot: {e}")
            
            return success
        finally:
            # Only release if WE acquired the lock (not another thread)
            if lock_acquired:
                _history_save_lock.release()
    
    # Register atexit handler as fallback (runs on normal exit, sys.exit, unhandled exceptions)
    import atexit
    atexit.register(emergency_cleanup)
    
    # Set up signal handler for graceful termination (SIGTERM from kill command)
    # SIGNAL SAFETY: Minimize work in signal handler to avoid race conditions
    # Only set flags and let the main training loop handle cleanup
    def _signal_stderr(message: str) -> None:
        """Write a signal-safe message to stderr without buffered I/O."""
        try:
            os.write(2, message.encode("utf-8", errors="replace"))
        except OSError:
            pass

    def signal_handler(signum, frame):
        global _shutdown_event, _shutdown_signal, _training_started, _shutdown_force_exit_timer
        nonlocal interrupted, signal_received

        # Guard: If shutdown already requested, force exit (e.g. timeout sent second
        # signal or SIGKILL is imminent; avoid leaving process orphaned)
        if _shutdown_event.is_set():
            try:
                _signal_stderr("\n[SIGNAL] Second signal received - forcing exit\n")
            except Exception:
                pass
            os._exit(128 + (signum if 0 < signum < 32 else 15))

        # Set flags atomically (thread-safe)
        interrupted = True
        signal_received = signum
        _shutdown_signal = signum
        _shutdown_event.set()

        if not _training_started:
            _signal_stderr("\n[SIGNAL] Received before training loop started\n")
            os._exit(128 + (signum if 0 < signum < 32 else 15))

        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = f"SIGNAL {signum}"
        _signal_stderr(f"\n\n[{sig_name}] Graceful shutdown requested\n")
        _signal_stderr(
            "   Training will stop after the current rollout/update chunk finishes.\n"
        )

        def _force_exit_if_still_running() -> None:
            _signal_stderr(
                f"\n[{sig_name}] Shutdown grace period expired - forcing exit.\n"
            )
            os._exit(128 + (signum if 0 < signum < 32 else 15))

        _shutdown_force_exit_timer = threading.Timer(30.0, _force_exit_if_still_running)
        _shutdown_force_exit_timer.daemon = True
        _shutdown_force_exit_timer.start()

        # Keep the handler minimal: cleanup and persistence happen in the
        # callback/finally path once the current rollout/update chunk finishes.
    
    # Register signal handlers
    original_sigterm = signal.signal(signal.SIGTERM, signal_handler)
    original_sigint = signal.signal(signal.SIGINT, signal_handler)
    
    try:
        # Save initial episode history BEFORE enabling signals
        # This ensures we have a record even if training terminates very early
        # Critical: Do this BEFORE setting _training_started to avoid race condition
        try:
            # Ensure output directory exists (should already, but be safe)
            os.makedirs(output_dir, exist_ok=True)
            
            initial_history_data = {
                'phase': 2 if is_phase2 else 1,
                'status': 'started',
                'saved_at': datetime.now().isoformat(),
                'total_episodes': 0,
                'best_buildings': 0 if not is_phase2 else None,
                'best_quality': 0.0 if is_phase2 else None,
                'curriculum_target': 1 if not is_phase2 else None,
                'config': config,  # Include full config for reproducibility
            }
            history_path = os.path.join(output_dir, "episode_history.json")
            with open(history_path, 'w') as f:
                json.dump(initial_history_data, f, indent=2)
            print(f"Initial episode history saved: {history_path}")
        except Exception as e:
            print(f"Warning: Could not save initial episode history: {e}")
            import traceback
            traceback.print_exc()
        
        # NOW mark training as started - signals will be processed after this
        _training_started = True
        total_timesteps_target = 100_000_000
        learn_chunk_timesteps = max(args.n_envs * args.n_steps, 1)
        log_progress("Training loop starting (signals will now be processed)...")
        log_progress(
            "Calling model.learn() in interruptible chunks of "
            f"{learn_chunk_timesteps} timesteps (target={total_timesteps_target:_})..."
        )

        while (
            model.num_timesteps < total_timesteps_target
            and not _shutdown_event.is_set()
            and not callback.termination_triggered
        ):
            remaining_timesteps = total_timesteps_target - model.num_timesteps
            learn_chunk = min(learn_chunk_timesteps, remaining_timesteps)
            model.learn(
                total_timesteps=learn_chunk,
                callback=callback,
                progress_bar=False,
                reset_num_timesteps=False,
            )
        log_progress("Interruptible model.learn() loop completed")
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user (Ctrl+C)")
        interrupted = True
    except SystemExit:
        # From signal handler - cleanup already done, just mark interrupted
        interrupted = True
        # Don't re-raise - let finally block complete and then exit gracefully
    finally:
        # Restore original signal handlers
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)
        if _shutdown_force_exit_timer is not None:
            _shutdown_force_exit_timer.cancel()
            _shutdown_force_exit_timer = None
        
        # Unregister atexit handler if we're doing normal cleanup
        try:
            atexit.unregister(emergency_cleanup)
        except Exception:
            pass
        
        training_time = time.time() - start_time
        
        # Final summary - use callback's values (source of truth for SubprocVecEnv)
        print("\n" + "="*70)
        status = "INTERRUPTED" if interrupted else "COMPLETE"
        if is_phase2:
            print(f"PHASE 2 TRAINING {status}")
            print("="*70)
            print(f"Best quality achieved: {callback.best_quality:.4f}")
            print(f"  Sunlight score: {callback.best_quality_details.get('sunlight_score', 0):.4f}")
            print(f"  Distribution score: {callback.best_quality_details.get('distribution_score', 0):.4f}")
            print(f"Completed episodes: {callback.completed_episodes}")
            print(f"Total episodes: {callback.total_episodes}")
        else:
            print(f"PHASE 1 TRAINING {status}")
            print("="*70)
            print(f"Best buildings achieved: {callback.best_buildings}")
            print(f"Total episodes: {callback.total_episodes}")
        
        print(f"Total timesteps: {model.num_timesteps:,}")
        print(f"Training time: {training_time/60:.1f} minutes")
        print(f"Models saved to: {model_dir}/")
        print("="*70)
        
        # Save episode history (retry if not already saved successfully by emergency cleanup)
        # Use thread-safe lock to prevent race with signal handler
        global _history_save_lock
        with _history_save_lock:
            if not history_saved:
                print("\nSaving episode history...")
                try:
                    result = save_episode_history(output_dir, callback, is_phase2, model, interrupted=interrupted)
                    if result:
                        history_saved = True
                    else:
                        print("WARNING: Episode history save returned False")
                except Exception as e:
                    print(f"WARNING: Failed to save episode history in finally block: {e}")
        
        # Close TensorBoard writer (moved inside finally for proper cleanup on signals)
        if tb_writer:
            tb_writer.close()
        
        # Close vectorized environment (moved inside finally for proper cleanup on signals)
        try:
            vec_env.close()
        except Exception as e:
            print(f"Warning: Failed to close vec_env: {e}")
    
    # If interrupted by signal, don't try to generate final layouts
    if interrupted:
        print("\nSkipping final layout generation due to interruption.")
        # Force process exit; avoids orphan when run under timeout or wrapper
        sys.exit(0)

    # Generate final layout diagrams
    from utils.visualize import generate_final_layouts
    
    best_model_path = os.path.join(model_dir, "best_model.zip")
    if os.path.exists(best_model_path):
        print("\nGenerating 10 final layout diagrams...")
        if is_phase2:
            max_b = args.max_buildings
        else:
            # Phase 1: use best_buildings from callback (source of truth)
            max_b = callback.best_buildings
        
        generate_final_layouts(
            model_path=best_model_path,
            output_dir=layouts_dir,
            n_layouts=10,
            max_buildings=max_b,
            use_mock=False,  # Use real simulation for final layouts
            seed=args.seed,
            scene_path=args.scene,
        )
        print(f"Layout diagrams saved to: {layouts_dir}")
    else:
        print(f"\nWarning: Best model not found at {best_model_path}")
    
    # Return appropriate result - use callback values (source of truth)
    if is_phase2:
        return callback.best_quality, callback.best_layout, output_dir
    else:
        return callback.best_buildings, output_dir


if __name__ == '__main__':
    result = main()
    if isinstance(result, tuple) and len(result) == 3:
        # Phase 2 result
        quality, layout, output_dir = result
        print(f"\nPhase 2 Final: Quality={quality:.4f}, Layout={layout}")
    elif isinstance(result, tuple) and len(result) == 2:
        # Phase 1 result
        best_buildings, output_dir = result
        print(f"\nPhase 1 Final: {best_buildings} buildings")
    else:
        print(f"\nFinal result: {result}")
