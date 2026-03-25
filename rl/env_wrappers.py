#!/usr/bin/env python3
"""
Environment Wrappers for Building Layout Optimization

This module contains the environment wrappers used for training.
Separated from train.py to make them picklable for SubprocVecEnv with spawn.

Classes defined in __main__ cannot be pickled properly when using multiprocessing
with 'spawn' start method, so we need them in a separate importable module.
"""
import math
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Import the base environment and constants
from envs.building_layout_env import (
    BuildingLayoutEnv, 
    BUILDING_WIDTH, 
    BUILDING_DEPTH, 
    BUILDING_HEIGHT,
    DEFAULT_SITE_WIDTH,
    DEFAULT_SITE_HEIGHT,
    MIN_SPACING_EW,
    MIN_SPACING_NS,
    MIN_SPACING_CORNER,
)


class EpisodeMonitorEnv(BuildingLayoutEnv):
    """
    Wrapper that adds curriculum-based rewards for building layout optimization.
    
    ARCHITECTURE NOTE:
    - Episode TRACKING is centralized in TerminationCallback (in train.py)
    - This wrapper only handles REWARD SHAPING based on curriculum state
    - With SubprocVecEnv, class-level variables don't sync across processes
    - Instance variables (_synced_*) are synced from callback via env_method()
    
    Scene Support:
    - Accepts scene_path parameter to load scene obstacles
    - Scene obstacles block building placement and cast shadows
    
    Curriculum Learning:
    - Start with curriculum_target = 1
    - Use fast early-catchup reward shaping while lessons are still easy
    - Taper to stricter near-frontier/frontier shaping once the target nears the best
    
    Exploration Bonus:
    - Reward for placing buildings in underutilized quadrants
    - Hindsight bonus when valid spots remain at termination
    
    Experience-Guided Exploration:
    - Stores reference layouts from successful record-breaking episodes
    - Occasionally starts from partial reference layouts to help learn
      the specific placement sequences that lead to high building counts
    - Adds similarity bonus for placements that match reference layouts
    
    Termination: Controlled by TerminationCallback using strict frontier mastery rules.
    """
    # =========================================================================
    # CLASS-LEVEL CONFIGURATION (defaults, set once at training start)
    # These are NOT used for tracking - tracking is done in the callback
    # =========================================================================
    
    # Default curriculum parameters (can be overridden before training)
    curriculum_target = 1        # Initial target (set to 1 at start)
    reliability_window = 100     # Episodes to evaluate success rate
    early_reliability_window = 100
    curriculum_threshold = 0.8   # 80% must hit target to advance curriculum
    early_curriculum_threshold = 0.8
    termination_threshold = 0.95 # 95% must hit best to terminate
    early_curriculum_step = 1
    near_frontier_gap = 0
    frontier_activation_buildings = 0
    early_target_lead = 0
    curriculum_band = 0
    helper_activation_target = 1
    fast_start_target_max = 0
    
    # Reward shaping parameters (constants)
    exploration_bonus_scale = 0.5  # Bonus for exploring underused quadrants
    hindsight_bonus_scale = 0.3    # Bonus multiplier for remaining valid spots
    curriculum_excess_bonus = 10.0  # Bonus per building above curriculum target
    curriculum_meet_bonus = 2.0    # Bonus for exactly meeting curriculum target
    curriculum_penalty_scale = 1.0  # Penalty per building below curriculum target
    early_curriculum_excess_bonus = 10.0
    early_curriculum_meet_bonus = 2.0
    early_curriculum_penalty_scale = 1.0
    near_target_bonus_scale = 0.0
    early_near_target_bonus_scale = 0.0
    guided_exploration_prob = 0.15  # 15% chance to start from partial reference layout
    early_guided_exploration_prob = 0.35
    guided_frontier_multiplier = 2.0  # Double guided starts when matching best
    reference_similarity_bonus = 0.5  # Bonus for placing near reference positions
    early_reference_similarity_bonus = 0.75
    min_reference_buildings_for_guided = 2
    early_guided_prefix_reserve = 1
    early_guided_episode_budget = 4
    early_similarity_placement_budget = 12
    early_guidance_decay_floor = 0.25
    
    # TensorBoard writer (set externally, main process only)
    tb_writer = None
    
    # Class-level tracking (used by callback for class variable updates)
    # NOTE: These are updated by callback but not used by workers directly
    # Workers use _synced_* instance variables instead
    best_buildings = 0
    
    # Track quadrant usage across episodes to guide exploration
    # NOTE: Each worker has its own local copy - doesn't sync across SubprocVecEnv
    quadrant_usage_ema = [0.25, 0.25, 0.25, 0.25]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._episode_buildings = 0
        # Instance-level copies of curriculum state (synced from callback for SubprocVecEnv)
        self._synced_curriculum_target = 1
        self._synced_best_buildings = 0
        # Instance-level quadrant EMA (for local worker exploration)
        self._local_quadrant_ema = [0.25, 0.25, 0.25, 0.25]
        
        # Experience-guided exploration state (instance-level for SubprocVecEnv)
        self._reference_layout = []  # Best known layout (synced from callback)
        self._reference_building_count = 0  # Building count of reference layout
        self._using_guided_start = False  # Whether current episode started from partial layout
        self._guided_start_positions = set()  # Positions from guided start (for reward shaping)
        self._guided_episodes_since_reference = 0
        self._guided_placements_since_reference = 0
        self._reference_generation = 0
        self.set_frontier_context(
            self._synced_curriculum_target,
            self._synced_best_buildings,
        )
    
    def __getstate__(self):
        """Make the environment picklable for SubprocVecEnv."""
        state = self.__dict__.copy()
        # Remove unpicklable attributes if they exist at instance level
        state.pop('_np_random', None)
        return state
    
    def __setstate__(self, state):
        """Restore the environment from pickle."""
        self.__dict__.update(state)
    
    def _normalize_buildings(
        self,
        buildings: List[Any],
    ) -> List[Tuple[int, int]]:
        """Normalize building tuples to plain `(x, y)` positions."""
        normalized: List[Tuple[int, int]] = []
        for building in buildings:
            if building is None:
                continue
            x, y = building[0], building[1]
            normalized.append((int(x), int(y)))
        return normalized
    
    def step(self, action):
        # If in deferred simulation mode, delegate to step_deferred
        if getattr(self, 'deferred_simulation', False):
            return self.step_deferred(action)
        
        obs, reward, terminated, truncated, info = super().step(action)
        self._episode_buildings = len(self.buildings)
        
        # Add exploration bonus for placing in underused quadrants
        if info.get('placement_valid', False) and len(self.buildings) > 0:
            bx, by = self.buildings[-1][:2]
            quadrant = self._get_quadrant(bx, by)

            # Bonus inversely proportional to quadrant usage (use local EMA)
            usage = self._local_quadrant_ema[quadrant]
            exploration_bonus = EpisodeMonitorEnv.exploration_bonus_scale * (0.25 - usage) * 4
            exploration_bonus = max(0, exploration_bonus)  # Only positive bonus
            reward += exploration_bonus
            info['exploration_bonus'] = exploration_bonus

            if self._should_apply_similarity_bonus(len(self.buildings)):
                similarity_bonus = self._compute_reference_similarity_bonus(bx, by)
                reward += similarity_bonus
                info['similarity_bonus'] = similarity_bonus
                self._record_similarity_guidance_use(similarity_bonus)
        
        # Add curriculum-based terminal reward adjustment
        if terminated:
            num_buildings = self._episode_buildings
            # Use instance variable that gets synced from callback
            # (class variable doesn't sync across SubprocVecEnv workers)
            target = self._synced_curriculum_target
            best = self._synced_best_buildings
            
            curriculum_bonus = self._compute_curriculum_terminal_adjustment(
                num_buildings=num_buildings,
                target=target,
            )
            reward += curriculum_bonus
            info['curriculum_bonus'] = curriculum_bonus
            
            # Hindsight bonus: reward for valid spots remaining (could have done better)
            # This teaches the agent that ending with valid spots is suboptimal
            valid_remaining = info.get('valid_actions_remaining', 0)
            if valid_remaining > 0 and num_buildings >= target - 1:
                # Only apply near the target to avoid noise early on
                # Scale by how close we are to best - more bonus when near breakthrough
                proximity_to_best = num_buildings / max(best, 1)
                hindsight = EpisodeMonitorEnv.hindsight_bonus_scale * min(valid_remaining / 100, 1.0) * proximity_to_best
                reward += hindsight
                info['hindsight_bonus'] = hindsight
            
            info['curriculum_target'] = target
            
            # Add episode result to info for main process callback
            info['episode_buildings'] = num_buildings
            info['episode_complete'] = True
            # Include actual building positions for rendering
            info['building_positions'] = list(self.buildings)
            
            # Update local quadrant usage EMA
            self._update_quadrant_usage()
        
        return obs, reward, terminated, truncated, info
    
    def _get_quadrant(self, x: int, y: int) -> int:
        """Get quadrant index (0=SW, 1=SE, 2=NW, 3=NE)."""
        qx = 1 if x >= self.site_width // 2 else 0
        qy = 1 if y >= self.site_height // 2 else 0
        return qx + 2 * qy
    
    def _apply_synced_curriculum_config(
        self,
        curriculum_config: Optional[Dict[str, Any]],
    ) -> None:
        """Apply curriculum/reward config pushed from the main process."""
        if not curriculum_config:
            return

        config_keys = (
            "reliability_window",
            "early_reliability_window",
            "curriculum_threshold",
            "early_curriculum_threshold",
            "termination_threshold",
            "early_curriculum_step",
            "fast_start_target_max",
            "near_frontier_gap",
            "frontier_activation_buildings",
            "early_target_lead",
            "curriculum_band",
            "helper_activation_target",
            "curriculum_excess_bonus",
            "curriculum_meet_bonus",
            "curriculum_penalty_scale",
            "early_curriculum_excess_bonus",
            "early_curriculum_meet_bonus",
            "early_curriculum_penalty_scale",
            "near_target_bonus_scale",
            "early_near_target_bonus_scale",
            "guided_exploration_prob",
            "early_guided_exploration_prob",
            "guided_frontier_multiplier",
            "reference_similarity_bonus",
            "early_reference_similarity_bonus",
            "min_reference_buildings_for_guided",
            "early_guided_prefix_reserve",
            "early_guided_episode_budget",
            "early_similarity_placement_budget",
            "early_guidance_decay_floor",
        )
        for key in config_keys:
            if key in curriculum_config:
                setattr(EpisodeMonitorEnv, key, curriculum_config[key])

    def sync_curriculum_state(
        self,
        curriculum_target: int,
        best_buildings: int,
        curriculum_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Sync curriculum state from the main process callback.
        
        This is called via env_method() to update worker processes in SubprocVecEnv,
        since class-level variables don't sync across process boundaries.
        """
        self._apply_synced_curriculum_config(curriculum_config)
        self._synced_curriculum_target = curriculum_target
        self._synced_best_buildings = best_buildings
        self.set_frontier_context(curriculum_target, best_buildings)

    def _get_reference_guidance_cutoff(self) -> int:
        """Return the episode depth where reference guidance should taper off."""
        target = max(self._synced_curriculum_target, 0)
        regime = self._get_training_regime()
        if regime == "early_catchup":
            return target + 1
        if regime == "near_frontier":
            return target
        return max(target - 1, 0)

    def _is_frontier_mastery_active(self) -> bool:
        """Return True once the controller should use frontier-aware strict behavior."""
        return (
            self._synced_best_buildings >= EpisodeMonitorEnv.frontier_activation_buildings
        )

    def _has_reference_guidance(self) -> bool:
        """Return True when a sufficiently large reference layout is available."""
        return len(self._reference_layout) >= EpisodeMonitorEnv.min_reference_buildings_for_guided

    def _is_near_frontier_guidance_active(self) -> bool:
        """Return True once the curriculum target reaches the current best frontier."""
        return self._synced_curriculum_target >= self._synced_best_buildings - 1

    def _is_early_guidance_active(self) -> bool:
        """Return True when early catch-up should benefit from best-layout guidance."""
        return (
            self._synced_best_buildings > 0
            and self._synced_curriculum_target < self._synced_best_buildings - 1
            and self._has_reference_guidance()
        )

    def _helper_shaping_active(self) -> bool:
        """Legacy algorithm keeps helper shaping available throughout training."""
        return True

    def _get_training_regime(self) -> str:
        """Legacy algorithm uses one standard curriculum regime."""
        return "standard"

    def _get_curriculum_band_floor(self, target: int) -> int:
        """Return the minimum building count that is considered near-target."""
        if target <= 0:
            return 0
        return max(target - EpisodeMonitorEnv.curriculum_band, 1)

    def _is_near_frontier_target(self) -> bool:
        """Return True once the synced target reaches the configured frontier band."""
        return self._get_training_regime() != "early_catchup"

    def _get_active_curriculum_reward_scales(self) -> Tuple[float, float, float]:
        """Return the standard terminal curriculum shaping scales."""
        return (
            EpisodeMonitorEnv.curriculum_excess_bonus,
            EpisodeMonitorEnv.curriculum_meet_bonus,
            EpisodeMonitorEnv.curriculum_penalty_scale,
        )

    def _get_active_near_target_bonus_scale(self) -> float:
        """Return the dense near-target bonus scale for the standard regime."""
        return EpisodeMonitorEnv.near_target_bonus_scale

    def _get_active_guided_exploration_prob(self) -> float:
        """Return the guided-start base probability for the active guidance mode."""
        if self._is_early_guidance_active():
            return self._get_annealed_guidance_value(
                standard_value=EpisodeMonitorEnv.guided_exploration_prob,
                boosted_value=EpisodeMonitorEnv.early_guided_exploration_prob,
                uses=self._guided_episodes_since_reference,
                budget=EpisodeMonitorEnv.early_guided_episode_budget,
            )
        return EpisodeMonitorEnv.guided_exploration_prob

    def _get_active_reference_similarity_bonus(self) -> float:
        """Return the similarity-bonus scale for the active guidance mode."""
        if self._is_early_guidance_active():
            return self._get_annealed_guidance_value(
                standard_value=EpisodeMonitorEnv.reference_similarity_bonus,
                boosted_value=EpisodeMonitorEnv.early_reference_similarity_bonus,
                uses=self._guided_placements_since_reference,
                budget=EpisodeMonitorEnv.early_similarity_placement_budget,
            )
        return EpisodeMonitorEnv.reference_similarity_bonus

    def _get_annealed_guidance_scale(self, uses: int, budget: int) -> float:
        """Return the remaining fraction of the early-guidance boost."""
        floor = min(max(float(EpisodeMonitorEnv.early_guidance_decay_floor), 0.0), 1.0)
        if budget <= 0:
            return floor

        clipped_uses = max(uses, 0)
        progress = min(clipped_uses / budget, 1.0)
        return 1.0 - ((1.0 - floor) * progress)

    def _get_annealed_guidance_value(
        self,
        standard_value: float,
        boosted_value: float,
        uses: int,
        budget: int,
    ) -> float:
        """Blend a boosted early-guidance value back toward the standard baseline."""
        anneal_scale = self._get_annealed_guidance_scale(uses=uses, budget=budget)
        return standard_value + ((boosted_value - standard_value) * anneal_scale)

    def _should_apply_similarity_bonus(self, num_buildings: int) -> bool:
        """Use reference guidance near the frontier and narrowly during early catch-up."""
        if self._is_near_frontier_guidance_active():
            return True
        if self._is_early_guidance_active():
            return num_buildings <= max(self._synced_curriculum_target, 1)
        return False

    def _should_offer_guided_start(self) -> bool:
        """Allow guided starts near the frontier and during capped early catch-up."""
        prefix_limit = self._get_guided_start_prefix_limit()
        return (
            (
                self._is_near_frontier_guidance_active()
                or self._is_early_guidance_active()
            )
            and self._synced_best_buildings > 0
            and self._has_reference_guidance()
            and 0 < prefix_limit < max(self._synced_curriculum_target, 1)
        )
    
    def get_synced_curriculum_state(self) -> tuple:
        """
        Get the current synced curriculum state for verification.
        
        Called by the callback to verify that sync succeeded.
        
        Returns:
            Tuple of (curriculum_target, best_buildings)
        """
        return (self._synced_curriculum_target, self._synced_best_buildings)

    def get_synced_curriculum_config(self) -> Dict[str, Any]:
        """Return reward-shaping config for worker-sync verification."""
        return {
            "reliability_window": EpisodeMonitorEnv.reliability_window,
            "early_reliability_window": EpisodeMonitorEnv.early_reliability_window,
            "curriculum_threshold": EpisodeMonitorEnv.curriculum_threshold,
            "early_curriculum_threshold": EpisodeMonitorEnv.early_curriculum_threshold,
            "termination_threshold": EpisodeMonitorEnv.termination_threshold,
            "early_curriculum_step": EpisodeMonitorEnv.early_curriculum_step,
            "fast_start_target_max": EpisodeMonitorEnv.fast_start_target_max,
            "near_frontier_gap": EpisodeMonitorEnv.near_frontier_gap,
            "frontier_activation_buildings": EpisodeMonitorEnv.frontier_activation_buildings,
            "early_target_lead": EpisodeMonitorEnv.early_target_lead,
            "curriculum_band": EpisodeMonitorEnv.curriculum_band,
            "helper_activation_target": EpisodeMonitorEnv.helper_activation_target,
            "curriculum_excess_bonus": EpisodeMonitorEnv.curriculum_excess_bonus,
            "curriculum_meet_bonus": EpisodeMonitorEnv.curriculum_meet_bonus,
            "curriculum_penalty_scale": EpisodeMonitorEnv.curriculum_penalty_scale,
            "early_curriculum_excess_bonus": EpisodeMonitorEnv.early_curriculum_excess_bonus,
            "early_curriculum_meet_bonus": EpisodeMonitorEnv.early_curriculum_meet_bonus,
            "early_curriculum_penalty_scale": EpisodeMonitorEnv.early_curriculum_penalty_scale,
            "near_target_bonus_scale": EpisodeMonitorEnv.near_target_bonus_scale,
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
    
    def get_reference_layout(self) -> tuple:
        """
        Get the current reference layout for debugging.
        
        Returns:
            Tuple of (layout_positions, building_count)
        """
        return (list(self._reference_layout), self._reference_building_count)
    
    def set_reference_layout(self, layout: List, building_count: int):
        """
        Set a reference layout for experience-guided exploration.
        
        Called by the callback when a new record is achieved. Workers use this
        to occasionally start from partial layouts of successful configurations.
        
        Args:
            layout: List of (x, y) building positions from a successful episode
                   Can be list of tuples or list of lists (for pickling compatibility)
            building_count: Number of buildings in the reference layout
        """
        # Validate input to prevent crashes later
        # Check for None first, then check if it's iterable with length
        if layout is None:
            self._reference_layout = []
            self._reference_building_count = 0
            self._guided_episodes_since_reference = 0
            self._guided_placements_since_reference = 0
            return
        
        # Validate that layout is iterable and has length
        try:
            layout_len = len(layout)
        except TypeError:
            # layout doesn't support len() - not a valid layout
            self._reference_layout = []
            self._reference_building_count = 0
            self._guided_episodes_since_reference = 0
            self._guided_placements_since_reference = 0
            return
        
        if layout_len == 0:
            self._reference_layout = []
            self._reference_building_count = 0
            self._guided_episodes_since_reference = 0
            self._guided_placements_since_reference = 0
            return
        
        # Validate that each position has at least 2 elements
        try:
            # Convert to list of tuples for consistent internal format
            validated_layout = []
            for pos in layout:
                if pos is None:
                    continue  # Skip None entries
                # Check if pos is iterable with at least 2 elements
                try:
                    pos_len = len(pos)
                except TypeError:
                    continue  # pos doesn't support len() - skip
                if pos_len < 2:
                    continue  # Skip entries with fewer than 2 elements
                x, y = int(pos[0]), int(pos[1])
                # Basic bounds check
                if 0 <= x < self.site_width and 0 <= y < self.site_height:
                    validated_layout.append((x, y))
            
            self._reference_layout = validated_layout
            self._reference_building_count = building_count if validated_layout else 0
            if validated_layout:
                self._reference_generation += 1
            self._guided_episodes_since_reference = 0
            self._guided_placements_since_reference = 0
        except (TypeError, ValueError, IndexError) as e:
            # On any error, clear the reference layout
            print(f"Warning: Invalid reference layout, clearing: {e}", file=sys.stderr, flush=True)
            self._reference_layout = []
            self._reference_building_count = 0
            self._guided_episodes_since_reference = 0
            self._guided_placements_since_reference = 0

    def _record_guided_episode_use(self) -> None:
        """Track successful early guided resets for annealing."""
        if self._is_early_guidance_active():
            self._guided_episodes_since_reference += 1

    def _record_similarity_guidance_use(self, similarity_bonus: float) -> None:
        """Track early similarity shaping uses for annealing."""
        if similarity_bonus > 0.0 and self._is_early_guidance_active():
            self._guided_placements_since_reference += 1
    
    def _compute_reference_similarity_bonus(self, x: int, y: int) -> float:
        """
        Compute bonus for placing a building near a reference layout position.
        
        Encourages the agent to learn placement patterns from successful layouts.
        """
        if not self._reference_layout:
            return 0.0
        
        # Check if this position is close to any reference position not yet placed
        min_distance = float('inf')
        for ref_x, ref_y in self._reference_layout:
            # Skip positions that might already be placed (approximately)
            already_placed = False
            for building in self.buildings[:-1]:  # Exclude current placement
                bx, by = int(building[0]), int(building[1])
                if abs(bx - ref_x) < 5 and abs(by - ref_y) < 5:
                    already_placed = True
                    break
            
            if not already_placed:
                dist = np.sqrt((x - ref_x)**2 + (y - ref_y)**2)
                min_distance = min(min_distance, dist)
        
        if min_distance == float('inf'):
            return 0.0
        
        # Bonus inversely proportional to distance (max 0.5 when exact match)
        # Bonus = 0.5 * exp(-distance / 20) - close placements get higher bonus
        bonus = self._get_active_reference_similarity_bonus() * np.exp(-min_distance / 20.0)
        return bonus

    def _compute_curriculum_terminal_adjustment(
        self,
        num_buildings: int,
        target: int,
    ) -> float:
        """Return the curriculum terminal reward adjustment for an episode result."""
        excess_bonus, meet_bonus, penalty_scale = self._get_active_curriculum_reward_scales()
        if num_buildings > target:
            excess = num_buildings - target
            return excess_bonus * excess
        if num_buildings == target:
            return meet_bonus
        shortfall = target - num_buildings
        return -penalty_scale * shortfall

    def _compute_near_target_bonus(
        self,
        num_buildings: int,
        target: int,
    ) -> float:
        """Dense near-target shaping is disabled in the rolled-back controller."""
        del num_buildings, target
        return 0.0

    def _guided_start_probability(self) -> float:
        """Return the guided-start probability for the current frontier state."""
        guided_prob = self._get_active_guided_exploration_prob()
        if self._synced_curriculum_target >= self._synced_best_buildings:
            guided_prob *= EpisodeMonitorEnv.guided_frontier_multiplier
        return min(max(guided_prob, 0.0), 1.0)

    def _get_guided_start_prefix_limit(self) -> int:
        """Return the maximum reference prefix length allowed for the current lesson."""
        if not self._reference_layout:
            return 0

        reserve = max(EpisodeMonitorEnv.early_guided_prefix_reserve, 0)
        target_limit = max(self._synced_curriculum_target - reserve, 1)
        return min(len(self._reference_layout), target_limit)

    def _select_guided_start_positions(self) -> List[Tuple[int, int]]:
        """Sample the prefix of a partial reference layout."""
        n_ref = len(self._reference_layout)
        prefix_limit = self._get_guided_start_prefix_limit()
        if n_ref <= 0 or prefix_limit <= 0:
            return []

        low = min(max(1, n_ref // 3), prefix_limit)
        high = min(max(low, int(n_ref * 0.7)), prefix_limit)
        if high <= low:
            n_start = low
        else:
            n_start = int(self.np_random.integers(low, high + 1))
        return list(self._reference_layout[:n_start])
    
    def _update_quadrant_usage(self):
        """Update local EMA of quadrant usage based on this episode."""
        if len(self.buildings) == 0:
            return
        
        # Count buildings per quadrant
        counts = [0, 0, 0, 0]
        for building in self.buildings:
            bx, by = int(building[0]), int(building[1])
            q = self._get_quadrant(bx, by)
            counts[q] += 1
        
        # Normalize to distribution
        total = sum(counts)
        if total > 0:
            dist = [c / total for c in counts]
            # Update local EMA (alpha=0.1 for slow adaptation)
            alpha = 0.1
            for i in range(4):
                self._local_quadrant_ema[i] = (
                    (1 - alpha) * self._local_quadrant_ema[i] + alpha * dist[i]
                )
    
    def reset(self, **kwargs):
        # Episode tracking is handled by TerminationCallback via info dict
        # Don't call _record_episode_result here to avoid duplicate counting
        # (With SubprocVecEnv, this would update local class copy anyway)
        self._episode_buildings = 0
        self._using_guided_start = False
        self._guided_start_positions = set()
        self.set_frontier_context(
            self._synced_curriculum_target,
            self._synced_best_buildings,
        )
        
        # First, do the standard reset
        obs, info = super().reset(**kwargs)
        
        # Experience-guided exploration: occasionally start from partial reference layout
        # This helps the model learn specific placement sequences that lead to high counts
        if self._reference_layout and self._should_offer_guided_start():
            if self.np_random.random() < self._guided_start_probability():
                guided_result = self._try_guided_start(obs, info)
                if guided_result is not None:
                    obs, info = guided_result
                    self._record_guided_episode_use()
        
        return obs, info
    
    def _check_placement_validity_against(
        self,
        x: int,
        y: int,
        existing_buildings: List[Any],
    ) -> tuple:
        """
        Check if a building placement is valid against a hypothetical list of buildings.
        
        This method does NOT modify self.buildings - it's purely a validation check
        used during guided exploration to validate positions without side effects.
        
        Args:
            x: Proposed building center X coordinate
            y: Proposed building center Y coordinate
            existing_buildings: List of `(x, y)` tuples
        
        Returns:
            (is_valid, failure_reason) tuple
        """
        normalized_buildings = self._normalize_buildings(existing_buildings)
        
        original_buildings = self.buildings
        self.buildings = [(x, y, 0.0) for x, y in normalized_buildings]
        try:
            return self._check_placement_validity(x, y, 0.0)
        finally:
            self.buildings = original_buildings
    
    def _try_guided_start(self, obs, info):
        """
        Attempt to start from a partial reference layout with transaction-like semantics.
        
        TRANSACTION PATTERN:
        1. Save original state before modifications (including RNG state)
        2. Attempt guided start modifications (using side-effect-free validation)
        3. On any failure, restore original state completely
        4. On success, return modified obs/info
        
        Returns:
            (obs, info) tuple on success, None on failure (state restored)
        """
        # =====================================================================
        # STEP 1: SAVE ORIGINAL STATE (for rollback on failure)
        # Including RNG state for reproducibility
        # =====================================================================
        
        # Save RNG state for complete reproducibility on rollback
        rng_state = None
        if hasattr(self, 'np_random') and self.np_random is not None:
            rng_state = self.np_random.bit_generator.state
        
        original_state = {
            'buildings': list(self.buildings),
            'occupancy_grid': self.occupancy_grid.copy(),
            'height_grid': self.height_grid.copy(),
            'sunlight_grid': self.sunlight_grid.copy() if self.sunlight_grid is not None else None,
            'valid_mask': self.valid_mask.copy() if self.valid_mask is not None else None,
            'action_mask_1d': self.action_mask_1d.copy() if self.action_mask_1d is not None else None,
            'sunlight_feasibility_mask': self.sunlight_feasibility_mask.copy() if self.sunlight_feasibility_mask is not None else None,
            'sunlight_sim_result': self.sunlight_sim_result,
            'initial_valid_count': self.initial_valid_count,
            '_previous_valid_count': self._previous_valid_count,
            '_rng_state': rng_state,  # Save RNG state for reproducibility
        }
        
        try:
            # =====================================================================
            # STEP 2: ATTEMPT GUIDED START MODIFICATIONS
            # =====================================================================
            start_positions = self._select_guided_start_positions()
            
            # Collect geometrically valid positions using side-effect-free validation
            # This does NOT modify self.buildings during the validation phase
            valid_positions = []
            temp_buildings = []  # Track buildings for validity checks
            for pos in start_positions:
                x, y = int(pos[0]), int(pos[1])
                # Check geometric validity against temp_buildings (no state modification)
                is_valid, _ = self._check_placement_validity_against(x, y, temp_buildings)
                if is_valid:
                    valid_positions.append((x, y))
                    temp_buildings.append((x, y))
            
            if not valid_positions:
                # No valid positions - rollback
                self._restore_state(original_state)
                return None
            
            # Place all buildings and update grids
            self.buildings = [(x, y, 0.0) for x, y in valid_positions]
            self._guided_start_positions = set(valid_positions)
            self._update_grids_for_buildings(valid_positions)
            
            # Run simulation ONCE for all buildings
            # Safety check: ensure simulator exists before running simulation
            if not self.use_mock_simulation:
                if self.simulator is None:
                    # Fallback if simulator is unavailable - abort guided start
                    self._restore_state(original_state)
                    return None
                
                if self.buildings:
                    try:
                        self.sunlight_sim_result = self.simulator.run_simulation(self.buildings)
                        self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask(
                            self.sunlight_sim_result
                        )
                        self.sunlight_grid = np.clip(
                            self.simulator.get_sunlight_matrix(self.buildings) / 480.0, 0.0, 1.0
                        )
                    except Exception as e:
                        # Simulation failed - restore state and abort guided start
                        print(f"Warning: Simulation failed in guided start: {e}", file=sys.stderr)
                        # Clean GPU memory BEFORE restoring state to prevent memory leaks
                        self._cleanup_gpu_memory()
                        self._restore_state(original_state)
                        return None
            
            # Validate ALL buildings for sunlight using BATCH validation
            # Safety check: ensure simulator exists before validation
            if not self.use_mock_simulation and self.buildings:
                if self.simulator is None:
                    # Fallback if simulator is unavailable - abort guided start
                    self._restore_state(original_state)
                    return None
                
                try:
                    valid_buildings = self._validate_layout_sunlight_batch(self.buildings)
                    if len(valid_buildings) != len(self.buildings):
                        # Some buildings failed validation - use only valid ones
                        self.buildings = [(x, y, 0.0) for x, y in valid_buildings]
                        self._guided_start_positions = set(valid_buildings)
                        
                        # Recompute everything for the reduced layout
                        self.occupancy_grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
                        self.height_grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
                        self._update_grids_for_buildings(valid_buildings)
                        
                        if valid_buildings:
                            self.sunlight_sim_result = self.simulator.run_simulation(valid_buildings)
                            self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask(
                                self.sunlight_sim_result
                            )
                            self.sunlight_grid = np.clip(
                                self.simulator.get_sunlight_matrix(valid_buildings) / 480.0, 0.0, 1.0
                            )
                except Exception as e:
                    # Validation failed - restore state and abort guided start
                    print(f"Warning: Sunlight validation failed in guided start: {e}", file=sys.stderr)
                    # Clean GPU memory BEFORE restoring state to prevent memory leaks
                    self._cleanup_gpu_memory()
                    self._restore_state(original_state)
                    return None
            
            # If no buildings remain after validation, rollback
            if not self.buildings:
                self._restore_state(original_state)
                return None
            
            # =====================================================================
            # STEP 3: FINALIZE STATE ON SUCCESS
            # =====================================================================
            self._using_guided_start = True
            self._episode_buildings = len(self.buildings)
            
            # Update action mask
            self.valid_mask = self._compute_valid_mask()
            geometric_mask = self._compute_geometric_mask_1d()
            self.action_mask_1d = (
                geometric_mask
                & self.sunlight_feasibility_mask
                & self.rotation_allowed_mask
            )
            
            current_valid_count = int(np.sum(self.action_mask_1d))
            self._previous_valid_count = current_valid_count
            self.initial_valid_count = current_valid_count
            
            # Update observation
            obs = self._get_observation()
            
            # Update info
            info['guided_start'] = True
            info['guided_start_buildings'] = len(self.buildings)
            info['num_buildings'] = len(self.buildings)
            info['valid_actions_remaining'] = current_valid_count
            info['remain'] = 1.0
            info['action_mask'] = self.action_mask_1d
            
            # STATE CONSISTENCY CHECK (non-fatal, with auto-correction)
            if len(self.buildings) != self._episode_buildings:
                sys.stderr.write(
                    f"  Warning: State inconsistency detected in guided exploration: "
                    f"buildings={len(self.buildings)}, _episode_buildings={self._episode_buildings}. "
                    f"Auto-correcting.\n"
                )
                sys.stderr.flush()
                # Auto-correct the inconsistency
                self._episode_buildings = len(self.buildings)
            
            return obs, info
            
        except (ValueError, IndexError, KeyError) as e:
            # =====================================================================
            # STEP 4: ROLLBACK ON EXPECTED FAILURES
            # These are expected errors that can occur during guided exploration
            # (e.g., invalid positions, missing data, etc.)
            # =====================================================================
            print(f"  Info: Guided exploration skipped ({type(e).__name__}: {e})", 
                  file=sys.stderr)
            # Clean GPU memory BEFORE restoring state to prevent memory leaks
            self._cleanup_gpu_memory()
            self._restore_state(original_state)
            return None
        except (RuntimeError, TypeError, AttributeError) as e:
            # =====================================================================
            # STEP 4b: ROLLBACK ON UNEXPECTED BUT RECOVERABLE FAILURES
            # These are unexpected errors that we log more prominently
            # =====================================================================
            print(f"  Warning: Guided exploration failed unexpectedly ({type(e).__name__}: {e})", 
                  file=sys.stderr)
            print(f"  Stack trace: {traceback.format_exc()}", file=sys.stderr)
            # Clean GPU memory BEFORE restoring state to prevent memory leaks
            self._cleanup_gpu_memory()
            self._restore_state(original_state)
            return None
    
    def _cleanup_gpu_memory(self):
        """
        Explicitly clean up GPU memory from failed operations.
        
        Call this BEFORE restoring state when an exception occurs during
        guided exploration. This ensures that any intermediate GPU tensors
        from failed simulations are properly freed.
        """
        try:
            if torch.cuda.is_available():
                # Clear any cached tensors
                torch.cuda.empty_cache()
                # Synchronize to ensure cleanup is complete before proceeding
                torch.cuda.synchronize()
        except Exception:
            pass  # Best-effort cleanup
    
    def _restore_state(self, saved_state):
        """Restore environment state from saved snapshot, including RNG state."""
        self.buildings = saved_state['buildings']
        self.occupancy_grid = saved_state['occupancy_grid']
        self.height_grid = saved_state['height_grid']
        if saved_state['sunlight_grid'] is not None:
            self.sunlight_grid = saved_state['sunlight_grid']
        if saved_state['valid_mask'] is not None:
            self.valid_mask = saved_state['valid_mask']
        if saved_state['action_mask_1d'] is not None:
            self.action_mask_1d = saved_state['action_mask_1d']
        if saved_state['sunlight_feasibility_mask'] is not None:
            self.sunlight_feasibility_mask = saved_state['sunlight_feasibility_mask']
        self.sunlight_sim_result = saved_state['sunlight_sim_result']
        self.initial_valid_count = saved_state['initial_valid_count']
        self._previous_valid_count = saved_state['_previous_valid_count']
        self._using_guided_start = False
        self._guided_start_positions = set()
        # BUG FIX: Also restore _episode_buildings to maintain consistency
        self._episode_buildings = len(saved_state['buildings'])
        
        # Restore RNG state for reproducibility
        rng_state = saved_state.get('_rng_state')
        if rng_state is not None and hasattr(self, 'np_random') and self.np_random is not None:
            try:
                self.np_random.bit_generator.state = rng_state
            except Exception:
                pass  # RNG state restoration is best-effort
    
    def _update_grids_for_buildings(self, buildings):
        """Update occupancy and height grids for given buildings."""
        normalized = self._normalize_buildings(buildings)
        for x, y in normalized:
            self._apply_building_to_grids(x, y, 0.0, occupied=True)
    
    def _validate_layout_sunlight_batch(self, buildings):
        """
        Validate sunlight for all buildings in a layout using BATCH validation.
        
        OPTIMIZATION: Instead of calling check_sunlight_requirement N times
        (which runs N simulations), we run ONE simulation and extract the
        sunlight data for all buildings.
        
        Returns:
            List of buildings that pass sunlight validation (in placement order)
        """
        if not buildings:
            return []
        
        # Safety check: if simulator is None, return all buildings as valid
        # (fallback to mock behavior)
        if self.simulator is None:
            return list(buildings)
        
        # Run simulation ONCE for all buildings
        sim_result = self.simulator.run_simulation(buildings)
        southern_edge_daylight = sim_result.get('southern_edge_daylight', {})
        
        # Check each building's sunlight using the batch result
        valid_buildings = []
        for idx, building in enumerate(buildings):
            x, y = building[0], building[1]
            edge_daylight = southern_edge_daylight.get(idx, [])
            if edge_daylight:
                min_daylight = min(edge_daylight)
                if min_daylight >= self.min_daylight:
                    valid_buildings.append((x, y))
            else:
                # No data - need to check individually (fallback)
                test_buildings = valid_buildings + [(x, y)]
                is_ok, _ = self.simulator.check_sunlight_requirement(
                    test_buildings, min_daylight=self.min_daylight, building_index=len(valid_buildings)
                )
                if is_ok:
                    valid_buildings.append((x, y))
        
        return valid_buildings
    
    # NOTE: Episode tracking is handled by TerminationCallback in train.py,
    # not by environment class methods. This ensures correct tracking with
    # SubprocVecEnv where class variables don't sync across processes.
    
    # =========================================================================
    # DEFERRED SIMULATION METHODS (for batched execution)
    # These override parent methods to add wrapper-specific reward shaping
    # =========================================================================
    
    def step_deferred(self, action):
        """
        Deferred step for batched simulation - applies action without simulation.
        """
        obs, reward, terminated, truncated, info = super().step_deferred(action)
        self._episode_buildings = len(self.buildings)
        return obs, reward, terminated, truncated, info
    
    def apply_batched_simulation_result(
        self,
        sunlight_grid,
        precomputed_mask=None,
        defer_mask_recompute: bool = False,
    ):
        """
        Apply batched simulation result from BatchedSunlightVecEnv.
        """
        super().apply_batched_simulation_result(
            sunlight_grid,
            precomputed_mask=precomputed_mask,
            defer_mask_recompute=defer_mask_recompute,
        )
    
    def finalize_step(self):
        """
        Finalize step after batched simulation - adds wrapper-specific reward shaping.
        """
        # Get base results from parent
        obs, reward, terminated, truncated, info = super().finalize_step()
        
        # Add wrapper-specific reward shaping (same as regular step)
        self._episode_buildings = len(self.buildings)
        
        # Add exploration bonus for placing in underused quadrants
        if info.get('placement_valid', False) and len(self.buildings) > 0:
            bx, by = self.buildings[-1][:2]
            quadrant = self._get_quadrant(bx, by)

            usage = self._local_quadrant_ema[quadrant]
            exploration_bonus = EpisodeMonitorEnv.exploration_bonus_scale * (0.25 - usage) * 4
            exploration_bonus = max(0, exploration_bonus)
            reward += exploration_bonus
            info['exploration_bonus'] = exploration_bonus

            if self._should_apply_similarity_bonus(len(self.buildings)):
                similarity_bonus = self._compute_reference_similarity_bonus(bx, by)
                reward += similarity_bonus
                info['similarity_bonus'] = similarity_bonus
                self._record_similarity_guidance_use(similarity_bonus)
        
        # Add curriculum-based terminal reward adjustment
        if terminated:
            num_buildings = self._episode_buildings
            target = self._synced_curriculum_target
            best = self._synced_best_buildings
            
            curriculum_bonus = self._compute_curriculum_terminal_adjustment(
                num_buildings=num_buildings,
                target=target,
            )
            reward += curriculum_bonus
            info['curriculum_bonus'] = curriculum_bonus
            
            valid_remaining = info.get('valid_actions_remaining', 0)
            if valid_remaining > 0 and num_buildings >= target - 1:
                proximity_to_best = num_buildings / max(best, 1)
                hindsight = EpisodeMonitorEnv.hindsight_bonus_scale * min(valid_remaining / 100, 1.0) * proximity_to_best
                reward += hindsight
                info['hindsight_bonus'] = hindsight
            
            info['curriculum_target'] = target
            info['episode_buildings'] = num_buildings
            info['episode_complete'] = True
            info['building_positions'] = list(self.buildings)
            
            self._update_quadrant_usage()
        
        return obs, reward, terminated, truncated, info
    
    @classmethod
    def reset_tracking(cls):
        """
        Reset class-level state for new training run.
        
        NOTE: This only resets the class-level defaults. Actual episode tracking
        is done in TerminationCallback - this just resets the reward shaping state.
        """
        cls.best_buildings = 0
        cls.curriculum_target = 1  # Start at 1 building
        cls.quadrant_usage_ema = [0.25, 0.25, 0.25, 0.25]  # Reset quadrant tracking
        cls.tb_writer = None


class Phase2MonitorEnv(BuildingLayoutEnv):
    """
    Wrapper for Phase 2 (layout optimization with fixed building count).
    
    ARCHITECTURE NOTE:
    - Episode TRACKING is centralized in Phase2TerminationCallback (in train.py)
    - This wrapper only passes episode data via info dict to the callback
    - With SubprocVecEnv, class-level variables don't sync across processes
    
    Termination conditions (checked by callback):
    1. patience consecutive completed episodes without quality improvement
    2. max_total_episodes reached (safety limit)
    3. episodes_since_last_best exceeds patience * 10 (no progress at all)
    
    Note on max_buildings:
    - max_buildings_target: Class variable for configuration/logging (set in main())
    - self.max_buildings: Instance variable from parent BuildingLayoutEnv (used in step())
    Both are set to the same value via args.max_buildings, but serve different purposes.
    """
    # =========================================================================
    # CLASS-LEVEL CONFIGURATION (set once at training start, not for tracking)
    # Actual tracking is done in Phase2TerminationCallback
    # =========================================================================
    
    # Configuration defaults
    patience = 100
    max_buildings_target = 10  # Config value (same as self.max_buildings)
    max_total_episodes = 10000  # Safety limit on total episodes
    
    # TensorBoard writer (main process only)
    tb_writer = None
    
    def __init__(self, **kwargs):
        # Enable phase2_mode in the base environment
        kwargs['phase2_mode'] = True
        super().__init__(**kwargs)
        self._episode_quality = 0.0
        self._episode_details = {}
        self._episode_layout = []
    
    def __getstate__(self):
        """Make the environment picklable for SubprocVecEnv."""
        state = self.__dict__.copy()
        state.pop('_np_random', None)
        return state
    
    def __setstate__(self, state):
        """Restore the environment from pickle."""
        self.__dict__.update(state)
    
    def step(self, action):
        # If in deferred simulation mode, delegate to step_deferred
        if getattr(self, 'deferred_simulation', False):
            return self.step_deferred(action)
        
        obs, reward, terminated, truncated, info = super().step(action)
        
        # Track quality if we've reached max buildings
        if self.max_buildings is not None and len(self.buildings) >= self.max_buildings:
            quality, details = self.compute_layout_quality()
            self._episode_quality = quality
            self._episode_details = details
            self._episode_layout = list(self.buildings)
        
        # Pass episode data to callback through info dict (for SubprocVecEnv compatibility)
        if terminated:
            info['phase2_episode_complete'] = True
            info['phase2_num_buildings'] = len(self.buildings)
            info['phase2_reached_max'] = self.max_buildings is not None and len(self.buildings) >= self.max_buildings
            if self.max_buildings is not None and len(self.buildings) >= self.max_buildings:
                info['phase2_quality'] = self._episode_quality
                info['phase2_details'] = dict(self._episode_details)
                info['phase2_layout'] = list(self._episode_layout)
        
        return obs, reward, terminated, truncated, info
    
    # =========================================================================
    # DEFERRED SIMULATION METHODS (for batched execution)
    # =========================================================================
    
    def step_deferred(self, action):
        """Deferred step for batched simulation."""
        obs, reward, terminated, truncated, info = super().step_deferred(action)
        return obs, reward, terminated, truncated, info
    
    def apply_batched_simulation_result(
        self,
        sunlight_grid,
        precomputed_mask=None,
        defer_mask_recompute: bool = False,
    ):
        """Apply batched simulation result from BatchedSunlightVecEnv."""
        super().apply_batched_simulation_result(
            sunlight_grid,
            precomputed_mask=precomputed_mask,
            defer_mask_recompute=defer_mask_recompute,
        )
    
    def finalize_step(self):
        """Finalize step after batched simulation - adds Phase2-specific tracking."""
        obs, reward, terminated, truncated, info = super().finalize_step()
        
        # Track quality if we've reached max buildings
        if self.max_buildings is not None and len(self.buildings) >= self.max_buildings:
            quality, details = self.compute_layout_quality()
            self._episode_quality = quality
            self._episode_details = details
            self._episode_layout = list(self.buildings)
        
        # Pass episode data to callback through info dict
        if terminated:
            info['phase2_episode_complete'] = True
            info['phase2_num_buildings'] = len(self.buildings)
            info['phase2_reached_max'] = self.max_buildings is not None and len(self.buildings) >= self.max_buildings
            if self.max_buildings is not None and len(self.buildings) >= self.max_buildings:
                info['phase2_quality'] = self._episode_quality
                info['phase2_details'] = dict(self._episode_details)
                info['phase2_layout'] = list(self._episode_layout)
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        # Episode tracking is handled by Phase2TerminationCallback via info dict
        # Don't call _record_episode_result here to avoid duplicate counting
        self._episode_quality = 0.0
        self._episode_details = {}
        self._episode_layout = []
        return super().reset(**kwargs)
    
    def sync_curriculum_state(self, curriculum_target: int, best_buildings: int):
        """Phase 2 doesn't use curriculum, but method needed for SubprocVecEnv compatibility."""
        # Log if called with unexpected values (helps debug misuse)
        # Phase 2 ignores curriculum state - this is expected behavior
        pass
    
    def get_synced_curriculum_state(self) -> tuple:
        """Phase 2 doesn't use curriculum, but method needed for SubprocVecEnv compatibility."""
        return (1, 0)  # Default values for Phase 2
    
    def set_reference_layout(self, layout: List, building_count: int):
        """Phase 2 doesn't use guided exploration, but method needed for SubprocVecEnv compatibility."""
        # Phase 2 ignores reference layouts - it focuses on quality optimization
        # with a fixed building count, not on discovering new building counts
        # Log if called with non-empty layout to help debug potential misuse
        if layout and len(layout) > 0:
            print(f"  [Phase2] Note: Ignoring reference layout with {len(layout)} buildings "
                  f"(Phase 2 focuses on quality, not discovery)", file=sys.stderr)
    
    def get_reference_layout(self) -> tuple:
        """Phase 2 doesn't use guided exploration, but method needed for consistency."""
        return ([], 0)
    
    @classmethod
    def reset_tracking(cls):
        """
        Reset class-level state for new training run.
        
        NOTE: This only resets the class-level configuration. Actual episode
        tracking is done in Phase2TerminationCallback.
        """
        # Only reset configuration that might need resetting
        cls.tb_writer = None


def mask_fn(env):
    """Action mask function for ActionMasker wrapper."""
    return env.get_action_mask()

