"""
Building Layout Gymnasium Environment

A Gymnasium-compatible environment for reinforcement learning-based
building layout optimization under sunlight and spacing constraints.
"""
import gymnasium as gym
from gymnasium import spaces
import math
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

from envs.sunlight_wrapper import SunlightSimulator
from utils.scene_loader import Scene, Obstacle, load_scene


# =============================================================================
# FIXED PHYSICAL CONSTANTS (DO NOT MODIFY)
# These are determined by the simulation environment
# =============================================================================
BUILDING_WIDTH = 35      # East-West dimension in meters
BUILDING_DEPTH = 16      # North-South dimension in meters  
BUILDING_HEIGHT = 54     # Height in meters (3 floors × 18m = 54m)
SAMPLING_RESOLUTION = 1.0  # Sampling point spacing in meters (1m grid)

# Default site dimensions (can be overridden per-scene)
DEFAULT_SITE_WIDTH = 200   # Site width in meters
DEFAULT_SITE_HEIGHT = 200  # Site height in meters
# =============================================================================


# =============================================================================
# ACTION SPACE HELPER FUNCTIONS
# These compute valid coordinate ranges based on site dimensions
# =============================================================================
def compute_valid_x_min() -> int:
    """Minimum valid X coordinate for building center."""
    return BUILDING_WIDTH // 2  # = 17

def compute_valid_x_max(site_width: int) -> int:
    """Maximum valid X coordinate for building center."""
    return site_width - BUILDING_WIDTH // 2  # e.g., 200 - 17 = 183

def compute_valid_y_min() -> int:
    """Minimum valid Y coordinate for building center (rounded up)."""
    return (BUILDING_DEPTH + 1) // 2  # = 8

def compute_valid_y_max(site_height: int) -> int:
    """Maximum valid Y coordinate for building center (rounded down)."""
    return site_height - (BUILDING_DEPTH + 1) // 2  # e.g., 200 - 8 = 192

def compute_action_space_size(site_width: int, site_height: int) -> int:
    """Compute total number of discrete actions for given site dimensions."""
    num_valid_x = compute_valid_x_max(site_width) - compute_valid_x_min() + 1
    num_valid_y = compute_valid_y_max(site_height) - compute_valid_y_min() + 1
    return num_valid_x * num_valid_y
# =============================================================================


# =============================================================================
# SPACING CONSTRAINTS (Hard constraints - enforced via action mask)
# These constraints CANNOT be violated - they are enforced in the prior action
# space through action masking. The agent cannot select actions that violate them.
# =============================================================================
# Building spacing coefficient (used for N-S spacing calculation)
SPACING_COEFFICIENT = 1.2

# East-West spacing: When buildings are side-by-side (overlapping N-S projections),
# E-W spacing must equal the building frontage (building width)
# This enforces staggered placement in the E-W direction
MIN_SPACING_EW = BUILDING_WIDTH  # 35m - building frontage

# North-South spacing: When buildings overlap in E-W direction (stacked N-S),
# N-S spacing must equal building height × spacing coefficient
# This ensures adequate sunlight access between rows
MIN_SPACING_NS = BUILDING_HEIGHT * SPACING_COEFFICIENT  # 54 × 1.2 = 64.8m

# Corner/diagonal spacing: When buildings are diagonal (no axis overlap),
# minimum edge spacing in both directions
MIN_SPACING_CORNER = 13  # 13m minimum for diagonal/corner placements
# =============================================================================


class BuildingLayoutEnv(gym.Env):
    """
    Gymnasium environment for building layout optimization.
    
    The agent places buildings on a configurable-size site (default 200x200m), subject to:
    - Boundary constraints (buildings must fit within site)
    - No overlap between buildings
    - E-W spacing: When buildings are side-by-side (N-S overlap), spacing >= frontage (35m)
    - N-S spacing: When buildings are stacked (E-W overlap), spacing >= height × 1.2 (64.8m)
    - Sunlight requirements (southern edge >= 120 min daylight)
    
    Site dimensions are loaded from the scene configuration file.
    
    Observation Space:
        Box(shape=(4, site_height, site_width), dtype=float32)
        - Channel 0: Occupancy grid (0=empty, 1=occupied)
        - Channel 1: Building height grid (normalized 0-1)
        - Channel 2: Sunlight map (normalized 0-1)
        - Channel 3: Valid action mask grid (1=valid placement, 0=invalid)
    
    Action Space:
        Discrete(num_valid_x * num_valid_y) - Each action maps to a valid grid cell (x, y)
        For 200x200 site: 31,635 actions
        For 400x400 site: 142,835 actions
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        max_buildings: Optional[int] = None,
        min_daylight: float = 120.0,
        valid_reward: float = 1.0,
        use_mock_simulation: bool = False,
        render_mode: Optional[str] = None,
        # Dynamic penalty hyperparameters
        penalty_window_k: int = 50,
        penalty_alpha: float = 1.0,
        penalty_gamma: float = 0.1,
        penalty_epsilon: float = 0.05,
        remain_threshold: float = 0.01,
        # Phase 2 mode for layout optimization
        phase2_mode: bool = False,
        # Force CPU for sunlight simulation (for multiprocessing workers)
        force_cpu: bool = False,
        # Scene configuration
        scene_path: Optional[str] = None,
        # CUDA stream for parallel GPU execution
        cuda_stream=None,
        enable_parallel: bool = True,
        # Deferred simulation mode for batched execution
        deferred_simulation: bool = False,
    ):
        """
        Initialize the building layout environment.
        
        Args:
            max_buildings: Optional safety limit on buildings (None = no limit, 
                          rely on automatic termination when A_remaining < threshold)
            min_daylight: Minimum required daylight at southern edge (minutes)
            valid_reward: Reward for valid placement
            use_mock_simulation: If True, use mock sunlight data (for testing)
            render_mode: Rendering mode ('human' or 'rgb_array')
            penalty_window_k: Window size K for invalid_rate calculation
            penalty_alpha: Weight for invalid_rate^2 term in penalty
            penalty_gamma: Weight for 1/remain term in penalty
            penalty_epsilon: Base penalty floor
            remain_threshold: Episode termination threshold (fraction of initial valid area).
                             Episode ends when remain < remain_threshold.
            phase2_mode: If True, use Phase 2 reward function (quality-only, no count rewards)
            scene_path: Path to scene YAML file. If None, uses empty scene (no obstacles).
            cuda_stream: Optional CUDA stream for parallel execution. If None and
                        enable_parallel=True, a new stream will be created.
            enable_parallel: If True, create a CUDA stream for parallel GPU execution.
                           This allows multiple environments to run concurrently on the same GPU.
            deferred_simulation: If True, step() will not run simulation immediately.
                               Instead, use step_deferred() + apply_batched_simulation_result() 
                               + finalize_step() for batched execution.
        """
        super().__init__()
        
        # Environment parameters
        self.max_buildings = max_buildings
        self.min_daylight = min_daylight
        self.valid_reward = valid_reward
        self.use_mock_simulation = use_mock_simulation
        self.render_mode = render_mode
        self.phase2_mode = phase2_mode
        self.force_cpu = force_cpu
        self.scene_path = scene_path
        self.enable_parallel = enable_parallel
        self.deferred_simulation = deferred_simulation
        
        # Deferred simulation state (for batched execution)
        self._deferred_step_pending = False
        self._deferred_action = None
        self._deferred_placement_valid = False
        self._deferred_failure_reason = None
        
        # Load scene FIRST (to get site dimensions and obstacles)
        if scene_path is not None:
            self.scene = load_scene(scene_path)
        else:
            self.scene = Scene.empty()
        
        # Set site dimensions from scene (for per-scene configurable map sizes)
        self.site_width = self.scene.site_width
        self.site_height = self.scene.site_height
        
        # Compute action space parameters based on site dimensions
        self.valid_x_min = compute_valid_x_min()  # = 17
        self.valid_x_max = compute_valid_x_max(self.site_width)
        self.valid_y_min = compute_valid_y_min()  # = 8
        self.valid_y_max = compute_valid_y_max(self.site_height)
        self.num_valid_x = self.valid_x_max - self.valid_x_min + 1
        self.num_valid_y = self.valid_y_max - self.valid_y_min + 1
        self.total_actions = self.num_valid_x * self.num_valid_y
        
        # Dynamic penalty hyperparameters
        self.K = penalty_window_k
        self.alpha = penalty_alpha
        self.gamma_penalty = penalty_gamma
        self.epsilon = penalty_epsilon
        self.remain_threshold = remain_threshold
        
        # Create CUDA stream for parallel execution if enabled
        import torch
        if cuda_stream is not None:
            self.cuda_stream = cuda_stream
        elif enable_parallel and not force_cpu and torch.cuda.is_available():
            self.cuda_stream = torch.cuda.Stream()
        else:
            self.cuda_stream = None
        
        # Initialize sunlight simulator (force_cpu for multiprocessing workers)
        # Pass scene obstacles, site dimensions, and CUDA stream for parallel execution
        self.simulator = SunlightSimulator(
            force_cpu=force_cpu, 
            obstacles=self.scene.obstacles,
            site_width=self.site_width,
            site_height=self.site_height,
            cuda_stream=self.cuda_stream
        )
        
        # Define observation space: (4, site_height, site_width) normalized to [0, 1]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, self.site_height, self.site_width),
            dtype=np.float32
        )
        
        # Define action space: Discrete with valid positions only
        self.action_space = spaces.Discrete(self.total_actions)
        
        # State variables (initialized in reset)
        self.buildings: List[Tuple[int, int]] = []
        self.occupancy_grid: np.ndarray = None
        self.height_grid: np.ndarray = None
        self.sunlight_grid: np.ndarray = None
        self.valid_mask: np.ndarray = None
        self.step_count: int = 0
        
        # Dynamic penalty state tracking
        self.invalid_history: List[bool] = []  # Track validity of last K actions
        self.initial_valid_count: int = 0  # |C_valid_initially|
        self.action_mask_1d: np.ndarray = None  # 1D action mask for MaskablePPO
        
        
        # Sunlight feasibility mask components
        self.sunlight_sim_result: Optional[Dict[str, Any]] = None  # Latest simulator result
        self.sunlight_duration_grid: np.ndarray = None  # 2D grid of sunlight durations
        self.sunlight_feasibility_mask: np.ndarray = None  # 1D sunlight-based mask
        
        # Enhanced reward tracking variables
        self._previous_valid_count: int = 0  # Valid count before last placement
        self.consecutive_failures: int = 0  # Track consecutive invalid placements
        
        # Flag to track when no valid actions remain (for proper episode termination)
        # This prevents the agent from taking an invalid fallback action
        self._no_valid_actions_state: bool = False
    
    def __getstate__(self):
        """Make the environment picklable for SubprocVecEnv."""
        state = self.__dict__.copy()
        # Remove unpicklable objects - will be recreated on unpickle
        state['simulator'] = None
        state.pop('_np_random', None)
        return state
    
    def __setstate__(self, state):
        """Restore the environment from pickle."""
        self.__dict__.update(state)
        
        # Reload scene if path was provided (scene object should be picklable)
        if not hasattr(self, 'scene') or self.scene is None:
            scene_path = getattr(self, 'scene_path', None)
            if scene_path is not None:
                from utils.scene_loader import load_scene
                self.scene = load_scene(scene_path)
            else:
                from utils.scene_loader import Scene
                self.scene = Scene.empty()
        
        # Ensure site dimensions are set from scene
        if not hasattr(self, 'site_width'):
            self.site_width = self.scene.site_width
        if not hasattr(self, 'site_height'):
            self.site_height = self.scene.site_height
        
        # Recreate the CUDA stream if parallel was enabled
        import torch
        enable_parallel = getattr(self, 'enable_parallel', True)
        force_cpu = getattr(self, 'force_cpu', False)
        if enable_parallel and not force_cpu and torch.cuda.is_available():
            self.cuda_stream = torch.cuda.Stream()
        else:
            self.cuda_stream = None
        
        # Initialize deferred simulation attributes if not present
        if not hasattr(self, 'deferred_simulation'):
            self.deferred_simulation = False
        if not hasattr(self, '_deferred_step_pending'):
            self._deferred_step_pending = False
        if not hasattr(self, '_deferred_action'):
            self._deferred_action = None
        if not hasattr(self, '_deferred_placement_valid'):
            self._deferred_placement_valid = False
        if not hasattr(self, '_deferred_failure_reason'):
            self._deferred_failure_reason = None
        
        # Recreate the simulator with same settings, obstacles, site dimensions, and CUDA stream
        from envs.sunlight_wrapper import SunlightSimulator
        try:
            obstacles = self.scene.obstacles if hasattr(self, 'scene') else []
            self.simulator = SunlightSimulator(
                force_cpu=force_cpu,
                obstacles=obstacles,
                site_width=self.site_width,
                site_height=self.site_height,
                cuda_stream=self.cuda_stream
            )
        except Exception as e:
            import sys
            print(f"Warning: Failed to recreate simulator in __setstate__: {e}", file=sys.stderr)
            self.simulator = None  # Will be checked before use
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options (unused)
        
        Returns:
            observation: Initial observation
            info: Additional information dictionary
        """
        super().reset(seed=seed)
        
        # Clear building list
        self.buildings = []
        self.step_count = 0
        
        # Clear invalid action history for dynamic penalty
        self.invalid_history = []
        
        # Initialize grids with site dimensions
        self.occupancy_grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
        self.height_grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
        self.sunlight_grid = np.ones((self.site_height, self.site_width), dtype=np.float32)  # Full sunlight initially
        self.valid_mask = self._compute_valid_mask()
        
        # Run initial simulation (no buildings) and compute sunlight feasibility
        # This also includes obstacle shadows in the sunlight grid
        if not self.use_mock_simulation and self.simulator is not None:
            self.sunlight_sim_result = self.simulator.run_simulation([])
            self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask(self.sunlight_sim_result)
            # Update sunlight_grid with initial simulation results (includes obstacle shadows)
            try:
                self.sunlight_grid = self.simulator.get_sunlight_matrix([])
                self.sunlight_grid = np.clip(self.sunlight_grid / 480.0, 0.0, 1.0)
            except Exception:
                pass  # Keep default grid on failure
        elif not self.use_mock_simulation and self.simulator is None:
            # Fallback if simulator failed to initialize
            import sys
            print("Warning: Simulator is None, falling back to mock mode for this reset", file=sys.stderr)
            self.sunlight_sim_result = {'simulate_point': [], 'time': []}
            self.sunlight_feasibility_mask = np.ones(self.total_actions, dtype=bool)
        else:
            # Mock mode: all positions are sunlight-feasible
            self.sunlight_sim_result = {'simulate_point': [], 'time': []}
            self.sunlight_feasibility_mask = np.ones(self.total_actions, dtype=bool)
        
        # Compute combined action mask: geometric AND sunlight
        geometric_mask = self._compute_geometric_mask_1d()
        self.action_mask_1d = geometric_mask & self.sunlight_feasibility_mask
        self.initial_valid_count = int(np.sum(self.action_mask_1d))
        
        # Initialize reward tracking for new episode
        self._previous_valid_count = self.initial_valid_count
        self.consecutive_failures = 0
        self._no_valid_actions_state = False  # Reset terminal state flag
        # Note: _historical_best and _ema_buildings persist across episodes
        
        observation = self._get_observation()
        info = {
            'num_buildings': 0,
            'valid_actions_remaining': self.initial_valid_count,
            'remain': 1.0,
            'action_mask': self.action_mask_1d,  # For MaskablePPO
            'scene_name': self.scene.name,
            'num_obstacles': len(self.scene.obstacles),
        }
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment with enhanced reward function.
        
        With combined action masking (geometric AND sunlight), the agent should only 
        select actions that satisfy both constraints. The sunlight check at step time
        is kept as a safety fallback but should not trigger with proper masking.
        
        Enhanced Reward Components:
        - Base reward (0.5) for valid placement
        - Efficiency bonus (±0.3) for preserving valid area
        - Distribution bonus (0~0.15) for even spatial spread
        - Lookahead bonus (±0.2) for maintaining future potential
        - Progressive multiplier that scales with building count
        - Terminal bonus at episode end
        
        Args:
            action: Discrete action index (0 to 31634)
        
        Returns:
            observation: New observation after action
            reward: Reward received
            terminated: Whether episode ended
            truncated: Whether episode was truncated (always False)
            info: Additional information
        """
        self.step_count += 1
        
        # PRIORITY CHECK: If no valid actions state was set by get_action_mask(),
        # terminate immediately WITHOUT processing the action. This prevents
        # the agent from receiving a penalty for the fallback action.
        if self._no_valid_actions_state:
            terminal_reward = self._compute_terminal_reward('no_valid_actions')
            observation = self._get_observation()
            info = {
                'placement_valid': False,
                'failure_reason': 'no_valid_actions_terminal_state',
                'num_buildings': len(self.buildings),
                'valid_actions_remaining': 0,
                'remain': 0.0,
                'action_mask': self.action_mask_1d,
                'termination_reason': 'no_valid_actions',
            }
            return observation, terminal_reward, True, False, info
        
        # Secondary check: verify action mask still has valid actions
        if not np.any(self.action_mask_1d):
            # Add terminal reward even for immediate termination
            terminal_reward = self._compute_terminal_reward('no_valid_actions')
            observation = self._get_observation()
            info = {
                'placement_valid': False,
                'failure_reason': 'no_valid_actions_remaining',
                'num_buildings': len(self.buildings),
                'valid_actions_remaining': 0,
                'remain': 0.0,
                'action_mask': self.action_mask_1d,
                'termination_reason': 'no_valid_actions',
            }
            return observation, terminal_reward, True, False, info
        
        # Decode action to (x, y) coordinates
        x, y = self._action_to_coords(action)
        
        # With action masking, both geometric and sunlight constraints should pass.
        # These checks are safety fallbacks in case masking fails.
        is_geom_valid, failure_reason = self._check_placement_validity(x, y)
        placement_valid = False
        
        if not is_geom_valid:
            # This should NOT happen with proper action masking.
            # NOTE: Do NOT modify sunlight_feasibility_mask here!
            # Geometric failures are handled by the geometric mask, not sunlight mask.
            # Corrupting the sunlight mask with geometric failures was causing
            # valid sunlight positions to be incorrectly blocked.
            self.invalid_history.append(True)
            
            info = {
                'placement_valid': False,
                'failure_reason': failure_reason,
                'num_buildings': len(self.buildings),
            }
        else:
            # Geometric constraints pass - check sunlight as safety fallback
            sunlight_valid = self._check_sunlight_requirement(x, y)
            
            if sunlight_valid:
                # Valid placement - update state
                self._place_building(x, y)
                self.invalid_history.append(False)
                placement_valid = True
                info = {
                    'placement_valid': True,
                    'building_center': (x, y),
                    'num_buildings': len(self.buildings)
                }
                
                # After valid placement: run new simulation and update sunlight mask
                if not self.use_mock_simulation and self.simulator is not None:
                    self.sunlight_sim_result = self.simulator.run_simulation(self.buildings)
                    self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask(
                        self.sunlight_sim_result
                    )
            else:
                # Sunlight constraint violated - update mask to prevent retry
                self.invalid_history.append(True)
                
                # Mark this position as sunlight-infeasible to prevent repeated attempts
                action_idx = self._coords_to_action(x, y)
                self.sunlight_feasibility_mask[action_idx] = False
                
                info = {
                    'placement_valid': False,
                    'failure_reason': 'insufficient_sunlight',
                    'num_buildings': len(self.buildings),
                }
        
        # Update combined action mask: geometric AND sunlight
        self.valid_mask = self._compute_valid_mask()
        geometric_mask = self._compute_geometric_mask_1d()
        self.action_mask_1d = geometric_mask & self.sunlight_feasibility_mask
        
        # Compute remain ratio based on combined mask
        current_valid_count = int(np.sum(self.action_mask_1d))
        remain = current_valid_count / max(self.initial_valid_count, 1)
        
        # Compute step reward using enhanced reward function
        reward = self._compute_step_reward(placement_valid)
        
        info['valid_actions_remaining'] = current_valid_count
        info['remain'] = remain
        info['action_mask'] = self.action_mask_1d
        
        # =====================================================================
        # TERMINATION CONDITIONS
        # =====================================================================
        terminated = False
        termination_reason = None
        
        # Condition 1: Three consecutive failures
        if self.consecutive_failures >= 3:
            terminated = True
            termination_reason = 'consecutive_failures'
        
        # Condition 2: No valid actions remain
        elif current_valid_count == 0:
            terminated = True
            termination_reason = 'no_valid_actions'
        
        # Condition 3: Valid area below threshold
        elif remain < self.remain_threshold:
            terminated = True
            termination_reason = 'area_exhausted'
        
        # Condition 4: Max buildings reached (optional)
        elif self.max_buildings is not None and len(self.buildings) >= self.max_buildings:
            terminated = True
            termination_reason = 'max_buildings'
        
        # Add terminal reward if episode ended
        if terminated:
            reward += self._compute_terminal_reward(termination_reason)
            info['termination_reason'] = termination_reason
        
        observation = self._get_observation()
        
        return observation, reward, terminated, False, info
    
    def _compute_dynamic_penalty(self) -> float:
        """
        Compute adaptive penalty for invalid actions (sunlight violations).
        
        Formula: penalty = -(alpha * invalid_rate^2 + gamma / remain + epsilon)
        
        Returns:
            Negative reward (penalty) value
        """
        # Compute invalid_rate from last K actions
        recent_history = self.invalid_history[-self.K:]
        if len(recent_history) > 0:
            invalid_rate = sum(recent_history) / len(recent_history)
        else:
            invalid_rate = 0.0
        
        # Compute remain ratio (geometric valid area)
        current_valid_count = int(np.sum(self.action_mask_1d))
        remain = current_valid_count / max(self.initial_valid_count, 1)
        remain = max(remain, 0.01)  # Avoid division by zero
        
        # Cap the 1/remain term to prevent extreme penalties when remain is very small
        # This prevents the penalty from dominating the reward signal
        remain_penalty = min(self.gamma_penalty / remain, 10.0)
        
        # Compute penalty with capped term
        penalty = -(self.alpha * (invalid_rate ** 2) + remain_penalty + self.epsilon)
        
        return penalty
    
    def _compute_step_reward(self, placement_valid: bool) -> float:
        """
        Compute reward for a single step with efficiency-focused incentives.
        
        Phase 1 Components:
        1. Base reward (1.0) for valid placement
        2. Remaining potential bonus (0~0.5) - reward for preserving valid area
        3. Progressive multiplier - later buildings worth more
        
        Phase 2 Components:
        - Step reward = 0 (no reward for placing buildings)
        - No penalty for invalid placements
        - Reward only comes at episode end via terminal reward
        
        Returns:
            Step reward value
        """
        # =====================================================================
        # PHASE 2 MODE: Zero step reward (quality-only at terminal)
        # =====================================================================
        if self.phase2_mode:
            # In Phase 2, we don't reward/penalize based on building count
            # All reward comes from layout quality at episode end
            if not placement_valid:
                self.consecutive_failures += 1
            else:
                self.consecutive_failures = 0
            return 0.0
        
        # =====================================================================
        # PHASE 1 MODE: Reward building count + efficiency
        # =====================================================================
        if not placement_valid:
            self.consecutive_failures += 1
            # Small penalty for invalid placement
            return -0.1
        
        # Reset failure counter on success
        self.consecutive_failures = 0
        
        # Base reward: +1.0 for each valid building placement
        reward = 1.0
        
        # Remaining potential bonus: reward for preserving valid placement options
        # This encourages efficient packing that leaves room for more buildings
        current_valid_count = int(np.sum(self.action_mask_1d))
        num_buildings = len(self.buildings)
        
        if num_buildings > 1 and self._previous_valid_count > 0:
            # Calculate how much valid area was consumed by this placement
            # Lower consumption = more efficient = higher bonus
            consumption_ratio = 1.0 - (current_valid_count / self._previous_valid_count)
            
            # Efficiency bonus: reward for low consumption (keeping options open)
            # Max bonus of 0.5 when consumption is minimal
            if consumption_ratio < 0.3:  # Very efficient placement
                efficiency_bonus = 0.5 * (0.3 - consumption_ratio) / 0.3
            else:
                efficiency_bonus = 0.0
            
            reward += efficiency_bonus
        
        # Progressive multiplier: later buildings are harder and more valuable
        # Buildings 10+ get a scaling bonus
        if num_buildings >= 10:
            progressive_bonus = 0.1 * (num_buildings - 9)  # +0.1 at 10, +0.2 at 11, etc.
            reward += min(progressive_bonus, 1.0)  # Cap at +1.0
        
        # Update previous valid count for next step
        self._previous_valid_count = current_valid_count
        
        return reward
    
    def _compute_distribution_bonus(self) -> float:
        """
        Bonus for maintaining balanced spatial distribution across quadrants.
        
        Returns:
            Distribution bonus in range [0, 0.15]
        """
        if len(self.buildings) < 2:
            return 0.0
        
        # Use the normalized distribution score and scale to bonus range
        return 0.15 * self._compute_distribution_score()
    
    def _compute_distribution_score(self) -> float:
        """
        Compute normalized distribution score (0-1 scale) for layout quality.
        
        Measures how evenly buildings are distributed across the site quadrants.
        Higher score = more even distribution.
        
        Returns:
            Distribution score in range [0, 1]
        """
        if len(self.buildings) < 2:
            return 1.0  # Single building is considered well-distributed
        
        # Divide site into 4 quadrants: SW, SE, NW, NE
        quadrant_counts = [0, 0, 0, 0]
        
        for (bx, by) in self.buildings:
            qx = 1 if bx >= self.site_width / 2 else 0
            qy = 1 if by >= self.site_height / 2 else 0
            quadrant_counts[qx + 2 * qy] += 1
        
        # Calculate evenness (inverse of variance)
        mean_count = len(self.buildings) / 4
        variance = sum((c - mean_count) ** 2 for c in quadrant_counts) / 4
        
        # Lower variance = more even = higher score
        # Normalize: max variance is when all buildings in one quadrant
        max_variance = (len(self.buildings) - mean_count) ** 2 * 0.75 + mean_count ** 2 * 0.25
        if max_variance > 0:
            normalized_variance = variance / max_variance
        else:
            normalized_variance = 0.0
        
        return 1.0 - normalized_variance
    
    def _compute_sunlight_score(self) -> float:
        """
        Compute normalized sunlight score (0-1 scale) for layout quality.
        
        Measures the total sunlight quality across all buildings.
        Higher score = better sunlight access.
        
        Returns:
            Sunlight score in range [0, 1]
        """
        if len(self.buildings) == 0:
            return 1.0  # No buildings = full sunlight potential
        
        if self.use_mock_simulation:
            # Mock mode: return a score based on building positions
            # Buildings in the south get more "sunlight"
            # Note: Y=0 is south, Y=site_height is north in the coordinate system
            total_score = 0.0
            for (bx, by) in self.buildings:
                # Lower y (more south) = better sunlight exposure
                position_score = 1.0 - (by / self.site_height)
                total_score += position_score
            return total_score / len(self.buildings)
        
        # Real simulation: use the sunlight duration at each building's south facade
        if self.sunlight_sim_result is None:
            return 0.5  # Default if no simulation data
        
        # Build sunlight grid from simulation result
        grid = self._build_sunlight_grid(self.sunlight_sim_result)
        
        half_depth = BUILDING_DEPTH // 2  # = 7 (consistent with _place_building)
        half_width = BUILDING_WIDTH // 2  # = 17
        
        total_sunlight = 0.0
        max_possible_sunlight = 480.0  # Max daylight from config (8 hours)
        
        for (bx, by) in self.buildings:
            # Sample sunlight at the building's south facade
            south_y = max(0, min(self.site_height - 1, by - half_depth))
            facade_sunlight = []
            
            # BUG FIX: Sample 30 points to match building footprint width (30 cells)
            # Building footprint is [bx - 17, bx + 18) = 35 cells, so sample [-17, +17]
            for dx in range(-half_width, half_width):
                x_idx = max(0, min(self.site_width - 1, bx + dx))
                facade_sunlight.append(grid[south_y, x_idx])
            
            # BUG FIX: Handle empty facade_sunlight list to avoid min() ValueError
            if facade_sunlight:
                # Use minimum sunlight along the facade (constraint-like)
                min_facade_sunlight = min(facade_sunlight)
                # Normalize to 0-1 based on max possible
                normalized = min(1.0, min_facade_sunlight / max_possible_sunlight)
                total_sunlight += normalized
            else:
                # Edge case: no valid facade samples, use default mid-value
                total_sunlight += 0.5
        
        return total_sunlight / len(self.buildings)
    
    def compute_layout_quality(self) -> Tuple[float, Dict[str, float]]:
        """
        Compute overall layout quality score for Phase 2 optimization.
        
        Combines sunlight and distribution scores with equal weights (50% each).
        
        Returns:
            Tuple of (combined_score, details_dict)
            - combined_score: Overall quality in range [0, 1]
            - details_dict: Individual component scores
        """
        sunlight_score = self._compute_sunlight_score()
        distribution_score = self._compute_distribution_score()
        
        # Equal weights: 50% sunlight, 50% distribution
        combined = 0.5 * sunlight_score + 0.5 * distribution_score
        
        details = {
            'sunlight_score': sunlight_score,
            'distribution_score': distribution_score,
            'combined_score': combined,
            'num_buildings': len(self.buildings),
        }
        
        return combined, details
    
    def _compute_terminal_reward(self, termination_reason: str) -> float:
        """
        Compute terminal bonus/penalty at episode end.
        
        Phase 1: Rewards based on building count
        Phase 2: Rewards based purely on layout quality (only if max_buildings reached)
        
        Args:
            termination_reason: Why the episode ended
        
        Returns:
            Terminal reward value
        """
        num_buildings = len(self.buildings)
        
        # =====================================================================
        # PHASE 2 MODE: Quality-only terminal reward
        # =====================================================================
        if self.phase2_mode:
            # Only reward if we reached max_buildings (completed layout)
            if self.max_buildings is not None and num_buildings >= self.max_buildings:
                # Compute layout quality and scale it
                quality_score, _ = self.compute_layout_quality()
                # Scale quality to meaningful reward range (0-10)
                return quality_score * 10.0
            else:
                # Did not reach max_buildings - no reward
                # (Don't penalize, just no reward for incomplete layouts)
                return 0.0
        
        # =====================================================================
        # PHASE 1 MODE: Simple terminal reward - ONLY focus on building count
        # Curriculum-based bonuses are added by EpisodeMonitorEnv wrapper
        # =====================================================================
        
        # Base reward: proportional to building count
        terminal_reward = num_buildings * 1.0
        
        return terminal_reward
    
    def _action_to_coords(self, action: int) -> Tuple[int, int]:
        """
        Convert discrete action index to (x, y) coordinates.
        
        Args:
            action: Discrete action index
        
        Returns:
            (x, y) building center coordinates in meters
        """
        x = (action % self.num_valid_x) + self.valid_x_min
        y = (action // self.num_valid_x) + self.valid_y_min
        return x, y
    
    def _coords_to_action(self, x: int, y: int) -> int:
        """
        Convert (x, y) coordinates to discrete action index.
        
        Args:
            x: X coordinate (East-West)
            y: Y coordinate (North-South)
        
        Returns:
            Discrete action index
        """
        return (y - self.valid_y_min) * self.num_valid_x + (x - self.valid_x_min)
    
    def _check_placement_validity(
        self, 
        x: int, 
        y: int
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if a building placement satisfies HARD CONSTRAINTS (excluding sunlight).
        
        This method is used to compute the prior action mask. All constraints
        checked here are absolute - they CANNOT be violated by the agent.
        
        Hard Constraints:
        1. Boundary: Building must fit within site boundaries
        2. No overlap: Buildings cannot physically overlap
        3. E-W spacing: When side-by-side (N-S overlap), spacing >= frontage (35m)
        4. N-S spacing: When stacked (E-W overlap), spacing >= height × 1.2 (64.8m)
        5. Obstacle avoidance: Buildings cannot overlap with scene obstacles
        
        Args:
            x: Proposed building center X coordinate
            y: Proposed building center Y coordinate
        
        Returns:
            (is_valid, failure_reason) tuple
        """
        # 1. Boundary check
        if not (self.valid_x_min <= x <= self.valid_x_max and self.valid_y_min <= y <= self.valid_y_max):
            return False, 'out_of_bounds'
        
        # 2. Check against scene obstacles
        for obstacle in self.scene.obstacles:
            if obstacle.overlaps_building(x, y, BUILDING_WIDTH, BUILDING_DEPTH):
                return False, 'obstacle_collision'
        
        # 3 & 4. Check against existing buildings
        for (ex, ey) in self.buildings:
            dx = abs(x - ex)  # Center distance East-West
            dy = abs(y - ey)  # Center distance North-South
            
            # Spacing = center distance - sum of half-widths
            spacing_ew = dx - BUILDING_WIDTH  # Both buildings have width 35
            spacing_ns = dy - BUILDING_DEPTH  # Both buildings have depth 16
            
            # Check overlap (both spacings negative means overlap)
            if spacing_ew < 0 and spacing_ns < 0:
                return False, 'overlap'
            
            # Check minimum spacing constraints when buildings are aligned
            # These constraints enforce staggered placement patterns
            
            if spacing_ew >= 0 and spacing_ns < 0:
                # Buildings are side-by-side in E-W direction (N-S projections overlap)
                # E-W spacing must be at least the building frontage (width = 35m)
                if spacing_ew < MIN_SPACING_EW:
                    return False, 'insufficient_ew_spacing'
            
            if spacing_ns >= 0 and spacing_ew < 0:
                # Buildings are stacked in N-S direction (E-W projections overlap)
                # N-S spacing must be at least height × spacing coefficient (64.8m)
                if spacing_ns < MIN_SPACING_NS:
                    return False, 'insufficient_ns_spacing'
            
            if spacing_ew >= 0 and spacing_ns >= 0:
                # Buildings are diagonal (no axis overlap)
                # Euclidean distance between nearest corners must be >= MIN_SPACING_CORNER (13m)
                corner_distance = math.sqrt(spacing_ew**2 + spacing_ns**2)
                if corner_distance < MIN_SPACING_CORNER:
                    return False, 'insufficient_corner_spacing'
        
        return True, None
    
    def _check_sunlight_requirement(self, x: int, y: int) -> bool:
        """
        Check if placing a building at (x, y) satisfies sunlight requirement.
        
        The new building AND all existing buildings must have adequate
        sunlight at their southern edges after placement.
        
        Args:
            x: Proposed building center X coordinate
            y: Proposed building center Y coordinate
        
        Returns:
            True if sunlight requirement is satisfied for ALL buildings
        """
        if self.use_mock_simulation:
            # Mock mode: use simplified shadow approximation
            # Buildings cast shadows to the NORTH
            # Check if new building would be in shadow of existing buildings
            # And if new building would shadow existing buildings
            return self._mock_sunlight_check(x, y)
        
        # Safety check: if simulator is None, fall back to mock check
        if self.simulator is None:
            return self._mock_sunlight_check(x, y)
        
        # Create temporary building list with new building
        temp_buildings = self.buildings + [(x, y)]
        
        # Check ALL buildings (not just the new one) for sunlight compliance
        # This catches cases where the new building's shadow affects existing ones
        for idx in range(len(temp_buildings)):
            is_valid, min_values = self.simulator.check_sunlight_requirement(
                temp_buildings,
                min_daylight=self.min_daylight,
                building_index=idx
            )
            if not is_valid:
                return False
        
        return True
    
    def _mock_sunlight_check(self, x: int, y: int) -> bool:
        """
        Simplified sunlight check for mock mode.
        
        Approximates shadow casting to the north.
        Buildings to the SOUTH cast shadows on buildings to the NORTH.
        
        Args:
            x: Proposed building center X coordinate
            y: Proposed building center Y coordinate
        
        Returns:
            True if placement is likely sunlight-valid
        """
        # Shadow parameters (approximate)
        # At winter solstice, shadow length ≈ 2.0 × building height
        shadow_multiplier = 2.0
        shadow_length = BUILDING_HEIGHT * shadow_multiplier  # ~108m
        
        # Check 1: Would any existing building's shadow fall on this new building?
        new_south_y = y - BUILDING_DEPTH / 2
        for (ex, ey) in self.buildings:
            # Building at (ex, ey) casts shadow to the NORTH
            # Shadow zone: from ey + BUILDING_DEPTH/2 to ey + BUILDING_DEPTH/2 + shadow_length
            existing_north_y = ey + BUILDING_DEPTH / 2
            shadow_end_y = existing_north_y + shadow_length
            
            # Check if new building's southern edge is in shadow zone
            if existing_north_y <= new_south_y <= shadow_end_y:
                # Check E-W overlap (shadow width roughly equals building width)
                if abs(x - ex) < BUILDING_WIDTH:
                    return False  # New building would be in shadow
        
        # Check 2: Would this new building's shadow fall on existing buildings?
        new_north_y = y + BUILDING_DEPTH / 2
        shadow_end_y = new_north_y + shadow_length
        
        for (ex, ey) in self.buildings:
            existing_south_y = ey - BUILDING_DEPTH / 2
            
            # Check if existing building's southern edge would be in new building's shadow
            if new_north_y <= existing_south_y <= shadow_end_y:
                # Check E-W overlap
                if abs(x - ex) < BUILDING_WIDTH:
                    return False  # Existing building would be shadowed
        
        return True
    
    def _place_building(self, x: int, y: int) -> None:
        """
        Place a building at the given coordinates and update state.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
        """
        # Add to building list
        self.buildings.append((x, y))
        
        # Update occupancy grid
        # Use floor division for min, ceiling division for max to handle odd dimensions
        half_w_floor = BUILDING_WIDTH // 2      # 17 for width 35
        half_w_ceil = (BUILDING_WIDTH + 1) // 2  # 18 for width 35
        half_d_floor = BUILDING_DEPTH // 2      # 8 for depth 16
        half_d_ceil = (BUILDING_DEPTH + 1) // 2  # 8 for depth 16
        
        x_min = max(0, x - half_w_floor)
        x_max = min(self.site_width, x + half_w_ceil)
        y_min = max(0, y - half_d_floor)
        y_max = min(self.site_height, y + half_d_ceil)
        
        # Note: Grid indices are [y, x] in numpy convention
        self.occupancy_grid[y_min:y_max, x_min:x_max] = 1.0
        
        # Update height grid (normalized)
        self.height_grid[y_min:y_max, x_min:x_max] = BUILDING_HEIGHT / 100.0  # Normalize by 100m
        
        # Update sunlight grid
        self._update_sunlight_grid()
    
    def _update_sunlight_grid(self) -> None:
        """Update the sunlight grid based on current building placements."""
        if self.use_mock_simulation:
            # Mock: decrease sunlight in shadowed areas (simplified)
            # Real implementation uses actual simulation
            return
        
        if self.buildings and self.simulator is not None:
            try:
                self.sunlight_grid = self.simulator.get_sunlight_matrix(self.buildings)
                # Normalize to [0, 1] with max daylight of 480 minutes (from config)
                self.sunlight_grid = np.clip(self.sunlight_grid / 480.0, 0.0, 1.0)
            except Exception:
                # If simulation fails, keep current grid
                pass
    
    def _compute_valid_mask(self) -> np.ndarray:
        """
        Compute a mask of valid placement positions (vectorized).
        
        Returns:
            2D array (site_height, site_width) with 1.0 for valid positions, 0.0 for invalid
        """
        mask = np.zeros((self.site_height, self.site_width), dtype=np.float32)
        
        # Start with all positions in valid range as valid
        mask[self.valid_y_min:self.valid_y_max+1, self.valid_x_min:self.valid_x_max+1] = 1.0
        
        # Exclude positions blocked by scene obstacles
        for obstacle in self.scene.obstacles:
            # Calculate exclusion zone around obstacle (building cannot overlap)
            # Center distance must be > (building_half + obstacle_half) to avoid overlap
            half_bw = BUILDING_WIDTH / 2
            half_bd = BUILDING_DEPTH / 2
            half_ow = obstacle.width / 2
            half_od = obstacle.depth / 2
            
            # Exclusion zone boundaries (building centers that would overlap)
            x_excl_min = max(self.valid_x_min, int(obstacle.x - half_bw - half_ow))
            x_excl_max = min(self.valid_x_max, int(obstacle.x + half_bw + half_ow))
            y_excl_min = max(self.valid_y_min, int(obstacle.y - half_bd - half_od))
            y_excl_max = min(self.valid_y_max, int(obstacle.y + half_bd + half_od))
            
            mask[y_excl_min:y_excl_max+1, x_excl_min:x_excl_max+1] = 0.0
            
            # If obstacle is tall enough to cast significant shadows, enforce N-S spacing
            # on its north side (obstacles cast shadows to the north like buildings)
            if obstacle.height >= BUILDING_HEIGHT * 0.5:
                # E-W overlap zone: building centers that would have E-W projection overlap
                x_overlap_min = max(self.valid_x_min, int(obstacle.x - half_bw - half_ow + 1))
                x_overlap_max = min(self.valid_x_max, int(obstacle.x + half_bw + half_ow - 1))
                
                # N-S exclusion zone north of obstacle (scaled by obstacle height)
                # spacing_ns = dy - (obstacle.depth/2 + building_depth/2) must be >= obstacle_spacing
                obstacle_spacing = obstacle.height * SPACING_COEFFICIENT
                # BUG FIX: Start exclusion zone just NORTH of obstacle (+ 1) not on its edge
                y_excl_south = max(self.valid_y_min, int(obstacle.y + half_od) + 1)
                y_excl_north = min(self.valid_y_max, int(obstacle.y + half_od + half_bd + obstacle_spacing))
                
                mask[y_excl_south:y_excl_north+1, x_overlap_min:x_overlap_max+1] = 0.0
        
        # Vectorized exclusion for each existing building
        for (ex, ey) in self.buildings:
            # Create exclusion zones based on spacing constraints
            # Zone 1: Overlap zone (center distance < building dimensions)
            x_overlap_min = max(self.valid_x_min, ex - BUILDING_WIDTH + 1)
            x_overlap_max = min(self.valid_x_max, ex + BUILDING_WIDTH - 1)
            y_overlap_min = max(self.valid_y_min, ey - BUILDING_DEPTH + 1)
            y_overlap_max = min(self.valid_y_max, ey + BUILDING_DEPTH - 1)
            mask[y_overlap_min:y_overlap_max+1, x_overlap_min:x_overlap_max+1] = 0.0
            
            # Zone 2: E-W spacing violation zone (when N-S aligned)
            # Buildings side-by-side need MIN_SPACING_EW = 35m between edges
            # Edge spacing = center_distance - BUILDING_WIDTH, must be >= MIN_SPACING_EW
            # So center_distance must be >= BUILDING_WIDTH + MIN_SPACING_EW = 60m
            # Use ceil() to ensure mask is conservative (excludes borderline cases)
            min_ew_center_dist = int(math.ceil(BUILDING_WIDTH + MIN_SPACING_EW))  # 60
            x_ew_min = max(self.valid_x_min, ex - min_ew_center_dist + 1)
            x_ew_max = min(self.valid_x_max, ex + min_ew_center_dist - 1)
            # Only when N-S overlap (y within building depth range)
            y_ns_overlap_min = max(self.valid_y_min, ey - BUILDING_DEPTH + 1)
            y_ns_overlap_max = min(self.valid_y_max, ey + BUILDING_DEPTH - 1)
            mask[y_ns_overlap_min:y_ns_overlap_max+1, x_ew_min:x_ew_max+1] = 0.0
            
            # Zone 3: N-S spacing violation zone (when E-W aligned)
            # Buildings stacked need MIN_SPACING_NS = 64.8m between edges
            # spacing_ns = dy - BUILDING_DEPTH must be >= MIN_SPACING_NS
            # So dy must be >= BUILDING_DEPTH + MIN_SPACING_NS = 79.8m
            # Use ceil() to ensure mask is conservative: excludes dy < 80 (was 79, missing 79.x cases)
            min_ns_center_dist_int = int(math.ceil(BUILDING_DEPTH + MIN_SPACING_NS))  # 80
            y_ns_min = max(self.valid_y_min, ey - min_ns_center_dist_int)
            y_ns_max = min(self.valid_y_max, ey + min_ns_center_dist_int)
            # Only when E-W overlap (x within building width range)
            # E-W overlap occurs when dx < BUILDING_WIDTH, i.e., spacing_ew < 0
            x_ew_overlap_min = max(self.valid_x_min, ex - BUILDING_WIDTH + 1)
            x_ew_overlap_max = min(self.valid_x_max, ex + BUILDING_WIDTH - 1)
            mask[y_ns_min:y_ns_max+1, x_ew_overlap_min:x_ew_overlap_max+1] = 0.0
            
            # Zone 4: Corner spacing violation zone (when diagonal)
            # Euclidean distance between nearest corners must be >= MIN_SPACING_CORNER (13m)
            # This creates quarter-circle exclusion zones at each corner
            
            # Building corners (edges, not center)
            corner_ne = (ex + BUILDING_WIDTH, ey + BUILDING_DEPTH)
            corner_nw = (ex - BUILDING_WIDTH, ey + BUILDING_DEPTH)
            corner_se = (ex + BUILDING_WIDTH, ey - BUILDING_DEPTH)
            corner_sw = (ex - BUILDING_WIDTH, ey - BUILDING_DEPTH)
            
            # For each corner, exclude positions within MIN_SPACING_CORNER radius
            # but only in the diagonal quadrant (where spacing_ew >= 0 AND spacing_ns >= 0)
            r = MIN_SPACING_CORNER
            
            # NE corner: affects positions where x > ex + BUILDING_WIDTH - 1 AND y > ey + BUILDING_DEPTH - 1
            for dy in range(r):
                for dx in range(r):
                    if dx*dx + dy*dy < r*r:  # Inside circle
                        px, py = corner_ne[0] + dx, corner_ne[1] + dy
                        if self.valid_x_min <= px <= self.valid_x_max and self.valid_y_min <= py <= self.valid_y_max:
                            mask[py, px] = 0.0
            
            # NW corner: affects positions where x < ex - BUILDING_WIDTH + 1 AND y > ey + BUILDING_DEPTH - 1
            for dy in range(r):
                for dx in range(r):
                    if dx*dx + dy*dy < r*r:  # Inside circle
                        px, py = corner_nw[0] - dx, corner_nw[1] + dy
                        if self.valid_x_min <= px <= self.valid_x_max and self.valid_y_min <= py <= self.valid_y_max:
                            mask[py, px] = 0.0
            
            # SE corner: affects positions where x > ex + BUILDING_WIDTH - 1 AND y < ey - BUILDING_DEPTH + 1
            for dy in range(r):
                for dx in range(r):
                    if dx*dx + dy*dy < r*r:  # Inside circle
                        px, py = corner_se[0] + dx, corner_se[1] - dy
                        if self.valid_x_min <= px <= self.valid_x_max and self.valid_y_min <= py <= self.valid_y_max:
                            mask[py, px] = 0.0
            
            # SW corner: affects positions where x < ex - BUILDING_WIDTH + 1 AND y < ey - BUILDING_DEPTH + 1
            for dy in range(r):
                for dx in range(r):
                    if dx*dx + dy*dy < r*r:  # Inside circle
                        px, py = corner_sw[0] - dx, corner_sw[1] - dy
                        if self.valid_x_min <= px <= self.valid_x_max and self.valid_y_min <= py <= self.valid_y_max:
                            mask[py, px] = 0.0
        
        return mask
    
    def _get_observation(self) -> np.ndarray:
        """
        Construct the observation array.
        
        Returns:
            Observation array of shape (4, site_height, site_width)
        """
        observation = np.stack([
            self.occupancy_grid,
            self.height_grid,
            self.sunlight_grid,
            self.valid_mask
        ], axis=0)
        
        return observation.astype(np.float32)
    
    def _build_sunlight_grid(self, sim_result: Dict[str, Any]) -> np.ndarray:
        """
        Build 2D sunlight duration grid from simulator result.
        
        Converts the simulator's list of points and times into a 2D numpy array
        for efficient vectorized operations. Uses 1m grid.
        
        Args:
            sim_result: Dictionary from simulator containing 'simulate_point' and 'time'
        
        Returns:
            2D array of shape (site_height, site_width) where grid[y, x] = sunlight duration.
            Default value is 0.0 for cells without data (treated as insufficient sunlight).
        """
        # FIX: Default to 0.0 (insufficient sunlight) so unknown positions fail sunlight check
        # This ensures positions without simulation data are treated as invalid
        grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
        
        points = sim_result.get('simulate_point', [])
        times = sim_result.get('time', [])
        
        for i, pt in enumerate(points):
            if i < len(times):
                x_idx = int(round(pt[0]))
                y_idx = int(round(pt[1]))
                if 0 <= x_idx < self.site_width and 0 <= y_idx < self.site_height:
                    grid[y_idx, x_idx] = times[i]
        
        return grid
    
    def _compute_sunlight_feasibility_mask(self, sim_result: Dict[str, Any]) -> np.ndarray:
        """
        Compute 1D mask of sunlight-feasible center positions (vectorized).
        
        A center (cx, cy) is feasible if the south facade (at cy - BUILDING_DEPTH/2)
        has sunlight >= min_daylight at all sampling points along the building width.
        
        Uses 1m grid for direct index-space operations.
        
        Args:
            sim_result: Dictionary from simulator containing sunlight data
        
        Returns:
            1D boolean array of length total_actions (True = sunlight feasible)
        """
        grid = self._build_sunlight_grid(sim_result)
        
        # Pre-compute constants in index space (1m = 1 index)
        half_depth = BUILDING_DEPTH // 2  # = 7 (consistent with _place_building)
        half_width = BUILDING_WIDTH // 2  # = 17
        
        # Facade x-offsets: -17 to +17 inclusive (35 points for 35m width at 1m spacing)
        # This matches the building footprint: x_min = x - 15, x_max = x + 15 (exclusive)
        facade_offsets = np.arange(-half_width, half_width)
        
        # All center coordinates (same as indices since 1m grid)
        cx_coords = np.arange(self.valid_x_min, self.valid_x_max + 1)  # Shape: (num_valid_x,)
        cy_coords = np.arange(self.valid_y_min, self.valid_y_max + 1)  # Shape: (num_valid_y,)
        
        # Meshgrid
        cx_grid, cy_grid = np.meshgrid(cx_coords, cy_coords)  # Both shape: (num_valid_y, num_valid_x)
        
        # South facade y-index: sample ONE ROW SOUTH of building footprint
        # Building footprint Y range: [cy - half_depth, cy + (BUILDING_DEPTH+1)//2)
        # To check sunlight on the south facade, we sample outside the building
        # BUG FIX: Previously used (cy - half_depth) which is INSIDE the building footprint
        # This caused the mask to check wrong row and miss shadow effects
        south_y = cy_grid - half_depth - 1  # Shape: (num_valid_y, num_valid_x)
        
        # All facade x-indices: shape (num_valid_y, num_valid_x, n_facade_points)
        facade_x = cx_grid[:, :, np.newaxis] + facade_offsets  # Shape: (num_valid_y, num_valid_x, 30)
        south_y_exp = np.broadcast_to(south_y[:, :, np.newaxis], facade_x.shape)
        
        # Clip to valid grid bounds
        facade_x = np.clip(facade_x, 0, self.site_width - 1)
        south_y_exp = np.clip(south_y_exp, 0, self.site_height - 1)
        
        # Extract sunlight at all facade points: shape (num_valid_y, num_valid_x, 30)
        # 30 points matches building footprint width (30 cells from x-15 to x+14)
        facade_sunlight = grid[south_y_exp, facade_x]
        
        # Min along facade >= threshold: shape (num_valid_y, num_valid_x)
        feasible_2d = np.min(facade_sunlight, axis=2) >= self.min_daylight
        
        # Flatten to 1D in action order: action = (y - valid_y_min) * num_valid_x + (x - valid_x_min)
        return feasible_2d.flatten().astype(bool)
    
    def _compute_geometric_mask_1d(self) -> np.ndarray:
        """
        Compute a 1D action mask for geometric constraints (vectorized).
        
        This mask enforces HARD CONSTRAINTS that CANNOT be violated:
        - Boundary constraints (buildings must fit within site)
        - No overlap between buildings
        - E-W spacing >= building frontage (35m) when side-by-side
        - N-S spacing >= height × coefficient (64.8m) when stacked
        
        Returns:
            1D boolean array of length total_actions (True = valid action)
        """
        # Use the 2D valid mask and extract the valid region
        valid_mask_2d = self._compute_valid_mask()
        
        # Extract the valid region [valid_y_min:valid_y_max+1, valid_x_min:valid_x_max+1]
        valid_region = valid_mask_2d[self.valid_y_min:self.valid_y_max+1, self.valid_x_min:self.valid_x_max+1]
        
        # Flatten in row-major order (y varies slowest, x varies fastest)
        # This matches action encoding: action = (y - valid_y_min) * num_valid_x + (x - valid_x_min)
        return valid_region.flatten().astype(bool)
    
    def get_action_mask(self) -> np.ndarray:
        """
        Get the current 1D action mask for use with MaskablePPO.
        
        This mask combines:
        - Geometric hard constraints (boundary, overlap, spacing) - CANNOT be violated
        - Sunlight feasibility constraints
        
        Actions masked as False are completely forbidden in the prior action space.
        
        Safety: If all actions are masked (no legal room), sets the _no_valid_actions_state
        flag and enables a fallback action to prevent MaskablePPO distribution errors.
        The step function will detect this flag and terminate immediately WITHOUT
        processing the action, avoiding invalid action penalties.
        
        Returns:
            1D boolean array of length TOTAL_ACTIONS (True = action allowed)
        """
        # Safety check: ensure at least one action is valid to prevent distribution errors
        if not np.any(self.action_mask_1d):
            # All actions masked - set the terminal state flag
            # The step function will detect this and terminate BEFORE processing the action
            self._no_valid_actions_state = True
            
            # Enable a fallback action to prevent MaskablePPO distribution errors
            # This action won't actually be executed - step() will terminate first
            fallback_mask = np.zeros(self.total_actions, dtype=bool)
            center_action = self.total_actions // 2  # Center of action space
            fallback_mask[center_action] = True
            return fallback_mask
        
        # Clear the flag if valid actions exist
        self._no_valid_actions_state = False
        return self.action_mask_1d
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the current state.
        
        Returns:
            RGB array if render_mode is 'rgb_array', None otherwise
        """
        if self.render_mode is None:
            return None
        
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot 1: Occupancy grid with buildings
        ax1 = axes[0]
        ax1.imshow(self.occupancy_grid, origin='lower', cmap='Blues')
        
        # Draw scene obstacles (gray)
        for obstacle in self.scene.obstacles:
            rect = Rectangle(
                (obstacle.x - obstacle.width/2, obstacle.y - obstacle.depth/2),
                obstacle.width, obstacle.depth,
                linewidth=2, edgecolor='gray', facecolor='lightgray', alpha=0.7
            )
            ax1.add_patch(rect)
            ax1.plot(obstacle.x, obstacle.y, 'gs', markersize=4)
        
        # Draw buildings (red)
        for (bx, by) in self.buildings:
            rect = Rectangle(
                (bx - BUILDING_WIDTH/2, by - BUILDING_DEPTH/2),
                BUILDING_WIDTH, BUILDING_DEPTH,
                linewidth=2, edgecolor='red', facecolor='none'
            )
            ax1.add_patch(rect)
            ax1.plot(bx, by, 'ro', markersize=5)
        ax1.set_title(f'Building Layout ({len(self.buildings)} buildings, {len(self.scene.obstacles)} obstacles)')
        ax1.set_xlabel('X (East-West)')
        ax1.set_ylabel('Y (North-South)')
        
        # Plot 2: Sunlight map
        ax2 = axes[1]
        im = ax2.imshow(self.sunlight_grid, origin='lower', cmap='YlOrRd')
        plt.colorbar(im, ax=ax2, label='Normalized Sunlight')
        ax2.set_title('Sunlight Map')
        ax2.set_xlabel('X (East-West)')
        ax2.set_ylabel('Y (North-South)')
        
        # Plot 3: Valid action mask
        ax3 = axes[2]
        ax3.imshow(self.valid_mask, origin='lower', cmap='Greens')
        ax3.set_title('Valid Placement Areas')
        ax3.set_xlabel('X (East-West)')
        ax3.set_ylabel('Y (North-South)')
        
        plt.tight_layout()
        
        if self.render_mode == 'rgb_array':
            fig.canvas.draw()
            data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return data
        else:
            plt.show()
            plt.close(fig)
            return None
    
    def close(self) -> None:
        """Clean up resources."""
        pass
    
    # =========================================================================
    # DEFERRED SIMULATION METHODS (for batched execution)
    # =========================================================================
    
    def step_deferred(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute step action WITHOUT running sunlight simulation.
        
        This is the first phase of batched execution:
        1. Apply the action (place building if valid)
        2. Skip simulation (will be done in batched mode)
        3. Return partial results (obs will be updated in finalize_step)
        
        Use with BatchedSunlightVecEnv:
        1. Call step_deferred() on all environments
        2. Collect building states and run batched simulation
        3. Call apply_batched_simulation_result() with simulation results
        4. Call finalize_step() to get final observations and rewards
        
        Args:
            action: Discrete action index
        
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
            NOTE: reward and observation are PARTIAL - call finalize_step() for final values
        """
        self.step_count += 1
        
        # Store action for finalize_step
        self._deferred_action = action
        self._deferred_step_pending = True
        
        # Check for no valid actions state
        if self._no_valid_actions_state:
            self._deferred_placement_valid = False
            self._deferred_failure_reason = 'no_valid_actions_terminal_state'
            return self._get_observation(), 0.0, True, False, {'deferred': True}
        
        if not np.any(self.action_mask_1d):
            self._deferred_placement_valid = False
            self._deferred_failure_reason = 'no_valid_actions_remaining'
            return self._get_observation(), 0.0, True, False, {'deferred': True}
        
        # Decode action
        x, y = self._action_to_coords(action)
        
        # Check geometric validity (sunlight check will be done after batched simulation)
        is_geom_valid, failure_reason = self._check_placement_validity(x, y)
        
        if not is_geom_valid:
            self.invalid_history.append(True)
            self._deferred_placement_valid = False
            self._deferred_failure_reason = failure_reason
        else:
            # Place building (but don't run simulation yet)
            self._place_building_no_simulation(x, y)
            self.invalid_history.append(False)
            self._deferred_placement_valid = True
            self._deferred_failure_reason = None
        
        # Return partial results - actual observation will be computed in finalize_step
        return self._get_observation(), 0.0, False, False, {'deferred': True}
    
    def _place_building_no_simulation(self, x: int, y: int) -> None:
        """
        Place a building without updating sunlight (for deferred simulation).
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
        """
        # Add to building list
        self.buildings.append((x, y))
        
        # Update occupancy grid
        half_w_floor = BUILDING_WIDTH // 2
        half_w_ceil = (BUILDING_WIDTH + 1) // 2
        half_d_floor = BUILDING_DEPTH // 2
        half_d_ceil = (BUILDING_DEPTH + 1) // 2
        
        x_min = max(0, x - half_w_floor)
        x_max = min(self.site_width, x + half_w_ceil)
        y_min = max(0, y - half_d_floor)
        y_max = min(self.site_height, y + half_d_ceil)
        
        self.occupancy_grid[y_min:y_max, x_min:x_max] = 1.0
        self.height_grid[y_min:y_max, x_min:x_max] = BUILDING_HEIGHT / 100.0
    
    def apply_batched_simulation_result(self, sunlight_grid: np.ndarray) -> None:
        """
        Apply sunlight simulation result from batched analyzer.
        
        This is the second phase of batched execution.
        Called by BatchedSunlightVecEnv after batched GPU simulation.
        
        Args:
            sunlight_grid: 2D array (site_height, site_width) of sunlight duration values
        """
        if not self._deferred_step_pending:
            return
        
        # Store sunlight grid (normalized)
        self.sunlight_grid = np.clip(sunlight_grid / 480.0, 0.0, 1.0)
        
        # Build simulation result in the format expected by other methods
        # Create simulate_point and time lists from the grid
        simulate_points = []
        time_values = []
        
        for x in range(self.site_width):
            for y in range(self.site_height):
                simulate_points.append([float(x), float(y)])
                time_values.append(float(sunlight_grid[y, x]))
        
        self.sunlight_sim_result = {
            'simulate_point': simulate_points,
            'time': time_values,
        }
        
        # Update sunlight feasibility mask based on new simulation
        self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask(
            self.sunlight_sim_result
        )
    
    def finalize_step(self) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Finalize step after batched simulation result is applied.
        
        This is the third phase of batched execution.
        Computes final rewards, observations, and termination conditions.
        
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if not self._deferred_step_pending:
            # Not in deferred mode or step already finalized
            return self._get_observation(), 0.0, False, False, {}
        
        self._deferred_step_pending = False
        
        # Handle immediate termination cases
        if self._deferred_failure_reason in ['no_valid_actions_terminal_state', 'no_valid_actions_remaining']:
            terminal_reward = self._compute_terminal_reward('no_valid_actions')
            info = {
                'placement_valid': False,
                'failure_reason': self._deferred_failure_reason,
                'num_buildings': len(self.buildings),
                'valid_actions_remaining': 0,
                'remain': 0.0,
                'action_mask': self.action_mask_1d,
                'termination_reason': 'no_valid_actions',
            }
            return self._get_observation(), terminal_reward, True, False, info
        
        # Decode the deferred action
        x, y = self._action_to_coords(self._deferred_action)
        
        # If geometric placement was invalid, handle it
        if not self._deferred_placement_valid:
            info = {
                'placement_valid': False,
                'failure_reason': self._deferred_failure_reason,
                'num_buildings': len(self.buildings),
            }
        else:
            # Check sunlight validity now that simulation is available
            sunlight_valid = self._check_sunlight_requirement_from_grid(x, y)
            
            if sunlight_valid:
                info = {
                    'placement_valid': True,
                    'building_center': (x, y),
                    'num_buildings': len(self.buildings),
                }
            else:
                # Sunlight failed - remove the building we placed
                if self.buildings and self.buildings[-1] == (x, y):
                    self.buildings.pop()
                    # Revert occupancy grid
                    half_w_floor = BUILDING_WIDTH // 2
                    half_w_ceil = (BUILDING_WIDTH + 1) // 2
                    half_d_floor = BUILDING_DEPTH // 2
                    half_d_ceil = (BUILDING_DEPTH + 1) // 2
                    
                    x_min = max(0, x - half_w_floor)
                    x_max = min(self.site_width, x + half_w_ceil)
                    y_min = max(0, y - half_d_floor)
                    y_max = min(self.site_height, y + half_d_ceil)
                    
                    self.occupancy_grid[y_min:y_max, x_min:x_max] = 0.0
                    self.height_grid[y_min:y_max, x_min:x_max] = 0.0
                
                self.invalid_history[-1] = True  # Mark as invalid
                self._deferred_placement_valid = False
                
                # Mark position as sunlight-infeasible
                action_idx = self._coords_to_action(x, y)
                self.sunlight_feasibility_mask[action_idx] = False
                
                info = {
                    'placement_valid': False,
                    'failure_reason': 'insufficient_sunlight',
                    'num_buildings': len(self.buildings),
                }
        
        # Update masks
        self.valid_mask = self._compute_valid_mask()
        geometric_mask = self._compute_geometric_mask_1d()
        self.action_mask_1d = geometric_mask & self.sunlight_feasibility_mask
        
        # Compute remain ratio
        current_valid_count = int(np.sum(self.action_mask_1d))
        remain = current_valid_count / max(self.initial_valid_count, 1)
        
        # Compute reward
        reward = self._compute_step_reward(self._deferred_placement_valid)
        
        info['valid_actions_remaining'] = current_valid_count
        info['remain'] = remain
        info['action_mask'] = self.action_mask_1d
        
        # Check termination
        terminated = False
        termination_reason = None
        
        if self.consecutive_failures >= 3:
            terminated = True
            termination_reason = 'consecutive_failures'
        elif current_valid_count == 0:
            terminated = True
            termination_reason = 'no_valid_actions'
        elif remain < self.remain_threshold:
            terminated = True
            termination_reason = 'area_exhausted'
        elif self.max_buildings is not None and len(self.buildings) >= self.max_buildings:
            terminated = True
            termination_reason = 'max_buildings'
        
        if terminated:
            reward += self._compute_terminal_reward(termination_reason)
            info['termination_reason'] = termination_reason
        
        return self._get_observation(), reward, terminated, False, info
    
    def _check_sunlight_requirement_from_grid(self, x: int, y: int) -> bool:
        """
        Check sunlight requirement using the stored sunlight grid.
        
        This is used in deferred simulation mode where we already have
        the simulation result but need to verify the building placement.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
        
        Returns:
            True if sunlight requirement is met
        """
        if self.use_mock_simulation:
            return self._mock_sunlight_check(x, y)
        
        if self.sunlight_sim_result is None:
            return True  # No simulation data, assume valid
        
        # Check all buildings for sunlight compliance
        for idx, (bx, by) in enumerate(self.buildings):
            grid = self._build_sunlight_grid(self.sunlight_sim_result)
            
            # Sample one row south of building
            half_depth = BUILDING_DEPTH // 2
            half_width = BUILDING_WIDTH // 2
            south_y = max(0, by - half_depth - 1)
            
            for dx in range(-half_width, half_width):
                x_idx = max(0, min(self.site_width - 1, bx + dx))
                if grid[south_y, x_idx] < self.min_daylight:
                    return False
        
        return True


# Register the environment with Gymnasium
gym.register(
    id='BuildingLayout-v0',
    entry_point='envs.building_layout_env:BuildingLayoutEnv',
    max_episode_steps=100,
)

