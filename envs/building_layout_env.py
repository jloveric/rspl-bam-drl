"""
Building Layout Gymnasium Environment

A Gymnasium-compatible environment for reinforcement learning-based
building layout optimization under sunlight and spacing constraints.
"""
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gymnasium as gym
from gymnasium import spaces
from matplotlib.path import Path as MplPath
import numpy as np
from scipy.ndimage import binary_erosion
import torch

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


PERF_DEBUG = os.getenv("BS_PERF_DEBUG", "0") == "1"
FRONTIER_SCALAR_DIM = 4
POLICY_OBSERVATION_MODE_MULTI_INPUT = "multi-input"
POLICY_OBSERVATION_MODE_SPATIAL = "spatial"
POLICY_OBSERVATION_MODES = (
    POLICY_OBSERVATION_MODE_MULTI_INPUT,
    POLICY_OBSERVATION_MODE_SPATIAL,
)
ObservationType = Union[np.ndarray, Dict[str, np.ndarray]]
_SCENE_MASK_STATIC_GEOMETRY_CACHE: Dict[Tuple[Any, ...], np.ndarray] = {}


def clear_static_scene_geometry_cache() -> None:
    """Release the shared exact scene-mask geometry cache."""
    _SCENE_MASK_STATIC_GEOMETRY_CACHE.clear()


def _make_frontier_scalar_space() -> spaces.Box:
    """Create the scalar observation space used by frontier-aware policies."""
    low = np.zeros(FRONTIER_SCALAR_DIM, dtype=np.float32)
    low[2] = -1.0
    high = np.ones(FRONTIER_SCALAR_DIM, dtype=np.float32)
    return spaces.Box(low=low, high=high, dtype=np.float32)


def build_policy_observation_space(
    observation_height: int,
    observation_width: int,
    policy_observation_mode: str,
) -> spaces.Space:
    """Return the observation space for the requested policy input mode."""
    spatial_space = spaces.Box(
        low=0.0,
        high=1.0,
        shape=(4, observation_height, observation_width),
        dtype=np.float32,
    )
    if policy_observation_mode == POLICY_OBSERVATION_MODE_SPATIAL:
        return spatial_space
    if policy_observation_mode == POLICY_OBSERVATION_MODE_MULTI_INPUT:
        return spaces.Dict(
            {
                "scalars": _make_frontier_scalar_space(),
                "spatial": spatial_space,
            }
        )
    raise ValueError(
        f"Unsupported policy_observation_mode `{policy_observation_mode}`. "
        f"Expected one of {POLICY_OBSERVATION_MODES}."
    )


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

def compute_action_space_size(
    site_width: int,
    site_height: int,
) -> int:
    """Compute total number of discrete position-only actions."""
    num_valid_x = compute_valid_x_max(site_width) - compute_valid_x_min() + 1
    num_valid_y = compute_valid_y_max(site_height) - compute_valid_y_min() + 1
    return num_valid_x * num_valid_y


def compute_observation_grid_shape(
    site_width: int,
    site_height: int,
    max_observation_dim: Optional[int] = 200,
) -> Tuple[int, int]:
    """Compute the policy observation grid size with an optional max dimension cap."""
    if max_observation_dim is None or max_observation_dim <= 0:
        return site_width, site_height

    max_site_dim = max(site_width, site_height)
    if max_site_dim <= max_observation_dim:
        return site_width, site_height

    scale = max_observation_dim / max_site_dim
    observation_width = max(1, int(round(site_width * scale)))
    observation_height = max(1, int(round(site_height * scale)))
    return observation_width, observation_height
# =============================================================================


# =============================================================================
# SPACE INFERENCE (for MultiGPUBatchedVecEnv - avoid full env construction)
# =============================================================================
def infer_env_spaces(
    scene_path: Optional[str] = None,
    max_buildings: Optional[int] = None,
    max_observation_dim: Optional[int] = 200,
    policy_observation_mode: str = POLICY_OBSERVATION_MODE_MULTI_INPUT,
) -> Tuple[Any, Any]:
    """
    Infer observation and action spaces from scene metadata without creating
    a full environment (avoids simulator init and expensive reset).
    
    Used by MultiGPUBatchedVecEnv for space discovery.
    
    Returns:
        (observation_space, action_space) matching BuildingLayoutEnv
    """
    if scene_path is not None:
        scene = load_scene(scene_path)
    else:
        scene = Scene.empty()
    site_width = scene.site_width
    site_height = scene.site_height
    observation_width, observation_height = compute_observation_grid_shape(
        site_width=site_width,
        site_height=site_height,
        max_observation_dim=max_observation_dim,
    )

    num_valid_x = compute_valid_x_max(site_width) - compute_valid_x_min() + 1
    num_valid_y = compute_valid_y_max(site_height) - compute_valid_y_min() + 1
    total_actions = num_valid_x * num_valid_y

    del max_buildings
    observation_space = build_policy_observation_space(
        observation_height=observation_height,
        observation_width=observation_width,
        policy_observation_mode=policy_observation_mode,
    )
    action_space = spaces.Discrete(total_actions)
    return observation_space, action_space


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
        Spatial-only legacy mode:
            Box(shape=(4, observation_height, observation_width), dtype=float32)
        Frontier-aware modern mode:
            Dict(
                spatial=Box(shape=(4, observation_height, observation_width), dtype=float32),
                scalars=Box(shape=(4,), dtype=float32),
            )
        - spatial[0]: Occupancy grid (0=empty, 1=occupied)
        - spatial[1]: Building height grid (normalized 0-1)
        - spatial[2]: Sunlight map (normalized 0-1)
        - spatial[3]: Valid action mask grid (1=valid placement, 0=invalid)
        - scalars[0]: Normalized building count
        - scalars[1]: Fraction of valid actions remaining
        - scalars[2]: Normalized curriculum gap (signed)
        - scalars[3]: Frontier indicator
    
    Action Space:
        Discrete(num_valid_x * num_valid_y)
        - Each action maps to (x, y) building center coordinates
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        max_buildings: Optional[int] = None,
        min_daylight: float = 120.0,
        valid_reward: float = 1.0,
        efficiency_bonus_scale: float = 1.0,
        progressive_bonus_scale: float = 1.0,
        terminal_reward_scale: float = 1.0,
        use_mock_simulation: bool = False,
        render_mode: Optional[str] = None,
        # Dynamic penalty hyperparameters
        penalty_window_k: int = 50,
        penalty_alpha: float = 1.0,
        penalty_gamma: float = 0.1,
        penalty_epsilon: float = 0.05,
        remain_threshold: float = 0.01,
        # Force CPU for sunlight simulation (for multiprocessing workers)
        force_cpu: bool = False,
        # Scene configuration
        scene_path: Optional[str] = None,
        # CUDA stream for parallel GPU execution
        cuda_stream=None,
        enable_parallel: bool = True,
        # Deferred simulation mode for batched execution
        deferred_simulation: bool = False,
        max_observation_dim: Optional[int] = 200,
        policy_observation_mode: str = POLICY_OBSERVATION_MODE_MULTI_INPUT,
    ):
        """
        Initialize the building layout environment.
        
        Args:
            max_buildings: Optional safety limit on buildings (None = no limit, 
                          rely on automatic termination when A_remaining < threshold)
            min_daylight: Minimum required daylight at southern edge (minutes)
            valid_reward: Reward for valid placement
            efficiency_bonus_scale: Scale factor for the efficiency bonus.
            progressive_bonus_scale: Scale factor for the late-building bonus.
            terminal_reward_scale: Scale factor for the base terminal count reward.
            use_mock_simulation: If True, use mock sunlight data (for testing)
            render_mode: Rendering mode ('human' or 'rgb_array')
            penalty_window_k: Window size K for invalid_rate calculation
            penalty_alpha: Weight for invalid_rate^2 term in penalty
            penalty_gamma: Weight for 1/remain term in penalty
            penalty_epsilon: Base penalty floor
            remain_threshold: Episode termination threshold (fraction of initial valid area).
                             Episode ends when remain < remain_threshold.
            scene_path: Path to scene YAML file. If None, uses empty scene (no obstacles).
            cuda_stream: Optional CUDA stream for parallel execution. If None and
                        enable_parallel=True, a new stream will be created.
            enable_parallel: If True, create a CUDA stream for parallel GPU execution.
                           This allows multiple environments to run concurrently on the same GPU.
            deferred_simulation: If True, step() will not run simulation immediately.
                               Instead, use step_deferred() + apply_batched_simulation_result() 
                               + finalize_step() for batched execution.
            max_observation_dim: Optional maximum size of the policy observation's
                                longest spatial edge. Larger scenes are downsampled
                                for the neural network while simulation stays exact.
            policy_observation_mode: Policy-facing observation format. `"spatial"`
                                restores the legacy CNN training input, while
                                `"multi-input"` exposes the frontier scalars used by
                                newer policy stacks.
        """
        super().__init__()
        
        # Environment parameters
        self.max_buildings = max_buildings
        self.min_daylight = min_daylight
        self.valid_reward = valid_reward
        self.efficiency_bonus_scale = efficiency_bonus_scale
        self.progressive_bonus_scale = progressive_bonus_scale
        self.terminal_reward_scale = terminal_reward_scale
        self.use_mock_simulation = use_mock_simulation
        self.render_mode = render_mode
        self.rotation_enabled = False
        self.rotation_min_deg = 0.0
        self.rotation_max_deg = 0.0
        self.rotation_step_deg = 1.0
        self.rotation_default_deg = 0.0
        self.force_cpu = force_cpu
        self.scene_path = scene_path
        self.enable_parallel = enable_parallel
        self.deferred_simulation = deferred_simulation
        self.max_observation_dim = max_observation_dim
        if policy_observation_mode not in POLICY_OBSERVATION_MODES:
            raise ValueError(
                f"Unsupported policy_observation_mode `{policy_observation_mode}`. "
                f"Expected one of {POLICY_OBSERVATION_MODES}."
            )
        self.policy_observation_mode = policy_observation_mode
        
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
        self.observation_width, self.observation_height = compute_observation_grid_shape(
            site_width=self.site_width,
            site_height=self.site_height,
            max_observation_dim=self.max_observation_dim,
        )
        if (
            self.observation_width == self.site_width
            and self.observation_height == self.site_height
        ):
            self._observation_x_indices = None
            self._observation_y_indices = None
        else:
            self._observation_x_indices = np.rint(
                np.linspace(0, self.site_width - 1, self.observation_width)
            ).astype(np.int32)
            self._observation_y_indices = np.rint(
                np.linspace(0, self.site_height - 1, self.observation_height)
            ).astype(np.int32)
        
        # Compute action space parameters based on site dimensions
        self.valid_x_min = compute_valid_x_min()  # = 17
        self.valid_x_max = compute_valid_x_max(self.site_width)
        self.valid_y_min = compute_valid_y_min()  # = 8
        self.valid_y_max = compute_valid_y_max(self.site_height)
        self.num_valid_x = self.valid_x_max - self.valid_x_min + 1
        self.num_valid_y = self.valid_y_max - self.valid_y_min + 1
        self.num_positions = self.num_valid_x * self.num_valid_y

        # Rotation is fully removed from runtime behavior; keep a single
        # zero-degree slice internally so legacy helper methods stay simple.
        self.rotation_angles = [0.0]
        self.num_rotations = 1
        self.rotation_index_map = {0.0: 0}
        self.default_rotation_index = 0
        self.total_actions = self.num_positions
        
        # Dynamic penalty hyperparameters
        self.K = penalty_window_k
        self.alpha = penalty_alpha
        self.gamma_penalty = penalty_gamma
        self.epsilon = penalty_epsilon
        self.remain_threshold = remain_threshold
        
        # Create CUDA stream for parallel execution if enabled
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
        
        # Define the policy-facing observation space. Legacy CNN runs consume the
        # spatial tensor directly, while the multi-input stack consumes Dict inputs.
        self.observation_space = build_policy_observation_space(
            observation_height=self.observation_height,
            observation_width=self.observation_width,
            policy_observation_mode=self.policy_observation_mode,
        )
        
        # Define action space: Discrete valid positions only
        self.action_space = spaces.Discrete(self.total_actions)
        
        # State variables (initialized in reset)
        self.buildings: List[Tuple[int, int, float]] = []
        self.occupancy_grid: np.ndarray = None
        self.height_grid: np.ndarray = None
        self.sunlight_grid: np.ndarray = None
        self.valid_mask: np.ndarray = None
        self.step_count: int = 0
        
        # Dynamic penalty state tracking
        self.invalid_history: List[bool] = []  # Track validity of last K actions
        self.initial_valid_count: int = 0  # |C_valid_initially|
        self.action_mask_1d: np.ndarray = None  # 1D action mask for MaskablePPO
        self.rotation_allowed_mask: np.ndarray = np.ones(self.total_actions, dtype=bool)
        
        
        # Sunlight feasibility mask components
        self.sunlight_sim_result: Optional[Dict[str, Any]] = None  # Latest simulator result
        self.sunlight_duration_grid: np.ndarray = None  # 2D grid of sunlight durations
        self.sunlight_feasibility_mask: np.ndarray = None  # 1D sunlight-based mask
        # Cached index buffers for fast sunlight feasibility recomputation.
        self._facade_offsets: Optional[np.ndarray] = None
        self._local_y_offset: float = 0.0
        self._center_x_grid: Optional[np.ndarray] = None
        self._center_y_grid: Optional[np.ndarray] = None
        self._facade_index_cache: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
        self._facade_linear_index_cache: Dict[float, np.ndarray] = {}
        self._sunlight_mask_buffer: Optional[np.ndarray] = None
        self._rotation_feasible_buffer: Optional[np.ndarray] = None
        self._rotation_cos: Optional[np.ndarray] = None
        self._rotation_sin: Optional[np.ndarray] = None
        self._facade_offset_x_by_rotation: Optional[np.ndarray] = None
        self._facade_offset_y_by_rotation: Optional[np.ndarray] = None
        self._center_x_flat: Optional[np.ndarray] = None
        self._center_y_flat: Optional[np.ndarray] = None
        self._geometric_static_no_obstacles_mask: Optional[np.ndarray] = None
        self._geometric_mask_cached: Optional[np.ndarray] = None
        self._torch_center_x: Optional[torch.Tensor] = None
        self._torch_center_y: Optional[torch.Tensor] = None
        self._torch_facade_offset_x: Optional[torch.Tensor] = None
        self._torch_facade_offset_y: Optional[torch.Tensor] = None
        self._deferred_mask_needs_update: bool = False
        self._deferred_prev_sunlight_duration_grid: Optional[np.ndarray] = None
        
        # Enhanced reward tracking variables
        self._previous_valid_count: int = 0  # Valid count before last placement
        self.consecutive_failures: int = 0  # Track consecutive invalid placements
        self._observation_curriculum_target: int = 0
        self._observation_best_buildings: int = 0
        
        # Flag to track when no valid actions remain (for proper episode termination)
        # This prevents the agent from taking an invalid fallback action
        self._no_valid_actions_state: bool = False
        self._init_sunlight_feasibility_cache()
    
    def _init_sunlight_feasibility_cache(self) -> None:
        """Initialize reusable buffers for sunlight feasibility mask computation."""
        half_depth = BUILDING_DEPTH // 2
        half_width = BUILDING_WIDTH // 2

        self._facade_offsets = np.arange(-half_width, half_width, dtype=np.float32)
        self._local_y_offset = -(half_depth + 1.0)

        cx_coords = np.arange(self.valid_x_min, self.valid_x_max + 1, dtype=np.float32)
        cy_coords = np.arange(self.valid_y_min, self.valid_y_max + 1, dtype=np.float32)
        self._center_x_grid, self._center_y_grid = np.meshgrid(cx_coords, cy_coords)
        self._center_x_flat = self._center_x_grid.reshape(-1)
        self._center_y_flat = self._center_y_grid.reshape(-1)

        self._facade_index_cache = {}
        self._facade_linear_index_cache = {}
        self._sunlight_mask_buffer = np.zeros(self.total_actions, dtype=bool)
        self._rotation_feasible_buffer = np.zeros((self.num_rotations, self.num_positions), dtype=bool)
        self._geometric_mask_cached = None
        self._geometric_static_no_obstacles_mask = None

        rotation_rads = np.deg2rad(np.array(self.rotation_angles, dtype=np.float32))
        self._rotation_cos = np.cos(rotation_rads).astype(np.float32)
        self._rotation_sin = np.sin(rotation_rads).astype(np.float32)
        self._facade_offset_x_by_rotation = (
            self._facade_offsets[np.newaxis, :] * self._rotation_cos[:, np.newaxis]
            - self._local_y_offset * self._rotation_sin[:, np.newaxis]
        ).astype(np.float32)
        self._facade_offset_y_by_rotation = (
            self._facade_offsets[np.newaxis, :] * self._rotation_sin[:, np.newaxis]
            + self._local_y_offset * self._rotation_cos[:, np.newaxis]
        ).astype(np.float32)

        # Rebuild torch caches lazily after pickling/reset.
        self._torch_center_x = None
        self._torch_center_y = None
        self._torch_facade_offset_x = None
        self._torch_facade_offset_y = None

        # Precomputed per-rotation building corner offsets and SAT axes for
        # vectorized geometric mask computation.
        half_w = BUILDING_WIDTH / 2.0
        half_d = BUILDING_DEPTH / 2.0
        local_corners = np.array(
            [[-half_w, -half_d], [half_w, -half_d], [half_w, half_d], [-half_w, half_d]],
            dtype=np.float32,
        )
        self._corner_offsets_by_rotation = np.zeros(
            (self.num_rotations, 4, 2), dtype=np.float32
        )
        self._sat_axes_by_rotation = np.zeros(
            (self.num_rotations, 2, 2), dtype=np.float32
        )
        for ri in range(self.num_rotations):
            c = float(self._rotation_cos[ri])
            s = float(self._rotation_sin[ri])
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            self._corner_offsets_by_rotation[ri] = local_corners @ rot.T
            self._sat_axes_by_rotation[ri, 0] = [c, s]
            self._sat_axes_by_rotation[ri, 1] = [-s, c]

    def _ensure_torch_sunlight_cache(self) -> bool:
        """
        Ensure torch tensors for rotation-enabled sunlight candidate evaluation.

        Returns:
            True when GPU/torch cache is ready and usable.
        """
        if self.force_cpu or not torch.cuda.is_available():
            return False
        if self._center_x_flat is None or self._center_y_flat is None:
            self._init_sunlight_feasibility_cache()

        device = torch.device("cuda")
        if (
            self._torch_center_x is None
            or self._torch_center_x.device != device
            or self._torch_center_x.shape[0] != self.num_positions
        ):
            self._torch_center_x = torch.as_tensor(self._center_x_flat, dtype=torch.float32, device=device)
            self._torch_center_y = torch.as_tensor(self._center_y_flat, dtype=torch.float32, device=device)
            self._torch_facade_offset_x = torch.as_tensor(
                self._facade_offset_x_by_rotation, dtype=torch.float32, device=device
            )
            self._torch_facade_offset_y = torch.as_tensor(
                self._facade_offset_y_by_rotation, dtype=torch.float32, device=device
            )
        return True

    def _compute_rotation_static_geometric_mask_no_obstacles(self) -> np.ndarray:
        """
        Compute boundary-only geometric mask for rotation-enabled no-obstacle case.
        """
        if self.scene.has_boundary() or self.scene.has_cutouts():
            return self._compute_rotation_static_geometric_mask_with_scene_mask()

        if self._center_x_flat is None or self._center_y_flat is None:
            self._init_sunlight_feasibility_cache()
        half_w = BUILDING_WIDTH / 2.0
        half_d = BUILDING_DEPTH / 2.0
        epsilon = 0.5
        mask = np.zeros((self.num_rotations, self.num_positions), dtype=bool)
        for rotation_idx in range(self.num_rotations):
            cos_r = float(self._rotation_cos[rotation_idx])
            sin_r = float(self._rotation_sin[rotation_idx])
            extent_x = abs(cos_r) * half_w + abs(sin_r) * half_d
            extent_y = abs(sin_r) * half_w + abs(cos_r) * half_d
            valid = (
                (self._center_x_flat - extent_x >= -epsilon)
                & (self._center_x_flat + extent_x <= self.site_width + epsilon)
                & (self._center_y_flat - extent_y >= -epsilon)
                & (self._center_y_flat + extent_y <= self.site_height + epsilon)
            )
            mask[rotation_idx, :] = valid
        return mask.reshape(-1)

    def _compute_rotation_static_geometric_mask_with_obstacles(self) -> np.ndarray:
        """
        Compute exact static geometric mask for no-buildings state with fixed obstacles.

        Constraints covered:
        - boundary validity for each rotation
        - obstacle collision (exact OBB-vs-AABB SAT test)
        """
        if self.scene.has_boundary() or self.scene.has_cutouts():
            return self._compute_rotation_static_geometric_mask_with_scene_mask()

        if self._center_x_flat is None or self._center_y_flat is None:
            self._init_sunlight_feasibility_cache()
        half_w = BUILDING_WIDTH / 2.0
        half_d = BUILDING_DEPTH / 2.0
        epsilon = 0.5
        mask = np.zeros((self.num_rotations, self.num_positions), dtype=bool)

        has_obstacles = len(self.scene.obstacles) > 0
        for rotation_idx in range(self.num_rotations):
            cos_r = float(self._rotation_cos[rotation_idx])
            sin_r = float(self._rotation_sin[rotation_idx])
            abs_cos = abs(cos_r)
            abs_sin = abs(sin_r)
            extent_x = abs_cos * half_w + abs_sin * half_d
            extent_y = abs_sin * half_w + abs_cos * half_d
            valid = (
                (self._center_x_flat - extent_x >= -epsilon)
                & (self._center_x_flat + extent_x <= self.site_width + epsilon)
                & (self._center_y_flat - extent_y >= -epsilon)
                & (self._center_y_flat + extent_y <= self.site_height + epsilon)
            )
            if not has_obstacles:
                mask[rotation_idx, :] = valid
                continue

            # Exact SAT for candidate rotated rectangle vs axis-aligned obstacle.
            for obstacle in self.scene.obstacles:
                ox = float(obstacle.x)
                oy = float(obstacle.y)
                c = float(obstacle.width) / 2.0
                d = float(obstacle.depth) / 2.0

                dx = ox - self._center_x_flat
                dy = oy - self._center_y_flat

                t_a0 = dx * cos_r + dy * sin_r
                t_a1 = -dx * sin_r + dy * cos_r

                sep_a0 = np.abs(t_a0) > (half_w + c * abs_cos + d * abs_sin + 1e-6)
                sep_a1 = np.abs(t_a1) > (half_d + c * abs_sin + d * abs_cos + 1e-6)
                sep_b0 = np.abs(dx) > (c + half_w * abs_cos + half_d * abs_sin + 1e-6)
                sep_b1 = np.abs(dy) > (d + half_w * abs_sin + half_d * abs_cos + 1e-6)
                separated = sep_a0 | sep_a1 | sep_b0 | sep_b1
                overlap = ~separated
                valid &= ~overlap
                if not valid.any():
                    break

            mask[rotation_idx, :] = valid
        return mask.reshape(-1)

    def _compute_rotation_static_geometric_mask_with_scene_mask(self) -> np.ndarray:
        """Compute rotation static mask exactly for scenes with polygon masks."""
        if self._center_x_flat is None or self._center_y_flat is None:
            self._init_sunlight_feasibility_cache()

        cache_key = self._get_static_scene_geometry_cache_key()
        cached_mask = _SCENE_MASK_STATIC_GEOMETRY_CACHE.get(cache_key)
        if cached_mask is not None:
            return cached_mask.copy()

        mask = np.zeros((self.num_rotations, self.num_positions), dtype=bool)
        center_x = self._center_x_flat.astype(int)
        center_y = self._center_y_flat.astype(int)

        for rotation_idx, rotation_deg in enumerate(self.rotation_angles):
            for position_idx, (x, y) in enumerate(zip(center_x, center_y)):
                is_valid, _ = self._check_placement_validity(
                    int(x),
                    int(y),
                    float(rotation_deg),
                )
                mask[rotation_idx, position_idx] = is_valid

        flattened_mask = mask.reshape(-1)
        _SCENE_MASK_STATIC_GEOMETRY_CACHE[cache_key] = flattened_mask.copy()
        return flattened_mask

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
        if not hasattr(self, '_deferred_mask_needs_update'):
            self._deferred_mask_needs_update = False
        if not hasattr(self, '_deferred_prev_sunlight_duration_grid'):
            self._deferred_prev_sunlight_duration_grid = None

        # Rotation support is intentionally removed; restore fixed zero-rotation state.
        self.rotation_enabled = False
        self.rotation_min_deg = 0.0
        self.rotation_max_deg = 0.0
        self.rotation_step_deg = 1.0
        self.rotation_default_deg = 0.0
        self.rotation_angles = [0.0]
        self.num_rotations = 1
        self.rotation_index_map = {0.0: 0}
        self.default_rotation_index = 0
        if not hasattr(self, 'num_positions'):
            self.num_positions = self.num_valid_x * self.num_valid_y
        if not hasattr(self, 'total_actions'):
            self.total_actions = self.num_positions
        self.rotation_allowed_mask = np.ones(self.total_actions, dtype=bool)
        if (
            not hasattr(self, '_facade_offsets')
            or self._facade_offsets is None
            or not hasattr(self, '_center_x_grid')
            or self._center_x_grid is None
            or not hasattr(self, '_facade_linear_index_cache')
            or not hasattr(self, '_sunlight_mask_buffer')
            or self._sunlight_mask_buffer is None
            or self._sunlight_mask_buffer.shape != (self.total_actions,)
        ):
            self._init_sunlight_feasibility_cache()

        # Ensure action space matches total_actions
        if not hasattr(self, 'action_space') or getattr(self.action_space, 'n', None) != self.total_actions:
            self.action_space = spaces.Discrete(self.total_actions)
        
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
    ) -> Tuple[ObservationType, Dict[str, Any]]:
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
        self._deferred_mask_needs_update = False
        self._deferred_prev_sunlight_duration_grid = None

        # Geometric stage first (used to filter expensive sunlight candidate evaluation).
        geometric_mask = self._compute_geometric_mask_1d()
        self._geometric_mask_cached = geometric_mask.copy()
        
        # Run initial simulation (no buildings) and compute sunlight feasibility.
        # Skip when no obstacles — 0 buildings + 0 obstacles = full sunlight everywhere.
        if not self.use_mock_simulation and self.simulator is not None:
            if len(self.scene.obstacles) > 0:
                self.sunlight_sim_result = self.simulator.run_simulation([])
                self.sunlight_duration_grid = self._build_sunlight_grid(self.sunlight_sim_result)
                self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask_from_grid(
                    self.sunlight_duration_grid,
                    geometric_mask=geometric_mask,
                )
                self.sunlight_grid = np.clip(self.sunlight_duration_grid / 480.0, 0.0, 1.0)
            else:
                self.sunlight_sim_result = {'sunlight_grid': np.full(
                    (self.site_height, self.site_width), 480.0, dtype=np.float32)}
                self.sunlight_duration_grid = self.sunlight_sim_result['sunlight_grid']
                self.sunlight_feasibility_mask = np.ones(self.total_actions, dtype=bool)
                self.sunlight_grid = np.ones((self.site_height, self.site_width), dtype=np.float32)
        elif not self.use_mock_simulation and self.simulator is None:
            # Fallback if simulator failed to initialize
            import sys
            print("Warning: Simulator is None, falling back to mock mode for this reset", file=sys.stderr)
            self.sunlight_sim_result = {'simulate_point': [], 'time': []}
            self.sunlight_duration_grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
            self.sunlight_feasibility_mask = np.ones(self.total_actions, dtype=bool)
        else:
            # Mock mode: all positions are sunlight-feasible
            self.sunlight_sim_result = {'simulate_point': [], 'time': []}
            self.sunlight_duration_grid = np.zeros((self.site_height, self.site_width), dtype=np.float32)
            self.sunlight_feasibility_mask = np.ones(self.total_actions, dtype=bool)
        
        # Compute combined action mask: geometric AND sunlight AND rotation availability
        self.valid_mask = self._build_valid_mask_from_geometric_mask(geometric_mask)
        self.action_mask_1d = (
            geometric_mask
            & self.sunlight_feasibility_mask
            & self.rotation_allowed_mask
        )
        self.initial_valid_count = int(np.sum(self.action_mask_1d))
        geometric_valid_count = int(np.sum(geometric_mask))
        
        # Initialize reward tracking for new episode
        self._previous_valid_count = self.initial_valid_count
        self.consecutive_failures = 0
        self._no_valid_actions_state = False  # Reset terminal state flag
        # Note: _historical_best and _ema_buildings persist across episodes
        
        observation = self._get_observation()
        info = {
            'num_buildings': 0,
            'valid_actions_remaining': self.initial_valid_count,
            'geometric_valid_actions': geometric_valid_count,
            'remain': 1.0,
            'action_mask': self.action_mask_1d,  # For MaskablePPO
            'scene_name': self.scene.name,
            'num_obstacles': len(self.scene.obstacles),
        }
        
        return observation, info
    
    def step(self, action: int) -> Tuple[ObservationType, float, bool, bool, Dict[str, Any]]:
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
            action: Discrete action index (0 to total_actions - 1)
        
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
        
        # Decode action to (x, y, rotation) coordinates
        x, y, rotation_deg = self._action_to_coords(action)
        
        # With action masking, both geometric and sunlight constraints should pass.
        # These checks are safety fallbacks in case masking fails.
        is_geom_valid, failure_reason = self._check_placement_validity(x, y, rotation_deg)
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
            sunlight_valid = self._check_sunlight_requirement(x, y, rotation_deg)
            
            if sunlight_valid:
                # Valid placement - update state
                self._place_building(x, y, rotation_deg)
                self.invalid_history.append(False)
                placement_valid = True
                info = {
                    'placement_valid': True,
                    'building_center': (x, y),
                    'rotation_deg': rotation_deg,
                    'num_buildings': len(self.buildings)
                }
                
                # After valid placement: run new simulation and update sunlight mask
                if not self.use_mock_simulation and self.simulator is not None:
                    self.sunlight_sim_result = self.simulator.run_simulation(self.buildings)
                    prev_grid = self.sunlight_duration_grid
                    self.sunlight_duration_grid = self._build_sunlight_grid(self.sunlight_sim_result)
                    # Two-stage exact pipeline: geometric survivors first, then sunlight.
                    geometric_mask = self._incremental_geometric_update_with_new_building(
                        self.buildings[-1]
                    )
                    self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask_delta(
                        self.sunlight_duration_grid,
                        old_grid=prev_grid,
                        geometric_mask=geometric_mask,
                    )
                else:
                    geometric_mask = self._incremental_geometric_update_with_new_building(
                        self.buildings[-1]
                    )
            else:
                # Sunlight constraint violated - update mask to prevent retry
                self.invalid_history.append(True)
                
                # Mark this position as sunlight-infeasible to prevent repeated attempts
                action_idx = self._coords_to_action(x, y, rotation_deg)
                self.sunlight_feasibility_mask[action_idx] = False
                
                info = {
                    'placement_valid': False,
                    'failure_reason': 'insufficient_sunlight',
                    'num_buildings': len(self.buildings),
                }
        
        # Update combined action mask: geometric AND sunlight AND rotation availability
        if placement_valid:
            geometric_mask = self._geometric_mask_cached
        elif self._geometric_mask_cached is not None:
            geometric_mask = self._geometric_mask_cached
        else:
            geometric_mask = self._compute_geometric_mask_1d()
            self._geometric_mask_cached = geometric_mask.copy()
        self.valid_mask = self._build_valid_mask_from_geometric_mask(geometric_mask)
        self.action_mask_1d = (
            geometric_mask
            & self.sunlight_feasibility_mask
            & self.rotation_allowed_mask
        )
        
        # Compute remain ratio based on combined mask
        current_valid_count = int(np.sum(self.action_mask_1d))
        geometric_valid_count = int(np.sum(geometric_mask))
        remain = current_valid_count / max(self.initial_valid_count, 1)
        
        # Compute step reward using enhanced reward function
        reward = self._compute_step_reward(placement_valid)
        
        info['valid_actions_remaining'] = current_valid_count
        info['geometric_valid_actions'] = geometric_valid_count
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
        geometric_valid_count = int(np.sum(geometric_mask))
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
        Compute reward for a single step.

        Returns:
            Step reward value
        """
        if not placement_valid:
            self.consecutive_failures += 1
            # Small penalty for invalid placement
            return -0.1
        
        # Reset failure counter on success
        self.consecutive_failures = 0
        
        # Base reward: a single dominant signal for each valid placement.
        reward = self.valid_reward
        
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
            
            reward += self.efficiency_bonus_scale * efficiency_bonus
        
        # Progressive multiplier: later buildings are harder and more valuable
        # Buildings 10+ get a scaling bonus
        if num_buildings >= 10:
            progressive_bonus = 0.1 * (num_buildings - 9)  # +0.1 at 10, +0.2 at 11, etc.
            reward += self.progressive_bonus_scale * min(progressive_bonus, 1.0)
        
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
        
        for (bx, by, _rot) in self.buildings:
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
            for (bx, by, _rot) in self.buildings:
                # Lower y (more south) = better sunlight exposure
                position_score = 1.0 - (by / self.site_height)
                total_score += position_score
            return total_score / len(self.buildings)
        
        # Real simulation: use the sunlight duration at each building's south facade
        if self.sunlight_sim_result is None:
            return 0.5  # Default if no simulation data
        
        # Use cached grid to avoid repeated list->grid reconstruction in hot paths.
        grid = self._get_sunlight_duration_grid()
        
        total_sunlight = 0.0
        max_possible_sunlight = 480.0  # Max daylight from config (8 hours)
        
        for (bx, by, brot) in self.buildings:
            sample_x, sample_y = self._get_south_facade_samples(bx, by, brot)
            facade_sunlight = grid[sample_y, sample_x]
            
            if facade_sunlight.size > 0:
                min_facade_sunlight = float(np.min(facade_sunlight))
                normalized = min(1.0, min_facade_sunlight / max_possible_sunlight)
                total_sunlight += normalized
            else:
                total_sunlight += 0.5
        
        return total_sunlight / len(self.buildings)
    
    def compute_layout_quality(self) -> Tuple[float, Dict[str, float]]:
        """
        Compute an overall layout quality score for evaluation and visualization.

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

        Args:
            termination_reason: Why the episode ended

        Returns:
            Terminal reward value
        """
        num_buildings = len(self.buildings)

        # Curriculum-based bonuses are added by EpisodeMonitorEnv.
        # Base terminal count reward stays configurable so the wrapper can own
        # curriculum shaping without double-counting by default.
        terminal_reward = num_buildings * self.terminal_reward_scale
        
        return terminal_reward
    
    def _normalize_rotation_deg(self, rotation_deg: float) -> float:
        """Normalize rotation angle for consistent lookup keys."""
        return float(round(rotation_deg, 6))
    
    def _build_rotation_angles(
        self,
        min_deg: float,
        max_deg: float,
        step_deg: float,
    ) -> List[float]:
        """
        Build the list of discretized rotation angles (inclusive endpoints).
        
        Args:
            min_deg: Minimum rotation angle (inclusive)
            max_deg: Maximum rotation angle (inclusive)
            step_deg: Step size in degrees
        
        Returns:
            List of rotation angles in degrees
        """
        if step_deg <= 0:
            raise ValueError("rotation_step_deg must be > 0")
        if max_deg < min_deg:
            raise ValueError("rotation_max_deg must be >= rotation_min_deg")
        
        steps = int(round((max_deg - min_deg) / step_deg))
        angles = [min_deg + i * step_deg for i in range(steps + 1)]
        return [self._normalize_rotation_deg(angle) for angle in angles]
    
    def _get_rotation_index(self, rotation_deg: float) -> int:
        """
        Get rotation index for a given angle.
        
        Args:
            rotation_deg: Rotation angle in degrees
        
        Returns:
            Rotation index in self.rotation_angles
        """
        normalized = self._normalize_rotation_deg(rotation_deg)
        if normalized not in self.rotation_index_map:
            raise ValueError(f"Rotation angle {rotation_deg} is not in rotation_angles")
        return self.rotation_index_map[normalized]
    
    def _build_rotation_allowed_mask(self) -> np.ndarray:
        """
        Build a mask that enables only allowed rotation actions.
        
        Returns:
            1D boolean mask of length total_actions
        """
        allowed = np.zeros(self.total_actions, dtype=bool)
        if self.num_rotations == 0:
            return allowed
        if self.rotation_enabled:
            allowed[:] = True
            return allowed
        
        start_idx = self.default_rotation_index * self.num_positions
        allowed[start_idx:start_idx + self.num_positions] = True
        return allowed
    
    def _action_to_coords(self, action: int) -> Tuple[int, int, float]:
        """
        Convert discrete action index to (x, y, rotation) coordinates.
        
        Args:
            action: Discrete action index
        
        Returns:
            (x, y, rotation_deg) building center coordinates and rotation
        """
        rotation_idx = action // self.num_positions
        position_idx = action % self.num_positions
        x = (position_idx % self.num_valid_x) + self.valid_x_min
        y = (position_idx // self.num_valid_x) + self.valid_y_min
        rotation_deg = self.rotation_angles[rotation_idx]
        return x, y, rotation_deg
    
    def _coords_to_action(self, x: int, y: int, rotation_deg: float) -> int:
        """
        Convert (x, y, rotation) coordinates to discrete action index.
        
        Args:
            x: X coordinate (East-West)
            y: Y coordinate (North-South)
            rotation_deg: Rotation angle in degrees
        
        Returns:
            Discrete action index
        """
        rotation_idx = self._get_rotation_index(rotation_deg)
        position_idx = (y - self.valid_y_min) * self.num_valid_x + (x - self.valid_x_min)
        return rotation_idx * self.num_positions + position_idx
    
    def _get_rotated_corners(
        self,
        x: float,
        y: float,
        rotation_deg: float,
    ) -> np.ndarray:
        """
        Get the 2D corners of a rotated building footprint.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            rotation_deg: Rotation angle in degrees (CCW)
        
        Returns:
            (4, 2) array of corners in world coordinates
        """
        half_w = BUILDING_WIDTH / 2.0
        half_d = BUILDING_DEPTH / 2.0
        corners = np.array([
            [-half_w, -half_d],
            [half_w, -half_d],
            [half_w, half_d],
            [-half_w, half_d],
        ], dtype=np.float32)
        
        if rotation_deg != 0.0:
            rad = math.radians(rotation_deg)
            cos_r = math.cos(rad)
            sin_r = math.sin(rad)
            rot = np.array([
                [cos_r, -sin_r],
                [sin_r, cos_r],
            ], dtype=np.float32)
            corners = corners @ rot.T
        
        corners[:, 0] += float(x)
        corners[:, 1] += float(y)
        return corners
    
    def _get_obstacle_corners(self, obstacle: Obstacle) -> np.ndarray:
        """Get axis-aligned corners for an obstacle."""
        half_w = obstacle.width / 2.0
        half_d = obstacle.depth / 2.0
        return np.array([
            [obstacle.x - half_w, obstacle.y - half_d],
            [obstacle.x + half_w, obstacle.y - half_d],
            [obstacle.x + half_w, obstacle.y + half_d],
            [obstacle.x - half_w, obstacle.y + half_d],
        ], dtype=np.float32)
    
    def _compute_aabb(self, corners: np.ndarray) -> Tuple[float, float, float, float]:
        """Compute axis-aligned bounding box from corners."""
        min_x = float(np.min(corners[:, 0]))
        max_x = float(np.max(corners[:, 0]))
        min_y = float(np.min(corners[:, 1]))
        max_y = float(np.max(corners[:, 1]))
        return min_x, max_x, min_y, max_y

    def _polygon_path(self, corners: np.ndarray) -> MplPath:
        """Create a closed matplotlib path from polygon corners."""
        closed_corners = np.vstack([corners, corners[0]]).astype(np.float32)
        codes = (
            [MplPath.MOVETO]
            + [MplPath.LINETO] * (len(closed_corners) - 2)
            + [MplPath.CLOSEPOLY]
        )
        return MplPath(closed_corners, codes)

    def _footprint_within_scene_mask(self, corners: np.ndarray) -> bool:
        """Return True if the footprint stays inside the scene buildable mask."""
        if not (self.scene.has_boundary() or self.scene.has_cutouts()):
            return True

        scene_mask = self.scene.get_buildable_mask()
        min_x, max_x, min_y, max_y = self._compute_aabb(corners)
        x_min = max(0, int(math.floor(min_x)))
        x_max = min(self.site_width - 1, int(math.ceil(max_x)))
        y_min = max(0, int(math.floor(min_y)))
        y_max = min(self.site_height - 1, int(math.ceil(max_y)))

        xs = np.arange(x_min, x_max + 1)
        ys = np.arange(y_min, y_max + 1)
        xx, yy = np.meshgrid(xs, ys)
        points = np.column_stack([xx.ravel(), yy.ravel()])

        inside_footprint = self._polygon_path(corners).contains_points(points).reshape(
            y_max - y_min + 1,
            x_max - x_min + 1,
        )
        if not np.any(inside_footprint):
            return False

        return bool(
            np.all(
                scene_mask[y_min:y_max + 1, x_min:x_max + 1][inside_footprint]
            )
        )

    def _get_static_scene_geometry_cache_key(self) -> Tuple[Any, ...]:
        """Build a stable cache key for exact no-buildings scene-mask geometry."""
        resolved_scene_path = (
            str(Path(self.scene_path).resolve()) if self.scene_path is not None else None
        )
        boundary_signature = (
            tuple((float(x), float(y)) for x, y in self.scene.boundary)
            if self.scene.boundary is not None
            else None
        )
        cutout_signature = tuple(
            tuple((float(x), float(y)) for x, y in cutout)
            for cutout in self.scene.cutouts
        )
        obstacle_signature = tuple(
            (
                str(obstacle.name),
                int(obstacle.x),
                int(obstacle.y),
                float(obstacle.width),
                float(obstacle.depth),
                float(obstacle.height),
            )
            for obstacle in self.scene.obstacles
        )
        return (
            resolved_scene_path,
            boundary_signature,
            cutout_signature,
            obstacle_signature,
            int(self.site_width),
            int(self.site_height),
            int(self.valid_x_min),
            int(self.valid_y_min),
            int(self.num_valid_x),
            int(self.num_valid_y),
            tuple(float(angle) for angle in self.rotation_angles),
        )

    def _get_static_scene_center_mask(self) -> np.ndarray:
        """Return the static footprint-safe center mask for the current scene."""
        buildable_mask = self.scene.get_buildable_mask()
        kernel = np.ones((BUILDING_DEPTH + 1, BUILDING_WIDTH), dtype=bool)
        return binary_erosion(buildable_mask, structure=kernel)
    
    def _interval_gap(
        self,
        min_a: float,
        max_a: float,
        min_b: float,
        max_b: float,
    ) -> float:
        """Compute non-negative gap between two 1D intervals."""
        return max(min_b - max_a, min_a - max_b, 0.0)

    def _get_extreme_vertex_index(
        self,
        corners: np.ndarray,
        axis_index: int,
        use_max: bool,
        tie_axis_index: int,
        tie_use_max: bool,
    ) -> int:
        """Get index of extreme vertex with deterministic tie-break."""
        best_idx = 0
        best_value = float(corners[0][axis_index])
        best_tie = float(corners[0][tie_axis_index])
        for i in range(1, len(corners)):
            value = float(corners[i][axis_index])
            tie_value = float(corners[i][tie_axis_index])
            if use_max:
                better = value > best_value
                tie_better = tie_value > best_tie if tie_use_max else tie_value < best_tie
                if better or (value == best_value and tie_better):
                    best_value = value
                    best_tie = tie_value
                    best_idx = i
            else:
                better = value < best_value
                tie_better = tie_value > best_tie if tie_use_max else tie_value < best_tie
                if better or (value == best_value and tie_better):
                    best_value = value
                    best_tie = tie_value
                    best_idx = i
        return best_idx

    def _get_chain_between_indices(
        self,
        corners: np.ndarray,
        start_idx: int,
        end_idx: int,
        forward: bool,
    ) -> np.ndarray:
        """Get polygon chain between indices (inclusive)."""
        n = len(corners)
        indices = []
        idx = start_idx
        while True:
            indices.append(idx)
            if idx == end_idx:
                break
            idx = (idx + (1 if forward else -1)) % n
        return corners[np.array(indices, dtype=int)]

    def _get_north_south_chains(self, corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (north_chain, south_chain) between west/east extremes."""
        west_idx = self._get_extreme_vertex_index(
            corners, axis_index=0, use_max=False, tie_axis_index=1, tie_use_max=False
        )
        east_idx = self._get_extreme_vertex_index(
            corners, axis_index=0, use_max=True, tie_axis_index=1, tie_use_max=True
        )
        chain_a = self._get_chain_between_indices(corners, west_idx, east_idx, forward=True)
        chain_b = self._get_chain_between_indices(corners, west_idx, east_idx, forward=False)
        avg_y_a = float(np.mean(chain_a[:, 1]))
        avg_y_b = float(np.mean(chain_b[:, 1]))
        if avg_y_a >= avg_y_b:
            return chain_a, chain_b
        return chain_b, chain_a

    def _get_east_west_chains(self, corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (east_chain, west_chain) between south/north extremes."""
        south_idx = self._get_extreme_vertex_index(
            corners, axis_index=1, use_max=False, tie_axis_index=0, tie_use_max=False
        )
        north_idx = self._get_extreme_vertex_index(
            corners, axis_index=1, use_max=True, tie_axis_index=0, tie_use_max=True
        )
        chain_a = self._get_chain_between_indices(corners, south_idx, north_idx, forward=True)
        chain_b = self._get_chain_between_indices(corners, south_idx, north_idx, forward=False)
        avg_x_a = float(np.mean(chain_a[:, 0]))
        avg_x_b = float(np.mean(chain_b[:, 0]))
        if avg_x_a >= avg_x_b:
            return chain_a, chain_b
        return chain_b, chain_a

    def _build_extruded_band(
        self,
        polyline: np.ndarray,
        offset_vec: np.ndarray,
    ) -> np.ndarray:
        """Create a band polygon between a polyline and its shifted copy."""
        shifted = polyline + offset_vec
        return np.vstack([polyline, shifted[::-1]]).astype(np.float32)

    def _cross_2d(self, a: np.ndarray, b: np.ndarray) -> float:
        """2D cross product of vectors a and b."""
        return float(a[0] * b[1] - a[1] * b[0])

    def _point_to_segment_distance(
        self,
        p: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
    ) -> float:
        """Distance from point p to segment ab."""
        ab = b - a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 == 0.0:
            return float(np.linalg.norm(p - a))
        t = float(np.dot(p - a, ab) / ab_len2)
        t = max(0.0, min(1.0, t))
        projection = a + t * ab
        return float(np.linalg.norm(p - projection))

    def _segments_intersect(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
        epsilon: float = 1e-9,
    ) -> bool:
        """Check if two line segments intersect."""
        def orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            return self._cross_2d(b - a, c - a)

        def on_segment(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
            return (
                min(a[0], b[0]) - epsilon <= c[0] <= max(a[0], b[0]) + epsilon
                and min(a[1], b[1]) - epsilon <= c[1] <= max(a[1], b[1]) + epsilon
            )

        o1 = orientation(p1, p2, q1)
        o2 = orientation(p1, p2, q2)
        o3 = orientation(q1, q2, p1)
        o4 = orientation(q1, q2, p2)

        if abs(o1) <= epsilon and on_segment(p1, p2, q1):
            return True
        if abs(o2) <= epsilon and on_segment(p1, p2, q2):
            return True
        if abs(o3) <= epsilon and on_segment(q1, q2, p1):
            return True
        if abs(o4) <= epsilon and on_segment(q1, q2, p2):
            return True

        return (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0)

    def _segment_distance(
        self,
        a1: np.ndarray,
        a2: np.ndarray,
        b1: np.ndarray,
        b2: np.ndarray,
    ) -> float:
        """Compute minimum distance between two segments."""
        if self._segments_intersect(a1, a2, b1, b2):
            return 0.0
        d1 = self._point_to_segment_distance(a1, b1, b2)
        d2 = self._point_to_segment_distance(a2, b1, b2)
        d3 = self._point_to_segment_distance(b1, a1, a2)
        d4 = self._point_to_segment_distance(b2, a1, a2)
        return min(d1, d2, d3, d4)

    def _min_distance_between_polygons(
        self,
        poly_a: np.ndarray,
        poly_b: np.ndarray,
    ) -> float:
        """Compute minimum distance between polygon edges."""
        if self._polygons_overlap(poly_a, poly_b):
            return 0.0
        min_dist = float("inf")
        for i in range(len(poly_a)):
            a1 = poly_a[i]
            a2 = poly_a[(i + 1) % len(poly_a)]
            for j in range(len(poly_b)):
                b1 = poly_b[j]
                b2 = poly_b[(j + 1) % len(poly_b)]
                dist = self._segment_distance(a1, a2, b1, b2)
                if dist < min_dist:
                    min_dist = dist
        return min_dist
    
    def _polygons_overlap(self, poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
        """
        Check overlap between two convex polygons using SAT.
        
        Args:
            poly_a: (N, 2) array of polygon A vertices
            poly_b: (M, 2) array of polygon B vertices
        
        Returns:
            True if polygons overlap, False otherwise
        """
        axes = []
        for poly in (poly_a, poly_b):
            for i in range(len(poly)):
                p1 = poly[i]
                p2 = poly[(i + 1) % len(poly)]
                edge = p2 - p1
                axis = np.array([-edge[1], edge[0]], dtype=np.float32)
                norm = np.linalg.norm(axis)
                if norm > 0:
                    axis = axis / norm
                axes.append(axis)
        
        for axis in axes:
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False
        
        return True

    # ==================================================================
    # Vectorized batch geometric checks (rotation-enabled fast path)
    # ==================================================================

    @staticmethod
    def _batch_sat_overlap(
        candidate_corners: np.ndarray,
        candidate_axes: np.ndarray,
        ref_corners: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorized SAT overlap check for N candidate rectangles vs 1 polygon.

        Args:
            candidate_corners: (N, 4, 2)
            candidate_axes: (2, 2) edge normals shared by all candidates
            ref_corners: (V, 2) single reference polygon

        Returns:
            (N,) bool — True where candidate overlaps the reference polygon.
        """
        n = candidate_corners.shape[0]

        ref_edges = np.roll(ref_corners, -1, axis=0) - ref_corners
        ref_norms = np.linalg.norm(ref_edges, axis=1, keepdims=True)
        ref_norms = np.where(ref_norms > 0, ref_norms, 1.0)
        ref_axes = np.stack([-ref_edges[:, 1], ref_edges[:, 0]], axis=1) / ref_norms

        all_axes = np.concatenate([candidate_axes, ref_axes], axis=0)
        n_axes = all_axes.shape[0]

        proj_c_all = np.einsum('nvi,ai->anv', candidate_corners, all_axes)
        c_min = proj_c_all.min(axis=2)
        c_max = proj_c_all.max(axis=2)

        proj_r_all = ref_corners @ all_axes.T
        r_min = proj_r_all.min(axis=0)
        r_max = proj_r_all.max(axis=0)

        separated = np.zeros(n, dtype=bool)
        for ai in range(n_axes):
            separated |= (c_max[ai] < r_min[ai]) | (c_min[ai] > r_max[ai])

        return ~separated

    @staticmethod
    def _batch_point_to_segment_dist(
        px: np.ndarray,
        py: np.ndarray,
        ax: float, ay: float,
        bx: float, by: float,
    ) -> np.ndarray:
        """
        Vectorized point-to-segment distance for N points vs 1 segment.

        Args:
            px, py: (N,) point coordinates
            ax, ay, bx, by: segment endpoint scalars

        Returns:
            (N,) distances
        """
        abx = bx - ax
        aby = by - ay
        ab_len2 = abx * abx + aby * aby
        if ab_len2 == 0.0:
            return np.sqrt((px - ax) ** 2 + (py - ay) ** 2)
        apx = px - ax
        apy = py - ay
        t = np.clip((apx * abx + apy * aby) / ab_len2, 0.0, 1.0)
        proj_x = ax + t * abx
        proj_y = ay + t * aby
        return np.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)

    @staticmethod
    def _batch_segments_intersect(
        p1x: np.ndarray, p1y: np.ndarray,
        p2x: np.ndarray, p2y: np.ndarray,
        q1x: float, q1y: float,
        q2x: float, q2y: float,
        epsilon: float = 1e-9,
    ) -> np.ndarray:
        """Vectorized segment-segment intersection for N segments vs 1 segment."""
        d1x = p2x - p1x
        d1y = p2y - p1y
        d2x = q2x - q1x
        d2y = q2y - q1y

        o1 = d1x * (q1y - p1y) - d1y * (q1x - p1x)
        o2 = d1x * (q2y - p1y) - d1y * (q2x - p1x)
        o3 = d2x * (p1y - q1y) - d2y * (p1x - q1x)
        o4 = d2x * (p2y - q1y) - d2y * (p2x - q1x)

        def on_seg_x(a, b, c):
            return (np.minimum(a, b) - epsilon <= c) & (c <= np.maximum(a, b) + epsilon)

        def on_seg(ax, ay, bx, by, cx, cy):
            return on_seg_x(ax, bx, cx) & on_seg_x(ay, by, cy)

        col1 = (np.abs(o1) <= epsilon) & on_seg(p1x, p1y, p2x, p2y, q1x, q1y)
        col2 = (np.abs(o2) <= epsilon) & on_seg(p1x, p1y, p2x, p2y, q2x, q2y)
        col3 = (np.abs(o3) <= epsilon) & on_seg(q1x, q1y, q2x, q2y, p1x, p1y)
        col4 = (np.abs(o4) <= epsilon) & on_seg(q1x, q1y, q2x, q2y, p2x, p2y)
        proper = ((o1 > 0) != (o2 > 0)) & ((o3 > 0) != (o4 > 0))

        return col1 | col2 | col3 | col4 | proper

    @staticmethod
    def _batch_segment_distance(
        a1x: np.ndarray, a1y: np.ndarray,
        a2x: np.ndarray, a2y: np.ndarray,
        b1x: float, b1y: float,
        b2x: float, b2y: float,
    ) -> np.ndarray:
        """Vectorized min distance between N segments (a1-a2) and 1 segment (b1-b2)."""
        intersects = BuildingLayoutEnv._batch_segments_intersect(
            a1x, a1y, a2x, a2y, b1x, b1y, b2x, b2y
        )
        d1 = BuildingLayoutEnv._batch_point_to_segment_dist(a1x, a1y, b1x, b1y, b2x, b2y)
        d2 = BuildingLayoutEnv._batch_point_to_segment_dist(a2x, a2y, b1x, b1y, b2x, b2y)

        abx_c = a2x - a1x
        aby_c = a2y - a1y
        ab_len2_c = abx_c * abx_c + aby_c * aby_c
        safe_len2 = np.where(ab_len2_c > 0, ab_len2_c, 1.0)

        def pt_to_cand_seg(px_s, py_s):
            apx_s = px_s - a1x
            apy_s = py_s - a1y
            t_s = np.clip((apx_s * abx_c + apy_s * aby_c) / safe_len2, 0.0, 1.0)
            prx = a1x + t_s * abx_c
            pry = a1y + t_s * aby_c
            return np.sqrt((px_s - prx) ** 2 + (py_s - pry) ** 2)

        d3 = pt_to_cand_seg(b1x, b1y)
        d4 = pt_to_cand_seg(b2x, b2y)

        dist = np.minimum(np.minimum(d1, d2), np.minimum(d3, d4))
        return np.where(intersects, 0.0, dist)

    @staticmethod
    def _batch_min_polygon_distance(
        candidate_corners: np.ndarray,
        ref_corners: np.ndarray,
        already_overlapping: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorized min polygon-polygon distance for N candidates vs 1 reference.

        Args:
            candidate_corners: (N, 4, 2)
            ref_corners: (4, 2)
            already_overlapping: (N,) bool — skip distance for these (set to 0)

        Returns:
            (N,) float distances (0.0 for overlapping pairs)
        """
        n = candidate_corners.shape[0]
        min_dist = np.full(n, np.inf, dtype=np.float64)
        min_dist[already_overlapping] = 0.0
        check = ~already_overlapping
        if not np.any(check):
            return min_dist

        cc = candidate_corners[check]
        nc = cc.shape[0]
        n_cand_edges = cc.shape[1]
        n_ref_edges = ref_corners.shape[0]

        running_min = np.full(nc, np.inf, dtype=np.float64)

        for ci in range(n_cand_edges):
            ci_next = (ci + 1) % n_cand_edges
            a1x = cc[:, ci, 0]
            a1y = cc[:, ci, 1]
            a2x = cc[:, ci_next, 0]
            a2y = cc[:, ci_next, 1]
            for ri in range(n_ref_edges):
                ri_next = (ri + 1) % n_ref_edges
                b1x = float(ref_corners[ri, 0])
                b1y = float(ref_corners[ri, 1])
                b2x = float(ref_corners[ri_next, 0])
                b2y = float(ref_corners[ri_next, 1])
                d = BuildingLayoutEnv._batch_segment_distance(
                    a1x, a1y, a2x, a2y, b1x, b1y, b2x, b2y
                )
                np.minimum(running_min, d, out=running_min)

        min_dist[check] = running_min
        return min_dist

    def _batch_violates_pairwise_spacing(
        self,
        candidate_centers: np.ndarray,
        rotation_idx: int,
        existing_corners: np.ndarray,
        existing_bands: Optional[list] = None,
    ) -> np.ndarray:
        """
        Vectorized pairwise spacing check for N candidates vs 1 existing building.

        Fast path:
            Use a single 4-axis SAT overlap against an inflated existing OBB
            (existing half extents are expanded by NS/EW spacing margins).

        Rescue path:
            If the fast path rejects a candidate, run the exact legacy
            polygon checks (building + 4 bands + corner distance) only on
            those rejected candidates to preserve strict parity.

        Args:
            candidate_centers: (N, 2)
            rotation_idx: index into self._corner_offsets_by_rotation
            existing_corners: (4, 2)
            existing_bands: [north_band, south_band, east_band, west_band]

        Returns:
            (N,) bool — True where candidate violates spacing constraints.
        """
        n = candidate_centers.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool)

        ex_center = np.mean(existing_corners, axis=0, dtype=np.float64)
        ex_cx = float(ex_center[0])
        ex_cy = float(ex_center[1])

        ex_axis_x = existing_corners[1] - existing_corners[0]
        ex_axis_y = existing_corners[3] - existing_corners[0]
        norm_x = float(np.linalg.norm(ex_axis_x))
        norm_y = float(np.linalg.norm(ex_axis_y))
        if norm_x == 0.0 or norm_y == 0.0:
            offsets = self._corner_offsets_by_rotation[rotation_idx]
            cand_corners = candidate_centers[:, None, :] + offsets[None, :, :]
            cand_axes = self._sat_axes_by_rotation[rotation_idx]
            invalid = self._batch_sat_overlap(cand_corners, cand_axes, existing_corners)
            if existing_bands is not None:
                for band_poly in existing_bands:
                    invalid |= self._batch_sat_overlap(cand_corners, cand_axes, band_poly)
            min_dists = self._batch_min_polygon_distance(
                cand_corners, existing_corners, invalid.copy()
            )
            invalid |= min_dists < MIN_SPACING_CORNER
            return invalid
        ex_axis_x = ex_axis_x / norm_x
        ex_axis_y = ex_axis_y / norm_y

        cand_axis_x = self._sat_axes_by_rotation[rotation_idx, 0]
        cand_axis_y = self._sat_axes_by_rotation[rotation_idx, 1]

        cand_hw = BUILDING_WIDTH * 0.5
        cand_hd = BUILDING_DEPTH * 0.5
        # Convert global EW/NS spacing margins into the existing building's
        # local axes so this broad phase remains a superset of band checks.
        ex_hw = (
            cand_hw
            + MIN_SPACING_EW * abs(float(ex_axis_x[0]))
            + MIN_SPACING_NS * abs(float(ex_axis_x[1]))
        )
        ex_hd = (
            cand_hd
            + MIN_SPACING_EW * abs(float(ex_axis_y[0]))
            + MIN_SPACING_NS * abs(float(ex_axis_y[1]))
        )

        dx = candidate_centers[:, 0] - ex_cx
        dy = candidate_centers[:, 1] - ex_cy

        dot_cx_exx = abs(float(cand_axis_x[0] * ex_axis_x[0] + cand_axis_x[1] * ex_axis_x[1]))
        dot_cy_exx = abs(float(cand_axis_y[0] * ex_axis_x[0] + cand_axis_y[1] * ex_axis_x[1]))
        dot_cx_exy = abs(float(cand_axis_x[0] * ex_axis_y[0] + cand_axis_x[1] * ex_axis_y[1]))
        dot_cy_exy = abs(float(cand_axis_y[0] * ex_axis_y[0] + cand_axis_y[1] * ex_axis_y[1]))

        dot_exx_cx = abs(float(ex_axis_x[0] * cand_axis_x[0] + ex_axis_x[1] * cand_axis_x[1]))
        dot_exy_cx = abs(float(ex_axis_y[0] * cand_axis_x[0] + ex_axis_y[1] * cand_axis_x[1]))
        dot_exx_cy = abs(float(ex_axis_x[0] * cand_axis_y[0] + ex_axis_x[1] * cand_axis_y[1]))
        dot_exy_cy = abs(float(ex_axis_y[0] * cand_axis_y[0] + ex_axis_y[1] * cand_axis_y[1]))

        t_exx = dx * ex_axis_x[0] + dy * ex_axis_x[1]
        t_exy = dx * ex_axis_y[0] + dy * ex_axis_y[1]
        t_cx = dx * cand_axis_x[0] + dy * cand_axis_x[1]
        t_cy = dx * cand_axis_y[0] + dy * cand_axis_y[1]

        r_cand_on_exx = cand_hw * dot_cx_exx + cand_hd * dot_cy_exx
        r_cand_on_exy = cand_hw * dot_cx_exy + cand_hd * dot_cy_exy
        r_exist_on_cx = ex_hw * dot_exx_cx + ex_hd * dot_exy_cx
        r_exist_on_cy = ex_hw * dot_exx_cy + ex_hd * dot_exy_cy

        sep1 = np.abs(t_exx) > (ex_hw + r_cand_on_exx)
        sep2 = np.abs(t_exy) > (ex_hd + r_cand_on_exy)
        sep3 = np.abs(t_cx) > (cand_hw + r_exist_on_cx)
        sep4 = np.abs(t_cy) > (cand_hd + r_exist_on_cy)

        fast_invalid = ~(sep1 | sep2 | sep3 | sep4)
        if existing_bands is None or not np.any(fast_invalid):
            return fast_invalid

        def rect_poly_sat_overlap(centers: np.ndarray, poly: np.ndarray) -> np.ndarray:
            """Exact SAT overlap for N identical rotated rectangles vs one polygon."""
            edges = np.roll(poly, -1, axis=0) - poly
            poly_axes = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
            axis_norms = np.linalg.norm(poly_axes, axis=1)
            valid_axes = axis_norms > 0.0
            if np.any(valid_axes):
                poly_axes = poly_axes[valid_axes] / axis_norms[valid_axes, None]
                axes = np.vstack([cand_axis_x[None, :], cand_axis_y[None, :], poly_axes])
            else:
                axes = np.vstack([cand_axis_x[None, :], cand_axis_y[None, :]])

            overlaps = np.ones(centers.shape[0], dtype=bool)
            for axis in axes:
                ax = float(axis[0])
                ay = float(axis[1])
                center_proj = centers[:, 0] * ax + centers[:, 1] * ay
                radius = (
                    cand_hw * abs(float(cand_axis_x[0] * ax + cand_axis_x[1] * ay))
                    + cand_hd * abs(float(cand_axis_y[0] * ax + cand_axis_y[1] * ay))
                )
                cand_min = center_proj - radius
                cand_max = center_proj + radius
                poly_proj = poly[:, 0] * ax + poly[:, 1] * ay
                poly_min = float(np.min(poly_proj))
                poly_max = float(np.max(poly_proj))
                overlaps &= (cand_max >= poly_min) & (poly_max >= cand_min)
                if not np.any(overlaps):
                    break
            return overlaps

        rescue_idx = np.where(fast_invalid)[0]
        rescue_centers = candidate_centers[rescue_idx]
        exact_invalid = rect_poly_sat_overlap(rescue_centers, existing_corners)
        for band_poly in existing_bands:
            exact_invalid |= rect_poly_sat_overlap(rescue_centers, band_poly)

        if np.any(~exact_invalid):
            survivors_idx = np.where(~exact_invalid)[0]
            offsets = self._corner_offsets_by_rotation[rotation_idx]
            survivors_corners = (
                rescue_centers[survivors_idx, None, :] + offsets[None, :, :]
            )
            min_dists = self._batch_min_polygon_distance(
                survivors_corners,
                existing_corners,
                np.zeros(survivors_corners.shape[0], dtype=bool),
            )
            exact_invalid[survivors_idx] |= min_dists < MIN_SPACING_CORNER

        invalid = fast_invalid.copy()
        invalid[rescue_idx] = exact_invalid
        return invalid

    def _violates_pairwise_spacing(
        self,
        candidate_corners: np.ndarray,
        existing_corners: np.ndarray,
    ) -> Optional[str]:
        """Return violation reason vs one existing building, or None when valid."""
        if self._polygons_overlap(candidate_corners, existing_corners):
            return "overlap"

        north_chain, south_chain = self._get_north_south_chains(existing_corners)
        north_band = self._build_extruded_band(
            north_chain,
            np.array([0.0, MIN_SPACING_NS], dtype=np.float32),
        )
        if self._polygons_overlap(candidate_corners, north_band):
            return "insufficient_ns_spacing"
        south_band = self._build_extruded_band(
            south_chain,
            np.array([0.0, -MIN_SPACING_NS], dtype=np.float32),
        )
        if self._polygons_overlap(candidate_corners, south_band):
            return "insufficient_ns_spacing"

        east_chain, west_chain = self._get_east_west_chains(existing_corners)
        east_band = self._build_extruded_band(
            east_chain,
            np.array([MIN_SPACING_EW, 0.0], dtype=np.float32),
        )
        if self._polygons_overlap(candidate_corners, east_band):
            return "insufficient_ew_spacing"
        west_band = self._build_extruded_band(
            west_chain,
            np.array([-MIN_SPACING_EW, 0.0], dtype=np.float32),
        )
        if self._polygons_overlap(candidate_corners, west_band):
            return "insufficient_ew_spacing"

        min_distance = self._min_distance_between_polygons(candidate_corners, existing_corners)
        if min_distance < MIN_SPACING_CORNER:
            return "insufficient_corner_spacing"
        return None
    
    def _check_placement_validity(
        self, 
        x: int, 
        y: int,
        rotation_deg: float,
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
            rotation_deg: Proposed rotation angle (degrees)
        
        Returns:
            (is_valid, failure_reason) tuple
        """
        # Compute rotated footprint corners and AABB for spacing checks
        corners = self._get_rotated_corners(x, y, rotation_deg)
        min_x, max_x, min_y, max_y = self._compute_aabb(corners)
        
        # 1. Boundary check (all corners must fit within site, allow half-cell tolerance)
        epsilon = 0.5
        if (
            min_x < -epsilon
            or max_x > self.site_width + epsilon
            or min_y < -epsilon
            or max_y > self.site_height + epsilon
        ):
            return False, 'out_of_bounds'
        
        # 1b. Scene mask check (outer boundary and inner cutouts)
        if not self._footprint_within_scene_mask(corners):
            return False, 'scene_mask_violation'

        # 2. Check against scene obstacles (SAT)
        for obstacle in self.scene.obstacles:
            obstacle_corners = self._get_obstacle_corners(obstacle)
            if self._polygons_overlap(corners, obstacle_corners):
                return False, 'obstacle_collision'
        
        # 3 & 4. Check against existing buildings
        for (ex, ey, er) in self.buildings:
            existing_corners = self._get_rotated_corners(ex, ey, er)
            violation = self._violates_pairwise_spacing(corners, existing_corners)
            if violation is not None:
                return False, violation
        
        return True, None
    
    def _check_sunlight_requirement(self, x: int, y: int, rotation_deg: float) -> bool:
        """
        Check if placing a building at (x, y) satisfies sunlight requirement.
        
        The new building AND all existing buildings must have adequate
        sunlight at their southern edges after placement.
        
        Args:
            x: Proposed building center X coordinate
            y: Proposed building center Y coordinate
            rotation_deg: Proposed rotation angle (degrees)
        
        Returns:
            True if sunlight requirement is satisfied for ALL buildings
        """
        if self.use_mock_simulation:
            # Mock mode: use simplified shadow approximation
            # Buildings cast shadows to the NORTH
            # Check if new building would be in shadow of existing buildings
            # And if new building would shadow existing buildings
            return self._mock_sunlight_check(x, y, rotation_deg)
        
        # Safety check: if simulator is None, fall back to mock check
        if self.simulator is None:
            return self._mock_sunlight_check(x, y, rotation_deg)
        
        # Create temporary building list with new building
        temp_buildings = self.buildings + [(x, y, rotation_deg)]
        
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
    
    def _mock_sunlight_check(self, x: int, y: int, rotation_deg: float) -> bool:
        """
        Simplified sunlight check for mock mode.
        
        Approximates shadow casting to the north.
        Buildings to the SOUTH cast shadows on buildings to the NORTH.
        
        Args:
            x: Proposed building center X coordinate
            y: Proposed building center Y coordinate
            rotation_deg: Proposed rotation angle (degrees)
        
        Returns:
            True if placement is likely sunlight-valid
        """
        # Shadow parameters (approximate)
        # At winter solstice, shadow length ≈ 2.0 × building height
        shadow_multiplier = 2.0
        shadow_length = BUILDING_HEIGHT * shadow_multiplier  # ~108m
        
        # Check 1: Would any existing building's shadow fall on this new building?
        new_south_y = y - BUILDING_DEPTH / 2
        for (ex, ey, _rot) in self.buildings:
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
        
        for (ex, ey, _rot) in self.buildings:
            existing_south_y = ey - BUILDING_DEPTH / 2
            
            # Check if existing building's southern edge would be in new building's shadow
            if new_north_y <= existing_south_y <= shadow_end_y:
                # Check E-W overlap
                if abs(x - ex) < BUILDING_WIDTH:
                    return False  # Existing building would be shadowed
        
        return True
    
    def _apply_building_to_grids(
        self,
        x: int,
        y: int,
        rotation_deg: float,
        occupied: bool,
    ) -> None:
        """
        Apply a building footprint to occupancy and height grids.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            rotation_deg: Rotation angle in degrees
            occupied: True to set occupancy, False to clear
        """
        corners = self._get_rotated_corners(x, y, rotation_deg)
        min_x, max_x, min_y, max_y = self._compute_aabb(corners)
        
        x_min = max(0, int(math.floor(min_x)))
        x_max = min(self.site_width - 1, int(math.ceil(max_x)))
        y_min = max(0, int(math.floor(min_y)))
        y_max = min(self.site_height - 1, int(math.ceil(max_y)))
        
        xs = np.arange(x_min, x_max + 1)
        ys = np.arange(y_min, y_max + 1)
        xv, yv = np.meshgrid(xs, ys)
        
        dx = xv - x
        dy = yv - y
        
        if rotation_deg != 0.0:
            rad = math.radians(rotation_deg)
            cos_r = math.cos(rad)
            sin_r = math.sin(rad)
            local_x = dx * cos_r + dy * sin_r
            local_y = -dx * sin_r + dy * cos_r
        else:
            local_x = dx
            local_y = dy
        
        half_w = BUILDING_WIDTH / 2.0
        half_d = BUILDING_DEPTH / 2.0
        inside = (np.abs(local_x) <= half_w) & (np.abs(local_y) <= half_d)
        
        value = 1.0 if occupied else 0.0
        height_value = BUILDING_HEIGHT / 100.0 if occupied else 0.0
        
        self.occupancy_grid[y_min:y_max + 1, x_min:x_max + 1][inside] = value
        self.height_grid[y_min:y_max + 1, x_min:x_max + 1][inside] = height_value
    
    def _place_building(self, x: int, y: int, rotation_deg: float) -> None:
        """
        Place a building at the given coordinates and update state.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            rotation_deg: Rotation angle in degrees
        """
        # Add to building list
        self.buildings.append((x, y, rotation_deg))
        
        # Update occupancy and height grids
        self._apply_building_to_grids(x, y, rotation_deg, occupied=True)
        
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
        if self.rotation_enabled:
            geometric_mask = self._compute_geometric_mask_1d()
            return self._build_valid_mask_from_geometric_mask(geometric_mask)
        
        mask = np.zeros((self.site_height, self.site_width), dtype=np.float32)
        
        # Start with all positions in valid range as valid
        mask[self.valid_y_min:self.valid_y_max+1, self.valid_x_min:self.valid_x_max+1] = 1.0

        # Apply static scene mask from polygon boundary and/or cutout polygons.
        if self.scene.has_boundary() or self.scene.has_cutouts():
            scene_center_mask = self._get_static_scene_center_mask().astype(np.float32)
            mask *= scene_center_mask
        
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
        for (ex, ey, _rot) in self.buildings:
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
    
    def _build_valid_mask_from_geometric_mask(self, geometric_mask: np.ndarray) -> np.ndarray:
        """
        Build a 2D valid mask from a 1D geometric action mask.
        
        Args:
            geometric_mask: 1D mask of length total_actions
        
        Returns:
            2D valid mask (site_height, site_width) with any-rotation validity
        """
        mask = np.zeros((self.site_height, self.site_width), dtype=np.float32)
        if geometric_mask.size == 0:
            return mask
        
        if self.num_rotations <= 1:
            valid_region = geometric_mask.reshape(self.num_valid_y, self.num_valid_x)
        else:
            reshaped = geometric_mask.reshape(self.num_rotations, self.num_valid_y, self.num_valid_x)
            valid_region = np.any(reshaped, axis=0)
        
        mask[
            self.valid_y_min:self.valid_y_max + 1,
            self.valid_x_min:self.valid_x_max + 1
        ] = valid_region.astype(np.float32)
        
        return mask

    def set_frontier_context(
        self,
        curriculum_target: Optional[int],
        best_buildings: Optional[int],
    ) -> None:
        """Store frontier statistics that should be exposed to the policy."""
        self._observation_curriculum_target = max(int(curriculum_target or 0), 0)
        self._observation_best_buildings = max(int(best_buildings or 0), 0)

    def _get_observation_target(self) -> int:
        """Return the reference target used to normalize frontier scalars."""
        candidates = [
            1,
            len(self.buildings),
            self._observation_curriculum_target,
            self._observation_best_buildings,
        ]
        if self.max_buildings is not None:
            candidates.append(int(self.max_buildings))
        return max(candidates)

    def _get_valid_actions_remaining_for_observation(self) -> int:
        """Return the current valid-action count without mutating env state."""
        if self._no_valid_actions_state:
            return 0
        if self.action_mask_1d is None:
            return self.initial_valid_count
        return int(np.count_nonzero(self.action_mask_1d))

    def _get_observation_scalars(self) -> np.ndarray:
        """Build normalized scalar context for the policy."""
        target = self._get_observation_target()
        num_buildings = len(self.buildings)
        valid_remaining = self._get_valid_actions_remaining_for_observation()
        valid_fraction = 0.0
        if self.initial_valid_count > 0:
            valid_fraction = valid_remaining / float(self.initial_valid_count)

        curriculum_target = self._observation_curriculum_target
        if curriculum_target <= 0:
            curriculum_target = num_buildings

        signed_gap = (curriculum_target - num_buildings) / float(target)
        at_frontier = float(num_buildings >= max(curriculum_target - 1, 0))

        return np.array(
            [
                min(num_buildings / float(target), 1.0),
                np.clip(valid_fraction, 0.0, 1.0),
                np.clip(signed_gap, -1.0, 1.0),
                at_frontier,
            ],
            dtype=np.float32,
        )

    def _get_observation(self) -> ObservationType:
        """
        Construct the observation dictionary.
        
        Returns:
            Observation dictionary with spatial maps and scalar frontier context
        """
        spatial_layers = (
            self.occupancy_grid,
            self.height_grid,
            self.sunlight_grid,
            self.valid_mask,
        )
        if self._observation_x_indices is None or self._observation_y_indices is None:
            spatial_observation = np.stack(spatial_layers, axis=0).astype(np.float32, copy=False)
        else:
            spatial_observation = np.stack(
                [
                    layer[np.ix_(self._observation_y_indices, self._observation_x_indices)]
                    for layer in spatial_layers
                ],
                axis=0,
            ).astype(np.float32, copy=False)

        if self.policy_observation_mode == POLICY_OBSERVATION_MODE_SPATIAL:
            return spatial_observation
        return {
            "spatial": spatial_observation,
            "scalars": self._get_observation_scalars(),
        }
    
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
        if sim_result is None:
            return np.zeros((self.site_height, self.site_width), dtype=np.float32)

        # Fast path for deferred batched simulation: full grid already provided.
        cached_grid = sim_result.get('sunlight_grid')
        if isinstance(cached_grid, np.ndarray):
            if cached_grid.shape != (self.site_height, self.site_width):
                raise ValueError(
                    f"sunlight_grid shape mismatch: {cached_grid.shape}, "
                    f"expected {(self.site_height, self.site_width)}"
                )
            return cached_grid.astype(np.float32, copy=False)

        # FIX: Default to 0.0 (insufficient sunlight) so unknown positions fail sunlight check.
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

    def _get_facade_indices(
        self,
        rotation_deg: float,
        cache_enabled: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return facade sample index tensors for the given rotation.

        Args:
            rotation_deg: Rotation angle in degrees
            cache_enabled: If True, cache computed indices for reuse
        """
        if self._facade_offsets is None or self._center_x_grid is None or self._center_y_grid is None:
            self._init_sunlight_feasibility_cache()

        key = self._normalize_rotation_deg(rotation_deg)
        if cache_enabled:
            cached = self._facade_index_cache.get(key)
            if cached is not None:
                return cached

        rotation_idx = self.rotation_index_map.get(key)
        if (
            rotation_idx is not None
            and self._facade_offset_x_by_rotation is not None
            and self._facade_offset_y_by_rotation is not None
        ):
            offset_x = self._facade_offset_x_by_rotation[rotation_idx]
            offset_y = self._facade_offset_y_by_rotation[rotation_idx]
        else:
            if rotation_deg != 0.0:
                rad = math.radians(rotation_deg)
                cos_r = math.cos(rad)
                sin_r = math.sin(rad)
            else:
                cos_r = 1.0
                sin_r = 0.0
            offset_x = self._facade_offsets * cos_r - self._local_y_offset * sin_r
            offset_y = self._facade_offsets * sin_r + self._local_y_offset * cos_r

        facade_x = np.rint(self._center_x_grid[:, :, np.newaxis] + offset_x).astype(np.int32)
        facade_y = np.rint(self._center_y_grid[:, :, np.newaxis] + offset_y).astype(np.int32)
        np.clip(facade_x, 0, self.site_width - 1, out=facade_x)
        np.clip(facade_y, 0, self.site_height - 1, out=facade_y)

        if cache_enabled:
            self._facade_index_cache[key] = (facade_x, facade_y)
        return facade_x, facade_y

    def _compose_sunlight_mask_from_positions(self, feasible_positions: np.ndarray) -> np.ndarray:
        """
        Compose full action-space sunlight mask from position-only feasibility.
        """
        if self._sunlight_mask_buffer is None or self._sunlight_mask_buffer.shape != (self.total_actions,):
            self._sunlight_mask_buffer = np.zeros(self.total_actions, dtype=bool)
        self._sunlight_mask_buffer.fill(False)
        start_idx = self.default_rotation_index * self.num_positions
        self._sunlight_mask_buffer[start_idx:start_idx + self.num_positions] = feasible_positions
        return self._sunlight_mask_buffer

    def _get_facade_linear_indices(self, rotation_deg: float, cache_enabled: bool) -> np.ndarray:
        """Return flattened facade linear indices with shape (num_positions, facade_samples)."""
        key = self._normalize_rotation_deg(rotation_deg)
        if cache_enabled:
            cached = self._facade_linear_index_cache.get(key)
            if cached is not None:
                return cached
        facade_x, facade_y = self._get_facade_indices(rotation_deg, cache_enabled=cache_enabled)
        linear = (facade_y.reshape(self.num_positions, -1) * self.site_width + facade_x.reshape(self.num_positions, -1))
        if cache_enabled:
            self._facade_linear_index_cache[key] = linear
        return linear

    def _compute_sunlight_feasibility_mask_delta(
        self,
        new_grid: np.ndarray,
        old_grid: Optional[np.ndarray],
        geometric_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Exact delta update for sunlight feasibility mask using changed sunlight cells.
        """
        if (
            old_grid is None
            or self.sunlight_feasibility_mask is None
            or old_grid.shape != new_grid.shape
        ):
            return self._compute_sunlight_feasibility_mask_from_grid(
                new_grid,
                geometric_mask=geometric_mask,
            )

        changed = np.not_equal(old_grid, new_grid)
        if not np.any(changed):
            return self.sunlight_feasibility_mask.copy()

        if not self.rotation_enabled:
            # Non-rotation mode has a lightweight full recompute path already.
            return self._compute_sunlight_feasibility_mask_from_grid(
                new_grid,
                geometric_mask=geometric_mask,
            )

        if (
            self._rotation_feasible_buffer is None
            or self._rotation_feasible_buffer.shape != (self.num_rotations, self.num_positions)
        ):
            self._rotation_feasible_buffer = np.zeros((self.num_rotations, self.num_positions), dtype=bool)
        updated_2d = self.sunlight_feasibility_mask.reshape(self.num_rotations, self.num_positions).copy()
        changed_flat = changed.reshape(-1)
        geometric_mask_2d = (
            geometric_mask.reshape(self.num_rotations, self.num_positions)
            if geometric_mask is not None
            else None
        )

        for rotation_idx, rotation_deg in enumerate(self.rotation_angles):
            linear = self._get_facade_linear_indices(rotation_deg, cache_enabled=True)
            impacted = np.any(changed_flat[linear], axis=1)
            if not np.any(impacted):
                continue
            pos_idx = np.where(impacted)[0]
            if geometric_mask_2d is not None:
                pos_idx = pos_idx[geometric_mask_2d[rotation_idx, pos_idx]]
            if pos_idx.size == 0:
                continue

            facade_x, facade_y = self._get_facade_indices(rotation_deg, cache_enabled=True)
            facade_x_flat = facade_x.reshape(self.num_positions, -1)[pos_idx]
            facade_y_flat = facade_y.reshape(self.num_positions, -1)[pos_idx]
            facade_sunlight = new_grid[facade_y_flat, facade_x_flat]
            updated_2d[rotation_idx, pos_idx] = (
                np.min(facade_sunlight, axis=1) >= self.min_daylight
            )
        return updated_2d.reshape(-1)
    
    def _compute_sunlight_feasibility_mask_from_grid(
        self,
        grid: np.ndarray,
        geometric_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute 1D mask of sunlight-feasible center positions (vectorized).

        Args:
            grid: 2D sunlight duration grid (site_height, site_width)

        Returns:
            1D boolean array of length total_actions (True = sunlight feasible)
        """
        if grid.shape != (self.site_height, self.site_width):
            raise ValueError(
                f"grid shape mismatch: {grid.shape}, expected {(self.site_height, self.site_width)}"
            )
        # Fast path: in rotation-disabled mode only the default rotation is legal.
        # Compute that slice only and keep all other slices False.
        if not self.rotation_enabled:
            default_rotation = self.rotation_angles[self.default_rotation_index]
            facade_x, facade_y = self._get_facade_indices(default_rotation, cache_enabled=True)
            facade_sunlight = grid[facade_y, facade_x]
            feasible_positions = (np.min(facade_sunlight, axis=2) >= self.min_daylight).reshape(-1)
            return self._compose_sunlight_mask_from_positions(feasible_positions)

        if geometric_mask is not None and geometric_mask.shape != (self.total_actions,):
            raise ValueError(
                f"geometric_mask shape mismatch: {geometric_mask.shape}, expected {(self.total_actions,)}"
            )

        # Rotation-enabled path: evaluate only geometric survivors when provided.
        if (
            self._rotation_feasible_buffer is None
            or self._rotation_feasible_buffer.shape != (self.num_rotations, self.num_positions)
        ):
            self._rotation_feasible_buffer = np.zeros((self.num_rotations, self.num_positions), dtype=bool)
        self._rotation_feasible_buffer.fill(False)

        geometric_mask_2d = (
            geometric_mask.reshape(self.num_rotations, self.num_positions)
            if geometric_mask is not None
            else None
        )

        # GPU-batched candidate sunlight evaluation (strict parity): computes the
        # exact same min-facade threshold, but in survivor batches.
        if self._ensure_torch_sunlight_cache():
            grid_t = torch.as_tensor(grid, dtype=torch.float32, device=self._torch_center_x.device)
            min_daylight_t = float(self.min_daylight)
            chunk_size = 8192
            for rotation_idx in range(self.num_rotations):
                if geometric_mask_2d is None:
                    pos_idx = np.arange(self.num_positions, dtype=np.int64)
                else:
                    pos_idx = np.where(geometric_mask_2d[rotation_idx])[0]
                if pos_idx.size == 0:
                    continue
                for start in range(0, pos_idx.size, chunk_size):
                    end = min(start + chunk_size, pos_idx.size)
                    chunk_idx_np = pos_idx[start:end]
                    chunk_idx = torch.as_tensor(
                        chunk_idx_np,
                        dtype=torch.long,
                        device=self._torch_center_x.device,
                    )
                    cx = self._torch_center_x.index_select(0, chunk_idx)
                    cy = self._torch_center_y.index_select(0, chunk_idx)
                    offx = self._torch_facade_offset_x[rotation_idx]
                    offy = self._torch_facade_offset_y[rotation_idx]
                    facade_x = torch.round(cx[:, None] + offx[None, :]).to(torch.long)
                    facade_y = torch.round(cy[:, None] + offy[None, :]).to(torch.long)
                    facade_x = torch.clamp(facade_x, 0, self.site_width - 1)
                    facade_y = torch.clamp(facade_y, 0, self.site_height - 1)
                    facade_sunlight = grid_t[facade_y, facade_x]
                    feasible_chunk = (torch.amin(facade_sunlight, dim=1) >= min_daylight_t)
                    self._rotation_feasible_buffer[rotation_idx, chunk_idx_np] = (
                        feasible_chunk.detach().cpu().numpy()
                    )
            return self._rotation_feasible_buffer.reshape(-1)

        for rotation_idx, rotation_deg in enumerate(self.rotation_angles):
            if geometric_mask_2d is not None:
                pos_idx = np.where(geometric_mask_2d[rotation_idx])[0]
                if pos_idx.size == 0:
                    continue
                facade_x, facade_y = self._get_facade_indices(rotation_deg, cache_enabled=False)
                facade_x_flat = facade_x.reshape(self.num_positions, -1)[pos_idx]
                facade_y_flat = facade_y.reshape(self.num_positions, -1)[pos_idx]
                facade_sunlight = grid[facade_y_flat, facade_x_flat]
                self._rotation_feasible_buffer[rotation_idx, pos_idx] = (
                    np.min(facade_sunlight, axis=1) >= self.min_daylight
                )
                continue

            facade_x, facade_y = self._get_facade_indices(rotation_deg, cache_enabled=False)
            facade_sunlight = grid[facade_y, facade_x]
            self._rotation_feasible_buffer[rotation_idx, :] = (
                np.min(facade_sunlight, axis=2) >= self.min_daylight
            ).reshape(-1)

        return self._rotation_feasible_buffer.reshape(-1)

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
        return self._compute_sunlight_feasibility_mask_from_grid(grid)

    @staticmethod
    def compute_sunlight_feasibility_masks_batch(
        envs: List["BuildingLayoutEnv"],
        sunlight_grids: List[np.ndarray],
        geometric_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[np.ndarray]:
        """
        Batch sunlight feasibility mask recomputation across compatible envs.

        Falls back to per-env recomputation if compatibility checks fail.
        """
        if not envs:
            return []
        if len(envs) != len(sunlight_grids):
            raise ValueError(
                f"env/grid count mismatch: {len(envs)} envs vs {len(sunlight_grids)} grids"
            )
        if geometric_masks is not None and len(geometric_masks) != len(envs):
            raise ValueError(
                f"env/geometric_mask count mismatch: {len(envs)} envs vs {len(geometric_masks)} masks"
            )

        ref = envs[0]
        compatible = all(
            env.site_width == ref.site_width
            and env.site_height == ref.site_height
            and env.num_positions == ref.num_positions
            and env.total_actions == ref.total_actions
            and env.default_rotation_index == ref.default_rotation_index
            and env.rotation_enabled == ref.rotation_enabled
            for env in envs
        )
        if not compatible:
            return [
                env._compute_sunlight_feasibility_mask_from_grid(
                    grid,
                    geometric_mask=None if geometric_masks is None else geometric_masks[i],
                )
                for i, (env, grid) in enumerate(zip(envs, sunlight_grids))
            ]

        # Rotation-enabled path uses per-env candidate filtering/GPU kernels.
        if ref.rotation_enabled:
            return [
                env._compute_sunlight_feasibility_mask_from_grid(
                    grid,
                    geometric_mask=None if geometric_masks is None else geometric_masks[i],
                )
                for i, (env, grid) in enumerate(zip(envs, sunlight_grids))
            ]

        if ref._ensure_torch_sunlight_cache():
            grid_batch_t = torch.as_tensor(
                np.stack([np.asarray(grid, dtype=np.float32) for grid in sunlight_grids], axis=0),
                dtype=torch.float32,
                device=ref._torch_center_x.device,
            )
            rotation_idx = ref.default_rotation_index
            offx = ref._torch_facade_offset_x[rotation_idx]
            offy = ref._torch_facade_offset_y[rotation_idx]
            chunk_size = 8192
            start_idx = rotation_idx * ref.num_positions
            masks = []

            for env_idx, env in enumerate(envs):
                feasible_positions = np.zeros(ref.num_positions, dtype=bool)
                if geometric_masks is None or geometric_masks[env_idx] is None:
                    pos_idx = np.arange(ref.num_positions, dtype=np.int64)
                else:
                    geometric_mask = geometric_masks[env_idx]
                    if geometric_mask.shape != (env.total_actions,):
                        raise ValueError(
                            f"geometric_mask shape mismatch: {geometric_mask.shape}, "
                            f"expected {(env.total_actions,)}"
                        )
                    pos_idx = np.where(geometric_mask[start_idx:start_idx + ref.num_positions])[0]

                if pos_idx.size > 0:
                    for start in range(0, pos_idx.size, chunk_size):
                        end = min(start + chunk_size, pos_idx.size)
                        chunk_idx_np = pos_idx[start:end]
                        chunk_idx = torch.as_tensor(
                            chunk_idx_np,
                            dtype=torch.long,
                            device=ref._torch_center_x.device,
                        )
                        cx = ref._torch_center_x.index_select(0, chunk_idx)
                        cy = ref._torch_center_y.index_select(0, chunk_idx)
                        facade_x = torch.round(cx[:, None] + offx[None, :]).to(torch.long)
                        facade_y = torch.round(cy[:, None] + offy[None, :]).to(torch.long)
                        facade_x = torch.clamp(facade_x, 0, ref.site_width - 1)
                        facade_y = torch.clamp(facade_y, 0, ref.site_height - 1)
                        facade_sunlight = grid_batch_t[env_idx, facade_y, facade_x]
                        feasible_chunk = torch.amin(facade_sunlight, dim=1) >= float(env.min_daylight)
                        feasible_positions[chunk_idx_np] = feasible_chunk.detach().cpu().numpy()

                masks.append(env._compose_sunlight_mask_from_positions(feasible_positions))
            return masks

        default_rotation = ref.rotation_angles[ref.default_rotation_index]
        facade_x, facade_y = ref._get_facade_indices(default_rotation, cache_enabled=True)
        grid_batch = np.stack([np.asarray(grid, dtype=np.float32) for grid in sunlight_grids], axis=0)
        min_sunlight = np.min(grid_batch[:, facade_y, facade_x], axis=3).reshape(len(envs), ref.num_positions)

        masks = []
        for env_idx, env in enumerate(envs):
            feasible_positions = min_sunlight[env_idx] >= env.min_daylight
            masks.append(env._compose_sunlight_mask_from_positions(feasible_positions))
        return masks

    def _get_sunlight_duration_grid(self) -> np.ndarray:
        """
        Return latest sunlight duration grid, rebuilding lazily if needed.

        Returns:
            2D sunlight duration grid with shape (site_height, site_width)
        """
        if self.sunlight_duration_grid is not None:
            return self.sunlight_duration_grid
        if self.sunlight_sim_result is None:
            return np.zeros((self.site_height, self.site_width), dtype=np.float32)
        self.sunlight_duration_grid = self._build_sunlight_grid(self.sunlight_sim_result)
        return self.sunlight_duration_grid
    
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
        if not self.buildings:
            if (
                self._geometric_static_no_obstacles_mask is None
                or self._geometric_static_no_obstacles_mask.shape != (self.total_actions,)
            ):
                if len(self.scene.obstacles) == 0:
                    self._geometric_static_no_obstacles_mask = (
                        self._compute_rotation_static_geometric_mask_no_obstacles()
                    )
                else:
                    self._geometric_static_no_obstacles_mask = (
                        self._compute_rotation_static_geometric_mask_with_obstacles()
                    )
            return self._geometric_static_no_obstacles_mask.copy()
        return self._compute_geometric_mask_1d_rotation_vectorized()

    def _build_existing_bands(
        self,
        existing_corners: np.ndarray,
    ) -> list:
        """Build the 4 spacing-band polygons for one existing building."""
        north_chain, south_chain = self._get_north_south_chains(existing_corners)
        east_chain, west_chain = self._get_east_west_chains(existing_corners)
        return [
            self._build_extruded_band(
                north_chain, np.array([0.0, MIN_SPACING_NS], dtype=np.float32)
            ),
            self._build_extruded_band(
                south_chain, np.array([0.0, -MIN_SPACING_NS], dtype=np.float32)
            ),
            self._build_extruded_band(
                east_chain, np.array([MIN_SPACING_EW, 0.0], dtype=np.float32)
            ),
            self._build_extruded_band(
                west_chain, np.array([-MIN_SPACING_EW, 0.0], dtype=np.float32)
            ),
        ]

    def _invalidate_mask_against_building(
        self,
        mask: np.ndarray,
        building: Tuple[int, int, float],
    ) -> None:
        """Vectorized in-place invalidation of mask entries that violate spacing
        constraints against one existing building."""
        if self._center_x_flat is None or self._center_y_flat is None:
            self._init_sunlight_feasibility_cache()

        ex, ey, er = building
        existing_corners = self._get_rotated_corners(ex, ey, er)
        bands = self._build_existing_bands(existing_corners)
        ex_min_x = float(np.min(existing_corners[:, 0]))
        ex_max_x = float(np.max(existing_corners[:, 0]))
        ex_min_y = float(np.min(existing_corners[:, 1]))
        ex_max_y = float(np.max(existing_corners[:, 1]))
        max_spacing = max(MIN_SPACING_EW, MIN_SPACING_NS, MIN_SPACING_CORNER)
        candidate_half_diag = 0.5 * math.hypot(BUILDING_WIDTH, BUILDING_DEPTH)
        influence = candidate_half_diag + max_spacing

        for rotation_idx in range(self.num_rotations):
            start = rotation_idx * self.num_positions
            active_pos = np.where(mask[start:start + self.num_positions])[0]
            if active_pos.size == 0:
                continue

            active_x = self._center_x_flat[active_pos]
            active_y = self._center_y_flat[active_pos]
            in_range = (
                (active_x >= ex_min_x - influence)
                & (active_x <= ex_max_x + influence)
                & (active_y >= ex_min_y - influence)
                & (active_y <= ex_max_y + influence)
            )
            if not np.any(in_range):
                continue

            check_pos = active_pos[in_range]
            centers = np.column_stack([
                active_x[in_range],
                active_y[in_range],
            ])
            invalid = self._batch_violates_pairwise_spacing(
                centers, rotation_idx, existing_corners, bands,
            )
            mask[start + check_pos[invalid]] = False

    def _compute_geometric_mask_1d_rotation_vectorized(self) -> np.ndarray:
        """Vectorized geometric mask for rotation-enabled mode with buildings."""
        if len(self.scene.obstacles) == 0:
            if (
                self._geometric_static_no_obstacles_mask is None
                or self._geometric_static_no_obstacles_mask.shape != (self.total_actions,)
            ):
                self._geometric_static_no_obstacles_mask = (
                    self._compute_rotation_static_geometric_mask_no_obstacles()
                )
            mask = self._geometric_static_no_obstacles_mask.copy()
        else:
            if (
                self._geometric_static_no_obstacles_mask is None
                or self._geometric_static_no_obstacles_mask.shape != (self.total_actions,)
            ):
                self._geometric_static_no_obstacles_mask = (
                    self._compute_rotation_static_geometric_mask_with_obstacles()
                )
            mask = self._geometric_static_no_obstacles_mask.copy()

        for building in self.buildings:
            self._invalidate_mask_against_building(mask, building)
        return mask

    def _incremental_geometric_update_with_new_building(
        self,
        new_building: Tuple[int, int, float],
    ) -> np.ndarray:
        """
        Exact delta update: invalidate only candidates that conflict with the new building.
        Uses fully vectorized batch SAT / distance checks.
        """
        if self._geometric_mask_cached is None:
            mask = self._compute_geometric_mask_1d()
            self._geometric_mask_cached = mask.copy()
            return mask

        mask = self._geometric_mask_cached.copy()
        self._invalidate_mask_against_building(mask, new_building)
        self._geometric_mask_cached = mask
        return mask
    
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
        from matplotlib.patches import Rectangle, Polygon
        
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
        for (bx, by, brot) in self.buildings:
            corners = self._get_rotated_corners(bx, by, brot)
            poly = Polygon(
                corners,
                closed=True,
                linewidth=2,
                edgecolor='red',
                facecolor='none'
            )
            ax1.add_patch(poly)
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
    
    def step_deferred(self, action: int) -> Tuple[ObservationType, float, bool, bool, Dict[str, Any]]:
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
        x, y, rotation_deg = self._action_to_coords(action)
        
        # The action mask already encodes all geometric constraints.
        # MaskablePPO only selects valid actions, so a mask lookup
        # replaces the expensive per-building _check_placement_validity.
        is_geom_valid = bool(self.action_mask_1d[action])
        
        if not is_geom_valid:
            self.invalid_history.append(True)
            self._deferred_placement_valid = False
            self._deferred_failure_reason = 'masked_invalid_action'
        else:
            self._place_building_no_simulation(x, y, rotation_deg)
            self.invalid_history.append(False)
            self._deferred_placement_valid = True
            self._deferred_failure_reason = None
        
        # Observation recomputed in finalize_step; skip construction here.
        return None, 0.0, False, False, {'deferred': True}
    
    def _place_building_no_simulation(self, x: int, y: int, rotation_deg: float) -> None:
        """
        Place a building without updating sunlight (for deferred simulation).
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            rotation_deg: Rotation angle in degrees
        """
        # Add to building list
        self.buildings.append((x, y, rotation_deg))
        
        # Update occupancy and height grids
        self._apply_building_to_grids(x, y, rotation_deg, occupied=True)
    
    def apply_batched_simulation_result(
        self,
        sunlight_grid: np.ndarray,
        precomputed_mask: Optional[np.ndarray] = None,
        defer_mask_recompute: bool = False,
    ) -> None:
        """
        Apply sunlight simulation result from batched analyzer.
        
        This is the second phase of batched execution.
        Called by BatchedSunlightVecEnv after batched GPU simulation.
        
        OPTIMIZATION: Uses sunlight grid directly - no Python list reconstruction.
        Never constructs simulate_point/time; _compute_sunlight_feasibility_mask_from_grid
        consumes the grid in-place. Legacy sunlight_sim_result is set only for
        _get_sunlight_duration_grid / _check_sunlight_requirement_from_grid compatibility.
        
        Args:
            sunlight_grid: 2D array (site_height, site_width) of sunlight duration values
        """
        if not self._deferred_step_pending:
            return
        perf_start = time.perf_counter()
        prev_grid = self.sunlight_duration_grid

        # Store raw duration grid and normalized observation channel (direct, no list conversion).
        self.sunlight_duration_grid = sunlight_grid.astype(np.float32, copy=False)
        self.sunlight_grid = np.clip(self.sunlight_duration_grid / 480.0, 0.0, 1.0)
        # Compatibility only: lazy consumers use _get_sunlight_duration_grid which prefers
        # sunlight_duration_grid; fallback dict uses 'sunlight_grid' key (no simulate_point/time).
        self.sunlight_sim_result = {'sunlight_grid': self.sunlight_duration_grid}

        grid_update_end = time.perf_counter()
        # Mask from grid directly - no _build_sunlight_grid or list iteration.
        if precomputed_mask is not None:
            if precomputed_mask.shape != (self.total_actions,):
                raise ValueError(
                    f"precomputed_mask shape mismatch: {precomputed_mask.shape}, "
                    f"expected {(self.total_actions,)}"
                )
            self.sunlight_feasibility_mask = precomputed_mask
            self._deferred_mask_needs_update = False
            self._deferred_prev_sunlight_duration_grid = None
        elif defer_mask_recompute:
            # finalize_step() will run sunlight recomputation after geometric filtering.
            self._deferred_prev_sunlight_duration_grid = prev_grid
            self._deferred_mask_needs_update = True
        else:
            self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask_delta(
                self.sunlight_duration_grid,
                old_grid=prev_grid,
            )
            self._deferred_mask_needs_update = False
            self._deferred_prev_sunlight_duration_grid = None
        mask_update_end = time.perf_counter()
        if PERF_DEBUG:
            print(
                "[PERF][BuildingLayoutEnv.apply_batched_simulation_result] "
                f"grid_store={grid_update_end - perf_start:.4f}s, "
                f"mask_recompute={mask_update_end - grid_update_end:.4f}s, "
                f"total={mask_update_end - perf_start:.4f}s"
            )
    
    def finalize_step(self) -> Tuple[ObservationType, float, bool, bool, Dict[str, Any]]:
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
        x, y, rotation_deg = self._action_to_coords(self._deferred_action)
        
        # If geometric placement was invalid, handle it
        if not self._deferred_placement_valid:
            info = {
                'placement_valid': False,
                'failure_reason': self._deferred_failure_reason,
                'num_buildings': len(self.buildings),
            }
        else:
            # Check sunlight validity now that simulation is available
            sunlight_valid = self._check_sunlight_requirement_from_grid(x, y, rotation_deg)
            
            if sunlight_valid:
                info = {
                    'placement_valid': True,
                    'building_center': (x, y),
                    'rotation_deg': rotation_deg,
                    'num_buildings': len(self.buildings),
                }
            else:
                # Sunlight failed - remove the building we placed
                if self.buildings and self.buildings[-1] == (x, y, rotation_deg):
                    self.buildings.pop()
                    self._apply_building_to_grids(x, y, rotation_deg, occupied=False)
                
                self.invalid_history[-1] = True  # Mark as invalid
                self._deferred_placement_valid = False
                
                # Mark position as sunlight-infeasible
                action_idx = self._coords_to_action(x, y, rotation_deg)
                self.sunlight_feasibility_mask[action_idx] = False
                
                info = {
                    'placement_valid': False,
                    'failure_reason': 'insufficient_sunlight',
                    'num_buildings': len(self.buildings),
                }
        
        # Update masks. If the layout did not change, reuse cached geometric mask.
        if self._deferred_placement_valid:
            geometric_mask = self._incremental_geometric_update_with_new_building(
                (x, y, rotation_deg)
            )
        elif self._geometric_mask_cached is not None:
            geometric_mask = self._geometric_mask_cached
        else:
            geometric_mask = self._compute_geometric_mask_1d()
            self._geometric_mask_cached = geometric_mask.copy()

        if self._deferred_mask_needs_update and self._deferred_placement_valid:
            self.sunlight_feasibility_mask = self._compute_sunlight_feasibility_mask_delta(
                self.sunlight_duration_grid,
                old_grid=self._deferred_prev_sunlight_duration_grid,
                geometric_mask=geometric_mask,
            )
        self._deferred_mask_needs_update = False
        self._deferred_prev_sunlight_duration_grid = None

        self.valid_mask = self._build_valid_mask_from_geometric_mask(geometric_mask)
        self.action_mask_1d = (
            geometric_mask
            & self.sunlight_feasibility_mask
            & self.rotation_allowed_mask
        )
        
        # Compute remain ratio
        current_valid_count = int(np.sum(self.action_mask_1d))
        geometric_valid_count = int(np.sum(geometric_mask))
        remain = current_valid_count / max(self.initial_valid_count, 1)
        
        # Compute reward
        reward = self._compute_step_reward(self._deferred_placement_valid)
        
        info['valid_actions_remaining'] = current_valid_count
        info['geometric_valid_actions'] = geometric_valid_count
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
    
    def _get_south_facade_samples(
        self,
        x: int,
        y: int,
        rotation_deg: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get sampling indices along the south facade of a rotated building.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            rotation_deg: Rotation angle in degrees
        
        Returns:
            Tuple of (sample_x, sample_y) integer arrays
        """
        key = self._normalize_rotation_deg(rotation_deg)
        rotation_idx = self.rotation_index_map.get(key)
        if (
            rotation_idx is not None
            and self._facade_offset_x_by_rotation is not None
            and self._facade_offset_y_by_rotation is not None
        ):
            offset_x = self._facade_offset_x_by_rotation[rotation_idx]
            offset_y = self._facade_offset_y_by_rotation[rotation_idx]
        else:
            half_depth = BUILDING_DEPTH // 2
            half_width = BUILDING_WIDTH // 2
            facade_offsets = np.arange(-half_width, half_width, dtype=np.float32)
            local_y = -(half_depth + 1.0)
            if rotation_deg != 0.0:
                rad = math.radians(rotation_deg)
                cos_r = math.cos(rad)
                sin_r = math.sin(rad)
            else:
                cos_r = 1.0
                sin_r = 0.0
            offset_x = facade_offsets * cos_r - local_y * sin_r
            offset_y = facade_offsets * sin_r + local_y * cos_r
        
        sample_x = np.rint(x + offset_x).astype(int)
        sample_y = np.rint(y + offset_y).astype(int)
        
        sample_x = np.clip(sample_x, 0, self.site_width - 1)
        sample_y = np.clip(sample_y, 0, self.site_height - 1)
        
        return sample_x, sample_y
    
    def _check_sunlight_requirement_from_grid(self, x: int, y: int, rotation_deg: float) -> bool:
        """
        Check sunlight requirement using the stored sunlight grid.
        
        This is used in deferred simulation mode where we already have
        the simulation result but need to verify the building placement.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            rotation_deg: Rotation angle in degrees
        
        Returns:
            True if sunlight requirement is met
        """
        if self.use_mock_simulation:
            return self._mock_sunlight_check(x, y, rotation_deg)
        
        if self.sunlight_sim_result is None and self.sunlight_duration_grid is None:
            return True  # No simulation data, assume valid
        grid = self._get_sunlight_duration_grid()
        
        # Check all buildings for sunlight compliance
        for (bx, by, brot) in self.buildings:
            sample_x, sample_y = self._get_south_facade_samples(bx, by, brot)
            if np.min(grid[sample_y, sample_x]) < self.min_daylight:
                return False
        
        return True


# Register the environment with Gymnasium
gym.register(
    id='BuildingLayout-v0',
    entry_point='envs.building_layout_env:BuildingLayoutEnv',
    max_episode_steps=100,
)
