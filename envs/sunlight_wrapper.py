"""
Sunlight Simulation Wrapper

Wraps the new GPU-accelerated SunlightAnalyzer to provide a clean interface
for the RL environment. All sunlight evaluation MUST go through this wrapper.
"""
import sys
import os
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, TYPE_CHECKING

# Add parent directory to path to import simulator module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.sunlight_analysis import SunlightAnalyzer

# Type hint for Obstacle without circular import
if TYPE_CHECKING:
    from utils.scene_loader import Obstacle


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


class SunlightSimulator:
    """
    Wrapper for the GPU-accelerated sunlight simulation.
    
    This class interfaces with the SunlightAnalyzer which uses PyTorch
    for GPU-accelerated ray tracing to compute sunlight visibility.
    
    Supports CUDA stream parallelization for running multiple simulators
    concurrently on the same GPU.
    """
    
    def __init__(self, config_path: Optional[str] = None, force_cpu: bool = False,
                 obstacles: Optional[List['Obstacle']] = None,
                 site_width: int = DEFAULT_SITE_WIDTH,
                 site_height: int = DEFAULT_SITE_HEIGHT,
                 cuda_stream: Optional[torch.cuda.Stream] = None):
        """
        Initialize the sunlight simulator wrapper.
        
        Args:
            config_path: Path to config.yaml. If None, uses default location.
            force_cpu: If True, force CPU computation (for worker processes)
            obstacles: Optional list of scene obstacles that cast shadows
            site_width: Site width in meters (default 200, can be overridden per-scene)
            site_height: Site height in meters (default 200, can be overridden per-scene)
            cuda_stream: Optional CUDA stream for parallel execution. Each environment
                        should have its own stream to enable concurrent GPU execution.
        """
        if config_path is None:
            # Default config path relative to simulator module
            simulator_dir = Path(__file__).parent.parent / "simulator"
            config_path = str(simulator_dir / "config.yaml")
        
        self.force_cpu = force_cpu
        self.obstacles = obstacles or []  # Store obstacles for shadow casting
        self.cuda_stream = cuda_stream
        
        # Store site dimensions (per-scene configurable)
        self.site_width = site_width
        self.site_height = site_height
        
        # Change to simulator directory for relative path resolution
        original_cwd = os.getcwd()
        simulator_dir = Path(config_path).parent
        
        try:
            os.chdir(simulator_dir)
            # Pass grid size override to analyzer based on site dimensions
            # Assuming square grid, use the max dimension
            grid_size_override = max(site_width, site_height)
            self.analyzer = SunlightAnalyzer(
                Path(config_path).name, 
                force_cpu=force_cpu,
                grid_size_override=grid_size_override,
                cuda_stream=cuda_stream
            )
        finally:
            os.chdir(original_cwd)
        
        # Get max duration from config or use default
        self.max_duration = self.analyzer.config.get('sunlight', {}).get('max_duration', 480.0)
        self.num_rays = self.analyzer.num_rays
        
        # Grid parameters (now from scene dimensions, not config)
        self.grid_size = self.analyzer.grid_size
        
        # Cache for simulation results (with size limits)
        self._last_result: Optional[Dict[str, Any]] = None
        self._last_buildings: Optional[List[Tuple[int, int]]] = None
        self._last_visible_counts: Optional[List[int]] = None
        
        # Memory management
        self._simulation_count = 0
        self._cleanup_interval = 50  # Clear GPU cache every N simulations
        self._device = self.analyzer.device
        self._max_cache_size = 100  # Clear old cache entries when exceeded
    
    def set_obstacles(self, obstacles: List['Obstacle']) -> None:
        """
        Set or update the list of scene obstacles.
        
        Args:
            obstacles: List of Obstacle objects that cast shadows
        """
        self.obstacles = obstacles
        # BUG FIX: Invalidate cache when obstacles change to prevent stale results
        self.clear_cache()
    
    def clear_cache(self) -> None:
        """
        Clear all cached results to free memory.
        
        Call this periodically during long training runs to prevent memory buildup.
        """
        self._last_result = None
        self._last_buildings = None
        self._last_visible_counts = None
        
        # Clear GPU cache if available
        if self._device.type == 'cuda':
            torch.cuda.empty_cache()
    
    def _visible_counts_to_duration(self, visible_counts: List[int]) -> List[float]:
        """
        Convert visible ray counts to sunlight duration (minutes).
        
        Args:
            visible_counts: List of visible ray counts per grid point
        
        Returns:
            List of sunlight duration values in minutes
        """
        # Scale: duration = (visible_count / num_rays) * max_duration
        return [
            (count / self.num_rays) * self.max_duration 
            for count in visible_counts
        ]
    
    def run_simulation(self, building_centers: List[Tuple[int, int]]) -> Dict[str, Any]:
        """
        Run sunlight simulation for the given building placements.
        
        Includes scene obstacles (set via __init__ or set_obstacles) in shadow
        calculations. Obstacles cast shadows but don't have sunlight requirements.
        
        Args:
            building_centers: List of (x, y) tuples representing building center 
                            coordinates in meters. [0,0] is southwest corner.
                            First value is East-West, second is North-South.
        
        Returns:
            Dictionary containing:
                - 'simulate_point': Coordinates of sampling points
                - 'time': Sunlight duration values (minutes)
                - 'visible_counts': Raw visible ray counts
                - 'southern_edge_daylight': Dict mapping building index to list of
                  daylight values at southern edge sampling points
        """
        # Convert numpy int64 to Python int
        coords = [(int(x), int(y)) for x, y in building_centers]
        
        # Run the GPU-accelerated analysis with obstacles
        visible_counts = self.analyzer.analyze(coords, obstacles=self.obstacles, quiet=True)
        
        # Convert to duration
        time_values = self._visible_counts_to_duration(visible_counts)
        
        # Build simulate_point list from ground grid
        ground_points = self.analyzer.ground_points.cpu().numpy()
        simulate_points = [[float(p[0]), float(p[1])] for p in ground_points]
        
        # Build result dictionary
        result = {
            'simulate_point': simulate_points,
            'time': time_values,
            'visible_counts': visible_counts,
        }
        
        # Cache results
        self._last_result = result
        self._last_buildings = list(building_centers)
        self._last_visible_counts = visible_counts
        
        # Extract southern edge daylight values for each building
        result['southern_edge_daylight'] = self._extract_southern_edge_daylight(
            building_centers, result
        )
        
        # Periodic GPU memory cleanup
        self._simulation_count += 1
        if self._device.type == 'cuda' and self._simulation_count % self._cleanup_interval == 0:
            torch.cuda.empty_cache()
        
        return result
    
    def _extract_southern_edge_daylight(
        self, 
        building_centers: List[Tuple[int, int]], 
        sim_result: Dict[str, Any]
    ) -> Dict[int, List[float]]:
        """
        Extract daylight values at the southern edge of each building.
        
        The southern edge is at y = center_y - BUILDING_DEPTH/2.
        
        Args:
            building_centers: List of (x, y) building center coordinates
            sim_result: Result dictionary from simulation
        
        Returns:
            Dictionary mapping building index to list of daylight values
            at the southern edge sampling points
        """
        southern_edge_daylight = {}
        
        # Get simulation data
        simulate_points = sim_result.get('simulate_point', [])
        time_values = sim_result.get('time', [])
        
        if not simulate_points or not time_values:
            return southern_edge_daylight
        
        # Build a lookup from (x, y) -> daylight value
        # Grid uses 1m spacing
        point_to_daylight = {}
        for i, point in enumerate(simulate_points):
            if i < len(time_values):
                # Round to nearest integer (1m grid)
                key = (round(point[0]), round(point[1]))
                point_to_daylight[key] = time_values[i]
        
        # For each building, find southern edge sampling points
        for idx, (cx, cy) in enumerate(building_centers):
            # Southern edge y-coordinate - sample OUTSIDE the building's south edge
            # Building footprint Y range: [cy - BUILDING_DEPTH//2, cy + (BUILDING_DEPTH+1)//2)
            # To check sunlight on the south facade, we sample ONE ROW SOUTH of the building
            # This ensures we're checking sunlight that reaches the building's south face,
            # not points that are UNDER the building (which would be blocked by it).
            # 
            # BUG FIX: Previously sampled at (cy - BUILDING_DEPTH//2) which is INSIDE the
            # building footprint. When the building is placed, those points get 0 sunlight
            # because they're blocked by the building itself!
            south_y = cy - BUILDING_DEPTH // 2 - 1  # One row SOUTH of building footprint
            south_y = max(0, south_y)  # Clamp to grid bounds
            
            # X range of building footprint (use floor division for consistency)
            # Building footprint is [cx - 17, cx + 18) = 35 cells
            # So west_x = cx - 15, east_x = cx + 15 (exclusive in range())
            west_x = cx - BUILDING_WIDTH // 2
            east_x = cx + BUILDING_WIDTH // 2  # This is exclusive upper bound
            west_x = max(0, west_x)
            east_x = min(self.site_width, east_x)  # Use site_width (not hardcoded)
            
            # Collect daylight values at southern edge
            edge_daylight = []
            
            # Sample points along southern edge (1m spacing)
            # BUG FIX: Sample [west_x, east_x) to match building footprint (30 cells)
            # Building footprint is [cx - 17, cx + 18) = 35 cells
            for sample_x in range(west_x, east_x):
                key = (sample_x, south_y)
                if key in point_to_daylight:
                    edge_daylight.append(point_to_daylight[key])
            
            southern_edge_daylight[idx] = edge_daylight
        
        return southern_edge_daylight
    
    def check_sunlight_requirement(
        self, 
        building_centers: List[Tuple[int, int]],
        min_daylight: float = 120.0,
        building_index: Optional[int] = None
    ) -> Tuple[bool, Dict[int, float]]:
        """
        Check if buildings meet the sunlight requirement.
        
        Checks the sunlight at the southern edge of the specified building.
        
        Args:
            building_centers: List of building center coordinates
            min_daylight: Minimum required daylight in minutes (default 120)
            building_index: If provided, only check this specific building.
                          If None, check all buildings.
        
        Returns:
            Tuple of:
                - bool: True if all checked buildings meet requirement
                - dict: Mapping of building index to minimum daylight at southern edge
        """
        # Run simulation
        result = self.run_simulation(building_centers)
        
        # Get southern edge daylight from result
        southern_edge = result.get('southern_edge_daylight', {})
        
        min_values = {}
        all_valid = True
        
        # Determine which building(s) to check
        if building_index is not None:
            indices_to_check = [building_index]
        else:
            indices_to_check = range(len(building_centers))
        
        for idx in indices_to_check:
            if idx >= len(building_centers):
                continue
            
            edge_daylight = southern_edge.get(idx, [])
            
            if edge_daylight:
                min_val = min(edge_daylight)
                min_values[idx] = min_val
                if min_val < min_daylight:
                    all_valid = False
            else:
                # No data at southern edge - check using grid lookup
                cx, cy = building_centers[idx]
                # Sample SOUTH of the building's footprint (consistent with _extract_southern_edge_daylight)
                # BUG FIX: Sample one row south of building to avoid checking points under the building
                south_y = cy - BUILDING_DEPTH // 2 - 1
                south_y = max(0, south_y)
                
                # Build point lookup from last result
                simulate_points = result.get('simulate_point', [])
                time_values = result.get('time', [])
                
                # FIX: Use correct tolerance matching building footprint
                # Building X footprint is [cx - 15, cx + 15), so points from cx-15 to cx+14
                # Use half_width - 1 = 14 for symmetric check, with +1 tolerance for floating point
                half_width = BUILDING_WIDTH // 2
                nearby_values = []
                for i, point in enumerate(simulate_points):
                    if i < len(time_values):
                        px, py = round(point[0]), round(point[1])
                        # X tolerance: within building footprint (+1 for boundary)
                        # Y tolerance: within 1 cell of south edge (for slight simulation misalignment)
                        if abs(px - cx) <= half_width and abs(py - south_y) <= 1:
                            nearby_values.append(time_values[i])
                
                if nearby_values:
                    min_val = min(nearby_values)
                    min_values[idx] = min_val
                    if min_val < min_daylight:
                        all_valid = False
                else:
                    # No data found - consider valid (first building has no shadows)
                    min_values[idx] = self.max_duration
        
        return all_valid, min_values
    
    def get_sunlight_matrix(
        self, 
        building_centers: List[Tuple[int, int]]
    ) -> np.ndarray:
        """
        Get a 2D sunlight matrix for the entire site.
        
        Args:
            building_centers: List of building center coordinates
        
        Returns:
            2D numpy array of shape (site_height, site_width) where each cell 
            contains the sunlight duration at that point.
        """
        result = self.run_simulation(building_centers)
        
        # Get time values and reshape to grid
        time_values = result.get('time', [])
        
        if not time_values:
            # Consistent with _build_sunlight_grid in building_layout_env.py:
            # Default to 0.0 (no sunlight) for unknown/error cases.
            # This is the conservative approach - positions without simulation data
            # are treated as having insufficient sunlight.
            return np.zeros((self.site_height, self.site_width), dtype=np.float32)
        
        # The grid is stored in row-major order (x varies fastest)
        # grid_size x grid_size points
        grid = np.array(time_values, dtype=np.float32)
        
        # Reshape to 2D - the analyzer uses grid (x, y) indexing
        # which becomes (grid_size, grid_size) when flattened with xx.flatten(), yy.flatten()
        grid = grid.reshape(self.grid_size, self.grid_size)
        
        # Transpose if needed to match (y, x) convention for images
        # The meshgrid uses indexing='ij' so shape is (n_x, n_y), need to transpose
        grid = grid.T
        
        return grid
    
    def get_last_result(self) -> Optional[Dict[str, Any]]:
        """Get the last simulation result without re-running simulation."""
        return self._last_result
    
    def synchronize(self):
        """Synchronize the CUDA stream (wait for all GPU operations to complete)."""
        if hasattr(self, 'analyzer') and self.analyzer is not None:
            self.analyzer.synchronize()
    
    @property
    def stream(self) -> Optional[torch.cuda.Stream]:
        """Get the CUDA stream used by this simulator."""
        return self.cuda_stream


# Convenience function for direct import
def run_simulation(building_centers: List[Tuple[int, int]], 
                   obstacles: Optional[List['Obstacle']] = None) -> Dict[str, Any]:
    """
    Convenience function to run sunlight simulation.
    
    Args:
        building_centers: List of (x, y) building center coordinates
        obstacles: Optional list of scene obstacles that cast shadows
    
    Returns:
        Simulation result dictionary
    """
    simulator = SunlightSimulator(obstacles=obstacles)
    return simulator.run_simulation(building_centers)

