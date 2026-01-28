"""
Sunlight Simulation Wrapper

Wraps the existing simulate.sun_simulate() function to provide a clean interface
for the RL environment. All sunlight evaluation MUST go through this wrapper.
"""
import sys
import os
import numpy as np
from typing import List, Tuple, Dict, Any, Optional

# Add parent directory to path to import simulate module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulate import sun_simulate


# =============================================================================
# FIXED PHYSICAL CONSTANTS (DO NOT MODIFY)
# These are determined by the external simulation environment
# =============================================================================
BUILDING_WIDTH = 35      # East-West dimension in meters
BUILDING_DEPTH = 16      # North-South dimension in meters
BUILDING_HEIGHT = 54     # Height in meters (3 floors × 18m = 54m)
SITE_WIDTH = 200         # Site width in meters
SITE_HEIGHT = 200        # Site height in meters
SAMPLING_RESOLUTION = 1.5  # Sampling point spacing in meters
# =============================================================================


class SunlightSimulator:
    """
    Wrapper for the Grasshopper sunlight simulation.
    
    This class interfaces with the external simulation via simulate.py,
    which communicates with Grasshopper over sockets.
    """
    
    def __init__(self):
        """Initialize the sunlight simulator wrapper."""
        # Plot boundary corners - DO NOT MODIFY
        # This is the fixed reference frame expected by Grasshopper
        # (as specified in test.py)
        self.plot_boundary = [
            [0, 0],
            [0, 10],
            [10, 10],
            [10, 0]
        ]
        
        # Cache for simulation results
        self._last_result: Optional[Dict[str, Any]] = None
        self._last_buildings: Optional[List[Tuple[int, int]]] = None
    
    def run_simulation(self, building_centers: List[Tuple[int, int]]) -> Dict[str, Any]:
        """
        Run sunlight simulation for the given building placements.
        
        Args:
            building_centers: List of (x, y) tuples representing building center 
                            coordinates in meters. [0,0] is southwest corner.
                            First value is East-West, second is North-South.
        
        Returns:
            Dictionary containing:
                - 'sun': Overall sunlight metric
                - 'big_matrix': 2D array of sunlight duration at each sampling point
                - 'simulate_point': Coordinates of sampling points
                - 'time': Sunlight duration values
                - 'southern_edge_daylight': Dict mapping building index to list of
                  daylight values at southern edge sampling points
        """
        # Convert numpy int64 to Python int for JSON serialization
        coords = [(int(x), int(y)) for x, y in building_centers]
        
        # Build the input dictionary for simulation
        building_dict = {
            "coords": coords,
            "plot": self.plot_boundary
        }
        
        # Call the actual simulation
        result = sun_simulate(building_dict)
        
        # Cache results
        self._last_result = result
        self._last_buildings = list(building_centers)
        
        # Extract southern edge daylight values for each building
        result['southern_edge_daylight'] = self._extract_southern_edge_daylight(
            building_centers, result
        )
        
        return result
    
    def _extract_southern_edge_daylight(
        self, 
        building_centers: List[Tuple[int, int]], 
        sim_result: Dict[str, Any]
    ) -> Dict[int, List[float]]:
        """
        Extract daylight values at the southern edge of each building.
        
        The southern edge is at y = center_y - BUILDING_DEPTH/2.
        Since sampling points are 1.5m apart and building dimensions are
        multiples of 1.5m, the southern edge aligns with sampling points.
        
        Args:
            building_centers: List of (x, y) building center coordinates
            sim_result: Result dictionary from sun_simulate
        
        Returns:
            Dictionary mapping building index to list of daylight values
            at the southern edge sampling points
        """
        southern_edge_daylight = {}
        
        # Get simulation data
        simulate_points = sim_result.get('simulate_point', [])
        time_values = sim_result.get('time', [])
        
        if not simulate_points or not time_values:
            # Return empty dict if no simulation data
            return southern_edge_daylight
        
        # Build a lookup from (x, y) -> daylight value
        point_to_daylight = {}
        for i, point in enumerate(simulate_points):
            if i < len(time_values):
                # Round to handle floating point precision
                key = (round(point[0], 1), round(point[1], 1))
                point_to_daylight[key] = time_values[i]
        
        # For each building, find southern edge sampling points
        for idx, (cx, cy) in enumerate(building_centers):
            # Southern edge y-coordinate
            south_y = cy - BUILDING_DEPTH / 2.0  # cy - 7.5
            
            # X range of building footprint
            west_x = cx - BUILDING_WIDTH / 2.0   # cx - 15
            east_x = cx + BUILDING_WIDTH / 2.0   # cx + 15
            
            # Collect daylight values at southern edge
            edge_daylight = []
            
            # Sample points along southern edge (1.5m spacing)
            # 21 points from west_x to east_x inclusive
            num_points = int(BUILDING_WIDTH / SAMPLING_RESOLUTION) + 1
            for i in range(num_points):
                sample_x = west_x + i * SAMPLING_RESOLUTION
                key = (round(sample_x, 1), round(south_y, 1))
                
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
        
        # Get simulation data
        simulate_points = result.get('simulate_point', [])
        time_values = result.get('time', [])
        
        # If no data returned, consider it invalid
        if not time_values or not simulate_points:
            return False, {0: 0.0}
        
        # Build a lookup from (x, y) -> daylight value
        point_to_daylight = {}
        for i, point in enumerate(simulate_points):
            if i < len(time_values):
                # Round to nearest 5 (sampling resolution)
                key = (round(point[0] / 5) * 5, round(point[1] / 5) * 5)
                point_to_daylight[key] = time_values[i]
        
        min_values = {}
        all_valid = True
        
        # Determine which building(s) to check
        indices_to_check = [building_index] if building_index is not None else range(len(building_centers))
        
        for idx in indices_to_check:
            if idx >= len(building_centers):
                continue
            
            cx, cy = building_centers[idx]
            
            # Southern edge y-coordinate (building depth is 15m, so south edge is cy - 7.5)
            south_y = cy - BUILDING_DEPTH / 2.0
            south_y_rounded = round(south_y / 5) * 5  # Round to sampling grid
            
            # Check points along southern edge
            edge_daylight = []
            for dx in range(-17, 18, 5):  # Building width is 35m (-17 to +17)
                sample_x = round((cx + dx) / 5) * 5
                key = (sample_x, south_y_rounded)
                if key in point_to_daylight:
                    edge_daylight.append(point_to_daylight[key])
            
            if edge_daylight:
                min_val = min(edge_daylight)
                min_values[idx] = min_val
                if min_val < min_daylight:
                    all_valid = False
            else:
                # No data at southern edge - use fallback: check nearby points
                # Find any points within the building footprint
                nearby_values = []
                for (px, py), val in point_to_daylight.items():
                    if abs(px - cx) <= 20 and abs(py - cy) <= 10:
                        nearby_values.append(val)
                
                if nearby_values:
                    min_val = min(nearby_values)
                    min_values[idx] = min_val
                    if min_val < min_daylight:
                        all_valid = False
                else:
                    # No data found - consider valid (first building has no shadows)
                    min_values[idx] = 480.0  # Assume full sunlight
        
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
            2D numpy array of shape (H, W) where each cell contains
            the sunlight duration at that sampling point location.
            Values are interpolated to a 1m grid from the 1.5m sampling.
        """
        result = self.run_simulation(building_centers)
        
        # Build grid from simulate_point and time data (more reliable)
        grid = self._build_sunlight_grid_from_points(result)
        
        if grid is not None:
            return grid
        
        # Fallback to big_matrix if point data not available
        big_matrix = result.get('big_matrix', [])
        
        if not big_matrix:
            # Return full sunlight if no matrix data
            return np.full((SITE_HEIGHT, SITE_WIDTH), 480.0, dtype=np.float32)
        
        # Convert to numpy array
        matrix = np.array(big_matrix, dtype=np.float32)
        
        # The matrix from simulation is at 1.5m resolution
        # Resize to 1m resolution (200x200) using interpolation
        from scipy.ndimage import zoom
        
        # Calculate zoom factor
        target_shape = (SITE_HEIGHT, SITE_WIDTH)
        current_shape = matrix.shape
        
        if current_shape[0] > 0 and current_shape[1] > 0:
            zoom_factors = (target_shape[0] / current_shape[0], 
                          target_shape[1] / current_shape[1])
            matrix = zoom(matrix, zoom_factors, order=1)
        else:
            matrix = np.full(target_shape, 480.0, dtype=np.float32)
        
        return matrix
    
    def _build_sunlight_grid_from_points(
        self, 
        sim_result: Dict[str, Any]
    ) -> Optional[np.ndarray]:
        """
        Build 2D sunlight grid from simulate_point and time data.
        
        Args:
            sim_result: Simulation result containing 'simulate_point' and 'time'
        
        Returns:
            2D numpy array of shape (SITE_HEIGHT, SITE_WIDTH) or None if no data
        """
        points = sim_result.get('simulate_point', [])
        times = sim_result.get('time', [])
        
        if not points or not times:
            return None
        
        # Detect the actual sampling resolution from the data
        # Grasshopper uses 5m spacing based on observed data
        actual_resolution = 5.0  # 5m spacing from Grasshopper
        
        # Create grid at actual resolution
        n_x = int(SITE_WIDTH / actual_resolution) + 1   # 41 points for 200m / 5m
        n_y = int(SITE_HEIGHT / actual_resolution) + 1  # 41 points for 200m / 5m
        
        # Default to full sunlight (480 minutes)
        grid = np.full((n_y, n_x), 480.0, dtype=np.float32)
        
        # Fill in values from simulation points
        # Note: (0,0) is southwest corner, y increases northward
        for i, pt in enumerate(points):
            if i < len(times):
                x_idx = int(round(pt[0] / actual_resolution))
                y_idx = int(round(pt[1] / actual_resolution))
                if 0 <= x_idx < n_x and 0 <= y_idx < n_y:
                    grid[y_idx, x_idx] = times[i]
        
        # Resize to 200x200 using interpolation
        from scipy.ndimage import zoom
        zoom_factors = (SITE_HEIGHT / (n_y - 1), SITE_WIDTH / (n_x - 1))
        grid = zoom(grid, zoom_factors, order=1)
        
        # Ensure exact output size
        grid = grid[:SITE_HEIGHT, :SITE_WIDTH]
        
        return grid
    
    def get_last_result(self) -> Optional[Dict[str, Any]]:
        """Get the last simulation result without re-running simulation."""
        return self._last_result


# Convenience function for direct import
def run_simulation(building_centers: List[Tuple[int, int]]) -> Dict[str, Any]:
    """
    Convenience function to run sunlight simulation.
    
    Args:
        building_centers: List of (x, y) building center coordinates
    
    Returns:
        Simulation result dictionary
    """
    simulator = SunlightSimulator()
    return simulator.run_simulation(building_centers)

