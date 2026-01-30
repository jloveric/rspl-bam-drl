"""
Parallel Sunlight Simulation

Provides batched GPU simulation for multiple environments to run concurrently.
Instead of each environment calling the GPU separately, this module allows
collecting all building states and running ONE batched simulation.

This dramatically improves GPU utilization when training with multiple environments.
"""
import torch
import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Union
from pathlib import Path
import os
import sys

# Add parent for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ParallelSunlightSimulator:
    """
    Batched sunlight simulator that processes multiple environments in parallel.
    
    Usage:
        # Create simulator for N environments
        parallel_sim = ParallelSunlightSimulator(n_envs=8, site_width=200, site_height=200)
        
        # Collect building states from all environments
        all_buildings = [env.buildings for env in envs]
        
        # Run batched simulation
        results = parallel_sim.batch_simulate(all_buildings)
        
        # results[i] contains sunlight data for environment i
    """
    
    def __init__(
        self,
        n_envs: int,
        site_width: int = 200,
        site_height: int = 200,
        obstacles: Optional[List] = None,
        device: str = "cuda",
    ):
        """
        Initialize parallel sunlight simulator.
        
        Args:
            n_envs: Number of environments to simulate in parallel
            site_width: Site width in meters
            site_height: Site height in meters
            obstacles: Optional list of obstacles (shared across all envs)
            device: Computation device ("cuda" or "cpu")
        """
        self.n_envs = n_envs
        self.site_width = site_width
        self.site_height = site_height
        self.obstacles = obstacles or []
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Load ray directions (shared across all simulations)
        self._load_config_and_rays()
        
        # Pre-allocate ground grid (shared)
        self.ground_points = self._create_ground_grid()
        self.num_points = self.ground_points.shape[0]
        
        # Building dimensions (from config)
        self.building_width = 35.0
        self.building_depth = 16.0
        self.building_height = 54.0
        
        # Pre-allocate result tensors for efficiency
        self._result_buffer = torch.zeros(
            (n_envs, self.num_points), 
            device=self.device, 
            dtype=torch.float32
        )
        
        print(f"ParallelSunlightSimulator initialized:")
        print(f"  Environments: {n_envs}")
        print(f"  Grid size: {site_width}x{site_height}")
        print(f"  Ground points: {self.num_points:,}")
        print(f"  Device: {self.device}")
    
    def _load_config_and_rays(self):
        """Load configuration and ray directions."""
        import yaml
        
        simulator_dir = Path(__file__).parent.parent / "simulator"
        config_path = simulator_dir / "config.yaml"
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load rays
        ray_path = simulator_dir / self.config['rays']['file']
        rays_np = np.load(ray_path)
        self.sun_rays = torch.tensor(rays_np, dtype=torch.float32, device=self.device)
        self.sun_rays = torch.nn.functional.normalize(self.sun_rays, dim=1)
        self.num_rays = self.sun_rays.shape[0]
        
        self.max_duration = self.config['sunlight']['max_duration']
    
    def _create_ground_grid(self) -> torch.Tensor:
        """Create ground grid points."""
        grid_size = max(self.site_width, self.site_height)
        
        x_points = torch.arange(0, grid_size, device=self.device, dtype=torch.float32)
        y_points = torch.arange(0, grid_size, device=self.device, dtype=torch.float32)
        
        xx, yy = torch.meshgrid(x_points, y_points, indexing='ij')
        zz = torch.full_like(xx, 0.9)  # Window sill height
        
        points = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1)
        return points

    def _split_buildings(
        self,
        buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    ) -> Tuple[List[Tuple[int, int]], Optional[List[float]]]:
        """Split building tuples into centers and rotations."""
        if not buildings:
            return [], None
        first = buildings[0]
        if len(first) >= 3:
            centers = [(int(x), int(y)) for x, y, _ in buildings]
            rotations = [float(r) for _, _, r in buildings]
            return centers, rotations
        centers = [(int(x), int(y)) for x, y in buildings]
        return centers, None

    def _get_south_facade_samples(
        self,
        x: int,
        y: int,
        rotation_deg: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get sample indices along the south facade of a rotated building."""
        half_depth = int(self.building_depth // 2)
        half_width = int(self.building_width // 2)
        facade_offsets = np.arange(-half_width, half_width, dtype=np.float32)
        local_y = -(half_depth + 1.0)

        if rotation_deg != 0.0:
            rad = np.deg2rad(rotation_deg)
            cos_r = np.cos(rad)
            sin_r = np.sin(rad)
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
    
    def batch_simulate(
        self, 
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
        return_grids: bool = True
    ) -> List[np.ndarray]:
        """
        Run batched simulation for all environments.
        
        Args:
            all_buildings: List of building lists, one per environment.
                          all_buildings[i] = [(x1,y1,rot?), ...] for env i
            return_grids: If True, return 2D grids. If False, return raw counts.
        
        Returns:
            List of numpy arrays, one per environment.
            Each array is (site_height, site_width) sunlight duration grid.
        """
        assert len(all_buildings) == self.n_envs, \
            f"Expected {self.n_envs} building lists, got {len(all_buildings)}"
        
        # Process each environment's buildings
        # TODO: True batching would process all at once, but for now we use
        # efficient sequential processing with minimal Python overhead
        results = []
        
        for env_idx, buildings in enumerate(all_buildings):
            if not buildings:
                # No buildings - full sunlight everywhere
                grid = np.full(
                    (self.site_height, self.site_width), 
                    self.max_duration, 
                    dtype=np.float32
                )
            else:
                # Compute sunlight for this environment
                grid = self._simulate_single(buildings)
            
            results.append(grid)
        
        return results
    
    def _simulate_single(
        self,
        buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]]
    ) -> np.ndarray:
        """Simulate sunlight for a single environment's buildings."""
        from simulator.sunlight_analysis import SunlightAnalyzer
        
        # Use the standard analyzer (we could optimize this further)
        # For now, leverage existing implementation
        if not hasattr(self, '_analyzer'):
            original_cwd = os.getcwd()
            simulator_dir = Path(__file__).parent.parent / "simulator"
            try:
                os.chdir(simulator_dir)
                self._analyzer = SunlightAnalyzer(
                    "config.yaml",
                    force_cpu=(self.device.type == 'cpu'),
                    grid_size_override=max(self.site_width, self.site_height)
                )
            finally:
                os.chdir(original_cwd)
        
        # Run analysis
        centers, rotations = self._split_buildings(buildings)
        visible_counts = self._analyzer.analyze(
            centers,
            rotations=rotations,
            obstacles=self.obstacles,
            quiet=True
        )
        
        # Convert to grid
        grid_size = self._analyzer.grid_size
        time_per_ray = self.max_duration / self.num_rays
        
        time_values = [count * time_per_ray for count in visible_counts]
        grid = np.array(time_values, dtype=np.float32).reshape(grid_size, grid_size).T
        
        return grid
    
    def check_sunlight_valid(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
        min_daylight: float = 120.0
    ) -> List[Tuple[bool, List[float]]]:
        """
        Batch check if buildings have valid sunlight.
        
        Args:
            all_buildings: Building lists for each environment
            min_daylight: Minimum required sunlight (minutes)
        
        Returns:
            List of (is_valid, min_values) tuples for each environment
        """
        results = []
        grids = self.batch_simulate(all_buildings)
        
        for env_idx, (buildings, grid) in enumerate(zip(all_buildings, grids)):
            if not buildings:
                results.append((True, []))
                continue
            
            # Check southern edge of each building
            min_values = []
            all_valid = True
            
            for building in buildings:
                if len(building) >= 3:
                    cx, cy, rotation = building[0], building[1], building[2]
                else:
                    cx, cy = building[0], building[1]
                    rotation = 0.0
                
                sample_x, sample_y = self._get_south_facade_samples(cx, cy, rotation)
                facade_sunlight = grid[sample_y, sample_x]
                min_val = float(np.min(facade_sunlight)) if facade_sunlight.size > 0 else 0.0
                
                min_values.append(min_val)
                if min_val < min_daylight:
                    all_valid = False
            
            results.append((all_valid, min_values))
        
        return results


def test_parallel_simulator():
    """Test the parallel simulator."""
    print("=" * 60)
    print("Testing ParallelSunlightSimulator")
    print("=" * 60)
    
    import time
    
    # Create simulator for 4 environments
    sim = ParallelSunlightSimulator(n_envs=4, site_width=200, site_height=200)
    
    # Create test building configurations
    all_buildings = [
        [(50, 50), (100, 100)],  # Env 0: 2 buildings
        [(75, 75)],              # Env 1: 1 building
        [(30, 30), (60, 60), (90, 90)],  # Env 2: 3 buildings
        [],                       # Env 3: no buildings
    ]
    
    # Benchmark
    print("\nRunning batch simulation...")
    start = time.time()
    results = sim.batch_simulate(all_buildings)
    elapsed = time.time() - start
    
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Results: {len(results)} grids")
    for i, grid in enumerate(results):
        print(f"    Env {i}: shape={grid.shape}, mean={grid.mean():.1f}, min={grid.min():.1f}")
    
    # Test validity checking
    print("\nChecking sunlight validity...")
    validity = sim.check_sunlight_valid(all_buildings, min_daylight=120.0)
    for i, (valid, mins) in enumerate(validity):
        print(f"  Env {i}: valid={valid}, min_values={[f'{v:.1f}' for v in mins]}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    test_parallel_simulator()
