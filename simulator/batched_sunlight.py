"""
Batched Sunlight Simulation

Provides GPU-accelerated batched sunlight simulation for multiple environments.
Instead of processing each environment sequentially, this module batches all
environments' building states and runs ONE GPU computation for maximum efficiency.

Key Features:
- Batched ray-triangle intersection using Möller-Trumbore algorithm
- Supports variable number of buildings per environment (with padding)
- Shared ground points and sun rays across all environments
- Returns per-environment sunlight grids

Performance:
- Current (sequential): N environments = N GPU calls, ~1.7 SPS total regardless of N
- Batched: N environments = 1 GPU call, near-linear scaling with N
"""
import torch
import numpy as np
import yaml
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from utils.scene_loader import Obstacle


class BatchedSunlightAnalyzer:
    """
    Batched GPU sunlight analyzer that processes multiple environments simultaneously.
    
    This class implements the core batched ray-triangle intersection algorithm,
    allowing all environments to share a single GPU computation.
    """
    
    def __init__(
        self,
        n_envs: int,
        grid_size: int = 200,
        config_path: Optional[str] = None,
        device: str = "cuda",
        obstacles: Optional[List['Obstacle']] = None,
    ):
        """
        Initialize the batched sunlight analyzer.
        
        Args:
            n_envs: Number of environments to process in parallel
            grid_size: Size of the ground grid (grid_size x grid_size)
            config_path: Path to config.yaml. If None, uses default location.
            device: Computation device ("cuda" or "cpu")
            obstacles: Optional list of obstacles shared across all environments
        """
        self.n_envs = n_envs
        self.grid_size = grid_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.obstacles = obstacles or []
        
        # Load configuration
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"
        self._load_config(config_path)
        
        # Pre-compute shared resources (same for all environments)
        self.ground_points = self._create_ground_grid()  # (grid_size^2, 3)
        self.sun_rays = self._load_ray_directions()       # (n_rays, 3)
        self.num_points = self.ground_points.shape[0]
        self.num_rays = self.sun_rays.shape[0]
        
        # Building dimensions from config
        self.building_width = self.config['building']['default_width_ew']
        self.building_depth = self.config['building']['default_depth_ns']
        self.building_height = self.config['building']['default_height']
        
        # Pre-compute obstacle triangles (shared across all environments)
        self.obstacle_triangles = self._create_obstacle_meshes()
        self.num_obstacle_triangles = self.obstacle_triangles.shape[0] if self.obstacle_triangles is not None else 0
        
        # Cache for covered points mask (obstacles only, computed once)
        self._obstacle_covered_mask = self._compute_obstacle_covered_mask()
        
        print(f"BatchedSunlightAnalyzer initialized:")
        print(f"  Environments: {n_envs}")
        print(f"  Grid size: {grid_size}x{grid_size} ({self.num_points:,} points)")
        print(f"  Sun rays: {self.num_rays}")
        print(f"  Obstacles: {len(self.obstacles)} ({self.num_obstacle_triangles} triangles)")
        print(f"  Device: {self.device}")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file."""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        self.max_duration = self.config.get('sunlight', {}).get('max_duration', 480.0)
        self.batch_size = self.config.get('computation', {}).get('batch_size', 4000)
    
    def _create_ground_grid(self) -> torch.Tensor:
        """Create ground grid points (shared across all environments)."""
        x_points = torch.arange(0, self.grid_size, device=self.device, dtype=self.dtype)
        y_points = torch.arange(0, self.grid_size, device=self.device, dtype=self.dtype)
        
        xx, yy = torch.meshgrid(x_points, y_points, indexing='ij')
        zz = torch.full_like(xx, self.config.get('grid', {}).get('z', 0.9))
        
        points = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1)
        return points
    
    def _load_ray_directions(self) -> torch.Tensor:
        """Load sun ray directions (shared across all environments)."""
        ray_file = self.config.get('rays', {}).get('file', 'ray_directions/beijing.npy')
        ray_path = Path(__file__).parent / ray_file
        
        rays_np = np.load(ray_path)
        rays = torch.tensor(rays_np, dtype=self.dtype, device=self.device)
        return torch.nn.functional.normalize(rays, dim=1)
    
    def _create_obstacle_meshes(self) -> Optional[torch.Tensor]:
        """Create triangle meshes for all obstacles (shared across environments)."""
        if not self.obstacles:
            return None
        
        all_triangles = []
        for obstacle in self.obstacles:
            triangles = self._create_box_mesh(
                obstacle.x, obstacle.y,
                obstacle.width, obstacle.depth, obstacle.height
            )
            all_triangles.append(triangles)
        
        return torch.cat(all_triangles, dim=0) if all_triangles else None
    
    def _create_box_mesh(
        self, 
        center_x: float, 
        center_y: float,
        width: float,
        depth: float,
        height: float
    ) -> torch.Tensor:
        """Create a box mesh (12 triangles) for a building or obstacle."""
        half_w = width / 2
        half_d = depth / 2
        
        # 8 vertices
        vertices = torch.tensor([
            [center_x - half_w, center_y - half_d, 0],
            [center_x + half_w, center_y - half_d, 0],
            [center_x + half_w, center_y + half_d, 0],
            [center_x - half_w, center_y + half_d, 0],
            [center_x - half_w, center_y - half_d, height],
            [center_x + half_w, center_y - half_d, height],
            [center_x + half_w, center_y + half_d, height],
            [center_x - half_w, center_y + half_d, height],
        ], dtype=self.dtype, device=self.device)
        
        # 12 triangles (6 faces, 2 triangles each)
        faces = [
            [0, 1, 2], [0, 2, 3],  # Bottom
            [4, 5, 6], [4, 6, 7],  # Top
            [3, 2, 6], [3, 6, 7],  # North
            [0, 1, 5], [0, 5, 4],  # South
            [1, 2, 6], [1, 6, 5],  # East
            [0, 3, 7], [0, 7, 4],  # West
        ]
        
        triangles = torch.stack([
            torch.stack([vertices[i] for i in face])
            for face in faces
        ])
        
        return triangles  # (12, 3, 3)
    
    def _compute_obstacle_covered_mask(self) -> torch.Tensor:
        """Compute mask of points covered by obstacles (computed once)."""
        covered = torch.zeros(self.num_points, dtype=torch.bool, device=self.device)
        
        for obstacle in self.obstacles:
            half_w = obstacle.width / 2
            half_d = obstacle.depth / 2
            
            rel_x = self.ground_points[:, 0] - obstacle.x
            rel_y = self.ground_points[:, 1] - obstacle.y
            
            inside = (torch.abs(rel_x) <= half_w + 1e-6) & (torch.abs(rel_y) <= half_d + 1e-6)
            covered = covered | inside
        
        return covered
    
    def _create_batched_building_meshes(
        self,
        all_buildings: List[List[Tuple[int, int]]]
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Create batched triangle meshes for all environments' buildings.
        
        Args:
            all_buildings: List of building lists, one per environment
                          all_buildings[i] = [(x1,y1), (x2,y2), ...] for env i
        
        Returns:
            triangles: (n_envs, max_triangles, 3, 3) padded tensor
            valid_mask: (n_envs, max_triangles) boolean mask for valid triangles
            max_buildings: Maximum number of buildings across all environments
        """
        n_envs = len(all_buildings)
        
        # Find max buildings to determine padding size
        max_buildings = max(len(buildings) for buildings in all_buildings) if all_buildings else 0
        if max_buildings == 0:
            # No buildings in any environment
            return (
                torch.empty((n_envs, 0, 3, 3), device=self.device, dtype=self.dtype),
                torch.empty((n_envs, 0), device=self.device, dtype=torch.bool),
                0
            )
        
        triangles_per_building = 12
        max_triangles = max_buildings * triangles_per_building
        
        # Pre-allocate tensors
        all_triangles = torch.zeros(
            (n_envs, max_triangles, 3, 3),
            device=self.device, dtype=self.dtype
        )
        valid_mask = torch.zeros(
            (n_envs, max_triangles),
            device=self.device, dtype=torch.bool
        )
        
        # Fill in building triangles for each environment
        for env_idx, buildings in enumerate(all_buildings):
            for bldg_idx, (cx, cy) in enumerate(buildings):
                # Create mesh for this building
                mesh = self._create_box_mesh(
                    float(cx), float(cy),
                    self.building_width, self.building_depth, self.building_height
                )  # (12, 3, 3)
                
                # Place in batched tensor
                start_idx = bldg_idx * triangles_per_building
                end_idx = start_idx + triangles_per_building
                all_triangles[env_idx, start_idx:end_idx] = mesh
                valid_mask[env_idx, start_idx:end_idx] = True
        
        return all_triangles, valid_mask, max_buildings
    
    def _compute_building_covered_masks(
        self,
        all_buildings: List[List[Tuple[int, int]]]
    ) -> torch.Tensor:
        """
        Compute masks of points covered by buildings for each environment.
        
        Args:
            all_buildings: List of building lists per environment
        
        Returns:
            covered_masks: (n_envs, num_points) boolean tensor
        """
        n_envs = len(all_buildings)
        covered_masks = torch.zeros(
            (n_envs, self.num_points),
            device=self.device, dtype=torch.bool
        )
        
        half_w = self.building_width / 2
        half_d = self.building_depth / 2
        
        for env_idx, buildings in enumerate(all_buildings):
            for (cx, cy) in buildings:
                rel_x = self.ground_points[:, 0] - cx
                rel_y = self.ground_points[:, 1] - cy
                
                inside = (torch.abs(rel_x) <= half_w + 1e-6) & (torch.abs(rel_y) <= half_d + 1e-6)
                covered_masks[env_idx] = covered_masks[env_idx] | inside
        
        return covered_masks
    
    def ray_triangle_intersect_batched(
        self,
        ray_origins: torch.Tensor,     # (B, 3) or (n_envs, B, 3)
        ray_dirs: torch.Tensor,        # (B, 3) or (R, 3)
        triangles: torch.Tensor,       # (n_envs, T, 3, 3)
        valid_mask: torch.Tensor,      # (n_envs, T)
    ) -> torch.Tensor:
        """
        Batched ray-triangle intersection using Möller-Trumbore algorithm.
        
        For each environment, checks if rays intersect with ANY of its triangles.
        
        Args:
            ray_origins: Ray origin points (B, 3) - shared across envs
            ray_dirs: Ray directions (R, 3) - shared across envs
            triangles: Triangle vertices (n_envs, T, 3, 3) - per env
            valid_mask: Valid triangle mask (n_envs, T) - per env
        
        Returns:
            hits: (n_envs, B, R) boolean tensor - True if ray hits any triangle
        """
        n_envs = triangles.shape[0]
        num_triangles = triangles.shape[1]
        B = ray_origins.shape[0]
        R = ray_dirs.shape[0]
        
        if num_triangles == 0:
            return torch.zeros((n_envs, B, R), device=self.device, dtype=torch.bool)
        
        # Expand dimensions for broadcasting
        # ray_origins: (B, 3) -> (1, B, 1, 1, 3)
        # ray_dirs: (R, 3) -> (1, 1, R, 1, 3)
        # triangles: (n_envs, T, 3, 3) -> vertices extraction
        
        ray_origins_exp = ray_origins.view(1, B, 1, 1, 3)  # (1, B, 1, 1, 3)
        ray_dirs_exp = ray_dirs.view(1, 1, R, 1, 3)        # (1, 1, R, 1, 3)
        
        # Extract triangle vertices: (n_envs, T, 3, 3) -> (n_envs, 1, 1, T, 3)
        v0 = triangles[:, :, 0, :].view(n_envs, 1, 1, num_triangles, 3)
        v1 = triangles[:, :, 1, :].view(n_envs, 1, 1, num_triangles, 3)
        v2 = triangles[:, :, 2, :].view(n_envs, 1, 1, num_triangles, 3)
        
        # Edge vectors
        edge1 = v1 - v0  # (n_envs, 1, 1, T, 3)
        edge2 = v2 - v0  # (n_envs, 1, 1, T, 3)
        
        # Möller-Trumbore algorithm
        # h = cross(ray_dir, edge2)
        h = torch.cross(
            ray_dirs_exp.expand(n_envs, B, R, num_triangles, 3),
            edge2.expand(n_envs, B, R, num_triangles, 3),
            dim=4
        )  # (n_envs, B, R, T, 3)
        
        # det = dot(edge1, h)
        det = (edge1 * h).sum(dim=4)  # (n_envs, B, R, T)
        
        # Avoid division by zero
        mask_det = torch.abs(det) > 1e-8
        inv_det = torch.where(mask_det, 1.0 / det, torch.zeros_like(det))
        
        # s = ray_origin - v0
        s = ray_origins_exp - v0  # (n_envs, B, 1, T, 3)
        s = s.expand(n_envs, B, R, num_triangles, 3)
        
        # u = inv_det * dot(s, h)
        u = inv_det * (s * h).sum(dim=4)  # (n_envs, B, R, T)
        
        # q = cross(s, edge1)
        q = torch.cross(s, edge1.expand(n_envs, B, R, num_triangles, 3), dim=4)
        
        # v = inv_det * dot(ray_dir, q)
        v = inv_det * (ray_dirs_exp.expand(n_envs, B, R, num_triangles, 3) * q).sum(dim=4)
        
        # t = inv_det * dot(edge2, q)
        t = inv_det * (edge2.expand(n_envs, B, R, num_triangles, 3) * q).sum(dim=4)
        
        # Intersection conditions
        intersect = (
            mask_det &
            (u >= -1e-8) & (u <= 1.0 + 1e-8) &
            (v >= -1e-8) & (u + v <= 1.0 + 1e-8) &
            (t > 1e-8)
        )  # (n_envs, B, R, T)
        
        # Apply valid triangle mask
        valid_mask_exp = valid_mask.view(n_envs, 1, 1, num_triangles)
        intersect = intersect & valid_mask_exp
        
        # Any intersection across triangles
        hits = intersect.any(dim=3)  # (n_envs, B, R)
        
        # Clean up
        del h, det, mask_det, inv_det, s, u, q, v, t, intersect
        del v0, v1, v2, edge1, edge2, ray_origins_exp, ray_dirs_exp, valid_mask_exp
        
        return hits
    
    def analyze_batched(
        self,
        all_buildings: List[List[Tuple[int, int]]],
    ) -> List[np.ndarray]:
        """
        Analyze sunlight for all environments in ONE GPU call.
        
        This is the main entry point for batched simulation.
        
        Args:
            all_buildings: List of building lists, one per environment.
                          all_buildings[i] = [(x1,y1), (x2,y2), ...] for env i
        
        Returns:
            List of (grid_size, grid_size) numpy arrays with sunlight duration per point
        """
        assert len(all_buildings) == self.n_envs, \
            f"Expected {self.n_envs} building lists, got {len(all_buildings)}"
        
        # Step 1: Create batched building meshes
        building_triangles, building_valid_mask, max_buildings = \
            self._create_batched_building_meshes(all_buildings)
        
        # Step 2: Combine with obstacle triangles (if any)
        if self.obstacle_triangles is not None:
            # Repeat obstacle triangles for each environment
            obstacle_repeated = self.obstacle_triangles.unsqueeze(0).expand(
                self.n_envs, -1, -1, -1
            )
            obstacle_valid = torch.ones(
                (self.n_envs, self.num_obstacle_triangles),
                device=self.device, dtype=torch.bool
            )
            
            # Concatenate building and obstacle triangles
            if building_triangles.shape[1] > 0:
                all_triangles = torch.cat([building_triangles, obstacle_repeated], dim=1)
                all_valid_mask = torch.cat([building_valid_mask, obstacle_valid], dim=1)
            else:
                all_triangles = obstacle_repeated
                all_valid_mask = obstacle_valid
        else:
            all_triangles = building_triangles
            all_valid_mask = building_valid_mask
        
        num_total_triangles = all_triangles.shape[1]
        
        # Step 3: Compute covered masks (points under buildings/obstacles)
        building_covered = self._compute_building_covered_masks(all_buildings)
        # Combine with obstacle covered mask
        covered_masks = building_covered | self._obstacle_covered_mask.unsqueeze(0)
        
        # Step 4: Initialize results
        results = torch.zeros(
            (self.n_envs, self.num_points),
            device=self.device, dtype=torch.int32
        )
        
        # Step 5: Process uncovered points in batches
        # For efficiency, we process all environments together but batch by points
        
        # Find points that are uncovered in at least one environment
        any_uncovered = ~covered_masks.all(dim=0)  # (num_points,)
        uncovered_indices = torch.where(any_uncovered)[0]
        num_uncovered = uncovered_indices.shape[0]
        
        if num_uncovered == 0 or num_total_triangles == 0:
            # All points covered or no triangles - set max visibility for uncovered
            for env_idx in range(self.n_envs):
                uncovered_env = ~covered_masks[env_idx]
                results[env_idx, uncovered_env] = self.num_rays
            return self._results_to_grids(results)
        
        # Process in batches
        for start_idx in range(0, num_uncovered, self.batch_size):
            end_idx = min(start_idx + self.batch_size, num_uncovered)
            batch_indices = uncovered_indices[start_idx:end_idx]
            batch_points = self.ground_points[batch_indices]  # (batch, 3)
            batch_size = batch_points.shape[0]
            
            # Check ray-triangle intersection for all envs
            # hits: (n_envs, batch, n_rays)
            hits = self.ray_triangle_intersect_batched(
                batch_points, self.sun_rays,
                all_triangles, all_valid_mask
            )
            
            # Count visible rays (not hit)
            visible_counts = (~hits).sum(dim=2).int()  # (n_envs, batch)
            
            # Store results, but only for points that are actually uncovered in each env
            for env_idx in range(self.n_envs):
                env_uncovered = ~covered_masks[env_idx, batch_indices]
                results[env_idx, batch_indices] = torch.where(
                    env_uncovered,
                    visible_counts[env_idx],
                    torch.zeros_like(visible_counts[env_idx])
                )
            
            # Cleanup batch tensors
            del hits, visible_counts, batch_points
        
        # Cleanup
        del all_triangles, all_valid_mask, building_triangles, building_valid_mask
        del building_covered, covered_masks
        
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        return self._results_to_grids(results)
    
    def _results_to_grids(self, results: torch.Tensor) -> List[np.ndarray]:
        """Convert batched results to list of sunlight duration grids."""
        # results: (n_envs, num_points) ray counts
        # Convert to duration and reshape to grids
        
        time_per_ray = self.max_duration / self.num_rays
        
        grids = []
        for env_idx in range(self.n_envs):
            # Convert ray counts to time
            time_values = results[env_idx].float() * time_per_ray
            
            # Reshape to 2D grid
            grid = time_values.view(self.grid_size, self.grid_size).T
            grids.append(grid.cpu().numpy())
        
        return grids
    
    def get_sunlight_matrices(
        self,
        all_buildings: List[List[Tuple[int, int]]]
    ) -> List[np.ndarray]:
        """
        Convenience method matching SunlightSimulator.get_sunlight_matrix() interface.
        
        Args:
            all_buildings: List of building lists per environment
        
        Returns:
            List of (grid_size, grid_size) sunlight duration grids
        """
        return self.analyze_batched(all_buildings)


def test_batched_analyzer():
    """Test the batched analyzer."""
    print("=" * 60)
    print("Testing BatchedSunlightAnalyzer")
    print("=" * 60)
    
    import time
    
    # Test with 4 environments
    n_envs = 4
    analyzer = BatchedSunlightAnalyzer(n_envs=n_envs, grid_size=200)
    
    # Create test building configurations
    all_buildings = [
        [(50, 50), (100, 100)],           # Env 0: 2 buildings
        [(75, 75)],                         # Env 1: 1 building
        [(30, 30), (60, 60), (90, 90)],    # Env 2: 3 buildings
        [],                                  # Env 3: no buildings
    ]
    
    # Benchmark
    print("\nRunning batched simulation...")
    start = time.time()
    results = analyzer.analyze_batched(all_buildings)
    elapsed = time.time() - start
    
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Results: {len(results)} grids")
    for i, grid in enumerate(results):
        print(f"    Env {i}: shape={grid.shape}, mean={grid.mean():.1f}, "
              f"min={grid.min():.1f}, max={grid.max():.1f}")
    
    # Verify results make sense
    print("\nVerification:")
    print(f"  Env 3 (no buildings) should have high sunlight: max={results[3].max():.1f}")
    print(f"  Env 2 (3 buildings) should have shadows: min={results[2].min():.1f}")
    
    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    test_batched_analyzer()
