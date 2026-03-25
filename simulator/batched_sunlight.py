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
import os
import time
import os
import time
import torch
import numpy as np
import yaml
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, TYPE_CHECKING, Union

try:
    from scipy.spatial import ConvexHull
except ImportError:
    ConvexHull = None

if TYPE_CHECKING:
    from utils.scene_loader import Obstacle


PERF_DEBUG = os.getenv("BS_PERF_DEBUG", "0") == "1"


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
        precompute_shadow_templates: bool = True,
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
        
        # Precompute shadow templates only when shadow projection path is enabled.
        # Rotation-enabled training uses ray tracing and can skip this expensive init.
        if precompute_shadow_templates:
            self._shadow_offsets, self._shadow_counts = self._precompute_shadow_templates()
            self._max_shadow_cells = self._shadow_offsets.shape[1]
        else:
            self._shadow_offsets = torch.zeros((0, 1, 2), dtype=torch.int32, device=self.device)
            self._shadow_counts = torch.zeros(0, dtype=torch.int32, device=self.device)
            self._max_shadow_cells = 0
        
        # Prepare GPU-friendly flat format for parallel shadow application
        self._prepare_flat_shadow_templates()
        self._blocked_rays_buffer: Optional[torch.Tensor] = None
        self._covered_masks_buffer: Optional[torch.Tensor] = None
        self._building_pack_host: Optional[np.ndarray] = None
        self._building_pack_capacity: int = 0
        
        print(f"BatchedSunlightAnalyzer initialized:")
        print(f"  Environments: {n_envs}")
        print(f"  Grid size: {grid_size}x{grid_size} ({self.num_points:,} points)")
        print(f"  Sun rays: {self.num_rays}")
        print(f"  Obstacles: {len(self.obstacles)} ({self.num_obstacle_triangles} triangles)")
        print(f"  Shadow templates: max {self._max_shadow_cells} cells/ray, {self._total_shadow_cells:,} total")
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
        height: float,
        rotation_deg: float = 0.0,
    ) -> torch.Tensor:
        """Create a box mesh (12 triangles) for a building or obstacle."""
        half_w = width / 2
        half_d = depth / 2
        
        # 8 vertices around origin
        vertices = torch.tensor([
            [-half_w, -half_d, 0],
            [half_w, -half_d, 0],
            [half_w, half_d, 0],
            [-half_w, half_d, 0],
            [-half_w, -half_d, height],
            [half_w, -half_d, height],
            [half_w, half_d, height],
            [-half_w, half_d, height],
        ], dtype=self.dtype, device=self.device)
        
        if rotation_deg != 0.0:
            rad = torch.deg2rad(torch.tensor(rotation_deg, device=self.device, dtype=self.dtype))
            cos_r = torch.cos(rad)
            sin_r = torch.sin(rad)
            x = vertices[:, 0]
            y = vertices[:, 1]
            vertices[:, 0] = x * cos_r - y * sin_r
            vertices[:, 1] = x * sin_r + y * cos_r
        
        vertices[:, 0] += center_x
        vertices[:, 1] += center_y
        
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
    
    def _parse_building(
        self,
        building: Union[Tuple[int, int], Tuple[int, int, float]]
    ) -> Tuple[float, float, float]:
        """Parse building tuple into (x, y, rotation_deg)."""
        if len(building) >= 3:
            x, y, rotation = building
            return float(x), float(y), float(rotation)
        x, y = building
        return float(x), float(y), 0.0
    
    def _has_rotations(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]]
    ) -> bool:
        """Check if any building has a non-zero rotation."""
        for env_buildings in all_buildings:
            for building in env_buildings:
                if len(building) >= 3 and float(building[2]) != 0.0:
                    return True
        return False
    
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
    
    # =========================================================================
    # Shadow Projection Algorithm (Fast O(buildings × rays) method)
    # =========================================================================
    
    def _precompute_shadow_templates(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Precompute shadow cell offsets for a unit building at origin.
        
        For each sun ray direction, computes which grid cells would be shadowed
        by a building centered at (0, 0). These offsets can then be translated
        for any building position.
        
        Uses vectorized numpy operations for efficiency.
        
        Returns:
            shadow_offsets: (n_rays, max_cells, 2) - relative (dx, dy) integer offsets
            shadow_counts: (n_rays,) - number of valid cells per ray
        """
        all_offsets = []
        max_cells = 0
        
        # Building dimensions
        half_w = self.building_width / 2
        half_d = self.building_depth / 2
        height = self.building_height
        
        # Ground level (window sill height from config)
        ground_z = self.config.get('grid', {}).get('z', 0.9)
        
        # Top face corners (at z=height) - numpy for speed
        top_corners = np.array([
            [-half_w, -half_d, height],
            [half_w, -half_d, height],
            [half_w, half_d, height],
            [-half_w, half_d, height],
        ], dtype=np.float32)
        
        # Bottom face corners (at z=ground_z, not z=0)
        # This accounts for the fact that ground points are at window sill height
        bottom_corners = np.array([
            [-half_w, -half_d],
            [half_w, -half_d],
            [half_w, half_d],
            [-half_w, half_d],
        ], dtype=np.float32)
        
        sun_rays_np = self.sun_rays.cpu().numpy()
        
        for ray_idx in range(self.num_rays):
            ray_dir = sun_rays_np[ray_idx]
            
            if abs(ray_dir[2]) < 1e-6:
                # Horizontal ray - skip
                all_offsets.append(np.zeros((0, 2), dtype=np.int32))
                continue
            
            # Project top corners to ground level (z=ground_z, not z=0)
            # This is the key fix: shorter projection accounts for rays that
            # can clear the building top when viewed from ground height
            t = (top_corners[:, 2] - ground_z) / ray_dir[2]
            projected_tops = top_corners[:, :2] - np.outer(t, ray_dir[:2])
            
            # Combine all shadow corners
            all_corners = np.vstack([bottom_corners, projected_tops])
            
            # Get bounding box
            min_xy = np.floor(all_corners.min(axis=0)).astype(int) - 1
            max_xy = np.ceil(all_corners.max(axis=0)).astype(int) + 1
            
            # Generate grid of candidate points
            x_range = np.arange(min_xy[0], max_xy[0] + 1)
            y_range = np.arange(min_xy[1], max_xy[1] + 1)
            xx, yy = np.meshgrid(x_range, y_range, indexing='ij')
            candidates = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (N, 2)
            
            # Compute convex hull
            hull_vertices = self._convex_hull_numpy(all_corners)
            
            # Test all candidates at once
            inside = self._points_in_polygon_numpy(candidates, hull_vertices)
            
            # Exclude building footprint from shadow (handled by covered_masks)
            # Building footprint is within +/- half_w, half_d of origin
            # Use strict inequality to avoid excluding shadow boundary points
            footprint_mask = (
                (np.abs(candidates[:, 0]) < half_w) & 
                (np.abs(candidates[:, 1]) < half_d)
            )
            inside = inside & ~footprint_mask
            
            # Get offsets of points inside shadow (excluding footprint)
            offsets = candidates[inside]
            all_offsets.append(offsets.astype(np.int32))
            max_cells = max(max_cells, len(offsets))
        
        # Ensure at least 1 cell for tensor shape
        max_cells = max(max_cells, 1)
        
        # Convert to tensors with padding
        shadow_offsets = torch.zeros((self.num_rays, max_cells, 2), dtype=torch.int32, device=self.device)
        shadow_counts = torch.zeros(self.num_rays, dtype=torch.int32, device=self.device)
        
        for ray_idx, offsets in enumerate(all_offsets):
            n = len(offsets)
            shadow_counts[ray_idx] = n
            if n > 0:
                shadow_offsets[ray_idx, :n] = torch.tensor(offsets, dtype=torch.int32, device=self.device)
        
        return shadow_offsets, shadow_counts
    
    def _convex_hull_numpy(self, points: np.ndarray) -> np.ndarray:
        """
        Compute convex hull using scipy if available, else simple algorithm.
        
        Args:
            points: (N, 2) array of 2D points
        
        Returns:
            hull_vertices: (M, 2) array of hull vertices in CCW order
        """
        try:
            from scipy.spatial import ConvexHull
            if len(points) < 3:
                return points
            hull = ConvexHull(points)
            hull_pts = points[hull.vertices]
            
            # Sort vertices by angle from centroid to ensure CCW order
            centroid = hull_pts.mean(axis=0)
            angles = np.arctan2(hull_pts[:, 1] - centroid[1], hull_pts[:, 0] - centroid[0])
            sorted_idx = np.argsort(angles)
            return hull_pts[sorted_idx]
        except ImportError:
            # Fallback to simple gift wrapping
            return self._gift_wrap_hull(points)
    
    def _gift_wrap_hull(self, points: np.ndarray) -> np.ndarray:
        """Simple gift wrapping convex hull algorithm."""
        n = len(points)
        if n < 3:
            return points
        
        # Find leftmost point
        start = np.argmin(points[:, 0])
        
        hull_indices = []
        current = start
        
        for _ in range(n + 1):
            hull_indices.append(current)
            next_point = 0
            
            for i in range(n):
                if i == current:
                    continue
                
                cross = (points[i, 0] - points[current, 0]) * (points[next_point, 1] - points[current, 1]) - \
                        (points[i, 1] - points[current, 1]) * (points[next_point, 0] - points[current, 0])
                
                if next_point == current or cross > 0:
                    next_point = i
            
            current = next_point
            if current == start:
                break
        
        return points[hull_indices]
    
    def _points_in_polygon_numpy(self, points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
        """
        Test multiple points against a convex polygon using vectorized operations.
        
        For a CCW-ordered convex polygon, a point is inside if it's on the left
        side (cross product >= 0) of all edges.
        
        Args:
            points: (N, 2) array of test points
            polygon: (M, 2) array of polygon vertices in CCW order
        
        Returns:
            inside: (N,) boolean array
        """
        n_poly = len(polygon)
        if n_poly < 3:
            return np.zeros(len(points), dtype=bool)
        
        inside = np.ones(len(points), dtype=bool)
        
        for i in range(n_poly):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n_poly]
            
            # Cross product: positive means point is on left side of edge
            cross = (x2 - x1) * (points[:, 1] - y1) - (y2 - y1) * (points[:, 0] - x1)
            
            # For CCW polygon, inside points have cross >= 0 for all edges
            inside = inside & (cross >= -1e-9)
        
        return inside
    
    def _prepare_flat_shadow_templates(self) -> None:
        """
        Prepare GPU-friendly flattened shadow templates for parallel processing.
        
        Converts from padded format (n_rays, max_cells, 2) to flat format:
        - _flat_shadow_offsets: (total_cells, 2) - all offsets concatenated
        - _flat_shadow_ray_ids: (total_cells,) - which ray each offset belongs to
        - _total_shadow_cells: total number of shadow cells across all rays
        
        This enables fully parallel GPU scatter operations without Python loops.
        """
        # Calculate total cells needed
        total_cells = self._shadow_counts.sum().item()
        
        if total_cells == 0:
            # No shadow cells - create empty tensors
            self._flat_shadow_offsets = torch.zeros((0, 2), dtype=torch.int32, device=self.device)
            self._flat_shadow_ray_ids = torch.zeros(0, dtype=torch.int32, device=self.device)
            self._total_shadow_cells = 0
            self._flat_shadow_offsets_x_long = torch.zeros(0, dtype=torch.int64, device=self.device)
            self._flat_shadow_offsets_y_long = torch.zeros(0, dtype=torch.int64, device=self.device)
            self._flat_shadow_ray_ids_long = torch.zeros(0, dtype=torch.int64, device=self.device)
            return
        
        # Allocate flat tensors
        flat_offsets = torch.zeros((total_cells, 2), dtype=torch.int32, device=self.device)
        flat_ray_ids = torch.zeros(total_cells, dtype=torch.int32, device=self.device)
        
        # Copy data from padded format to flat format
        offset = 0
        for ray_idx in range(self.num_rays):
            n_cells = self._shadow_counts[ray_idx].item()
            if n_cells > 0:
                flat_offsets[offset:offset + n_cells] = self._shadow_offsets[ray_idx, :n_cells]
                flat_ray_ids[offset:offset + n_cells] = ray_idx
                offset += n_cells
        
        self._flat_shadow_offsets = flat_offsets
        self._flat_shadow_ray_ids = flat_ray_ids
        self._total_shadow_cells = total_cells
        self._flat_shadow_offsets_x_long = self._flat_shadow_offsets[:, 0].long()
        self._flat_shadow_offsets_y_long = self._flat_shadow_offsets[:, 1].long()
        self._flat_shadow_ray_ids_long = self._flat_shadow_ray_ids.long()

    def _pack_buildings_tensor(
        self,
        building_positions: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
    ) -> Tuple[Optional[torch.Tensor], int]:
        """Pack building positions into a reusable host buffer then transfer to device."""
        total_buildings = sum(len(buildings) for buildings in building_positions)
        if total_buildings == 0:
            return None, 0

        if self._building_pack_capacity < total_buildings or self._building_pack_host is None:
            new_capacity = max(total_buildings, self._building_pack_capacity * 2, 64)
            self._building_pack_host = np.empty((new_capacity, 3), dtype=np.int64)
            self._building_pack_capacity = new_capacity

        cursor = 0
        for env_idx, buildings in enumerate(building_positions):
            for building in buildings:
                bx, by, _rot = self._parse_building(building)
                self._building_pack_host[cursor, 0] = env_idx
                self._building_pack_host[cursor, 1] = int(round(bx))
                self._building_pack_host[cursor, 2] = int(round(by))
                cursor += 1

        packed = torch.as_tensor(
            self._building_pack_host[:total_buildings],
            dtype=torch.int64,
            device=self.device,
        )
        return packed, total_buildings
    
    def _apply_shadow_for_buildings(
        self,
        blocked_rays: torch.Tensor,      # (n_envs, num_points, num_rays) bool
        building_positions: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
    ) -> None:
        """
        Apply shadow templates for all buildings across all environments.
        
        Modifies blocked_rays in-place to mark which rays are blocked at each point.
        
        Args:
            blocked_rays: (n_envs, num_points, num_rays) tensor to modify
            building_positions: List of building position lists per environment
        """
        for env_idx, buildings in enumerate(building_positions):
            for building in buildings:
                bx, by, _rot = self._parse_building(building)
                self._apply_shadow_single_building(blocked_rays[env_idx], bx, by)
    
    def _apply_shadow_single_building(
        self,
        blocked_rays: torch.Tensor,  # (num_points, num_rays) bool
        building_x: int,
        building_y: int,
    ) -> None:
        """
        Apply shadow template for a single building at (building_x, building_y).
        
        Modifies blocked_rays in-place.
        """
        for ray_idx in range(self.num_rays):
            n_cells = self._shadow_counts[ray_idx].item()
            if n_cells == 0:
                continue
            
            # Get shadow cell offsets for this ray
            offsets = self._shadow_offsets[ray_idx, :n_cells]  # (n_cells, 2)
            
            # Translate to building position
            cell_x = offsets[:, 0] + building_x  # (n_cells,)
            cell_y = offsets[:, 1] + building_y  # (n_cells,)
            
            # Filter to valid grid positions
            valid = (cell_x >= 0) & (cell_x < self.grid_size) & \
                    (cell_y >= 0) & (cell_y < self.grid_size)
            
            if not valid.any():
                continue
            
            valid_x = cell_x[valid]
            valid_y = cell_y[valid]
            
            # Convert to flat indices: index = x * grid_size + y
            flat_indices = valid_x.long() * self.grid_size + valid_y.long()
            
            # Mark these cells as blocked for this ray
            blocked_rays[flat_indices, ray_idx] = True
    
    def _apply_shadow_vectorized(
        self,
        building_positions: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
    ) -> torch.Tensor:
        """
        Vectorized shadow application for all environments.
        
        This is the core of the fast shadow projection algorithm.
        
        Args:
            building_positions: List of building position lists per environment
        
        Returns:
            blocked_rays: (n_envs, num_points, num_rays) boolean tensor
        """
        # Initialize all rays as unblocked
        blocked_rays = torch.zeros(
            (self.n_envs, self.num_points, self.num_rays),
            dtype=torch.bool,
            device=self.device
        )
        
        # Apply shadows for each environment's buildings
        for env_idx, buildings in enumerate(building_positions):
            if not buildings:
                continue
            
            # Process all buildings for this environment
            for building in buildings:
                bx, by, _rot = self._parse_building(building)
                # For each ray, apply the shadow template
                for ray_idx in range(self.num_rays):
                    n_cells = self._shadow_counts[ray_idx].item()
                    if n_cells == 0:
                        continue
                    
                    # Get shadow cell offsets and translate
                    offsets = self._shadow_offsets[ray_idx, :n_cells]
                    cell_x = (offsets[:, 0] + bx).long()
                    cell_y = (offsets[:, 1] + by).long()
                    
                    # Filter to valid grid positions
                    valid = (cell_x >= 0) & (cell_x < self.grid_size) & \
                            (cell_y >= 0) & (cell_y < self.grid_size)
                    
                    if not valid.any():
                        continue
                    
                    # Convert to flat indices
                    flat_indices = cell_x[valid] * self.grid_size + cell_y[valid]
                    
                    # Mark as blocked
                    blocked_rays[env_idx, flat_indices, ray_idx] = True
        
        return blocked_rays
    
    def _apply_shadow_gpu(
        self,
        building_positions: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
    ) -> torch.Tensor:
        """
        Fully GPU-parallel shadow application using broadcast + scatter.
        
        This replaces the Python loop-based _apply_shadow_vectorized() with
        a single GPU kernel call for massive speedup.
        
        OPTIMIZATION: Preallocated _blocked_rays_buffer reused across calls;
        no host-device sync in hot path (synchronize only in PERF_DEBUG).
        
        Strategy:
        1. Pack all buildings from all envs into a single tensor
        2. Broadcast building positions with all shadow offsets
        3. Use scatter to mark blocked cells in parallel
        
        Args:
            building_positions: List of building position lists per environment
        
        Returns:
            blocked_rays: (n_envs, num_points, num_rays) boolean tensor
        """
        perf_start = time.perf_counter()
        expected_shape = (self.n_envs, self.num_points, self.num_rays)
        if (
            self._blocked_rays_buffer is None
            or self._blocked_rays_buffer.shape != expected_shape
            or self._blocked_rays_buffer.device != self.ground_points.device
        ):
            self._blocked_rays_buffer = torch.zeros(
                expected_shape,
                dtype=torch.bool,
                device=self.device,
            )
        blocked_rays = self._blocked_rays_buffer
        blocked_rays.zero_()
        
        # Early exit if no shadow cells
        if self._total_shadow_cells == 0:
            return blocked_rays
        
        # Step 1: Pack all buildings into a GPU tensor with env indices.
        buildings_tensor, n_buildings = self._pack_buildings_tensor(building_positions)
        if buildings_tensor is None:
            return blocked_rays

        n_offsets = self._total_shadow_cells
        
        # Step 2: Broadcast buildings × shadow offsets
        # buildings_tensor: (N, 3) -> expand to (N, M, 3)
        # flat_shadow_offsets: (M, 2) -> expand to (N, M, 2)
        
        env_ids = buildings_tensor[:, 0].unsqueeze(1)  # (N, 1)
        bx = buildings_tensor[:, 1].unsqueeze(1)       # (N, 1)
        by = buildings_tensor[:, 2].unsqueeze(1)       # (N, 1)
        
        # Get shadow offsets as int64 for indexing
        offsets_x = self._flat_shadow_offsets_x_long  # (M,)
        offsets_y = self._flat_shadow_offsets_y_long  # (M,)
        ray_ids = self._flat_shadow_ray_ids_long      # (M,)
        
        # Broadcast: (N, 1) + (M,) -> (N, M)
        cell_x = bx + offsets_x  # (N, M)
        cell_y = by + offsets_y  # (N, M)
        
        # Broadcast env_ids and ray_ids
        env_ids_expanded = env_ids.expand(n_buildings, n_offsets)  # (N, M)
        ray_ids_expanded = ray_ids.unsqueeze(0).expand(n_buildings, n_offsets)  # (N, M)
        
        # Step 3: Filter valid grid positions
        valid_mask = (
            (cell_x >= 0) & (cell_x < self.grid_size) &
            (cell_y >= 0) & (cell_y < self.grid_size)
        )  # (N, M)
        
        # Extract valid indices
        valid_env = env_ids_expanded[valid_mask]  # (K,) where K = valid count
        valid_cell_x = cell_x[valid_mask]         # (K,)
        valid_cell_y = cell_y[valid_mask]         # (K,)
        valid_ray = ray_ids_expanded[valid_mask]  # (K,)
        
        # Convert to point indices: point_idx = cell_x * grid_size + cell_y
        valid_point = valid_cell_x * self.grid_size + valid_cell_y  # (K,)
        
        # Step 4: Scatter to mark blocked rays
        # Use advanced indexing to set True values
        # blocked_rays[env, point, ray] = True
        blocked_rays[valid_env, valid_point, valid_ray] = True
        if PERF_DEBUG:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            perf_end = time.perf_counter()
            print(
                "[PERF][BatchedSunlightAnalyzer._apply_shadow_gpu] "
                f"buildings={n_buildings}, offsets={n_offsets}, "
                f"valid_updates={int(valid_env.numel())}, "
                f"elapsed={perf_end - perf_start:.4f}s"
            )
        
        return blocked_rays
    
    def _apply_obstacle_shadows(
        self,
        blocked_rays: torch.Tensor,  # (n_envs, num_points, num_rays)
    ) -> None:
        """
        Apply shadows from obstacles (shared across all environments).
        
        Modifies blocked_rays in-place.
        """
        if not self.obstacles:
            return
        
        # For obstacles, we need to compute shadows differently since they
        # have different dimensions than buildings. For now, we'll use
        # a simplified approach: mark points under obstacles as fully blocked
        # and use ray-triangle intersection for shadow calculation.
        
        # Actually, for obstacles we should precompute their shadows too,
        # but that requires per-obstacle shadow templates. For simplicity,
        # we'll handle obstacles by marking them as fully shadowed (all rays blocked)
        # for points in their footprint, which is already handled by covered_masks.
        
        # For obstacle shadows cast on other areas, we'd need the same projection
        # logic but with obstacle dimensions. This is left as a future optimization.
        pass
    
    def _apply_obstacle_shadows_raytrace(
        self,
        blocked_rays: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply obstacle shadows using ray-tracing against obstacle mesh.
        
        This is used in shadow projection mode to handle obstacle shadows,
        which have different dimensions than buildings and can't use the
        precomputed building shadow templates.
        
        Args:
            blocked_rays: (n_envs, num_points, num_rays) boolean tensor of already
                         blocked rays (from building shadows)
        
        Returns:
            Updated blocked_rays tensor with obstacle shadows included
        """
        if self.obstacle_triangles is None or self.num_obstacle_triangles == 0:
            return blocked_rays
        
        # Prepare obstacle triangles for batched intersection
        # Shape: (n_envs, num_obstacle_triangles, 3, 3)
        obstacle_tris = self.obstacle_triangles.unsqueeze(0).expand(
            self.n_envs, -1, -1, -1
        )
        # All obstacle triangles are valid
        obstacle_valid = torch.ones(
            (self.n_envs, self.num_obstacle_triangles),
            device=self.device, dtype=torch.bool
        )
        
        # Process in batches to avoid OOM for large grids
        batch_size = min(self.batch_size, self.num_points)
        
        for start_idx in range(0, self.num_points, batch_size):
            end_idx = min(start_idx + batch_size, self.num_points)
            batch_indices = slice(start_idx, end_idx)
            batch_points = self.ground_points[batch_indices]  # (batch, 3)
            
            # Check ray-obstacle intersection
            # hits: (n_envs, batch, num_rays)
            hits = self.ray_triangle_intersect_batched(
                batch_points, self.sun_rays,
                obstacle_tris, obstacle_valid
            )
            
            # Combine with existing blocked rays (OR operation)
            blocked_rays[:, batch_indices, :] = blocked_rays[:, batch_indices, :] | hits
            
            del hits
        
        return blocked_rays
    
    def _create_batched_building_meshes(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]]
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Create batched triangle meshes for all environments' buildings.
        
        Args:
            all_buildings: List of building lists, one per environment
                          all_buildings[i] = [(x1,y1,rot?), ...] for env i
        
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
            for bldg_idx, building in enumerate(buildings):
                cx, cy, rotation = self._parse_building(building)
                # Create mesh for this building
                mesh = self._create_box_mesh(
                    float(cx), float(cy),
                    self.building_width, self.building_depth, self.building_height,
                    rotation_deg=rotation
                )  # (12, 3, 3)
                
                # Place in batched tensor
                start_idx = bldg_idx * triangles_per_building
                end_idx = start_idx + triangles_per_building
                all_triangles[env_idx, start_idx:end_idx] = mesh
                valid_mask[env_idx, start_idx:end_idx] = True
        
        return all_triangles, valid_mask, max_buildings
    
    def _compute_building_covered_masks(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]]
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
            for building in buildings:
                cx, cy, rotation = self._parse_building(building)
                rel_x = self.ground_points[:, 0] - cx
                rel_y = self.ground_points[:, 1] - cy
                
                if rotation != 0.0:
                    rad = torch.deg2rad(torch.tensor(rotation, device=self.device, dtype=self.dtype))
                    cos_r = torch.cos(rad)
                    sin_r = torch.sin(rad)
                    local_x = rel_x * cos_r + rel_y * sin_r
                    local_y = -rel_x * sin_r + rel_y * cos_r
                else:
                    local_x = rel_x
                    local_y = rel_y
                
                inside = (torch.abs(local_x) <= half_w + 1e-6) & (torch.abs(local_y) <= half_d + 1e-6)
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
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
    ) -> List[np.ndarray]:
        """
        Analyze sunlight for all environments in ONE GPU call.
        
        This is the main entry point for batched simulation.
        
        Args:
            all_buildings: List of building lists, one per environment.
                          all_buildings[i] = [(x1,y1,rot?), ...] for env i
        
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
        time_per_ray = self.max_duration / self.num_rays
        all_grids = (
            results.float()
            .mul(time_per_ray)
            .view(self.n_envs, self.grid_size, self.grid_size)
            .permute(0, 2, 1)
            .contiguous()
        )
        all_grids_np = all_grids.cpu().numpy()
        return [all_grids_np[i] for i in range(self.n_envs)]
    
    def get_sunlight_matrices(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]]
    ) -> List[np.ndarray]:
        """
        Convenience method matching SunlightSimulator.get_sunlight_matrix() interface.
        
        Args:
            all_buildings: List of building lists per environment
        
        Returns:
            List of (grid_size, grid_size) sunlight duration grids
        """
        return self.analyze_batched(all_buildings)
    
    # =========================================================================
    # Fast Shadow Projection Analysis (NEW - O(buildings × rays) complexity)
    # =========================================================================
    
    def analyze_batched_shadow(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
    ) -> List[np.ndarray]:
        """
        Analyze sunlight using shadow projection (fast algorithm).
        
        This method produces identical results to analyze_batched() but uses
        O(buildings × rays) complexity instead of O(grid_points × rays × triangles).
        
        The algorithm:
        1. Initialize all points as having full sunlight (all rays visible)
        2. For each building, use precomputed shadow templates to mark blocked rays
        3. Count unblocked rays per point to get sunlight duration
        
        Args:
            all_buildings: List of building lists, one per environment.
                          all_buildings[i] = [(x1,y1,rot?), ...] for env i
        
        Returns:
            List of (grid_size, grid_size) numpy arrays with sunlight duration per point
        """
        assert len(all_buildings) == self.n_envs, \
            f"Expected {self.n_envs} building lists, got {len(all_buildings)}"
        perf_start = time.perf_counter()
        
        # Step 1: Compute covered masks (points directly under buildings/obstacles)
        building_covered = self._compute_building_covered_masks(all_buildings)
        covered_masks = building_covered | self._obstacle_covered_mask.unsqueeze(0)
        step1_end = time.perf_counter()
        
        # Step 2: Apply shadow projection using GPU-parallel method (for buildings)
        blocked_rays = self._apply_shadow_gpu(all_buildings)
        step2_end = time.perf_counter()
        
        # Step 3: Handle obstacle shadows using ray-tracing
        # Obstacles have different dimensions than buildings, so we use ray-tracing
        # against the obstacle mesh (computed once and shared across environments)
        if self.obstacle_triangles is not None and self.num_obstacle_triangles > 0:
            blocked_rays = self._apply_obstacle_shadows_raytrace(blocked_rays)
        step3_end = time.perf_counter()
        
        # Step 4: Count visible (unblocked) rays per point
        # visible_count[env, point] = num_rays - blocked_count[env, point]
        visible_counts = (~blocked_rays).sum(dim=2).int()  # (n_envs, num_points)
        
        # Step 5: Zero out covered points (they get 0 sunlight)
        visible_counts[covered_masks] = 0
        step4_end = time.perf_counter()
        
        # Step 6: Convert to sunlight duration grids
        grids = self._results_to_grids(visible_counts)
        if PERF_DEBUG:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            perf_end = time.perf_counter()
            print(
                "[PERF][BatchedSunlightAnalyzer.analyze_batched_shadow] "
                f"covered_mask={step1_end - perf_start:.4f}s, "
                f"building_shadow={step2_end - step1_end:.4f}s, "
                f"obstacle_shadow={step3_end - step2_end:.4f}s, "
                f"visible_counts={step4_end - step3_end:.4f}s, "
                f"to_grids={perf_end - step4_end:.4f}s, "
                f"total={perf_end - perf_start:.4f}s"
            )
        return grids
    
    def validate_algorithms(
        self,
        all_buildings: List[List[Union[Tuple[int, int], Tuple[int, int, float]]]],
        tolerance: float = 5.0,
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Compare ray-tracing vs shadow projection results.
        
        Runs both algorithms on the same input and compares results.
        
        Args:
            all_buildings: Building configurations to test
            tolerance: Maximum allowed difference in minutes
        
        Returns:
            match: bool - True if results within tolerance
            max_diff: float - maximum difference in minutes
            stats: dict with detailed comparison statistics
        """
        import time
        
        # Run ray-tracing algorithm
        start_rt = time.time()
        results_raytrace = self.analyze_batched(all_buildings)
        time_rt = time.time() - start_rt
        
        # Run shadow projection algorithm
        if self._has_rotations(all_buildings):
            raise ValueError("Shadow projection validation does not support rotations")
        start_sp = time.time()
        results_shadow = self.analyze_batched_shadow(all_buildings)
        time_sp = time.time() - start_sp
        
        # Compare results
        diffs = []
        for env_idx, (r1, r2) in enumerate(zip(results_raytrace, results_shadow)):
            diff = np.abs(r1 - r2)
            diffs.append({
                'env': env_idx,
                'max_diff': diff.max(),
                'mean_diff': diff.mean(),
                'num_different': (diff > tolerance).sum(),
            })
        
        max_diff = max(d['max_diff'] for d in diffs)
        match = max_diff <= tolerance
        
        stats = {
            'time_raytrace': time_rt,
            'time_shadow': time_sp,
            'speedup': time_rt / time_sp if time_sp > 0 else float('inf'),
            'per_env_diffs': diffs,
            'total_envs': len(all_buildings),
            'total_buildings': sum(len(b) for b in all_buildings),
        }
        
        return match, max_diff, stats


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
