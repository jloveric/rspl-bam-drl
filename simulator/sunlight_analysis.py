# sunlight_analysis.py
import torch
import numpy as np
import yaml
import random
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, TYPE_CHECKING
from contextlib import nullcontext
import time
import json

# Type hint for Obstacle without circular import
if TYPE_CHECKING:
    from utils.scene_loader import Obstacle


class SunlightAnalyzer:
    def __init__(self, config_path: str = "config.yaml", force_cpu: bool = False,
                 grid_size_override: Optional[int] = None,
                 cuda_stream: Optional[torch.cuda.Stream] = None):
        """初始化日照分析器
        
        Args:
            config_path: Path to config file
            force_cpu: If True, force CPU computation (for multiprocessing workers)
            grid_size_override: If provided, overrides the grid size from config.
                               Use this to support different site dimensions per scene.
            cuda_stream: Optional CUDA stream for parallel execution. If provided,
                        all GPU operations will use this stream, allowing multiple
                        analyzers to run concurrently on the same GPU.
        """
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 设置计算设备和精度
        if force_cpu:
            self.device = torch.device('cpu')
        else:
            self.device = torch.device(self.config['computation']['device'])
        
        # 使用单精度计算和存储
        self.dtype = torch.float32
        
        # CUDA stream for parallel execution
        # If not provided, create a new stream for this analyzer
        self.cuda_stream = cuda_stream
        if self.cuda_stream is None and self.device.type == 'cuda':
            self.cuda_stream = torch.cuda.Stream(device=self.device)
        
        # 预计算地面网格点 (use override if provided, else config value)
        self.grid_size = grid_size_override if grid_size_override is not None else self.config['grid']['size']
        self.ground_points = self._create_ground_grid()
        
        # 加载射线方向
        self.sun_rays = self._load_ray_directions()
        self.num_rays = self.sun_rays.shape[0]
        
        # 建筑默认尺寸 (Building default dimensions)
        # Naming convention: width_ew = East-West, depth_ns = North-South
        self.building_width_ew = self.config['building']['default_width_ew']
        self.building_depth_ns = self.config['building']['default_depth_ns']
        self.building_height = self.config['building']['default_height']
        
        # 性能统计
        self.stats = {"total_checks": 0, "intersections": 0}
    
    def _create_ground_grid(self) -> torch.Tensor:
        """创建地面网格点
        
        IMPORTANT: Uses torch.arange to create INTEGER grid coordinates (0, 1, 2, ..., 199).
        This ensures 1:1 mapping between grid indices and meter coordinates.
        
        Previous bug: torch.linspace(0, 199, 200) created NON-integer coordinates
        like [0, 0.995, 1.99, ...] which caused lookup mismatches in the environment.
        """
        # Use arange to get exact integer coordinates: 0, 1, 2, ..., grid_size-1
        # This ensures 1m = 1 grid index for consistent lookups
        x_points = torch.arange(
            0, self.grid_size,
            device=self.device, dtype=self.dtype
        )
        y_points = torch.arange(
            0, self.grid_size,
            device=self.device, dtype=self.dtype
        )
        
        xx, yy = torch.meshgrid(x_points, y_points, indexing='ij')
        zz = torch.full_like(xx, self.config['grid']['z'], dtype=self.dtype)
        
        points = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1)
        return points
    
    def _load_ray_directions(self) -> torch.Tensor:
        """加载射线方向"""
        ray_path = Path(self.config['rays']['file'])
        rays_np = np.load(ray_path)
        
        rays = torch.tensor(rays_np, dtype=self.dtype, device=self.device)
        return torch.nn.functional.normalize(rays, dim=1)
    
    def create_building_mesh(self, base_center: Tuple[int, int], 
                            rotation: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        创建建筑网格并计算包围盒
        返回: (三角形顶点, 包围盒)
        """
        base_x, base_y = float(base_center[0]), float(base_center[1])
        # half_ew = half width East-West, half_ns = half depth North-South
        half_ew, half_ns = self.building_width_ew / 2, self.building_depth_ns / 2
        height = self.building_height
        
        # 8个顶点 (8 vertices of the building box)
        # X axis = East-West (half_ew), Y axis = North-South (half_ns)
        vertices_base = torch.tensor([
            [-half_ew, -half_ns, 0], [half_ew, -half_ns, 0], [half_ew, half_ns, 0], [-half_ew, half_ns, 0],
            [-half_ew, -half_ns, height], [half_ew, -half_ns, height], [half_ew, half_ns, height], [-half_ew, half_ns, height]
        ], dtype=self.dtype, device=self.device)
        
        # 应用旋转
        if rotation != 0:
            rad = torch.deg2rad(torch.tensor(rotation, dtype=self.dtype, device=self.device))
            cos_r, sin_r = torch.cos(rad), torch.sin(rad)
            
            # 只旋转x,y坐标
            x = vertices_base[:, 0]
            y = vertices_base[:, 1]
            vertices_base[:, 0] = x * cos_r - y * sin_r
            vertices_base[:, 1] = x * sin_r + y * cos_r
        
        # 平移到建筑中心
        vertices = vertices_base + torch.tensor([base_x, base_y, 0], 
                                               dtype=self.dtype, device=self.device)
        
        # 创建三角形（6个面，12个三角形）
        faces = [
            # 底面
            [0, 1, 2], [0, 2, 3],
            # 顶面
            [4, 5, 6], [4, 6, 7],
            # 北面
            [3, 2, 6], [3, 6, 7],
            # 南面
            [0, 1, 5], [0, 5, 4],
            # 东面
            [1, 2, 6], [1, 6, 5],
            # 西面
            [0, 3, 7], [0, 7, 4],
        ]
        
        triangles = torch.stack([vertices[i] for tri in faces for i in tri])
        triangles = triangles.reshape(len(faces), 3, 3)
        
        # 计算建筑的2D包围盒（用于快速剔除）
        x_min = torch.min(vertices[:, 0]) - 1.0
        x_max = torch.max(vertices[:, 0]) + 1.0
        y_min = torch.min(vertices[:, 1]) - 1.0
        y_max = torch.max(vertices[:, 1]) + 1.0
        bbox = torch.tensor([x_min, x_max, y_min, y_max], 
                           dtype=self.dtype, device=self.device)
        
        return triangles, bbox
    
    def create_obstacle_mesh(self, obstacle: 'Obstacle') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create a mesh for a scene obstacle (similar to building mesh).
        
        Args:
            obstacle: Obstacle object with x, y, width, depth, height attributes
        
        Returns:
            Tuple of (triangles tensor, bounding box tensor)
        """
        base_x, base_y = float(obstacle.x), float(obstacle.y)
        l2, w2 = obstacle.width / 2, obstacle.depth / 2
        height = obstacle.height
        
        # 8 vertices for the box
        vertices_base = torch.tensor([
            [-l2, -w2, 0], [l2, -w2, 0], [l2, w2, 0], [-l2, w2, 0],
            [-l2, -w2, height], [l2, -w2, height], [l2, w2, height], [-l2, w2, height]
        ], dtype=self.dtype, device=self.device)
        
        # Translate to obstacle center
        vertices = vertices_base + torch.tensor([base_x, base_y, 0], 
                                               dtype=self.dtype, device=self.device)
        
        # Create triangles (6 faces, 12 triangles)
        faces = [
            # Bottom face
            [0, 1, 2], [0, 2, 3],
            # Top face
            [4, 5, 6], [4, 6, 7],
            # North face
            [3, 2, 6], [3, 6, 7],
            # South face
            [0, 1, 5], [0, 5, 4],
            # East face
            [1, 2, 6], [1, 6, 5],
            # West face
            [0, 3, 7], [0, 7, 4],
        ]
        
        triangles = torch.stack([vertices[i] for tri in faces for i in tri])
        triangles = triangles.reshape(len(faces), 3, 3)
        
        # Compute bounding box
        x_min = torch.min(vertices[:, 0]) - 1.0
        x_max = torch.max(vertices[:, 0]) + 1.0
        y_min = torch.min(vertices[:, 1]) - 1.0
        y_max = torch.max(vertices[:, 1]) + 1.0
        bbox = torch.tensor([x_min, x_max, y_min, y_max], 
                           dtype=self.dtype, device=self.device)
        
        return triangles, bbox
    
    def ray_triangle_intersect_batch(self, 
                                   ray_origin: torch.Tensor,  # (B, 3)
                                   ray_dir: torch.Tensor,     # (B, 3)
                                   triangles: torch.Tensor    # (T, 3, 3)
                                   ) -> torch.Tensor:
        """
        批量射线-三角形相交检测
        返回: (B, T) 布尔张量，表示每条射线是否与每个三角形相交
        """
        B = ray_origin.shape[0]  # 射线数量
        T = triangles.shape[0]   # 三角形数量
        
        # 扩展维度以支持广播
        # ray_origin: (B, 1, 3), ray_dir: (B, 1, 3)
        # triangles: (1, T, 3, 3)
        ray_origin_exp = ray_origin.unsqueeze(1)  # (B, 1, 3)
        ray_dir_exp = ray_dir.unsqueeze(1)        # (B, 1, 3)
        triangles_exp = triangles.unsqueeze(0)    # (1, T, 3, 3)
        
        # 三角形顶点
        v0 = triangles_exp[:, :, 0]  # (1, T, 3)
        v1 = triangles_exp[:, :, 1]  # (1, T, 3)
        v2 = triangles_exp[:, :, 2]  # (1, T, 3)
        
        # 计算边向量
        edge1 = v1 - v0  # (1, T, 3)
        edge2 = v2 - v0  # (1, T, 3)
        
        # Möller-Trumbore算法
        h = torch.cross(ray_dir_exp, edge2, dim=2)  # (B, T, 3)
        det = torch.sum(edge1 * h, dim=2)  # (B, T)
        
        # 避免除零
        mask_det = torch.abs(det) > 1e-8
        inv_det = torch.where(mask_det, 1.0 / det, torch.zeros_like(det))
        
        s = ray_origin_exp - v0  # (B, T, 3)
        u = inv_det * torch.sum(s * h, dim=2)
        
        q = torch.cross(s, edge1, dim=2)
        v = inv_det * torch.sum(ray_dir_exp * q, dim=2)
        t = inv_det * torch.sum(edge2 * q, dim=2)
        
        # 相交条件
        intersect = mask_det & (u >= -1e-8) & (u <= 1.0 + 1e-8) & \
                   (v >= -1e-8) & (u + v <= 1.0 + 1e-8) & (t > 1e-8)
        
        # Clean up large intermediate tensors
        del h, det, mask_det, inv_det, s, u, q, v, t
        del ray_origin_exp, ray_dir_exp, triangles_exp
        del edge1, edge2, v0, v1, v2
        
        return intersect  # (B, T)
    
    def is_point_inside_building(self, points: torch.Tensor, 
                               building_center: Tuple[int, int],
                               rotation: float = 0.0) -> torch.Tensor:
        """
        批量判断点是否在建筑内部
        points: (N, 3) 张量
        返回: (N,) 布尔张量
        """
        N = points.shape[0]
        base_x, base_y = float(building_center[0]), float(building_center[1])
        half_ew, half_ns = self.building_width_ew / 2, self.building_depth_ns / 2
        
        # 计算相对于建筑中心的坐标
        rel_x = points[:, 0] - base_x
        rel_y = points[:, 1] - base_y
        
        # 如果建筑有旋转，进行逆旋转
        if rotation != 0:
            rad = torch.deg2rad(torch.tensor(-rotation, dtype=self.dtype, device=self.device))
            cos_r, sin_r = torch.cos(rad), torch.sin(rad)
            x_rot = rel_x * cos_r - rel_y * sin_r
            y_rot = rel_x * sin_r + rel_y * cos_r
            rel_x, rel_y = x_rot, y_rot
        
        # 检查是否在矩形内 (X = E-W, Y = N-S)
        inside = (torch.abs(rel_x) <= half_ew + 1e-6) & (torch.abs(rel_y) <= half_ns + 1e-6)
        return inside
    
    def is_point_inside_obstacle(self, points: torch.Tensor, 
                                obstacle: 'Obstacle') -> torch.Tensor:
        """
        批量判断点是否在障碍物内部 (Check if points are inside obstacle)
        
        Args:
            points: (N, 3) tensor of ground points
            obstacle: Obstacle object with x, y, width, depth attributes
        
        Returns:
            (N,) boolean tensor indicating which points are inside
        """
        base_x, base_y = float(obstacle.x), float(obstacle.y)
        l2, w2 = obstacle.width / 2, obstacle.depth / 2
        
        # Calculate relative coordinates
        rel_x = points[:, 0] - base_x
        rel_y = points[:, 1] - base_y
        
        # Check if inside rectangle (obstacles don't rotate)
        inside = (torch.abs(rel_x) <= l2 + 1e-6) & (torch.abs(rel_y) <= w2 + 1e-6)
        return inside
    
    def analyze(self, building_positions: List[Tuple[int, int]], 
               rotations: Optional[List[float]] = None,
               obstacles: Optional[List['Obstacle']] = None,
               quiet: bool = False,
               non_blocking: bool = False) -> List[int]:
        """
        分析建筑群的日照影响 (Analyze sunlight impact of building group)
        
        Args:
            building_positions: List of (x, y) building center coordinates
            rotations: Optional list of rotation angles for each building
            obstacles: Optional list of Obstacle objects that also cast shadows
            quiet: If True, suppress progress output
            non_blocking: If True, don't synchronize at end (for parallel execution)
        
        Returns:
            List of visible ray counts for each ground point
        """
        # Use CUDA stream for parallel execution if available
        stream_context = torch.cuda.stream(self.cuda_stream) if self.cuda_stream else nullcontext()
        
        with stream_context:
            return self._analyze_impl(building_positions, rotations, obstacles, quiet, non_blocking)
    
    def _analyze_impl(self, building_positions: List[Tuple[int, int]], 
                     rotations: Optional[List[float]] = None,
                     obstacles: Optional[List['Obstacle']] = None,
                     quiet: bool = False,
                     non_blocking: bool = False) -> List[int]:
        """Internal implementation of analyze (runs within stream context)."""
        num_buildings = len(building_positions)
        num_obstacles = len(obstacles) if obstacles else 0
        num_points = self.ground_points.shape[0]
        
        # 1. 检测被建筑覆盖的点 (Detect points covered by buildings)
        covered_mask = torch.zeros(num_points, dtype=torch.bool, device=self.device)
        
        for i, pos in enumerate(building_positions):
            rotation = rotations[i] if rotations else 0.0
            inside = self.is_point_inside_building(self.ground_points, pos, rotation)
            covered_mask = covered_mask | inside
        
        # Also mark points covered by obstacles
        if obstacles:
            for obstacle in obstacles:
                inside = self.is_point_inside_obstacle(self.ground_points, obstacle)
                covered_mask = covered_mask | inside
        
        if not quiet:
            covered_count = covered_mask.sum().item()
            print(f"建筑数: {num_buildings}, 障碍物数: {num_obstacles}")
        
        # 2. 创建所有建筑的三角形网格和包围盒 (Create all building and obstacle meshes)
        all_triangles = []
        all_bboxes = []
        
        # Create building meshes
        for i, pos in enumerate(building_positions):
            rotation = rotations[i] if rotations else 0.0
            triangles, bbox = self.create_building_mesh(pos, rotation)
            all_triangles.append(triangles)
            all_bboxes.append(bbox)
        
        # Create obstacle meshes (obstacles also cast shadows)
        if obstacles:
            for obstacle in obstacles:
                triangles, bbox = self.create_obstacle_mesh(obstacle)
                all_triangles.append(triangles)
                all_bboxes.append(bbox)
        
        if all_triangles:
            all_triangles = torch.cat(all_triangles, dim=0)  # (T_total, 3, 3)
            all_bboxes = torch.stack(all_bboxes)  # (N, 4)
            num_triangles = all_triangles.shape[0]
        else:
            all_triangles = torch.empty((0, 3, 3), device=self.device, dtype=self.dtype)
            all_bboxes = torch.empty((0, 4), device=self.device, dtype=self.dtype)
            num_triangles = 0
        
        # 3. 准备计算结果
        results = torch.zeros(num_points, device=self.device, dtype=torch.int32)
        
        # 4. 批量处理未被覆盖的点
        uncovered_indices = torch.where(~covered_mask)[0]
        num_uncovered = uncovered_indices.shape[0]
        
        if num_uncovered == 0:
            # 所有点都被覆盖
            return [0] * num_points
        
        batch_size = self.config['computation']['batch_size']
        
        for start_idx in range(0, num_uncovered, batch_size):
            end_idx = min(start_idx + batch_size, num_uncovered)
            batch_indices = uncovered_indices[start_idx:end_idx]
            batch_points = self.ground_points[batch_indices]
            batch_size_current = batch_points.shape[0]
            
            # 扩展为所有射线
            ray_origins = batch_points.repeat_interleave(self.num_rays, dim=0)  # (B*R, 3)
            ray_dirs = self.sun_rays.repeat(batch_size_current, 1)              # (B*R, 3)
            
            # 检查相交
            if num_triangles > 0:
                # 快速剔除：检查射线起点是否在建筑包围盒内
                # 这里简化处理，如果起点在包围盒内，则可能有相交
                # 实际应用中可以更精细的剔除
                intersects = self.ray_triangle_intersect_batch(ray_origins, ray_dirs, all_triangles)
                ray_hits = torch.any(intersects, dim=1)  # (B*R,)
            else:
                ray_hits = torch.zeros(ray_origins.shape[0], 
                                      device=self.device, dtype=torch.bool)
            
            # 统计每个点的可见射线数
            ray_hits_reshaped = ray_hits.reshape(batch_size_current, self.num_rays)
            visible_counts = (ray_hits_reshaped == False).sum(dim=1)  # 未被击中的射线数
            
            # 存储结果
            results[batch_indices] = visible_counts.int()
            
            # Clean up batch tensors
            del batch_points, ray_origins, ray_dirs, ray_hits, ray_hits_reshaped, visible_counts
            
            # Periodic GPU memory cleanup - REDUCED FREQUENCY
            # empty_cache() is expensive (forces GPU sync), only call every 50 batches
            # With batch_size=4000, a 400x400 map has ~40 batches, so this rarely triggers
            if self.device.type == 'cuda' and (start_idx // batch_size) % 50 == 0:
                torch.cuda.empty_cache()
            
            # 进度显示
            if not quiet:
                progress = (end_idx / num_uncovered) * 100
                print(f"计算进度: {progress:.1f}%", end='\r')
        
        if not quiet:
            print("\n计算完成!")
        
        # Clean up all triangles tensor
        del all_triangles
        
        # Synchronize stream if not in non-blocking mode
        if not non_blocking and self.cuda_stream is not None:
            self.cuda_stream.synchronize()
        
        # 转换为列表并返回
        visible_counts_list = results.cpu().numpy().tolist()
        
        # Final GPU memory cleanup
        del results
        if self.device.type == 'cuda' and not non_blocking:
            torch.cuda.empty_cache()
        
        return visible_counts_list
    
    def synchronize(self):
        """Synchronize the CUDA stream (wait for all operations to complete)."""
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()
    
    def benchmark(self, num_runs: int = 100, seed: int = 42) -> Dict[str, float]:
        """性能基准测试
        
        Args:
            num_runs: Number of benchmark iterations
            seed: Random seed for reproducibility
        """
        print(f"\n性能基准测试 ({num_runs}次运行)...")
        
        # BUG FIX: Seed random for reproducible benchmarks
        random.seed(seed)
        
        min_b = self.config['rl']['min_buildings']
        max_b = self.config['rl']['max_buildings']
        
        total_time = 0
        for i in range(num_runs):
            # 随机生成建筑
            num_b = random.randint(min_b, max_b)
            positions = [(random.randint(0, 99), random.randint(0, 99)) 
                        for _ in range(num_b)]
            
            # 执行分析
            start = time.time()
            self.analyze(positions, quiet=True)
            total_time += time.time() - start
            
            if (i + 1) % 10 == 0:
                print(f"  已完成 {i+1}/{num_runs} 次")
        
        avg_time = total_time / num_runs
        fps = 1.0 / avg_time if avg_time > 0 else 0
        
        print(f"\n平均时间: {avg_time:.4f}秒, FPS: {fps:.1f}")
        return {"avg_time": avg_time, "fps": fps}


def save_result_for_gh(
    building_positions: List[Tuple[int, int]],
    visible_counts: List[int],
    output_path: str
):
    """将结果保存为JSON文件"""
    sanitized_positions = []
    for pos in building_positions:
        if len(pos) >= 2:
            sanitized_positions.append([int(pos[0]), int(pos[1])])
    
    result = {
        "building_positions": sanitized_positions,
        "visible_counts": visible_counts
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"结果已保存到: {output_path}")


def main():
    """主函数"""
    print("=" * 60)
    print("日照分析系统")
    print("=" * 60)
    
    # 初始化分析器
    analyzer = SunlightAnalyzer("config.yaml")
    
    # 基准测试
    try:
        benchmark_result = analyzer.benchmark(num_runs=100)
    except Exception as e:
        print(f"基准测试出错: {e}")
        benchmark_result = {"avg_time": 0, "fps": 0}
    
    # 测试单次运行
    print("\n" + "=" * 60)
    print("测试单次运行...")
    
    # 随机生成建筑
    min_b = analyzer.config['rl']['min_buildings']
    max_b = analyzer.config['rl']['max_buildings']
    num_buildings = random.randint(min_b, max_b)
    building_positions = [(random.randint(0, 99), random.randint(0, 99)) 
                         for _ in range(num_buildings)]
    
    # 执行日照分析
    try:
        visible_counts = analyzer.analyze(building_positions, quiet=False)
        
        # 统计信息
        covered_points = visible_counts.count(0)
        max_rays = analyzer.num_rays
        avg_visibility = sum(visible_counts) / len(visible_counts)
        
        # 保存结果
        output_path = "result_for_gh.json"
        save_result_for_gh(building_positions, visible_counts, output_path)
        
        return {
            "building_positions": building_positions,
            "visible_counts": visible_counts,
            "benchmark": benchmark_result
        }
        
    except Exception as e:
        print(f"分析过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()