"""
Batched Sunlight Vectorized Environment

A custom vectorized environment wrapper that batches sunlight simulation
across multiple environments for maximum GPU efficiency.

Key Innovation:
- Instead of each environment running independent simulation (serialized GPU calls),
  this wrapper collects building states from ALL environments and runs ONE batched
  GPU simulation, then distributes results back.

Performance Benefit:
- Sequential: N envs = N GPU calls, ~1.7 SPS total (GPU underutilized)
- Batched: N envs = 1 GPU call, near-linear scaling with N
"""
import numpy as np
import torch
from typing import List, Tuple, Dict, Any, Optional, Callable, Union
from collections import OrderedDict

# Stable-Baselines3 VecEnv interface
try:
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvObs, VecEnvStepReturn
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False
    VecEnv = object  # Fallback

from envs.building_layout_env import BuildingLayoutEnv
from simulator.batched_sunlight import BatchedSunlightAnalyzer


class BatchedSunlightVecEnv(VecEnv if HAS_SB3 else object):
    """
    Custom vectorized environment with batched GPU sunlight simulation.
    
    This environment wraps multiple BuildingLayoutEnv instances and coordinates
    their sunlight simulation through a single batched GPU call for efficiency.
    
    Usage:
        envs = [BuildingLayoutEnv(..., deferred_simulation=True) for _ in range(n_envs)]
        vec_env = BatchedSunlightVecEnv(envs, device='cuda')
        
        # Use with MaskablePPO or any VecEnv-compatible algorithm
        model = MaskablePPO("CnnPolicy", vec_env, ...)
    
    Key Methods:
        step_async(actions): Apply actions to environments (no simulation yet)
        step_wait(): Run batched simulation and return results
        reset(): Reset all environments
        get_attr(name): Get attribute from environments
        env_method(method_name, *args): Call method on environments
    """
    
    def __init__(
        self,
        envs: List[BuildingLayoutEnv],
        device: str = "cuda",
        config_path: Optional[str] = None,
        use_shadow_projection: bool = False,
    ):
        """
        Initialize the batched vectorized environment.
        
        Args:
            envs: List of BuildingLayoutEnv instances (should have deferred_simulation=True)
            device: Device for batched simulation ("cuda" or "cpu")
            config_path: Optional path to simulator config file
            use_shadow_projection: If True, use fast O(buildings × rays) shadow projection
                                   instead of O(grid_points × rays × triangles) ray-tracing.
                                   Shadow projection is faster but has ~5% edge inaccuracy.
        """
        self.envs = envs
        self.num_envs = len(envs)
        
        if self.num_envs == 0:
            raise ValueError("At least one environment is required")
        
        # Reference environment for space definitions
        self._ref_env = envs[0]
        
        # Get site dimensions and obstacles from reference environment
        self.site_width = self._ref_env.site_width
        self.site_height = self._ref_env.site_height
        self.obstacles = self._ref_env.scene.obstacles
        self.rotation_enabled = getattr(self._ref_env, 'rotation_enabled', False)
        
        # Verify all environments have same configuration
        for i, env in enumerate(envs):
            assert env.site_width == self.site_width, \
                f"Env {i} has different site_width: {env.site_width} vs {self.site_width}"
            assert env.site_height == self.site_height, \
                f"Env {i} has different site_height: {env.site_height} vs {self.site_height}"
        
        # Initialize batched analyzer for shared simulation
        self.device = device
        self.use_shadow_projection = use_shadow_projection
        if self.rotation_enabled and self.use_shadow_projection:
            print("Rotation enabled - disabling shadow projection for correctness")
            self.use_shadow_projection = False
        self.batched_analyzer = BatchedSunlightAnalyzer(
            n_envs=self.num_envs,
            grid_size=max(self.site_width, self.site_height),
            config_path=config_path,
            device=device,
            obstacles=self.obstacles,
        )
        
        # VecEnv interface requirements
        if HAS_SB3:
            observation_space = self._ref_env.observation_space
            action_space = self._ref_env.action_space
            super().__init__(self.num_envs, observation_space, action_space)
        
        # Step management
        self._actions: Optional[np.ndarray] = None
        self._step_results: Optional[List[Tuple]] = None
        
        # Track which environments need reset
        self._needs_reset = np.zeros(self.num_envs, dtype=bool)
        
        # Cached observations and infos
        self._obs = None
        self._infos = [{}] * self.num_envs
        
        print(f"BatchedSunlightVecEnv initialized:")
        print(f"  Environments: {self.num_envs}")
        print(f"  Site size: {self.site_width}x{self.site_height}")
        print(f"  Device: {device}")
        print(f"  Obstacles: {len(self.obstacles)}")
        print(f"  Shadow projection: {use_shadow_projection}")
    
    def step_async(self, actions: np.ndarray) -> None:
        """
        Begin step execution (non-blocking).
        
        This stores the actions and prepares for batched simulation.
        The actual simulation happens in step_wait().
        
        Args:
            actions: Array of actions, shape (num_envs,)
        """
        self._actions = actions
    
    def step_wait(self) -> VecEnvStepReturn:
        """
        Wait for step completion and return results.
        
        This method:
        1. Applies actions to each environment (deferred simulation mode)
        2. Collects building states from all environments
        3. Runs ONE batched GPU simulation
        4. Distributes results back to environments
        5. Returns stacked observations, rewards, dones, infos
        
        Returns:
            Tuple of (observations, rewards, dones, infos)
        """
        if self._actions is None:
            raise RuntimeError("step_async must be called before step_wait")
        
        actions = self._actions
        self._actions = None
        
        # Phase 1: Apply actions to all environments (without simulation)
        # Each environment updates its building state but skips simulation
        partial_results = []
        for i, env in enumerate(self.envs):
            # Apply action in deferred mode - this updates buildings but doesn't run simulation
            obs, reward, terminated, truncated, info = env.step_deferred(int(actions[i]))
            partial_results.append((obs, reward, terminated, truncated, info))
        
        # Phase 2: Collect building states from all environments
        all_buildings = [env.buildings.copy() for env in self.envs]
        
        # Phase 3: Run ONE batched GPU simulation
        if self.use_shadow_projection:
            sunlight_grids = self.batched_analyzer.analyze_batched_shadow(all_buildings)
        else:
            sunlight_grids = self.batched_analyzer.analyze_batched(all_buildings)
        
        # Phase 4: Batch-compute sunlight masks on GPU, then distribute
        ref = self.envs[0]
        device = self.batched_analyzer.ground_points.device

        # Cache facade indices on first call
        if not hasattr(self, '_facade_linear_idx_t'):
            half_depth = 16 // 2
            half_width = 35 // 2
            facade_offsets = np.arange(-half_width, half_width, dtype=np.float32)
            local_y = -(half_depth + 1.0)
            cx = np.arange(ref.valid_x_min, ref.valid_x_max + 1)
            cy = np.arange(ref.valid_y_min, ref.valid_y_max + 1)
            cx_g, cy_g = np.meshgrid(cx, cy)
            fx = np.rint(cx_g[:, :, np.newaxis] + facade_offsets).astype(np.int64)
            fy = np.rint(cy_g[:, :, np.newaxis] + local_y).astype(np.int64)
            fx = np.clip(fx, 0, ref.site_width - 1)
            fy = np.clip(fy, 0, ref.site_height - 1)
            linear = fy * ref.site_width + fx  # (num_valid_y, num_valid_x, n_facade)
            self._facade_linear_idx_t = torch.as_tensor(
                linear.reshape(-1), dtype=torch.long, device=device
            )
            self._n_facade = fx.shape[2]

        grid_t = torch.as_tensor(
            np.stack(sunlight_grids, axis=0), dtype=torch.float32, device=device
        )  # (n_envs, H, W)
        grid_flat = grid_t.reshape(self.num_envs, -1)  # (n_envs, H*W)
        facade_vals = grid_flat[:, self._facade_linear_idx_t]  # (n_envs, P*F)
        facade_vals = facade_vals.reshape(self.num_envs, ref.num_positions, self._n_facade)
        feasible = torch.amin(facade_vals, dim=2) >= ref.min_daylight  # (n_envs, P)
        feasible_np = feasible.cpu().numpy()

        for i, env in enumerate(self.envs):
            env.sunlight_grid = np.clip(sunlight_grids[i] / 480.0, 0.0, 1.0)
            env.sunlight_sim_result = {'sunlight_grid': sunlight_grids[i]}
            mask = np.zeros(env.total_actions, dtype=bool)
            mask[:env.num_positions] = feasible_np[i]
            env.sunlight_feasibility_mask = mask
        
        # Phase 5: Finalize step results (compute rewards, masks, observations)
        observations = []
        rewards = []
        terminateds = []
        truncateds = []
        infos = []
        
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.finalize_step()
            observations.append(obs)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(info)
            
            # Track which environments need reset
            self._needs_reset[i] = terminated or truncated
        
        # Stack results
        obs_array = np.stack(observations, axis=0)
        reward_array = np.array(rewards, dtype=np.float32)
        done_array = np.array([t or tr for t, tr in zip(terminateds, truncateds)], dtype=bool)
        
        # SB3 uses 'dones' not separate terminated/truncated arrays
        self._obs = obs_array
        self._infos = infos
        
        return obs_array, reward_array, done_array, infos
    
    def step(self, actions: np.ndarray) -> VecEnvStepReturn:
        """
        Synchronous step through all environments.
        
        Convenience method that calls step_async then step_wait.
        
        Args:
            actions: Array of actions, shape (num_envs,)
        
        Returns:
            Tuple of (observations, rewards, dones, infos)
        """
        self.step_async(actions)
        return self.step_wait()
    
    def reset(self) -> VecEnvObs:
        """
        Reset all environments.
        
        Returns:
            Stacked initial observations
        """
        observations = []
        self._infos = []
        
        for env in self.envs:
            obs, info = env.reset()
            observations.append(obs)
            self._infos.append(info)
        
        self._needs_reset[:] = False
        self._obs = np.stack(observations, axis=0)
        return self._obs
    
    def close(self) -> None:
        """Close all environments and clean up resources."""
        for env in self.envs:
            env.close()
        
        # Clean up GPU resources
        if hasattr(self, 'batched_analyzer') and self.device == 'cuda':
            torch.cuda.empty_cache()
    
    def get_attr(self, attr_name: str, indices: Optional[List[int]] = None) -> List[Any]:
        """
        Get attribute from environments.
        
        Args:
            attr_name: Attribute name to retrieve
            indices: Optional list of environment indices (default: all)
        
        Returns:
            List of attribute values
        """
        # Special case for action_masks - return from get_action_mask() method
        if attr_name == 'action_masks':
            masks = self.get_action_masks()
            if indices is None:
                return [masks[i] for i in range(self.num_envs)]
            return [masks[i] for i in indices]
        
        if indices is None:
            indices = range(self.num_envs)
        return [getattr(self.envs[i], attr_name) for i in indices]
    
    def set_attr(
        self, 
        attr_name: str, 
        value: Any, 
        indices: Optional[List[int]] = None
    ) -> None:
        """
        Set attribute on environments.
        
        Args:
            attr_name: Attribute name to set
            value: Value to set (can be list for per-env values)
            indices: Optional list of environment indices (default: all)
        """
        if indices is None:
            indices = range(self.num_envs)
        
        if isinstance(value, list):
            for i, idx in enumerate(indices):
                setattr(self.envs[idx], attr_name, value[i])
        else:
            for idx in indices:
                setattr(self.envs[idx], attr_name, value)
    
    def env_method(
        self,
        method_name: str,
        *method_args,
        indices: Optional[List[int]] = None,
        **method_kwargs
    ) -> List[Any]:
        """
        Call a method on environments.
        
        Args:
            method_name: Method name to call
            *method_args: Positional arguments to pass
            indices: Optional list of environment indices (default: all)
            **method_kwargs: Keyword arguments to pass
        
        Returns:
            List of method return values
        """
        # Special case for action_masks - use get_action_mask() instead
        if method_name == 'action_masks':
            masks = self.get_action_masks()
            if indices is None:
                return [masks[i] for i in range(self.num_envs)]
            return [masks[i] for i in indices]
        
        if indices is None:
            indices = range(self.num_envs)
        return [
            getattr(self.envs[i], method_name)(*method_args, **method_kwargs) 
            for i in indices
        ]
    
    def env_is_wrapped(
        self, 
        wrapper_class: type, 
        indices: Optional[List[int]] = None
    ) -> List[bool]:
        """
        Check if environments are wrapped with a specific wrapper.
        
        Args:
            wrapper_class: Wrapper class to check for
            indices: Optional list of environment indices (default: all)
        
        Returns:
            List of booleans indicating if each env is wrapped
        """
        if indices is None:
            indices = range(self.num_envs)
        return [isinstance(self.envs[i], wrapper_class) for i in indices]
    
    def get_images(self) -> List[Optional[np.ndarray]]:
        """Get rendered images from all environments."""
        return [env.render() for env in self.envs]
    
    def seed(self, seed: Optional[int] = None) -> List[Optional[int]]:
        """Seed all environments."""
        if seed is None:
            return [None] * self.num_envs
        return [env.reset(seed=seed + i)[1].get('seed') for i, env in enumerate(self.envs)]
    
    # ===========================================================================
    # Action Mask Support for MaskablePPO
    # ===========================================================================
    
    def get_action_masks(self) -> np.ndarray:
        """
        Get action masks from all environments.
        
        Required for MaskablePPO compatibility.
        
        Returns:
            2D boolean array of shape (num_envs, n_actions)
        """
        masks = [env.get_action_mask() for env in self.envs]
        return np.stack(masks, axis=0)
    
    def action_masks(self) -> np.ndarray:
        """Alias for get_action_masks() - required by MaskablePPO."""
        return self.get_action_masks()


class MultiGPUBatchedVecEnv(VecEnv if HAS_SB3 else object):
    """
    Multi-GPU Batched Sunlight Vectorized Environment.
    
    Distributes environments across multiple GPUs, with each GPU running its own
    BatchedSunlightVecEnv for efficient batched simulation.
    
    Architecture:
    - Main process coordinates training
    - Each GPU has a subprocess running BatchedSunlightVecEnv
    - Environments are distributed: N_total / N_gpus per GPU
    - Each GPU batches its environments into ONE kernel call
    
    Example with 8 GPUs and 128 environments:
    - GPU 0: BatchedSunlightVecEnv with 16 environments
    - GPU 1: BatchedSunlightVecEnv with 16 environments
    - ...
    - GPU 7: BatchedSunlightVecEnv with 16 environments
    - Each GPU runs ONE batched simulation per step
    """
    
    def __init__(
        self,
        gpu_ids: List[int],
        envs_per_gpu: List[int],
        scene_path: Optional[str] = None,
        phase2: bool = False,
        max_buildings: Optional[int] = None,
        base_seed: int = 42,
        use_shadow_projection: bool = False,
        rotation_enabled: bool = False,
        rotation_min_deg: float = -45.0,
        rotation_max_deg: float = 45.0,
        rotation_step_deg: float = 5.0,
        rotation_default_deg: float = 0.0,
    ):
        """
        Initialize multi-GPU batched environment.
        
        Args:
            gpu_ids: List of GPU IDs to use (e.g., [0, 1, 2, 3, 4, 5, 6, 7])
            envs_per_gpu: Number of environments per GPU (e.g., [16, 16, 16, ...])
            scene_path: Path to scene configuration
            phase2: Whether to use Phase2MonitorEnv
            max_buildings: Maximum buildings for Phase 2
            base_seed: Random seed base
            use_shadow_projection: If True, use fast O(buildings × rays) shadow projection
                                   instead of O(grid_points × rays × triangles) ray-tracing.
            rotation_enabled: If True, include rotation in the action space
            rotation_min_deg: Minimum rotation angle in degrees
            rotation_max_deg: Maximum rotation angle in degrees
            rotation_step_deg: Rotation step size in degrees
            rotation_default_deg: Default rotation angle when rotation is disabled
        """
        self.gpu_ids = gpu_ids
        self.envs_per_gpu = envs_per_gpu
        self.n_gpus = len(gpu_ids)
        self.num_envs = sum(envs_per_gpu)
        self.scene_path = scene_path
        self.phase2 = phase2
        self.max_buildings = max_buildings
        self._base_seed = base_seed
        self.use_shadow_projection = use_shadow_projection
        self.rotation_enabled = rotation_enabled
        self.rotation_min_deg = rotation_min_deg
        self.rotation_max_deg = rotation_max_deg
        self.rotation_step_deg = rotation_step_deg
        self.rotation_default_deg = rotation_default_deg

        if self.rotation_enabled and self.use_shadow_projection:
            print("Rotation enabled - disabling shadow projection for correctness")
            self.use_shadow_projection = False
        
        # Create reference environment to get spaces
        from rl.env_wrappers import EpisodeMonitorEnv, Phase2MonitorEnv
        if phase2:
            ref_env = Phase2MonitorEnv(
                scene_path=scene_path,
                max_buildings=max_buildings,
                deferred_simulation=True,
                rotation_enabled=rotation_enabled,
                rotation_min_deg=rotation_min_deg,
                rotation_max_deg=rotation_max_deg,
                rotation_step_deg=rotation_step_deg,
                rotation_default_deg=rotation_default_deg,
            )
        else:
            ref_env = EpisodeMonitorEnv(
                scene_path=scene_path,
                deferred_simulation=True,
                rotation_enabled=rotation_enabled,
                rotation_min_deg=rotation_min_deg,
                rotation_max_deg=rotation_max_deg,
                rotation_step_deg=rotation_step_deg,
                rotation_default_deg=rotation_default_deg,
            )
        ref_env.reset()
        
        # VecEnv interface
        if HAS_SB3:
            observation_space = ref_env.observation_space
            action_space = ref_env.action_space
            super().__init__(self.num_envs, observation_space, action_space)
        
        ref_env.close()
        
        # Create worker processes using 'spawn' for CUDA compatibility
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        
        self.parent_conns = []
        self.child_conns = []
        self.processes = []
        
        env_offset = 0
        for gpu_idx, (gpu_id, n_envs) in enumerate(zip(gpu_ids, envs_per_gpu)):
            parent_conn, child_conn = ctx.Pipe()
            self.parent_conns.append(parent_conn)
            self.child_conns.append(child_conn)
            
            p = ctx.Process(
                target=_gpu_worker,
                args=(
                    child_conn,
                    gpu_id,
                    n_envs,
                    scene_path,
                    phase2,
                    max_buildings,
                    base_seed + env_offset,
                    use_shadow_projection,
                    rotation_enabled,
                    rotation_min_deg,
                    rotation_max_deg,
                    rotation_step_deg,
                    rotation_default_deg,
                ),
                daemon=True,
            )
            p.start()
            self.processes.append(p)
            env_offset += n_envs
        
        # Wait for workers to initialize
        for conn in self.parent_conns:
            msg = conn.recv()
            if msg != "ready":
                raise RuntimeError(f"Worker failed to initialize: {msg}")
        
        print(f"MultiGPUBatchedVecEnv initialized:")
        print(f"  GPUs: {gpu_ids}")
        print(f"  Environments per GPU: {envs_per_gpu}")
        print(f"  Total environments: {self.num_envs}")
        print(f"  Shadow projection: {use_shadow_projection}")
    
    def step_async(self, actions: np.ndarray) -> None:
        """Send actions to all GPU workers."""
        action_offset = 0
        for i, (conn, n_envs) in enumerate(zip(self.parent_conns, self.envs_per_gpu)):
            gpu_actions = actions[action_offset:action_offset + n_envs]
            conn.send(("step", gpu_actions))
            action_offset += n_envs
    
    def step_wait(self) -> VecEnvStepReturn:
        """Wait for results from all GPU workers."""
        all_obs = []
        all_rewards = []
        all_dones = []
        all_infos = []
        
        for conn in self.parent_conns:
            obs, rewards, dones, infos = conn.recv()
            all_obs.append(obs)
            all_rewards.append(rewards)
            all_dones.append(dones)
            all_infos.extend(infos)
        
        return (
            np.concatenate(all_obs, axis=0),
            np.concatenate(all_rewards, axis=0),
            np.concatenate(all_dones, axis=0),
            all_infos,
        )
    
    def step(self, actions: np.ndarray) -> VecEnvStepReturn:
        """Synchronous step."""
        self.step_async(actions)
        return self.step_wait()
    
    def reset(self) -> VecEnvObs:
        """Reset all environments."""
        for conn in self.parent_conns:
            conn.send(("reset", None))
        
        all_obs = []
        for conn in self.parent_conns:
            obs = conn.recv()
            all_obs.append(obs)
        
        return np.concatenate(all_obs, axis=0)
    
    def close(self) -> None:
        """Close all workers."""
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except:
                pass
        
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
    
    def get_action_masks(self) -> np.ndarray:
        """Get action masks from all workers."""
        for conn in self.parent_conns:
            conn.send(("get_masks", None))
        
        all_masks = []
        for conn in self.parent_conns:
            masks = conn.recv()
            all_masks.append(masks)
        
        return np.concatenate(all_masks, axis=0)
    
    def action_masks(self) -> np.ndarray:
        """Alias for get_action_masks() - required by MaskablePPO."""
        return self.get_action_masks()
    
    def get_attr(self, attr_name: str, indices: Optional[List[int]] = None) -> List[Any]:
        """Get attribute from environments."""
        # Special case for action_masks - use the action_masks() method
        if attr_name == 'action_masks':
            masks = self.action_masks()
            if indices is None:
                return [masks[i] for i in range(self.num_envs)]
            return [masks[i] for i in indices]
        
        for conn in self.parent_conns:
            conn.send(("get_attr", attr_name))
        
        results = []
        for conn in self.parent_conns:
            result = conn.recv()
            results.extend(result)
        
        if indices is not None:
            results = [results[i] for i in indices]
        return results
    
    def set_attr(self, attr_name: str, value: Any, indices: Optional[List[int]] = None) -> None:
        """Set attribute on environments."""
        for conn in self.parent_conns:
            conn.send(("set_attr", (attr_name, value, indices)))
        for conn in self.parent_conns:
            conn.recv()  # Wait for completion
    
    def env_method(self, method_name: str, *args, indices: Optional[List[int]] = None, **kwargs) -> List[Any]:
        """Call method on environments."""
        # Special case for action_masks - use action_masks() method
        if method_name == 'action_masks':
            masks = self.action_masks()
            if indices is None:
                return [masks[i] for i in range(self.num_envs)]
            return [masks[i] for i in indices]
        
        for conn in self.parent_conns:
            conn.send(("env_method", (method_name, args, kwargs, indices)))
        
        results = []
        for conn in self.parent_conns:
            result = conn.recv()
            results.extend(result)
        
        if indices is not None:
            results = [results[i] for i in indices]
        return results
    
    def env_is_wrapped(self, wrapper_class: type, indices: Optional[List[int]] = None) -> List[bool]:
        """Check if environments are wrapped."""
        return [False] * (len(indices) if indices else self.num_envs)
    
    def seed(self, seed: Optional[int] = None) -> List[Optional[int]]:
        """Seed all environments (required by SB3)."""
        if seed is None:
            return [None] * self.num_envs
        # Send seed command to all workers
        for i, conn in enumerate(self.parent_conns):
            conn.send(("seed", seed + sum(self.envs_per_gpu[:i])))
        # Collect results
        results = []
        for conn in self.parent_conns:
            result = conn.recv()
            results.extend(result)
        return results


def _gpu_worker(
    conn,
    gpu_id: int,
    n_envs: int,
    scene_path: Optional[str],
    phase2: bool,
    max_buildings: Optional[int],
    seed: int,
    use_shadow_projection: bool = False,
    rotation_enabled: bool = False,
    rotation_min_deg: float = -45.0,
    rotation_max_deg: float = 45.0,
    rotation_step_deg: float = 5.0,
    rotation_default_deg: float = 0.0,
):
    """
    Worker process that runs BatchedSunlightVecEnv on a single GPU.
    
    This function runs in a separate process with its own CUDA context.
    """
    import os
    import torch
    
    # Set GPU for this worker BEFORE importing anything that uses CUDA
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    # Now import and create environments
    from rl.env_wrappers import EpisodeMonitorEnv, Phase2MonitorEnv
    
    try:
        # Device 0 is now our assigned GPU (due to CUDA_VISIBLE_DEVICES)
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        
        # Create environments with deferred simulation
        envs = []
        for i in range(n_envs):
            if phase2:
                env = Phase2MonitorEnv(
                    use_mock_simulation=False,
                    max_buildings=max_buildings,
                    remain_threshold=0.001,
                    force_cpu=False,
                    scene_path=scene_path,
                    deferred_simulation=True,
                    rotation_enabled=rotation_enabled,
                    rotation_min_deg=rotation_min_deg,
                    rotation_max_deg=rotation_max_deg,
                    rotation_step_deg=rotation_step_deg,
                    rotation_default_deg=rotation_default_deg,
                )
            else:
                env = EpisodeMonitorEnv(
                    use_mock_simulation=False,
                    max_buildings=None,
                    remain_threshold=0.001,
                    force_cpu=False,
                    scene_path=scene_path,
                    deferred_simulation=True,
                    rotation_enabled=rotation_enabled,
                    rotation_min_deg=rotation_min_deg,
                    rotation_max_deg=rotation_max_deg,
                    rotation_step_deg=rotation_step_deg,
                    rotation_default_deg=rotation_default_deg,
                )
            env.reset(seed=seed + i)
            envs.append(env)
        
        # Create BatchedSunlightVecEnv
        vec_env = BatchedSunlightVecEnv(
            envs, 
            device='cuda',
            use_shadow_projection=use_shadow_projection,
        )
        
        # Signal ready
        conn.send("ready")
        
        # Main loop
        while True:
            cmd, data = conn.recv()
            
            if cmd == "step":
                result = vec_env.step(data)
                conn.send(result)
            
            elif cmd == "reset":
                obs = vec_env.reset()
                conn.send(obs)
            
            elif cmd == "get_masks":
                masks = vec_env.get_action_masks()
                conn.send(masks)
            
            elif cmd == "get_attr":
                result = vec_env.get_attr(data)
                conn.send(result)
            
            elif cmd == "set_attr":
                attr_name, value, indices = data
                vec_env.set_attr(attr_name, value, indices)
                conn.send("done")
            
            elif cmd == "env_method":
                method_name, args, kwargs, indices = data
                result = vec_env.env_method(method_name, *args, indices=indices, **kwargs)
                conn.send(result)
            
            elif cmd == "seed":
                base_seed = data
                result = vec_env.seed(base_seed)
                conn.send(result)
            
            elif cmd == "close":
                vec_env.close()
                break
    
    except Exception as e:
        conn.send(f"error: {e}")
        raise


def make_batched_vec_env(
    env_fn: Callable[[], BuildingLayoutEnv],
    n_envs: int,
    device: str = "cuda",
) -> BatchedSunlightVecEnv:
    """
    Factory function to create a BatchedSunlightVecEnv.
    
    Args:
        env_fn: Function that creates a BuildingLayoutEnv with deferred_simulation=True
        n_envs: Number of environments to create
        device: Device for batched simulation
    
    Returns:
        BatchedSunlightVecEnv instance
    
    Example:
        def make_env():
            return BuildingLayoutEnv(
                scene_path="scenes/scene1_large/scene.yaml",
                deferred_simulation=True,
            )
        
        vec_env = make_batched_vec_env(make_env, n_envs=8, device="cuda")
    """
    envs = [env_fn() for _ in range(n_envs)]
    return BatchedSunlightVecEnv(envs, device=device)


# ===========================================================================
# Test function
# ===========================================================================

def test_batched_vec_env():
    """Test the batched vectorized environment."""
    import time
    
    print("=" * 60)
    print("Testing BatchedSunlightVecEnv")
    print("=" * 60)
    
    # Create environments with deferred simulation
    n_envs = 4
    envs = []
    for i in range(n_envs):
        env = BuildingLayoutEnv(
            scene_path=None,  # Empty scene
            use_mock_simulation=False,
            deferred_simulation=True,
        )
        envs.append(env)
    
    # Create batched vec env
    vec_env = BatchedSunlightVecEnv(envs, device="cuda")
    
    # Reset
    print("\nResetting environments...")
    obs = vec_env.reset()
    print(f"  Observation shape: {obs.shape}")
    
    # Get action masks
    masks = vec_env.get_action_masks()
    print(f"  Action mask shape: {masks.shape}")
    print(f"  Valid actions per env: {[m.sum() for m in masks]}")
    
    # Take a few steps
    print("\nTaking steps...")
    total_steps = 10
    start = time.time()
    
    for step in range(total_steps):
        # Random valid actions
        actions = []
        for i, env in enumerate(vec_env.envs):
            mask = env.get_action_mask()
            valid_actions = np.where(mask)[0]
            if len(valid_actions) > 0:
                action = np.random.choice(valid_actions)
            else:
                action = 0
            actions.append(action)
        actions = np.array(actions)
        
        # Step
        obs, rewards, dones, infos = vec_env.step(actions)
        
        if step % 5 == 0:
            buildings = [len(env.buildings) for env in vec_env.envs]
            print(f"  Step {step}: buildings={buildings}, rewards={rewards}")
        
        # Reset any done environments
        for i, done in enumerate(dones):
            if done:
                vec_env.envs[i].reset()
    
    elapsed = time.time() - start
    sps = total_steps * n_envs / elapsed
    print(f"\n  Time: {elapsed:.3f}s for {total_steps} steps x {n_envs} envs")
    print(f"  SPS: {sps:.1f}")
    
    # Clean up
    vec_env.close()
    
    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    test_batched_vec_env()
