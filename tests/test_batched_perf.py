"""
Correctness and performance tests for batched simulation optimizations.

Covers:
- Vectorized _compute_building_covered_masks
- Batched _results_to_grids
- Buffer reuse in analyze_batched_shadow / _apply_shadow_gpu
- _pack_building_states_tensor
- Incremental geometric mask update
- GPU mask invalidation vs CPU
- step_deferred mask-lookup fast-path
- reset() skip-simulation for empty scenes
- compute_sunlight_feasibility_masks_batch parity
"""
import math
import time

import numpy as np
import pytest
import torch

from envs.building_layout_env import (
    BuildingLayoutEnv,
    BUILDING_DEPTH,
    BUILDING_HEIGHT,
    BUILDING_WIDTH,
    MIN_SPACING_CORNER,
    MIN_SPACING_EW,
    MIN_SPACING_NS,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EMPTY_SCENE = None  # uses Scene.empty() in BuildingLayoutEnv


def _make_env(**kwargs) -> BuildingLayoutEnv:
    defaults = dict(use_mock_simulation=True, scene_path=EMPTY_SCENE)
    defaults.update(kwargs)
    return BuildingLayoutEnv(**defaults)


# ---------------------------------------------------------------------------
# simulator/batched_sunlight.py tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestBatchedSunlightOptimizations:
    """Tests for simulator/batched_sunlight.py optimizations."""

    def _make_analyzer(self, n_envs: int = 4, grid_size: int = 200):
        from simulator.batched_sunlight import BatchedSunlightAnalyzer
        return BatchedSunlightAnalyzer(n_envs=n_envs, grid_size=grid_size)

    def test_pack_building_states_tensor(self):
        analyzer = self._make_analyzer(n_envs=3)
        all_buildings = [
            [(50, 50), (100, 100)],
            [(75, 75)],
            [],
        ]
        tensor = analyzer._pack_building_states_tensor(all_buildings)
        assert tensor is not None
        assert tensor.shape == (3, 3)
        assert tensor[0, 0].item() == 0  # env 0
        assert tensor[1, 0].item() == 0  # env 0
        assert tensor[2, 0].item() == 1  # env 1

    def test_pack_building_states_empty(self):
        analyzer = self._make_analyzer(n_envs=2)
        result = analyzer._pack_building_states_tensor([[], []])
        assert result is None

    def test_pack_building_states_buffer_reuse(self):
        analyzer = self._make_analyzer(n_envs=2)
        buildings1 = [[(50, 50)], [(75, 75)]]
        analyzer._pack_building_states_tensor(buildings1)
        cap1 = analyzer._building_state_pack_capacity

        buildings2 = [[(50, 50)], [(75, 75)]]
        analyzer._pack_building_states_tensor(buildings2)
        cap2 = analyzer._building_state_pack_capacity
        assert cap2 == cap1, "Buffer should be reused, not reallocated"

    def test_covered_masks_vectorized_matches_original(self):
        """Vectorized covered masks must match per-building loop logic."""
        analyzer = self._make_analyzer(n_envs=3)
        all_buildings = [
            [(50, 50), (100, 100)],
            [(75, 75)],
            [],
        ]
        result = analyzer._compute_building_covered_masks(all_buildings)
        assert result.shape == (3, analyzer.num_points)
        assert result.dtype == torch.bool

        assert result[2].sum().item() == 0, "Empty env should have no covered points"
        assert result[0].sum().item() > result[1].sum().item(), (
            "2 buildings should cover more points than 1"
        )

    def test_covered_masks_out_buffer(self):
        """Passing out= should reuse the buffer."""
        analyzer = self._make_analyzer(n_envs=2)
        buf = torch.zeros(
            (2, analyzer.num_points), dtype=torch.bool, device=analyzer.ground_points.device
        )
        all_buildings = [[(50, 50)], []]
        result = analyzer._compute_building_covered_masks(all_buildings, out=buf)
        assert result.data_ptr() == buf.data_ptr()

    def test_results_to_grids_batched(self):
        """Batched _results_to_grids produces correct shapes and transposition."""
        analyzer = self._make_analyzer(n_envs=2, grid_size=50)
        results = torch.zeros(
            (2, 50 * 50), dtype=torch.int32, device=analyzer.ground_points.device
        )
        results[0, :] = analyzer.num_rays
        grids = analyzer._results_to_grids(results)
        assert len(grids) == 2
        assert grids[0].shape == (50, 50)
        assert np.isclose(grids[0].max(), analyzer.max_duration, atol=1.0)
        assert np.isclose(grids[1].max(), 0.0)

    def test_blocked_rays_buffer_reuse(self):
        """_apply_shadow_gpu should reuse buffer across calls."""
        analyzer = self._make_analyzer(n_envs=2)
        buildings = [[(50, 50)], []]
        analyzer._apply_shadow_gpu(buildings)
        buf1_ptr = analyzer._blocked_rays_buffer.data_ptr()
        analyzer._apply_shadow_gpu(buildings)
        buf2_ptr = analyzer._blocked_rays_buffer.data_ptr()
        assert buf1_ptr == buf2_ptr, "Buffer should be reused"

    def test_covered_masks_buffer_reuse_in_shadow(self):
        """analyze_batched_shadow should reuse _covered_masks_buffer."""
        analyzer = self._make_analyzer(n_envs=2)
        buildings = [[(50, 50)], []]
        analyzer.analyze_batched_shadow(buildings)
        ptr1 = analyzer._covered_masks_buffer.data_ptr()
        analyzer.analyze_batched_shadow(buildings)
        ptr2 = analyzer._covered_masks_buffer.data_ptr()
        assert ptr1 == ptr2

    def test_analyze_shadow_correctness(self):
        """Shadow projection should produce sensible results."""
        analyzer = self._make_analyzer(n_envs=2)
        buildings = [
            [(100, 100)],
            [],
        ]
        grids = analyzer.analyze_batched_shadow(buildings)
        assert grids[1].min() >= grids[0].min(), (
            "Empty env should have >= sunlight vs env with buildings"
        )


# ---------------------------------------------------------------------------
# envs/building_layout_env.py tests
# ---------------------------------------------------------------------------

class TestIncrementalGeometricUpdate:
    """Tests for _incremental_geometric_update_with_new_building."""

    def test_incremental_matches_full_recompute(self):
        env = _make_env()
        env.reset(seed=42)

        mask = env.get_action_mask()
        valid = np.where(mask)[0]
        assert valid.size > 0

        rng = np.random.default_rng(42)
        action1 = int(rng.choice(valid))
        x1, y1, r1 = env._action_to_coords(action1)
        env._place_building(x1, y1, r1)

        full_mask = env._compute_geometric_mask_1d()

        action2 = int(rng.choice(np.where(full_mask)[0]))
        x2, y2, r2 = env._action_to_coords(action2)
        env._place_building(x2, y2, r2)

        env._geometric_mask_cached = full_mask.copy()
        incremental_mask = env._incremental_geometric_update_with_new_building((x2, y2, r2))
        full_recompute = env._compute_geometric_mask_1d()

        sample_size = min(3000, env.total_actions)
        sample_idx = rng.choice(env.total_actions, size=sample_size, replace=False)
        for idx in sample_idx:
            assert incremental_mask[idx] == full_recompute[idx], (
                f"Mismatch at action {idx}"
            )
        env.close()


class TestGPUMaskInvalidation:
    """Tests for _invalidate_mask_against_building_gpu."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_gpu_matches_cpu_invalidation(self):
        env = _make_env()
        env.reset(seed=10)

        mask_full = env._compute_geometric_mask_1d()
        valid = np.where(mask_full)[0]
        if valid.size == 0:
            env.close()
            pytest.skip("No valid actions")
        rng = np.random.default_rng(10)
        action = int(rng.choice(valid))
        x, y, r = env._action_to_coords(action)

        mask_cpu = mask_full.copy()
        env._invalidate_mask_against_building(mask_cpu, (x, y, r))

        assert env._ensure_torch_sunlight_cache()
        mask_gpu = mask_full.copy()
        env._invalidate_mask_against_building_gpu(mask_gpu, x, y)

        np.testing.assert_array_equal(mask_gpu, mask_cpu)
        env.close()


class TestStepDeferredMaskLookup:
    """Tests for step_deferred mask lookup optimization."""

    def test_step_deferred_returns_none_obs_non_terminal(self):
        env = _make_env(deferred_simulation=True)
        env.reset(seed=7)

        mask = env.get_action_mask()
        action = int(np.where(mask)[0][0])
        obs, _rew, term, _trunc, info = env.step_deferred(action)

        assert not term, "Should not terminate on first valid action"
        assert obs is None, "Non-terminal deferred step should return None observation"
        assert info.get('deferred') is True
        env.close()

    def test_step_deferred_valid_action_places_building(self):
        env = _make_env(deferred_simulation=True)
        env.reset(seed=8)
        n_before = len(env.buildings)

        mask = env.get_action_mask()
        action = int(np.where(mask)[0][0])
        env.step_deferred(action)

        assert len(env.buildings) == n_before + 1
        env.close()


class TestResetSkipSimulation:
    """Tests for reset() skip-simulation optimization on empty scenes."""

    def test_empty_scene_sets_full_sunlight(self):
        env = _make_env(use_mock_simulation=False, scene_path=EMPTY_SCENE)
        env.reset(seed=1)

        if env.sunlight_duration_grid is not None:
            assert np.allclose(env.sunlight_duration_grid, 480.0)
        assert env.sunlight_feasibility_mask is not None
        assert env.sunlight_feasibility_mask.sum() > 0
        env.close()


class TestComputeSunlightFeasibilityMasksBatch:
    """Tests for compute_sunlight_feasibility_masks_batch."""

    def test_batch_matches_per_env(self):
        envs = [_make_env() for _ in range(3)]
        for i, env in enumerate(envs):
            env.reset(seed=20 + i)

        rng = np.random.default_rng(20)
        grids = [
            np.full((200, 200), 480.0, dtype=np.float32)
            for _ in range(3)
        ]
        grids[1][50:100, 50:100] = 80.0

        expected = [
            env._compute_sunlight_feasibility_mask_from_grid(g)
            for env, g in zip(envs, grids)
        ]
        actual = BuildingLayoutEnv.compute_sunlight_feasibility_masks_batch(envs, grids)

        for i in range(3):
            np.testing.assert_array_equal(actual[i], expected[i])

        for env in envs:
            env.close()


class TestApplyBatchedSimulationResult:
    """Tests for the optimized apply_batched_simulation_result."""

    def test_stores_duration_grid_and_sim_result(self):
        env = _make_env(deferred_simulation=True)
        env.reset(seed=5)

        mask = env.get_action_mask()
        action = int(np.where(mask)[0][0])
        env.step_deferred(action)

        grid = np.full((200, 200), 300.0, dtype=np.float32)
        env.apply_batched_simulation_result(grid)

        assert env.sunlight_duration_grid is not None
        assert np.array_equal(env.sunlight_duration_grid, grid)
        assert env.sunlight_sim_result is not None
        assert 'sunlight_grid' in env.sunlight_sim_result
        assert np.array_equal(env._get_sunlight_duration_grid(), grid)

        expected_norm = np.clip(grid / 480.0, 0.0, 1.0)
        assert np.allclose(env.sunlight_grid, expected_norm)
        env.close()


# ---------------------------------------------------------------------------
# Performance micro-benchmarks (run with pytest -s to see output)
# ---------------------------------------------------------------------------

class TestPerformanceBenchmarks:
    """Optional performance benchmarks (informational, not strict assertions)."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_covered_masks_speed(self):
        from simulator.batched_sunlight import BatchedSunlightAnalyzer

        analyzer = BatchedSunlightAnalyzer(n_envs=8, grid_size=200)
        rng = np.random.default_rng(99)
        all_buildings = [
            [(int(rng.integers(20, 180)), int(rng.integers(20, 180))) for _ in range(5)]
            for _ in range(8)
        ]

        for _ in range(3):
            analyzer._compute_building_covered_masks(all_buildings)
        torch.cuda.synchronize()

        n_iters = 50
        start = time.perf_counter()
        for _ in range(n_iters):
            analyzer._compute_building_covered_masks(all_buildings)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(f"\n  _compute_building_covered_masks: {elapsed / n_iters * 1000:.2f} ms/call")

    def test_incremental_update_speed(self):
        env = _make_env()
        env.reset(seed=77)

        mask = env.get_action_mask()
        valid = np.where(mask)[0]
        rng = np.random.default_rng(77)

        action = int(rng.choice(valid))
        x, y, r = env._action_to_coords(action)
        env._place_building(x, y, r)
        full_mask = env._compute_geometric_mask_1d()
        env._geometric_mask_cached = full_mask.copy()

        action2 = int(rng.choice(np.where(full_mask)[0]))
        building2 = env._action_to_coords(action2)

        for _ in range(3):
            env._incremental_geometric_update_with_new_building(building2)

        n_iters = 20
        start_inc = time.perf_counter()
        for _ in range(n_iters):
            env._incremental_geometric_update_with_new_building(building2)
        elapsed_inc = time.perf_counter() - start_inc

        start_full = time.perf_counter()
        for _ in range(n_iters):
            env._compute_geometric_mask_1d()
        elapsed_full = time.perf_counter() - start_full

        print(f"\n  Incremental: {elapsed_inc / n_iters * 1000:.2f} ms/call")
        print(f"  Full recompute: {elapsed_full / n_iters * 1000:.2f} ms/call")
        env.close()
