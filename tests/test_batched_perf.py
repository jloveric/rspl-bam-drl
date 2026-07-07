"""
Correctness and performance tests for batched simulation optimizations.

Covers:
- _pack_buildings_tensor host-buffer reuse
- Covered-mask sanity checks
- Batched _results_to_grids
- Repeated analyze_batched_shadow stability
- Incremental geometric mask update
- step_deferred mask-lookup fast-path
- reset() skip-simulation for empty scenes
- compute_sunlight_feasibility_masks_batch parity
"""
import time
from typing import Any

import numpy as np
import pytest
import torch

from envs.building_layout_env import BuildingLayoutEnv
from simulator.batched_sunlight import BatchedSunlightAnalyzer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EMPTY_SCENE = None  # uses Scene.empty() in BuildingLayoutEnv
DEFAULT_GRID_SIZE = 200
SMALL_GRID_SIZE = 50
FULL_SUNLIGHT_MINUTES = 480.0
LOW_SUNLIGHT_MINUTES = 80.0
PARTIAL_SUNLIGHT_MINUTES = 300.0


def _make_env(**kwargs: Any) -> BuildingLayoutEnv:
    defaults = dict(use_mock_simulation=True, scene_path=EMPTY_SCENE)
    defaults.update(kwargs)
    return BuildingLayoutEnv(**defaults)


# ---------------------------------------------------------------------------
# simulator/batched_sunlight.py tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestBatchedSunlightOptimizations:
    """Tests for simulator/batched_sunlight.py optimizations."""

    def _make_analyzer(
        self,
        n_envs: int = 4,
        grid_size: int = DEFAULT_GRID_SIZE,
    ) -> BatchedSunlightAnalyzer:
        return BatchedSunlightAnalyzer(n_envs=n_envs, grid_size=grid_size)

    def test_pack_buildings_tensor(self) -> None:
        analyzer = self._make_analyzer(n_envs=3)
        all_buildings = [
            [(50, 50), (100, 100)],
            [(75, 75)],
            [],
        ]
        tensor, total_buildings = analyzer._pack_buildings_tensor(all_buildings)
        assert tensor is not None
        assert total_buildings == 3
        assert tensor.shape == (3, 3)
        assert tensor[0, 0].item() == 0  # env 0
        assert tensor[1, 0].item() == 0  # env 0
        assert tensor[2, 0].item() == 1  # env 1

    def test_pack_buildings_empty(self) -> None:
        analyzer = self._make_analyzer(n_envs=2)
        tensor, total_buildings = analyzer._pack_buildings_tensor([[], []])
        assert tensor is None
        assert total_buildings == 0

    def test_pack_buildings_buffer_reuse(self) -> None:
        analyzer = self._make_analyzer(n_envs=2)
        buildings1 = [[(50, 50)], [(75, 75)]]
        analyzer._pack_buildings_tensor(buildings1)
        cap1 = analyzer._building_pack_capacity

        buildings2 = [[(50, 50)], [(75, 75)]]
        analyzer._pack_buildings_tensor(buildings2)
        cap2 = analyzer._building_pack_capacity
        assert cap2 == cap1, "Buffer should be reused, not reallocated"

    def test_covered_masks_scale_with_more_buildings(self) -> None:
        """Covered masks should expand as more buildings are added."""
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

    def test_covered_masks_accept_three_tuple_buildings(self) -> None:
        """Covered-mask helper should accept env building tuples with rotation slots."""
        analyzer = self._make_analyzer(n_envs=2)
        all_buildings = [[(50, 50, 0.0)], []]
        result = analyzer._compute_building_covered_masks(all_buildings)
        assert result.shape == (2, analyzer.num_points)
        assert result[0].any()
        assert not result[1].any()

    def test_results_to_grids_batched(self) -> None:
        """Batched _results_to_grids produces correct shapes and transposition."""
        analyzer = self._make_analyzer(n_envs=2, grid_size=SMALL_GRID_SIZE)
        results = torch.zeros(
            (2, SMALL_GRID_SIZE * SMALL_GRID_SIZE),
            dtype=torch.int32,
            device=analyzer.ground_points.device,
        )
        results[0, :] = analyzer.num_rays
        grids = analyzer._results_to_grids(results)
        assert len(grids) == 2
        assert grids[0].shape == (SMALL_GRID_SIZE, SMALL_GRID_SIZE)
        assert np.isclose(grids[0].max(), analyzer.max_duration, atol=1.0)
        assert np.isclose(grids[1].max(), 0.0)

    def test_blocked_rays_buffer_reuse(self) -> None:
        """_apply_shadow_gpu should reuse buffer across calls."""
        analyzer = self._make_analyzer(n_envs=2)
        buildings = [[(50, 50)], []]
        analyzer._apply_shadow_gpu(buildings)
        buf1_ptr = analyzer._blocked_rays_buffer.data_ptr()
        analyzer._apply_shadow_gpu(buildings)
        buf2_ptr = analyzer._blocked_rays_buffer.data_ptr()
        assert buf1_ptr == buf2_ptr, "Buffer should be reused"

    def test_analyze_shadow_repeated_calls_are_stable(self) -> None:
        """Repeated shadow analysis should return identical grids for identical inputs."""
        analyzer = self._make_analyzer(n_envs=2)
        buildings = [[(50, 50)], []]
        grids1 = analyzer.analyze_batched_shadow(buildings)
        grids2 = analyzer.analyze_batched_shadow(buildings)
        assert len(grids1) == len(grids2) == 2
        assert np.array_equal(grids1[0], grids2[0])
        assert np.array_equal(grids1[1], grids2[1])

    def test_analyze_shadow_correctness(self) -> None:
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

    def test_incremental_matches_full_recompute(self) -> None:
        env = _make_env()
        try:
            env.reset(seed=42)

            mask = env.get_action_mask()
            valid = np.where(mask)[0]
            assert valid.size > 0

            rng = np.random.default_rng(42)
            action1 = int(rng.choice(valid))
            x1, y1, r1 = env._action_to_coords(action1)
            env._place_building(x1, y1, r1)

            full_mask = env._compute_geometric_mask_1d()
            next_valid = np.where(full_mask)[0]
            assert next_valid.size > 0

            action2 = int(rng.choice(next_valid))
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
        finally:
            env.close()


class TestStepDeferredMaskLookup:
    """Tests for step_deferred mask lookup optimization."""

    def test_step_deferred_returns_none_obs_non_terminal(self) -> None:
        env = _make_env(deferred_simulation=True)
        try:
            env.reset(seed=7)

            mask = env.get_action_mask()
            assert mask.any()
            action = int(np.where(mask)[0][0])
            obs, _rew, term, _trunc, info = env.step_deferred(action)

            assert not term, "Should not terminate on first valid action"
            assert obs is None, "Non-terminal deferred step should return None observation"
            assert info.get('deferred') is True
        finally:
            env.close()

    def test_step_deferred_valid_action_places_building(self) -> None:
        env = _make_env(deferred_simulation=True)
        try:
            env.reset(seed=8)
            n_before = len(env.buildings)

            mask = env.get_action_mask()
            assert mask.any()
            action = int(np.where(mask)[0][0])
            env.step_deferred(action)

            assert len(env.buildings) == n_before + 1
        finally:
            env.close()


class TestResetSkipSimulation:
    """Tests for reset() skip-simulation optimization on empty scenes."""

    def test_empty_scene_sets_full_sunlight(self) -> None:
        env = _make_env(use_mock_simulation=False, scene_path=EMPTY_SCENE)
        try:
            env.reset(seed=1)

            if env.sunlight_duration_grid is not None:
                assert np.allclose(env.sunlight_duration_grid, FULL_SUNLIGHT_MINUTES)
            assert env.sunlight_feasibility_mask is not None
            assert env.sunlight_feasibility_mask.sum() > 0
        finally:
            env.close()


class TestComputeSunlightFeasibilityMasksBatch:
    """Tests for compute_sunlight_feasibility_masks_batch."""

    def test_batch_matches_per_env(self) -> None:
        envs = [_make_env() for _ in range(3)]
        try:
            for i, env in enumerate(envs):
                env.reset(seed=20 + i)

            grids = [
                np.full((DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE), FULL_SUNLIGHT_MINUTES, dtype=np.float32)
                for _ in range(3)
            ]
            grids[1][50:100, 50:100] = LOW_SUNLIGHT_MINUTES

            expected = [
                env._compute_sunlight_feasibility_mask_from_grid(g)
                for env, g in zip(envs, grids)
            ]
            actual = BuildingLayoutEnv.compute_sunlight_feasibility_masks_batch(envs, grids)

            for i in range(3):
                np.testing.assert_array_equal(actual[i], expected[i])
        finally:
            for env in envs:
                env.close()


class TestApplyBatchedSimulationResult:
    """Tests for the optimized apply_batched_simulation_result."""

    def test_stores_duration_grid_and_sim_result(self) -> None:
        env = _make_env(deferred_simulation=True)
        try:
            env.reset(seed=5)

            mask = env.get_action_mask()
            assert mask.any()
            action = int(np.where(mask)[0][0])
            env.step_deferred(action)

            grid = np.full(
                (DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE),
                PARTIAL_SUNLIGHT_MINUTES,
                dtype=np.float32,
            )
            env.apply_batched_simulation_result(grid)

            assert env.sunlight_duration_grid is not None
            assert np.array_equal(env.sunlight_duration_grid, grid)
            assert env.sunlight_sim_result is not None
            assert 'sunlight_grid' in env.sunlight_sim_result
            assert np.array_equal(env._get_sunlight_duration_grid(), grid)

            expected_norm = np.clip(grid / FULL_SUNLIGHT_MINUTES, 0.0, 1.0)
            assert np.allclose(env.sunlight_grid, expected_norm)
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Performance micro-benchmarks (run with pytest -s to see output)
# ---------------------------------------------------------------------------

class TestPerformanceBenchmarks:
    """Optional performance benchmarks (informational, not strict assertions)."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_covered_masks_speed(self) -> None:
        analyzer = BatchedSunlightAnalyzer(n_envs=8, grid_size=DEFAULT_GRID_SIZE)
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
        print(
            f"\n  _compute_building_covered_masks: {elapsed / n_iters * 1000:.2f} ms/call",
            flush=True,
        )

    def test_incremental_update_speed(self) -> None:
        env = _make_env()
        try:
            env.reset(seed=77)

            mask = env.get_action_mask()
            valid = np.where(mask)[0]
            assert valid.size > 0
            rng = np.random.default_rng(77)

            action = int(rng.choice(valid))
            x, y, r = env._action_to_coords(action)
            env._place_building(x, y, r)
            full_mask = env._compute_geometric_mask_1d()
            env._geometric_mask_cached = full_mask.copy()

            next_valid = np.where(full_mask)[0]
            assert next_valid.size > 0
            action2 = int(rng.choice(next_valid))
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

            print(f"\n  Incremental: {elapsed_inc / n_iters * 1000:.2f} ms/call", flush=True)
            print(f"  Full recompute: {elapsed_full / n_iters * 1000:.2f} ms/call", flush=True)
        finally:
            env.close()
