"""
Test script for the Building Layout RL system.

Tests environment initialization, action space, constraint validation,
and basic step functionality.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pytest

# Add project root to path
sys.path.insert(0, '.')

print("=" * 60)
print("Building Layout RL System Tests")
print("=" * 60)


def _spatial_obs(obs):
    """Return the spatial tensor from either observation format."""
    if isinstance(obs, dict):
        return obs["spatial"]
    return obs


def _spatial_space_shape(env) -> tuple:
    """Return the spatial observation shape from either observation space."""
    if hasattr(env.observation_space, "spaces"):
        return env.observation_space.spaces["spatial"].shape
    return env.observation_space.shape


def _silence_callback_side_effects(callback) -> None:
    """Disable persistence/sync side effects for focused callback unit tests."""
    callback._sync_curriculum_to_workers = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._save_checkpoint = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._render_best_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._broadcast_successful_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._set_model_entropy = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback.model = type("DummyModel", (), {"ent_coef": callback.base_ent_coef})()


def test_direct_grid_mask_parity() -> None:
    """Regression: direct-grid path matches legacy simulate_point/time path."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene1_large/scene.yaml',
    )
    env.reset(seed=123)

    grid_rng = np.random.default_rng(123)
    sunlight_grid = grid_rng.uniform(
        low=0.0,
        high=480.0,
        size=(env.site_height, env.site_width),
    ).astype(np.float32)

    direct_mask = env._compute_sunlight_feasibility_mask({'sunlight_grid': sunlight_grid})

    legacy_points = []
    legacy_times = []
    for x in range(env.site_width):
        for y in range(env.site_height):
            legacy_points.append([float(x), float(y)])
            legacy_times.append(float(sunlight_grid[y, x]))

    legacy_mask = env._compute_sunlight_feasibility_mask(
        {'simulate_point': legacy_points, 'time': legacy_times}
    )
    assert np.array_equal(direct_mask, legacy_mask)
    env.close()


def test_apply_batched_result_keeps_grid_semantics() -> None:
    """Regression: deferred batched result stores and reuses duration grid."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene1_large/scene.yaml',
        deferred_simulation=True,
    )
    env.reset(seed=321)
    env._deferred_step_pending = True

    grid_rng = np.random.default_rng(321)
    sunlight_grid = grid_rng.uniform(
        low=0.0,
        high=480.0,
        size=(env.site_height, env.site_width),
    ).astype(np.float32)

    env.apply_batched_simulation_result(sunlight_grid)

    assert env.sunlight_duration_grid is not None
    assert env.sunlight_sim_result is not None
    assert 'sunlight_grid' in env.sunlight_sim_result
    assert np.array_equal(env._get_sunlight_duration_grid(), sunlight_grid)
    expected_norm = np.clip(sunlight_grid / 480.0, 0.0, 1.0)
    assert np.allclose(env.sunlight_grid, expected_norm)

    expected_mask = env._compute_sunlight_feasibility_mask({'sunlight_grid': sunlight_grid})
    assert np.array_equal(env.sunlight_feasibility_mask, expected_mask)
    env.close()


def test_batched_mask_recompute_matches_per_env_large_scene() -> None:
    """Regression: batched large-scene mask recompute matches per-env evaluation."""
    from envs.building_layout_env import BuildingLayoutEnv

    envs = [
        BuildingLayoutEnv(
            use_mock_simulation=True,
            scene_path='scenes/scene1_large/scene.yaml',
        )
        for _ in range(2)
    ]
    try:
        for idx, env in enumerate(envs):
            env.reset(seed=30 + idx)

        grid_a = np.full((400, 400), 480.0, dtype=np.float32)
        grid_a[120:220, 150:250] = 90.0
        grid_b = np.full((400, 400), 480.0, dtype=np.float32)
        grid_b[180:280, 50:150] = 60.0
        grids = [grid_a, grid_b]

        expected_masks = [
            env._compute_sunlight_feasibility_mask_from_grid(grid)
            for env, grid in zip(envs, grids)
        ]
        actual_masks = BuildingLayoutEnv.compute_sunlight_feasibility_masks_batch(envs, grids)

        for actual_mask, expected_mask in zip(actual_masks, expected_masks):
            assert np.array_equal(actual_mask, expected_mask)
    finally:
        for env in envs:
            env.close()


def test_observation_exposes_frontier_scalars() -> None:
    """EpisodeMonitorEnv should expose capped spatial maps and frontier scalars."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene1_large/scene.yaml',
    )
    env.sync_curriculum_state(curriculum_target=37, best_buildings=37)
    obs, _info = env.reset(seed=7)

    try:
        assert set(obs.keys()) == {"spatial", "scalars"}
        assert env.site_height == 400
        assert env.site_width == 400
        assert obs["spatial"].shape == env.observation_space.spaces["spatial"].shape
        assert obs["spatial"].shape == (4, 200, 200)
        assert obs["scalars"].shape == (4,)
        assert np.isclose(obs["scalars"][0], 0.0)
        assert np.isclose(obs["scalars"][1], 1.0)
        assert obs["scalars"][2] > 0.0
        assert np.isclose(obs["scalars"][3], 0.0)
    finally:
        env.close()


def test_large_scene_observation_cap_preserves_full_action_space() -> None:
    """Large scenes may cap policy observations without shrinking the action space."""
    from envs.building_layout_env import BuildingLayoutEnv, compute_action_space_size

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene1_large/scene.yaml',
    )
    try:
        obs, _info = env.reset(seed=13)
        assert obs["spatial"].shape == (4, 200, 200)
        assert env.total_actions == compute_action_space_size(400, 400)
    finally:
        env.close()


def test_spatial_policy_observation_mode_restores_legacy_tensor() -> None:
    """Legacy policy mode should expose only the spatial tensor to the CNN."""
    from gymnasium import spaces
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene1_large/scene.yaml',
        policy_observation_mode='spatial',
    )
    env.sync_curriculum_state(curriculum_target=37, best_buildings=37)
    obs, _info = env.reset(seed=9)

    try:
        assert isinstance(env.observation_space, spaces.Box)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (4, 200, 200)
        assert obs.shape == env.observation_space.shape
    finally:
        env.close()


def test_resolve_policy_config_defaults_to_legacy_for_fresh_training() -> None:
    """Fresh training should default back to the legacy CNN policy stack."""
    from rl.train import resolve_policy_config

    args = argparse.Namespace(
        policy_stack="auto",
        scene="scenes/scene0_empty_200/scene.yaml",
        max_observation_dim=200,
        feature_extractor="auto",
        feature_dim=0,
        policy_hidden_dim=0,
    )

    (
        policy_stack,
        policy_type,
        observation_mode,
        policy_kwargs,
        feature_extractor,
        feature_dim,
        policy_hidden_dim,
        _reason,
    ) = resolve_policy_config(args)

    assert policy_stack == "legacy-cnn"
    assert policy_type == "CnnPolicy"
    assert observation_mode == "spatial"
    assert policy_kwargs == {"normalize_images": False}
    assert feature_extractor == "SB3-NatureCNN"
    assert feature_dim is None
    assert policy_hidden_dim is None


def test_step_reward_restores_efficiency_and_progressive_terms() -> None:
    """Default step reward should include the legacy shaping terms."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(use_mock_simulation=True)
    obs, _info = env.reset(seed=11)

    try:
        assert obs is not None
        env.buildings = [(20, 20, 0.0)] * 10
        env._previous_valid_count = max(int(np.sum(env.action_mask_1d)), 1)
        reward = env._compute_step_reward(placement_valid=True)
        assert reward > env.valid_reward
    finally:
        env.close()


def test_terminal_reward_defaults_to_legacy_count_signal() -> None:
    """Default terminal reward should restore the building-count signal."""
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(use_mock_simulation=True)
    env.reset(seed=13)

    try:
        env.buildings = [(20, 20, 0.0), (40, 40, 0.0), (60, 60, 0.0)]
        reward = env._compute_terminal_reward("no_valid_actions")
        assert np.isclose(reward, 3.0)
    finally:
        env.close()


def test_similarity_bonus_stays_active_near_frontier() -> None:
    """Legacy reference replay bonus stays active once the target nears the best."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    try:
        env.sync_curriculum_state(curriculum_target=5, best_buildings=5)
        assert env._should_apply_similarity_bonus(3)
        assert env._should_apply_similarity_bonus(4)
        assert env._should_apply_similarity_bonus(5)
    finally:
        env.close()


def test_guided_start_only_activates_near_frontier() -> None:
    """Historical guided starts should remain off during early curriculum catch-up."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    try:
        env.set_reference_layout(
            [
                (20, 20, 0.0),
                (40, 40, 0.0),
                (60, 60, 0.0),
                (80, 80, 0.0),
            ],
            building_count=36,
        )
        env.sync_curriculum_state(curriculum_target=30, best_buildings=36)
        assert not env._should_offer_guided_start()

        env.sync_curriculum_state(curriculum_target=35, best_buildings=36)
        assert env._should_offer_guided_start()
    finally:
        env.close()


def test_guided_start_prefers_fast_grid_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guided starts should reuse the fast grid path instead of legacy simulator calls."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=False)
    try:
        obs, info = env.reset(seed=17)
        full_sun_grid = np.full((env.site_height, env.site_width), 480.0, dtype=np.float32)

        monkeypatch.setattr(
            env,
            "_select_guided_start_positions",
            lambda: [(40, 40), (120, 120)],
        )
        monkeypatch.setattr(
            env,
            "_compute_guided_start_sunlight_grid",
            lambda buildings: full_sun_grid,
        )

        def _fail_legacy_simulator(*_args, **_kwargs) -> None:
            raise AssertionError("legacy guided-start simulator path should not be used")

        monkeypatch.setattr(env.simulator, "run_simulation", _fail_legacy_simulator)
        monkeypatch.setattr(env.simulator, "get_sunlight_matrix", _fail_legacy_simulator)

        guided_result = env._try_guided_start(obs, info)

        assert guided_result is not None
        _guided_obs, guided_info = guided_result
        assert guided_info["guided_start"] is True
        assert guided_info["guided_start_buildings"] == 2
        assert env._using_guided_start is True
        assert len(env.buildings) == 2
        assert env.sunlight_duration_grid is not None
        assert np.array_equal(env.sunlight_duration_grid, full_sun_grid)
    finally:
        env.close()


def test_guided_start_refreshes_geometric_cache_for_deferred_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred updates must keep guided-start prefix buildings in the geometry cache."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene0_empty_200/scene.yaml',
        deferred_simulation=True,
    )
    try:
        obs, info = env.reset(seed=11)
        monkeypatch.setattr(
            env,
            "_select_guided_start_positions",
            lambda: [(68, 135), (117, 114)],
        )

        guided_result = env._try_guided_start(obs, info)

        assert guided_result is not None
        _guided_obs, guided_info = guided_result
        assert guided_info["guided_start"] is True
        assert guided_info["guided_start_buildings"] == 2

        full_mask = env._compute_geometric_mask_1d()
        assert env._geometric_mask_cached is not None
        assert np.array_equal(env._geometric_mask_cached, full_mask)

        safe_action = env._coords_to_action(183, 91, 0.0)
        overlap_action = env._coords_to_action(63, 135, 0.0)

        assert env._check_placement_validity(183, 91, 0.0) == (True, None)
        assert env._check_placement_validity(63, 135, 0.0) == (False, "overlap")
        assert not bool(env.action_mask_1d[overlap_action])

        env.step_deferred(safe_action)
        env.apply_batched_simulation_result(
            np.full((env.site_height, env.site_width), 480.0, dtype=np.float32)
        )
        _obs, _reward, _terminated, _truncated, step_info = env.finalize_step()

        assert step_info["placement_valid"] is True
        assert not bool(env.action_mask_1d[overlap_action])
    finally:
        env.close()


def test_guided_start_rollback_restores_geometric_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guided-start rollback must restore the pre-attempt geometric cache."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(
        use_mock_simulation=True,
        scene_path='scenes/scene0_empty_200/scene.yaml',
        deferred_simulation=True,
    )
    try:
        obs, info = env.reset(seed=13)
        original_cache = env._geometric_mask_cached.copy()
        original_action_mask = env.action_mask_1d.copy()

        monkeypatch.setattr(
            env,
            "_select_guided_start_positions",
            lambda: [(68, 135), (117, 114)],
        )
        monkeypatch.setattr(
            env,
            "_get_observation",
            lambda: (_ for _ in ()).throw(RuntimeError("guided-start rollback probe")),
        )

        guided_result = env._try_guided_start(obs, info)

        assert guided_result is None
        assert env.buildings == []
        assert env._using_guided_start is False
        assert np.array_equal(env._geometric_mask_cached, original_cache)
        assert np.array_equal(env.action_mask_1d, original_action_mask)
    finally:
        env.close()


def test_guided_start_prewarm_runs_once_per_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guided-start prewarm should only execute one real warmup per shared cache key."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=False)
    key = env._get_guided_start_analyzer_cache_key()

    class FakeAnalyzer:
        def __init__(self) -> None:
            self.device = type("FakeDevice", (), {"type": "cpu"})()
            self.shadow_calls = 0
            self.ray_calls = 0

        def analyze_batched_shadow(self, _layouts):
            self.shadow_calls += 1
            return [np.full((env.site_height, env.site_width), 480.0, dtype=np.float32)]

        def analyze_batched(self, _layouts):
            self.ray_calls += 1
            return [np.full((env.site_height, env.site_width), 480.0, dtype=np.float32)]

    fake_analyzer = FakeAnalyzer()

    try:
        EpisodeMonitorEnv._guided_start_analyzer_warm_keys.discard(key)
        monkeypatch.setattr(env, "_get_guided_start_analyzer", lambda: fake_analyzer)

        env.prewarm_guided_start_resources()
        env.prewarm_guided_start_resources()

        assert fake_analyzer.shadow_calls == 1
        assert fake_analyzer.ray_calls == 0
        assert key in EpisodeMonitorEnv._guided_start_analyzer_warm_keys
    finally:
        EpisodeMonitorEnv._guided_start_analyzer_warm_keys.discard(key)
        env.close()


def test_guided_start_cache_re_registers_after_reset_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live envs should re-register shared analyzer refs after reset_tracking clears caches."""
    import rl.env_wrappers as env_wrappers_module
    from rl.env_wrappers import EpisodeMonitorEnv

    class FakeAnalyzer:
        def __init__(self, *_args, **_kwargs) -> None:
            self.device = type("FakeDevice", (), {"type": "cpu"})()

    monkeypatch.setattr(env_wrappers_module, "BatchedSunlightAnalyzer", FakeAnalyzer)

    EpisodeMonitorEnv.reset_tracking()
    env_a = EpisodeMonitorEnv(use_mock_simulation=False)
    env_b = EpisodeMonitorEnv(use_mock_simulation=False)
    key = env_a._get_guided_start_analyzer_cache_key()

    try:
        analyzer_a = env_a._get_guided_start_analyzer()
        analyzer_b = env_b._get_guided_start_analyzer()
        assert analyzer_a is analyzer_b
        assert EpisodeMonitorEnv._guided_start_analyzer_refs[key] == 2

        EpisodeMonitorEnv.reset_tracking()
        assert key not in EpisodeMonitorEnv._guided_start_analyzer_cache

        analyzer_a = env_a._get_guided_start_analyzer()
        analyzer_b = env_b._get_guided_start_analyzer()
        assert analyzer_a is analyzer_b
        assert EpisodeMonitorEnv._guided_start_analyzer_refs[key] == 2
    finally:
        env_a.close()
        env_b.close()
        EpisodeMonitorEnv.reset_tracking()


def test_helper_shaping_stays_active_from_start() -> None:
    """Legacy helper shaping is effectively available throughout training."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    try:
        env.set_reference_layout(
            [
                (20, 20, 0.0),
                (40, 40, 0.0),
                (60, 60, 0.0),
                (80, 80, 0.0),
            ],
            building_count=4,
        )
        env.sync_curriculum_state(curriculum_target=3, best_buildings=4)

        assert env._helper_shaping_active()
        assert env._should_apply_similarity_bonus(2)
    finally:
        env.close()


def test_worker_curriculum_config_round_trips_guidance_fields() -> None:
    """Worker sync config should preserve annealed early-guidance fields."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_guided_exploration_prob = EpisodeMonitorEnv.guided_exploration_prob
    old_early_guided_exploration_prob = EpisodeMonitorEnv.early_guided_exploration_prob
    old_reference_similarity_bonus = EpisodeMonitorEnv.reference_similarity_bonus
    old_early_reference_similarity_bonus = EpisodeMonitorEnv.early_reference_similarity_bonus
    old_min_reference = EpisodeMonitorEnv.min_reference_buildings_for_guided
    old_prefix_reserve = EpisodeMonitorEnv.early_guided_prefix_reserve
    old_episode_budget = EpisodeMonitorEnv.early_guided_episode_budget
    old_placement_budget = EpisodeMonitorEnv.early_similarity_placement_budget
    old_decay_floor = EpisodeMonitorEnv.early_guidance_decay_floor
    try:
        env.sync_curriculum_state(
            curriculum_target=3,
            best_buildings=4,
            curriculum_config={
                "guided_exploration_prob": 0.25,
                "early_guided_exploration_prob": 0.45,
                "reference_similarity_bonus": 0.75,
                "early_reference_similarity_bonus": 0.9,
                "min_reference_buildings_for_guided": 3,
                "early_guided_prefix_reserve": 2,
                "early_guided_episode_budget": 5,
                "early_similarity_placement_budget": 11,
                "early_guidance_decay_floor": 0.4,
            },
        )

        synced_config = env.get_synced_curriculum_config()
        assert synced_config["guided_exploration_prob"] == 0.25
        assert synced_config["early_guided_exploration_prob"] == 0.45
        assert synced_config["reference_similarity_bonus"] == 0.75
        assert synced_config["early_reference_similarity_bonus"] == 0.9
        assert synced_config["min_reference_buildings_for_guided"] == 3
        assert synced_config["early_guided_prefix_reserve"] == 2
        assert synced_config["early_guided_episode_budget"] == 5
        assert synced_config["early_similarity_placement_budget"] == 11
        assert np.isclose(synced_config["early_guidance_decay_floor"], 0.4)
        assert env._helper_shaping_active()
    finally:
        EpisodeMonitorEnv.guided_exploration_prob = old_guided_exploration_prob
        EpisodeMonitorEnv.early_guided_exploration_prob = old_early_guided_exploration_prob
        EpisodeMonitorEnv.reference_similarity_bonus = old_reference_similarity_bonus
        EpisodeMonitorEnv.early_reference_similarity_bonus = old_early_reference_similarity_bonus
        EpisodeMonitorEnv.min_reference_buildings_for_guided = old_min_reference
        EpisodeMonitorEnv.early_guided_prefix_reserve = old_prefix_reserve
        EpisodeMonitorEnv.early_guided_episode_budget = old_episode_budget
        EpisodeMonitorEnv.early_similarity_placement_budget = old_placement_budget
        EpisodeMonitorEnv.early_guidance_decay_floor = old_decay_floor
        env.close()


def test_curriculum_terminal_adjustment_uses_configured_scales() -> None:
    """Terminal curriculum shaping should respect the configured reward scales."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_excess = EpisodeMonitorEnv.curriculum_excess_bonus
    old_meet = EpisodeMonitorEnv.curriculum_meet_bonus
    old_penalty = EpisodeMonitorEnv.curriculum_penalty_scale
    try:
        EpisodeMonitorEnv.curriculum_excess_bonus = 3.0
        EpisodeMonitorEnv.curriculum_meet_bonus = 1.0
        EpisodeMonitorEnv.curriculum_penalty_scale = 0.5
        env.sync_curriculum_state(curriculum_target=30, best_buildings=30)

        assert np.isclose(env._compute_curriculum_terminal_adjustment(32, 30), 6.0)
        assert np.isclose(env._compute_curriculum_terminal_adjustment(30, 30), 1.0)
        assert np.isclose(env._compute_curriculum_terminal_adjustment(28, 30), -1.0)
    finally:
        EpisodeMonitorEnv.curriculum_excess_bonus = old_excess
        EpisodeMonitorEnv.curriculum_meet_bonus = old_meet
        EpisodeMonitorEnv.curriculum_penalty_scale = old_penalty
        env.close()


def test_low_targets_still_use_standard_terminal_adjustment_scales() -> None:
    """Low curriculum targets should still use the standard legacy terminal shaping."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_curriculum_excess = EpisodeMonitorEnv.curriculum_excess_bonus
    old_curriculum_meet = EpisodeMonitorEnv.curriculum_meet_bonus
    old_curriculum_penalty = EpisodeMonitorEnv.curriculum_penalty_scale
    old_early_excess = EpisodeMonitorEnv.early_curriculum_excess_bonus
    old_early_meet = EpisodeMonitorEnv.early_curriculum_meet_bonus
    old_early_penalty = EpisodeMonitorEnv.early_curriculum_penalty_scale
    try:
        EpisodeMonitorEnv.curriculum_excess_bonus = 3.0
        EpisodeMonitorEnv.curriculum_meet_bonus = 1.0
        EpisodeMonitorEnv.curriculum_penalty_scale = 0.5
        EpisodeMonitorEnv.early_curriculum_excess_bonus = 10.0
        EpisodeMonitorEnv.early_curriculum_meet_bonus = 2.0
        EpisodeMonitorEnv.early_curriculum_penalty_scale = 1.0
        env.sync_curriculum_state(curriculum_target=3, best_buildings=3)

        assert np.isclose(env._compute_curriculum_terminal_adjustment(4, 3), 3.0)
        assert np.isclose(env._compute_curriculum_terminal_adjustment(3, 3), 1.0)
        assert np.isclose(env._compute_curriculum_terminal_adjustment(2, 3), -0.5)
    finally:
        EpisodeMonitorEnv.curriculum_excess_bonus = old_curriculum_excess
        EpisodeMonitorEnv.curriculum_meet_bonus = old_curriculum_meet
        EpisodeMonitorEnv.curriculum_penalty_scale = old_curriculum_penalty
        EpisodeMonitorEnv.early_curriculum_excess_bonus = old_early_excess
        EpisodeMonitorEnv.early_curriculum_meet_bonus = old_early_meet
        EpisodeMonitorEnv.early_curriculum_penalty_scale = old_early_penalty
        env.close()


def test_near_target_bonus_respects_closing_band_scale() -> None:
    """Dense shaping should grow as the agent closes the final curriculum gap."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_band = EpisodeMonitorEnv.curriculum_band
    old_bonus = EpisodeMonitorEnv.near_target_bonus_scale
    try:
        EpisodeMonitorEnv.curriculum_band = 2
        EpisodeMonitorEnv.near_target_bonus_scale = 0.6
        env.sync_curriculum_state(curriculum_target=9, best_buildings=11)

        lower_band_bonus = env._compute_near_target_bonus(7, 9)
        upper_band_bonus = env._compute_near_target_bonus(8, 9)

        assert lower_band_bonus > 0.0
        assert upper_band_bonus > lower_band_bonus
        assert np.isclose(env._compute_near_target_bonus(6, 9), 0.0)
        assert np.isclose(env._compute_near_target_bonus(9, 9), 0.0)
    finally:
        EpisodeMonitorEnv.curriculum_band = old_band
        EpisodeMonitorEnv.near_target_bonus_scale = old_bonus
        env.close()


def test_step_reports_near_target_bonus_when_enabled() -> None:
    """A valid placement inside the closing band should expose a dense bonus."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_band = EpisodeMonitorEnv.curriculum_band
    old_bonus = EpisodeMonitorEnv.near_target_bonus_scale
    try:
        EpisodeMonitorEnv.curriculum_band = 1
        EpisodeMonitorEnv.near_target_bonus_scale = 0.4
        env.sync_curriculum_state(curriculum_target=2, best_buildings=3)
        env.reset(seed=123)

        action = int(np.where(env.get_action_mask())[0][0])
        _obs, _reward, _terminated, _truncated, info = env.step(action)

        assert info["placement_valid"] is True
        assert info["near_target_bonus"] == pytest.approx(0.4)
    finally:
        EpisodeMonitorEnv.curriculum_band = old_band
        EpisodeMonitorEnv.near_target_bonus_scale = old_bonus
        env.close()


def test_near_target_bonus_uses_early_scale_during_catchup() -> None:
    """Catch-up guidance should switch dense near-target shaping to the early scale."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_band = EpisodeMonitorEnv.curriculum_band
    old_bonus = EpisodeMonitorEnv.near_target_bonus_scale
    old_early_bonus = EpisodeMonitorEnv.early_near_target_bonus_scale
    try:
        EpisodeMonitorEnv.curriculum_band = 2
        EpisodeMonitorEnv.near_target_bonus_scale = 0.2
        EpisodeMonitorEnv.early_near_target_bonus_scale = 0.5
        env.set_reference_layout(
            [
                (20, 20, 0.0),
                (40, 40, 0.0),
                (60, 60, 0.0),
                (80, 80, 0.0),
            ],
            building_count=36,
        )
        env.sync_curriculum_state(curriculum_target=30, best_buildings=36)
        assert env._get_training_regime() == "early_catchup"
        assert env._get_active_near_target_bonus_scale() == pytest.approx(0.5)

        env.sync_curriculum_state(curriculum_target=35, best_buildings=36)
        assert env._get_training_regime() == "frontier"
        assert env._get_active_near_target_bonus_scale() == pytest.approx(0.2)
    finally:
        EpisodeMonitorEnv.curriculum_band = old_band
        EpisodeMonitorEnv.near_target_bonus_scale = old_bonus
        EpisodeMonitorEnv.early_near_target_bonus_scale = old_early_bonus
        env.close()


def test_worker_curriculum_config_round_trips_plateau_rescue_fields(tmp_path) -> None:
    """Rescue-mode sync should expose boosted guidance and replay payloads to workers."""
    from rl.env_wrappers import EpisodeMonitorEnv
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    _silence_callback_side_effects(callback)
    callback.curriculum_target = 6
    callback.best_buildings = 8
    callback.curriculum_band = 2
    callback.near_target_bonus_scale = 0.2
    callback.plateau_rescue_active = True
    callback.plateau_rescue_guided_exploration_prob = 0.35
    callback.plateau_rescue_guided_frontier_multiplier = 3.0
    callback.plateau_rescue_reference_similarity_bonus = 0.9
    callback.plateau_rescue_near_target_bonus_scale = 0.45
    callback.plateau_rescue_replay_candidates = 2
    callback.successful_layouts = {
        5: [[(20, 20), (40, 40), (60, 60)]],
        4: [[(25, 25), (45, 45)]],
    }

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_config = env.get_synced_curriculum_config().copy()
    try:
        sync_config = callback._get_worker_curriculum_config()
        rescue_payload = callback._get_worker_rescue_layout_payload()
        env.sync_curriculum_state(
            curriculum_target=callback.curriculum_target,
            best_buildings=callback.best_buildings,
            curriculum_config=sync_config,
        )
        env.set_rescue_layouts(rescue_payload)

        synced_config = env.get_synced_curriculum_config()
        assert synced_config["plateau_rescue_active"] is True
        assert synced_config["guided_exploration_prob"] == pytest.approx(0.35)
        assert synced_config["early_guided_exploration_prob"] == pytest.approx(0.35)
        assert synced_config["guided_frontier_multiplier"] == pytest.approx(3.0)
        assert synced_config["reference_similarity_bonus"] == pytest.approx(0.9)
        assert synced_config["early_reference_similarity_bonus"] == pytest.approx(0.9)
        assert synced_config["near_target_bonus_scale"] == pytest.approx(0.45)
        assert synced_config["early_near_target_bonus_scale"] == pytest.approx(0.45)
        assert env.get_rescue_layout_count() == len(rescue_payload)
    finally:
        env.sync_curriculum_state(
            curriculum_target=1,
            best_buildings=0,
            curriculum_config=old_config,
        )
        env.set_rescue_layouts([])
        env.close()


def test_plateau_rescue_prefers_near_miss_guidance_layout() -> None:
    """An active plateau rescue should guide the episode from near-miss layouts."""
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True)
    old_config = env.get_synced_curriculum_config().copy()
    rescue_layout = [(25, 25), (55, 55), (85, 85)]
    try:
        env.sync_curriculum_state(
            curriculum_target=4,
            best_buildings=6,
            curriculum_config={
                **old_config,
                "plateau_rescue_active": True,
            },
        )
        env.set_reference_layout(
            [
                (20, 20, 0.0),
                (40, 40, 0.0),
                (60, 60, 0.0),
                (80, 80, 0.0),
            ],
            building_count=6,
        )
        env.set_rescue_layouts([rescue_layout])
        env.reset(seed=7)

        assert env._get_guidance_layout() == rescue_layout
        assert env.get_rescue_layout_count() == 1
    finally:
        env.sync_curriculum_state(
            curriculum_target=1,
            best_buildings=0,
            curriculum_config=old_config,
        )
        env.set_rescue_layouts([])
        env.close()


def test_controller_switches_between_curriculum_regimes(tmp_path) -> None:
    """The callback should expose early, standard, and frontier regimes."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )

    callback.reliability_window = 100
    callback.curriculum_threshold = 0.8
    callback.early_reliability_window = 20
    callback.early_curriculum_threshold = 0.6
    callback.early_curriculum_step = 2
    callback.fast_start_target_max = 4
    callback.frontier_activation_buildings = 8
    callback.near_frontier_gap = 1

    callback.curriculum_target = 3
    assert callback._get_training_regime() == "early_catchup"
    assert callback._get_active_curriculum_window() == 20
    assert np.isclose(callback._get_active_curriculum_threshold(), 0.6)
    assert callback._get_active_curriculum_step() == 2

    callback.best_buildings = 7
    callback.curriculum_target = 5
    assert callback._get_training_regime() == "standard"
    assert callback._get_active_curriculum_window() == 100
    assert np.isclose(callback._get_active_curriculum_threshold(), 0.8)

    callback.best_buildings = 8
    callback.curriculum_target = 7
    assert callback._get_training_regime() == "frontier_mastery"


def test_curriculum_advancement_respects_ceiling_and_step(tmp_path) -> None:
    """Curriculum graduation should honor both the active step and the target ceiling."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    _silence_callback_side_effects(callback)
    callback.reliability_window = 4
    callback.curriculum_threshold = 0.75
    callback.early_reliability_window = 4
    callback.early_curriculum_threshold = 0.75
    callback.early_curriculum_step = 3
    callback.fast_start_target_max = 5
    callback.early_target_lead = 1
    callback.curriculum_target = 2
    callback.best_buildings = 3

    for _ in range(4):
        callback._record_episode_result(2)

    assert callback.curriculum_target == 4
    assert callback.curriculum_advanced_at_episode == 4


def test_callback_records_near_target_progress_metrics(tmp_path) -> None:
    """Near-target helper metrics should be populated instead of zeroed."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    _silence_callback_side_effects(callback)
    callback.reliability_window = 4
    callback.curriculum_threshold = 0.8
    callback.curriculum_band = 2
    callback.curriculum_target = 5
    callback.best_buildings = 6

    for count in [4, 4, 5, 3]:
        callback._record_episode_result(count)

    assert callback.last_curriculum_success_pct == pytest.approx(0.25)
    assert callback.last_near_target_curriculum_pct == pytest.approx(0.75)
    assert callback.last_near_target_best_pct == pytest.approx(0.75)


def test_frontier_extension_starts_and_completes_before_termination(tmp_path) -> None:
    """Reliable frontier mastery should run a bounded extension before stopping."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    _silence_callback_side_effects(callback)
    callback.reliability_window = 4
    callback.curriculum_threshold = 0.75
    callback.termination_threshold = 0.75
    callback.frontier_activation_buildings = 5
    callback.near_frontier_gap = 0
    callback.frontier_extra_episodes = 2
    callback.frontier_entropy_multiplier = 2.0
    callback.curriculum_target = 5
    callback.best_buildings = 5

    for _ in range(4):
        callback._record_episode_result(5)

    assert callback.frontier_extension_active is True
    assert callback.termination_triggered is False
    assert callback.current_ent_coef == pytest.approx(callback.base_ent_coef * 2.0)

    callback._record_episode_result(5)
    assert callback.frontier_extension_active is True
    assert callback.termination_triggered is False

    callback._record_episode_result(5)
    assert callback.frontier_extension_active is False
    assert callback.termination_triggered is True
    assert callback.training_stop_reason == "reliability_achieved"


def test_render_skips_training_sunlight_overlay_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Best-layout renders should not run blocking sunlight recomputation by default."""
    import rl.train as train_module
    import utils.visualize as visualize_module
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
        scene_path='scenes/scene1_large/scene.yaml',
    )
    callback.best_layout = [(20, 20), (80, 80), (140, 140)]
    callback._cached_site_width = 400
    callback._cached_site_height = 400

    captured = {}
    expected_scene_mask = np.ones((8, 8), dtype=bool)

    def fake_visualize_layout_with_quality(**kwargs) -> None:
        captured.update(kwargs)
        Path(kwargs["save_path"]).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(train_module, "RENDER_TRAINING_SUNLIGHT", False)
    monkeypatch.setattr(callback, "_get_scene_obstacles", lambda: [])
    monkeypatch.setattr(callback, "_get_scene_mask", lambda: expected_scene_mask)
    monkeypatch.setattr(
        callback,
        "_get_render_simulator",
        lambda _obstacles: (_ for _ in ()).throw(AssertionError("sunlight render should be skipped")),
    )
    monkeypatch.setattr(
        visualize_module,
        "visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )

    callback._render_best_layout(num_buildings=3, episode=1)

    assert captured["sunlight_map"] is None
    assert captured["scene_mask"] is expected_scene_mask
    assert captured["site_width"] == 400
    assert captured["site_height"] == 400
    assert (tmp_path / "layouts" / "best_3b_ep1.png").exists()


def test_render_uses_cached_best_sunlight_grid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """New-best renders should reuse the worker-provided sunlight map."""
    import rl.train as train_module
    import utils.visualize as visualize_module
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
        scene_path='scenes/scene1_large/scene.yaml',
    )
    callback.best_layout = [(20, 20), (80, 80), (140, 140)]
    callback.best_sunlight_grid = np.full((400, 400), 0.75, dtype=np.float32)
    callback._cached_site_width = 400
    callback._cached_site_height = 400

    captured = {}
    expected_scene_mask = np.ones((8, 8), dtype=bool)

    def fake_visualize_layout_with_quality(**kwargs) -> None:
        captured.update(kwargs)
        Path(kwargs["save_path"]).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(train_module, "RENDER_TRAINING_SUNLIGHT", False)
    monkeypatch.setattr(callback, "_get_scene_obstacles", lambda: [])
    monkeypatch.setattr(callback, "_get_scene_mask", lambda: expected_scene_mask)
    monkeypatch.setattr(
        callback,
        "_get_render_simulator",
        lambda _obstacles: (_ for _ in ()).throw(AssertionError("simulator should not be called")),
    )
    monkeypatch.setattr(
        visualize_module,
        "visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )

    callback._render_best_layout(num_buildings=3, episode=1)

    assert captured["sunlight_map"] is not None
    assert captured["scene_mask"] is expected_scene_mask
    assert captured["sunlight_map"].shape == (400, 400)
    assert np.allclose(captured["sunlight_map"], 0.75)
    assert (tmp_path / "layouts" / "best_3b_ep1.png").exists()


def test_new_record_stores_best_sunlight_grid(tmp_path) -> None:
    """New-best callback state should preserve the worker-provided sunlight map."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback._sync_curriculum_to_workers = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._broadcast_successful_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._save_checkpoint = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._reset_entropy = lambda *args, **kwargs: None  # type: ignore[method-assign]
    callback._render_best_layout = lambda *args, **kwargs: None  # type: ignore[method-assign]

    sunlight_grid = np.full((16, 16), 0.5, dtype=np.float16)
    callback._record_episode_result(
        5,
        building_positions=[(20, 20), (80, 80)],
        sunlight_grid=sunlight_grid,
    )

    assert callback.best_buildings == 5
    assert callback.best_sunlight_grid is not None
    assert callback.best_sunlight_grid.dtype == np.float32
    assert np.allclose(callback.best_sunlight_grid, 0.5)


def test_episode_monitor_finalize_step_attaches_render_grid_for_new_best(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred rollout path should forward the cached sunlight map for new bests."""
    from envs.building_layout_env import BuildingLayoutEnv
    from rl.env_wrappers import EpisodeMonitorEnv

    env = EpisodeMonitorEnv(use_mock_simulation=True, deferred_simulation=True)
    try:
        obs, _ = env.reset(seed=123)
        env.sync_curriculum_state(curriculum_target=5, best_buildings=5)
        env.buildings = [
            (20, 20, 0.0),
            (60, 20, 0.0),
            (100, 20, 0.0),
            (20, 80, 0.0),
            (60, 80, 0.0),
            (100, 80, 0.0),
        ]
        env._episode_buildings = len(env.buildings)
        env.sunlight_grid = np.full((env.site_height, env.site_width), 0.5, dtype=np.float32)

        def fake_finalize_step(_self):
            return obs, 1.0, True, False, {"valid_actions_remaining": 0}

        monkeypatch.setattr(BuildingLayoutEnv, "finalize_step", fake_finalize_step)

        _, _, terminated, _, info = env.finalize_step()

        assert terminated
        assert info["episode_complete"] is True
        assert info["episode_buildings"] == 6
        assert info["episode_sunlight_grid"].dtype == np.float16
        assert np.allclose(info["episode_sunlight_grid"], 0.5)
    finally:
        env.close()


def test_initial_scene_render_skips_training_sunlight_overlay_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Initial scene render should avoid blocking sunlight simulation by default."""
    import envs.sunlight_wrapper as sunlight_wrapper_module
    import rl.train as train_module
    import utils.visualize as visualize_module

    captured = {}

    def fake_visualize_layout_with_quality(**kwargs) -> None:
        captured.update(kwargs)
        Path(kwargs["save_path"]).write_text("rendered", encoding="utf-8")

    class FailingSimulator:
        def __init__(self, *args, **kwargs):
            raise AssertionError("SunlightSimulator should not be instantiated")

    monkeypatch.setattr(train_module, "RENDER_TRAINING_SUNLIGHT", False)
    monkeypatch.setattr(
        visualize_module,
        "visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )
    monkeypatch.setattr(sunlight_wrapper_module, "SunlightSimulator", FailingSimulator)

    train_module._render_initial_scene(
        layouts_dir=str(tmp_path),
        scene_path='scenes/scene_mask_13/scene.yaml',
        seed=42,
    )

    assert captured["sunlight_map"] is None
    assert captured["scene_mask"] is not None
    assert captured["scene_mask"].shape == (400, 400)
    assert captured["site_width"] == 400
    assert captured["site_height"] == 400
    assert (tmp_path / "initial_scene.png").exists()


def test_training_end_renders_final_best_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Training end should emit a final best-layout artifact."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback.best_buildings = 9
    callback.total_episodes = 123
    callback.best_layout = [(20, 20), (80, 80)]
    callback.model = type("DummyModel", (), {"save": lambda self, path: Path(path).write_text("model", encoding="utf-8")})()

    rendered = {}

    def fake_render(num_buildings, episode, artifact_stem=None, title=None):
        rendered["num_buildings"] = num_buildings
        rendered["episode"] = episode
        rendered["artifact_stem"] = artifact_stem
        rendered["title"] = title

    monkeypatch.setattr(callback, "_render_best_layout", fake_render)

    callback._on_training_end()

    summary_path = tmp_path / "models" / "training_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["final_best_model_saved"] is True
    assert rendered["num_buildings"] == 9
    assert rendered["episode"] == 123
    assert rendered["artifact_stem"] == "final_best_layout"
    assert "FINAL BEST" in rendered["title"]


def test_training_end_tolerates_final_save_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Training-end summary/rendering should survive a final checkpoint save failure."""
    from rl.train import TerminationCallback

    callback = TerminationCallback(
        save_dir=str(tmp_path / "models"),
        layouts_dir=str(tmp_path / "layouts"),
        output_dir=str(tmp_path / "results"),
    )
    callback.best_buildings = 13
    callback.total_episodes = 456
    callback.best_layout = [(20, 20), (80, 80)]
    callback.model = type(
        "FailingModel",
        (),
        {"save": lambda self, path: (_ for _ in ()).throw(RuntimeError("save failed"))},
    )()

    rendered = {}

    def fake_render(num_buildings, episode, artifact_stem=None, title=None):
        rendered["num_buildings"] = num_buildings
        rendered["episode"] = episode
        rendered["artifact_stem"] = artifact_stem
        rendered["title"] = title

    monkeypatch.setattr(callback, "_render_best_layout", fake_render)

    callback._on_training_end()

    summary_path = tmp_path / "models" / "training_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["final_best_model_saved"] is False
    assert rendered["num_buildings"] == 13
    assert rendered["episode"] == 456
    assert rendered["artifact_stem"] == "final_best_layout"
    assert "FINAL BEST" in rendered["title"]


def test_generate_final_layouts_ranks_top_k_by_quality_and_spatial_obs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Final inference should honor spatial observations and rank top-k by quality."""
    import sb3_contrib
    from sb3_contrib.common import wrappers as sb3_wrappers
    import envs.building_layout_env as building_layout_module
    from utils.visualize import generate_final_layouts

    episode_specs = [
        {
            "buildings": [(20, 20), (60, 20), (100, 20), (140, 20), (180, 20)],
            "quality": 0.72,
        },
        {
            "buildings": [(20, 20), (60, 20), (100, 20), (140, 20)],
            "quality": 0.95,
        },
        {
            "buildings": [(20, 20), (60, 20), (100, 20), (140, 20), (180, 20), (220, 20)],
            "quality": 0.80,
        },
    ]
    init_kwargs = []

    class FakeEnv:
        created = 0

        def __init__(
            self,
            *,
            use_mock_simulation,
            max_buildings,
            max_observation_dim,
            policy_observation_mode,
            remain_threshold,
            render_mode,
            scene_path,
        ) -> None:
            del use_mock_simulation, max_buildings, remain_threshold, render_mode, scene_path
            self.spec = episode_specs[FakeEnv.created]
            FakeEnv.created += 1
            self.policy_observation_mode = policy_observation_mode
            self.max_observation_dim = max_observation_dim
            self.action_mask_1d = np.array([True], dtype=bool)
            self.buildings = []
            self.sunlight_grid = np.zeros((8, 8), dtype=np.float32)
            self.unwrapped = self
            init_kwargs.append(
                {
                    "policy_observation_mode": policy_observation_mode,
                    "max_observation_dim": max_observation_dim,
                }
            )

        def _make_obs(self):
            spatial = np.zeros((4, 8, 8), dtype=np.float32)
            if self.policy_observation_mode == "spatial":
                return spatial
            return {
                "spatial": spatial,
                "scalars": np.zeros(4, dtype=np.float32),
            }

        def reset(self, seed=None):
            del seed
            return self._make_obs(), {}

        def get_action_mask(self):
            return np.array([True], dtype=bool)

        def step(self, action):
            del action
            self.buildings = list(self.spec["buildings"])
            return self._make_obs(), 0.0, True, False, {}

        def compute_layout_quality(self):
            return self.spec["quality"], {
                "sunlight_score": self.spec["quality"],
                "distribution_score": 0.5,
            }

        def close(self) -> None:
            return None

    class FakeModel:
        def predict(self, obs, deterministic=True, action_masks=None):
            del obs, deterministic, action_masks
            return 0, None

    def fake_visualize_layout_with_quality(
        *,
        buildings,
        quality_details,
        sunlight_map,
        obstacles,
        scene_mask,
        save_path,
        title,
        show,
        site_width,
        site_height,
    ) -> None:
        del (
            buildings,
            quality_details,
            sunlight_map,
            obstacles,
            scene_mask,
            title,
            show,
            site_width,
            site_height,
        )
        Path(save_path).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(
        sb3_contrib.MaskablePPO,
        "load",
        staticmethod(lambda model_path, device="cpu": FakeModel()),
    )
    monkeypatch.setattr(sb3_wrappers, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(building_layout_module, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr(
        "utils.visualize.visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )
    monkeypatch.setattr(
        "utils.visualize.annotate_result_validations",
        lambda **kwargs: (list(kwargs["results"]), [], list(kwargs["results"])),
    )
    (tmp_path / "layout_03.png").write_text("stale", encoding="utf-8")

    summary = generate_final_layouts(
        model_path=str(tmp_path / "best_model.zip"),
        output_dir=str(tmp_path),
        n_layouts=3,
        top_k=2,
        use_mock=True,
        seed=7,
        scene_path=None,
        policy_observation_mode="spatial",
        max_observation_dim=123,
        deterministic=False,
    )

    assert [entry["policy_observation_mode"] for entry in init_kwargs] == [
        "spatial",
        "spatial",
        "spatial",
    ]
    assert [entry["max_observation_dim"] for entry in init_kwargs] == [123, 123, 123]
    assert summary["policy_observation_mode"] == "spatial"
    assert summary["best_quality"] == pytest.approx(0.95)
    assert summary["best_num_buildings"] == 4
    assert summary["best_layout_episode"] == 2
    assert summary["best_layout"] == episode_specs[1]["buildings"]
    assert summary["top_k"] == 2
    assert summary["deterministic_policy"] is False
    assert [entry["episode"] for entry in summary["top_results"]] == [2, 3]
    assert summary["top_results"][0]["rank"] == 1
    assert summary["top_results"][1]["rank"] == 2
    assert summary["top_results"][0]["render_path"] == str(tmp_path / "layout_01.png")
    assert summary["top_results"][1]["render_path"] == str(tmp_path / "layout_02.png")
    assert len(summary["all_results"]) == 3
    assert (tmp_path / "layout_01.png").exists()
    assert (tmp_path / "layout_02.png").exists()
    assert not (tmp_path / "layout_03.png").exists()
    assert (tmp_path / "best_layout.png").exists()
    assert (tmp_path / "final_inference_layout.png").exists()
    assert summary["final_layout_path"] == str(tmp_path / "final_inference_layout.png")
    assert summary["summary_path"] == str(tmp_path / "layouts_summary.json")


def test_generate_final_layouts_infers_spatial_obs_from_legacy_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Legacy CNN checkpoints should force spatial final-inference observations."""
    import sb3_contrib
    from gymnasium import spaces
    from sb3_contrib.common import wrappers as sb3_wrappers
    import envs.building_layout_env as building_layout_module
    from utils.visualize import generate_final_layouts

    init_kwargs = []

    class FakeEnv:
        def __init__(
            self,
            *,
            use_mock_simulation,
            max_buildings,
            max_observation_dim,
            policy_observation_mode,
            remain_threshold,
            render_mode,
            scene_path,
        ) -> None:
            del use_mock_simulation, max_buildings, remain_threshold, render_mode, scene_path
            self.policy_observation_mode = policy_observation_mode
            self.max_observation_dim = max_observation_dim
            self.action_mask_1d = np.array([True], dtype=bool)
            self.buildings = []
            self.sunlight_grid = np.zeros((200, 200), dtype=np.float32)
            self.unwrapped = self
            init_kwargs.append(
                {
                    "policy_observation_mode": policy_observation_mode,
                    "max_observation_dim": max_observation_dim,
                }
            )

        def _make_obs(self):
            spatial = np.zeros((4, 200, 200), dtype=np.float32)
            if self.policy_observation_mode == "spatial":
                return spatial
            return {
                "spatial": spatial,
                "scalars": np.zeros(4, dtype=np.float32),
            }

        def reset(self, seed=None):
            del seed
            return self._make_obs(), {}

        def get_action_mask(self):
            return np.array([True], dtype=bool)

        def step(self, action):
            del action
            self.buildings = [(20, 20)]
            return self._make_obs(), 0.0, True, False, {}

        def compute_layout_quality(self):
            return 0.5, {
                "sunlight_score": 0.5,
                "distribution_score": 0.5,
            }

        def close(self) -> None:
            return None

    class FakeModel:
        observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, 200, 200),
            dtype=np.float32,
        )

        def predict(self, obs, deterministic=True, action_masks=None):
            del deterministic, action_masks
            assert isinstance(obs, np.ndarray)
            return 0, None

    def fake_visualize_layout_with_quality(
        *,
        buildings,
        quality_details,
        sunlight_map,
        obstacles,
        scene_mask,
        save_path,
        title,
        show,
        site_width,
        site_height,
    ) -> None:
        del (
            buildings,
            quality_details,
            sunlight_map,
            obstacles,
            scene_mask,
            title,
            show,
            site_width,
            site_height,
        )
        Path(save_path).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(
        sb3_contrib.MaskablePPO,
        "load",
        staticmethod(lambda model_path, device="cpu": FakeModel()),
    )
    monkeypatch.setattr(sb3_wrappers, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(building_layout_module, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr(
        "utils.visualize.visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )
    monkeypatch.setattr(
        "utils.visualize.annotate_result_validations",
        lambda **kwargs: (list(kwargs["results"]), [], list(kwargs["results"])),
    )

    summary = generate_final_layouts(
        model_path=str(tmp_path / "legacy_best_model.zip"),
        output_dir=str(tmp_path),
        n_layouts=1,
        use_mock=True,
        seed=11,
        scene_path=None,
        policy_observation_mode="multi-input",
        max_observation_dim=123,
    )

    assert init_kwargs == [
        {
            "policy_observation_mode": "spatial",
            "max_observation_dim": 200,
        }
    ]
    assert summary["policy_observation_mode"] == "spatial"
    assert summary["max_observation_dim"] == 200


def test_generate_final_layouts_rejects_boundary_violations_before_ranking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Final layout export should filter rejected layouts before ranking and rendering."""
    import sb3_contrib
    from sb3_contrib.common import wrappers as sb3_wrappers
    import envs.building_layout_env as building_layout_module
    from utils.visualize import generate_final_layouts

    episode_specs = [
        {"buildings": [(10, 10)], "quality": 0.95},
        {"buildings": [(60, 60)], "quality": 0.80},
    ]
    render_calls = []

    class FakeScene:
        site_width = 100
        site_height = 100
        obstacles = []

        def has_boundary(self) -> bool:
            return True

        def has_cutouts(self) -> bool:
            return False

        def get_buildable_mask(self) -> np.ndarray:
            return np.ones((100, 100), dtype=bool)

    class FakeEnv:
        created = 0

        def __init__(
            self,
            *,
            use_mock_simulation,
            max_buildings,
            max_observation_dim,
            policy_observation_mode,
            remain_threshold=0.001,
            render_mode=None,
            scene_path=None,
        ) -> None:
            del (
                use_mock_simulation,
                max_buildings,
                max_observation_dim,
                policy_observation_mode,
                remain_threshold,
                render_mode,
                scene_path,
            )
            self.spec = None
            if FakeEnv.created < len(episode_specs):
                self.spec = episode_specs[FakeEnv.created]
                FakeEnv.created += 1
            self.site_width = 100
            self.site_height = 100
            self.scene = FakeScene()
            self.action_mask_1d = np.array([True], dtype=bool)
            self.buildings = []
            self.sunlight_grid = np.zeros((8, 8), dtype=np.float32)
            self.unwrapped = self

        def reset(self, seed=None):
            del seed
            return np.zeros((4, 8, 8), dtype=np.float32), {}

        def get_action_mask(self):
            return np.array([True], dtype=bool)

        def step(self, action):
            del action
            assert self.spec is not None
            self.buildings = list(self.spec["buildings"])
            return np.zeros((4, 8, 8), dtype=np.float32), 0.0, True, False, {}

        def compute_layout_quality(self):
            assert self.spec is not None
            return self.spec["quality"], {
                "sunlight_score": self.spec["quality"],
                "distribution_score": 0.5,
            }

        def _get_rotated_corners(self, x, y, rotation_deg):
            del rotation_deg
            return np.array(
                [[x - 1, y - 1], [x + 1, y - 1], [x + 1, y + 1], [x - 1, y + 1]],
                dtype=np.float32,
            )

        def _compute_aabb(self, corners):
            return (
                float(np.min(corners[:, 0])),
                float(np.max(corners[:, 0])),
                float(np.min(corners[:, 1])),
                float(np.max(corners[:, 1])),
            )

        def _footprint_within_scene_mask(self, corners):
            center_x, center_y = np.mean(corners, axis=0)
            return not (center_x < 20 and center_y < 20)

        def _check_placement_validity(self, x, y, rotation_deg):
            del rotation_deg
            if x < 20 and y < 20:
                return False, "scene_mask_violation"
            return True, None

        def close(self) -> None:
            return None

    class FakeModel:
        def predict(self, obs, deterministic=True, action_masks=None):
            del obs, deterministic, action_masks
            return 0, None

    def fake_visualize_layout_with_quality(
        *,
        buildings,
        quality_details,
        sunlight_map,
        obstacles,
        scene_mask,
        save_path,
        title,
        show,
        site_width,
        site_height,
    ) -> None:
        del quality_details, sunlight_map, obstacles, title, show, site_width, site_height
        render_calls.append(
            {
                "buildings": list(buildings),
                "scene_mask": scene_mask,
                "save_path": save_path,
            }
        )
        Path(save_path).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(
        sb3_contrib.MaskablePPO,
        "load",
        staticmethod(lambda model_path, device="cpu": FakeModel()),
    )
    monkeypatch.setattr(sb3_wrappers, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(building_layout_module, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr("utils.visualize.load_scene", lambda scene_path: FakeScene())
    monkeypatch.setattr(
        "utils.visualize.visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )

    summary = generate_final_layouts(
        model_path=str(tmp_path / "best_model.zip"),
        output_dir=str(tmp_path),
        n_layouts=2,
        top_k=2,
        use_mock=True,
        seed=21,
        scene_path="fake_scene.yaml",
        policy_observation_mode="spatial",
        max_observation_dim=8,
        deterministic=False,
    )

    assert summary["best_layout_episode"] == 2
    assert summary["valid_candidate_layouts"] == 1
    assert summary["rejected_candidate_layouts"] == 1
    assert [entry["episode"] for entry in summary["top_results"]] == [2]
    assert [entry["episode"] for entry in summary["valid_results"]] == [2]
    assert [entry["episode"] for entry in summary["rejected_results"]] == [1]
    assert summary["rejected_results"][0]["boundary_clearance_reason"] == "scene_mask_violation"
    assert render_calls
    assert all(call["scene_mask"] is not None for call in render_calls)


def test_generate_final_layouts_infers_multi_input_obs_from_dict_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Multi-input checkpoints should force Dict final-inference observations."""
    import sb3_contrib
    from gymnasium import spaces
    from sb3_contrib.common import wrappers as sb3_wrappers
    import envs.building_layout_env as building_layout_module
    from utils.visualize import generate_final_layouts

    init_kwargs = []

    class FakeEnv:
        def __init__(
            self,
            *,
            use_mock_simulation,
            max_buildings,
            max_observation_dim,
            policy_observation_mode,
            remain_threshold,
            render_mode,
            scene_path,
        ) -> None:
            del use_mock_simulation, max_buildings, remain_threshold, render_mode, scene_path
            self.policy_observation_mode = policy_observation_mode
            self.max_observation_dim = max_observation_dim
            self.action_mask_1d = np.array([True], dtype=bool)
            self.buildings = []
            self.sunlight_grid = np.zeros((200, 200), dtype=np.float32)
            self.unwrapped = self
            init_kwargs.append(
                {
                    "policy_observation_mode": policy_observation_mode,
                    "max_observation_dim": max_observation_dim,
                }
            )

        def _make_obs(self):
            spatial = np.zeros((4, 200, 200), dtype=np.float32)
            if self.policy_observation_mode == "spatial":
                return spatial
            return {
                "spatial": spatial,
                "scalars": np.zeros(4, dtype=np.float32),
            }

        def reset(self, seed=None):
            del seed
            return self._make_obs(), {}

        def get_action_mask(self):
            return np.array([True], dtype=bool)

        def step(self, action):
            del action
            self.buildings = [(20, 20), (60, 20)]
            return self._make_obs(), 0.0, True, False, {}

        def compute_layout_quality(self):
            return 0.6, {
                "sunlight_score": 0.6,
                "distribution_score": 0.5,
            }

        def close(self) -> None:
            return None

    class FakeModel:
        observation_space = spaces.Dict(
            {
                "spatial": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(4, 200, 200),
                    dtype=np.float32,
                ),
                "scalars": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(4,),
                    dtype=np.float32,
                ),
            }
        )

        def predict(self, obs, deterministic=True, action_masks=None):
            del deterministic, action_masks
            assert isinstance(obs, dict)
            assert "spatial" in obs
            assert "scalars" in obs
            return 0, None

    def fake_visualize_layout_with_quality(
        *,
        buildings,
        quality_details,
        sunlight_map,
        obstacles,
        scene_mask,
        save_path,
        title,
        show,
        site_width,
        site_height,
    ) -> None:
        del (
            buildings,
            quality_details,
            sunlight_map,
            obstacles,
            scene_mask,
            title,
            show,
            site_width,
            site_height,
        )
        Path(save_path).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(
        sb3_contrib.MaskablePPO,
        "load",
        staticmethod(lambda model_path, device="cpu": FakeModel()),
    )
    monkeypatch.setattr(sb3_wrappers, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(building_layout_module, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr(
        "utils.visualize.visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )
    monkeypatch.setattr(
        "utils.visualize.annotate_result_validations",
        lambda **kwargs: (list(kwargs["results"]), [], list(kwargs["results"])),
    )

    summary = generate_final_layouts(
        model_path=str(tmp_path / "multi_input_best_model.zip"),
        output_dir=str(tmp_path),
        n_layouts=1,
        use_mock=True,
        seed=12,
        scene_path=None,
        policy_observation_mode="spatial",
        max_observation_dim=123,
    )

    assert init_kwargs == [
        {
            "policy_observation_mode": "multi-input",
            "max_observation_dim": 200,
        }
    ]
    assert summary["policy_observation_mode"] == "multi-input"
    assert summary["max_observation_dim"] == 200


def test_generate_final_layouts_uses_guarded_action_mask_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Final inference should use get_action_mask() so fallback masks reach predict()."""
    import sb3_contrib
    from gymnasium import spaces
    from sb3_contrib.common import wrappers as sb3_wrappers
    import envs.building_layout_env as building_layout_module
    from utils.visualize import generate_final_layouts

    mask_calls = {"count": 0}

    class FakeEnv:
        def __init__(
            self,
            *,
            use_mock_simulation,
            max_buildings,
            max_observation_dim,
            policy_observation_mode,
            remain_threshold,
            render_mode,
            scene_path,
        ) -> None:
            del (
                use_mock_simulation,
                max_buildings,
                max_observation_dim,
                policy_observation_mode,
                remain_threshold,
                render_mode,
                scene_path,
            )
            self.action_mask_1d = np.zeros(3, dtype=bool)
            self.buildings = []
            self.sunlight_grid = np.zeros((8, 8), dtype=np.float32)
            self.unwrapped = self

        def reset(self, seed=None):
            del seed
            return np.zeros((4, 8, 8), dtype=np.float32), {}

        def get_action_mask(self):
            mask_calls["count"] += 1
            return np.array([False, True, False], dtype=bool)

        def step(self, action):
            assert action == 1
            self.buildings = [(20, 20)]
            return np.zeros((4, 8, 8), dtype=np.float32), 0.0, True, False, {}

        def compute_layout_quality(self):
            return 0.7, {
                "sunlight_score": 0.7,
                "distribution_score": 0.5,
            }

        def close(self) -> None:
            return None

    class FakeModel:
        observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, 8, 8),
            dtype=np.float32,
        )

        def predict(self, obs, deterministic=True, action_masks=None):
            del obs, deterministic
            assert np.array_equal(action_masks, np.array([False, True, False], dtype=bool))
            return 1, None

    def fake_visualize_layout_with_quality(
        *,
        buildings,
        quality_details,
        sunlight_map,
        obstacles,
        scene_mask,
        save_path,
        title,
        show,
        site_width,
        site_height,
    ) -> None:
        del (
            buildings,
            quality_details,
            sunlight_map,
            obstacles,
            scene_mask,
            title,
            show,
            site_width,
            site_height,
        )
        Path(save_path).write_text("rendered", encoding="utf-8")

    monkeypatch.setattr(
        sb3_contrib.MaskablePPO,
        "load",
        staticmethod(lambda model_path, device="cpu": FakeModel()),
    )
    monkeypatch.setattr(sb3_wrappers, "ActionMasker", lambda env, fn: env)
    monkeypatch.setattr(building_layout_module, "BuildingLayoutEnv", FakeEnv)
    monkeypatch.setattr(
        "utils.visualize.visualize_layout_with_quality",
        fake_visualize_layout_with_quality,
    )
    monkeypatch.setattr(
        "utils.visualize.annotate_result_validations",
        lambda **kwargs: (list(kwargs["results"]), [], list(kwargs["results"])),
    )

    summary = generate_final_layouts(
        model_path=str(tmp_path / "legacy_best_model.zip"),
        output_dir=str(tmp_path),
        n_layouts=1,
        use_mock=True,
        seed=13,
        scene_path=None,
        policy_observation_mode="spatial",
        max_observation_dim=8,
    )

    assert mask_calls["count"] >= 1
    assert summary["best_num_buildings"] == 1


def test_attach_final_inference_summary_persists_final_layout_metadata() -> None:
    """Training summary should expose the selected post-training inference result."""
    from rl.train import attach_final_inference_summary

    training_summary = {
        "best_buildings": 13,
        "total_episodes": 2000,
    }
    layout_summary = {
        "best_layout": [(20, 20), (60, 20)],
        "best_quality": 0.88,
        "best_num_buildings": 2,
        "best_layout_episode": 4,
        "final_layout_path": "results/layouts/final_inference_layout.png",
        "summary_path": "results/layouts/layouts_summary.json",
        "policy_observation_mode": "spatial",
        "top_k": 10,
        "ranking_metric": "quality_desc_then_num_buildings_desc",
        "deterministic_policy": False,
    }

    merged = attach_final_inference_summary(
        training_summary,
        requested_episodes=10,
        requested_top_k=10,
        generated=True,
        layout_summary=layout_summary,
        reason="completed",
    )

    assert merged["final_inference_requested_episodes"] == 10
    assert merged["final_inference_requested_top_k"] == 10
    assert merged["final_inference_generated"] is True
    assert merged["final_inference_best_num_buildings"] == 2
    assert merged["final_inference_best_layout_episode"] == 4
    assert merged["final_inference_best_quality"] == 0.88
    assert merged["final_inference_best_layout"] == [(20, 20), (60, 20)]
    assert merged["final_inference_layout_path"] == "results/layouts/final_inference_layout.png"
    assert merged["final_inference_summary_path"] == "results/layouts/layouts_summary.json"
    assert merged["final_inference_policy_observation_mode"] == "spatial"
    assert merged["final_inference_top_k"] == 10
    assert merged["final_inference_ranking_metric"] == "quality_desc_then_num_buildings_desc"
    assert merged["final_inference_deterministic_policy"] is False
    assert merged["final_inference_reason"] == "completed"


def test_maskable_categorical_simplex_patch_clears_stale_probs_cache() -> None:
    """Compatibility patch should clear stale cached probs before reinitialization."""
    import torch
    from sb3_contrib.common.maskable.distributions import MaskableCategorical
    from utils.sb3_compat import (
        ensure_maskable_categorical_simplex_patch,
        is_maskable_categorical_simplex_patch_applied,
    )

    ensure_maskable_categorical_simplex_patch()
    assert is_maskable_categorical_simplex_patch_applied()

    logits = torch.randn(2, 5, dtype=torch.float32)
    masks = torch.tensor(
        [
            [True, False, True, True, False],
            [True, True, False, True, False],
        ],
        dtype=torch.bool,
    )

    dist = MaskableCategorical(logits=logits)
    dist.probs = torch.full((2, 5), 0.5, dtype=torch.float32)
    dist.apply_masking(masks)

    probs = dist.probs
    row_sums = probs.sum(dim=1)
    assert torch.isfinite(probs).all()
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)


def test_batched_vec_env_seed_queues_reset_seeds() -> None:
    """Queued seeds should be consumed on batched resets rather than ignored."""
    from envs.batched_vec_env import BatchedSunlightVecEnv
    from envs.building_layout_env import BuildingLayoutEnv

    env = BuildingLayoutEnv(
        use_mock_simulation=True,
        deferred_simulation=True,
    )
    original_reset = env.reset
    recorded_seeds = []

    def tracking_reset(*, seed=None, options=None):
        recorded_seeds.append(seed)
        return original_reset(seed=seed, options=options)

    env.reset = tracking_reset  # type: ignore[assignment]

    vec_env = BatchedSunlightVecEnv([env], device="cpu")
    try:
        assert vec_env.seed(123) == [123]
        vec_env.reset()
        assert recorded_seeds[-1] == 123

        assert vec_env.seed(321) == [321]
        vec_env._reset_env(0)
        assert recorded_seeds[-1] == 321
    finally:
        vec_env.close()

# Test 1: Import modules
print("\n[Test 1] Importing modules...")
try:
    from envs.building_layout_env import (
        BuildingLayoutEnv,
        BUILDING_WIDTH, BUILDING_DEPTH, BUILDING_HEIGHT,
        DEFAULT_SITE_WIDTH, DEFAULT_SITE_HEIGHT,
        compute_valid_x_min, compute_valid_x_max,
        compute_valid_y_min, compute_valid_y_max,
        compute_action_space_size,
        MIN_SPACING_EW, MIN_SPACING_NS, MIN_SPACING_CORNER,
    )
    from envs.sunlight_wrapper import SunlightSimulator
    from rl.networks import CustomCNN, LightweightCNN, get_feature_extractor
    print("  [PASS] All modules imported successfully")
except Exception as e:
    print(f"  [FAIL] Import error: {e}")
    if "stable_baselines3" in str(e):
        pytest.skip("stable_baselines3 not installed", allow_module_level=True)
    sys.exit(1)

# Test 2: Verify fixed constants
print("\n[Test 2] Verifying fixed physical constants...")
constants_ok = True
if BUILDING_WIDTH != 35:
    print(f"  [FAIL] BUILDING_WIDTH should be 35, got {BUILDING_WIDTH}")
    constants_ok = False
if BUILDING_DEPTH != 16:
    print(f"  [FAIL] BUILDING_DEPTH should be 16, got {BUILDING_DEPTH}")
    constants_ok = False
if BUILDING_HEIGHT != 54:
    print(f"  [FAIL] BUILDING_HEIGHT should be 54, got {BUILDING_HEIGHT}")
    constants_ok = False
if DEFAULT_SITE_WIDTH != 200:
    print(f"  [FAIL] DEFAULT_SITE_WIDTH should be 200, got {DEFAULT_SITE_WIDTH}")
    constants_ok = False
if DEFAULT_SITE_HEIGHT != 200:
    print(f"  [FAIL] DEFAULT_SITE_HEIGHT should be 200, got {DEFAULT_SITE_HEIGHT}")
    constants_ok = False

if constants_ok:
    print("  [PASS] All fixed constants verified")
    print(f"         Building: {BUILDING_WIDTH}m x {BUILDING_DEPTH}m x {BUILDING_HEIGHT}m")
    print(f"         Default Site: {DEFAULT_SITE_WIDTH}m x {DEFAULT_SITE_HEIGHT}m")

# Test 3: Verify action space dimensions (using helper functions)
print("\n[Test 3] Verifying action space dimensions...")
# For default 200x200 site with building 35m x 16m:
# valid_x_min = 35 // 2 = 17
# valid_x_max = 200 - 17 = 183
# valid_y_min = (16 + 1) // 2 = 8
# valid_y_max = 200 - 8 = 192
VALID_X_MIN = compute_valid_x_min()  # 17
VALID_X_MAX = compute_valid_x_max(DEFAULT_SITE_WIDTH)  # 183
VALID_Y_MIN = compute_valid_y_min()  # 8
VALID_Y_MAX = compute_valid_y_max(DEFAULT_SITE_HEIGHT)  # 192
NUM_VALID_X = VALID_X_MAX - VALID_X_MIN + 1  # 167
NUM_VALID_Y = VALID_Y_MAX - VALID_Y_MIN + 1  # 185
TOTAL_ACTIONS = compute_action_space_size(DEFAULT_SITE_WIDTH, DEFAULT_SITE_HEIGHT)

expected_x_range = 167  # [17, 183] inclusive
expected_y_range = 185  # [8, 192] inclusive
expected_actions = expected_x_range * expected_y_range  # 30,895

if NUM_VALID_X == expected_x_range and NUM_VALID_Y == expected_y_range:
    print(f"  [PASS] Valid X range: {NUM_VALID_X} positions [{VALID_X_MIN}, {VALID_X_MAX}]")
    print(f"  [PASS] Valid Y range: {NUM_VALID_Y} positions [{VALID_Y_MIN}, {VALID_Y_MAX}]")
    print(f"  [PASS] Total actions: {TOTAL_ACTIONS}")
else:
    print(f"  [FAIL] Expected {expected_x_range}x{expected_y_range}={expected_actions} actions")
    print(f"         Got {NUM_VALID_X}x{NUM_VALID_Y}={TOTAL_ACTIONS}")

# Also verify for 400x400 site
# valid_x_max = 400 - 17 = 383
# valid_y_max = 400 - 8 = 392
VALID_X_MAX_400 = compute_valid_x_max(400)  # 383
VALID_Y_MAX_400 = compute_valid_y_max(400)  # 392
NUM_VALID_X_400 = VALID_X_MAX_400 - VALID_X_MIN + 1  # 367
NUM_VALID_Y_400 = VALID_Y_MAX_400 - VALID_Y_MIN + 1  # 385
TOTAL_ACTIONS_400 = compute_action_space_size(400, 400)
expected_actions_400 = 367 * 385  # 141,295

if TOTAL_ACTIONS_400 == expected_actions_400:
    print(f"  [PASS] 400x400 site: {TOTAL_ACTIONS_400} actions (expected {expected_actions_400})")
else:
    print(f"  [FAIL] 400x400 site: expected {expected_actions_400}, got {TOTAL_ACTIONS_400}")

# Test 4: Verify spacing constraints
print("\n[Test 4] Verifying spacing constraints...")
# MIN_SPACING_EW = BUILDING_WIDTH = 35m (side-by-side constraint)
# MIN_SPACING_NS = BUILDING_HEIGHT * 1.2 = 54 * 1.2 = 64.8m (stacked constraint)
# MIN_SPACING_CORNER = 13m (diagonal/corner constraint)
if MIN_SPACING_EW == 35:
    print(f"  [PASS] East-West spacing: {MIN_SPACING_EW}m (building width)")
else:
    print(f"  [FAIL] E-W spacing should be 35m (building width), got {MIN_SPACING_EW}m")

if MIN_SPACING_NS == 64.8:
    print(f"  [PASS] North-South spacing: {MIN_SPACING_NS}m (height * 1.2)")
else:
    print(f"  [FAIL] N-S spacing should be 64.8m (height * 1.2), got {MIN_SPACING_NS}m")

if MIN_SPACING_CORNER == 13:
    print(f"  [PASS] Corner spacing: {MIN_SPACING_CORNER}m (diagonal minimum)")
else:
    print(f"  [FAIL] Corner spacing should be 13m, got {MIN_SPACING_CORNER}m")

# Test 5: Initialize environment with mock simulation
print("\n[Test 5] Initializing environment (mock simulation)...")
try:
    env = BuildingLayoutEnv(
        max_buildings=10,
        min_daylight=120.0,
        use_mock_simulation=True,
    )
    print("  [PASS] Environment created")
    print(f"         Observation space: {_spatial_space_shape(env)}")
    print(f"         Action space: Discrete({env.action_space.n})")
except Exception as e:
    print(f"  [FAIL] Environment creation failed: {e}")
    sys.exit(1)

# Test 6: Reset environment
print("\n[Test 6] Testing environment reset...")
try:
    obs, info = env.reset(seed=42)
    print(f"  [PASS] Reset successful")
    print(f"         Observation shape: {_spatial_obs(obs).shape}")
    print(f"         Info: {info}")
    # Observation shape should match environment's site dimensions
    expected_shape = (4, env.site_height, env.site_width)
    assert _spatial_obs(obs).shape == expected_shape, (
        f"Wrong observation shape: {_spatial_obs(obs).shape}, expected {expected_shape}"
    )
except Exception as e:
    print(f"  [FAIL] Reset failed: {e}")

# Test 7: Test action-to-coordinate mapping
print("\n[Test 7] Testing action-to-coordinate mapping...")
# Use environment's total_actions for last action test
# With BUILDING_WIDTH=35: valid_x_min=17, valid_x_max=183, num_valid_x=167
env_total_actions = env.total_actions
default_rotation = env.rotation_default_deg
default_rotation_idx = env.default_rotation_index
base_action = default_rotation_idx * env.num_positions
test_cases = [
    (base_action + 0, (17, 8, default_rotation)),  # First action (default rotation)
    (base_action + (env.num_valid_x - 1), (183, 8, default_rotation)),
    (base_action + env.num_valid_x, (17, 9, default_rotation)),
    (base_action + (env.num_positions - 1), (env.valid_x_max, env.valid_y_max, default_rotation)),
    (env_total_actions - 1, (env.valid_x_max, env.valid_y_max, env.rotation_angles[-1])),
]
mapping_ok = True
for action, expected_coord in test_cases:
    x, y, rotation = env._action_to_coords(action)
    if (x, y, rotation) != expected_coord:
        print(f"  [FAIL] Action {action}: expected {expected_coord}, got ({x}, {y}, {rotation})")
        mapping_ok = False
if mapping_ok:
    print("  [PASS] Action-to-coordinate mapping correct")

# Test 8: Test coordinate-to-action reverse mapping
print("\n[Test 8] Testing coordinate-to-action reverse mapping...")
reverse_ok = True
for original_action, (x, y, rotation) in test_cases:
    recovered_action = env._coords_to_action(x, y, rotation)
    if recovered_action != original_action:
        print(f"  [FAIL] Coord ({x},{y}): expected action {original_action}, got {recovered_action}")
        reverse_ok = False
if reverse_ok:
    print("  [PASS] Coordinate-to-action reverse mapping correct")

# Test 9: Test constraint validation - boundary
print("\n[Test 9] Testing boundary constraint validation...")
# With BUILDING_WIDTH=35, BUILDING_DEPTH=16:
# valid_x_min=17, valid_x_max=183, valid_y_min=8, valid_y_max=192
boundary_tests = [
    ((100, 100), True, "center of site"),
    ((17, 8), True, "min valid corner"),
    ((183, 192), True, "max valid corner"),
    ((16, 100), False, "x too small"),
    ((184, 100), False, "x too large"),
    ((100, 7), False, "y too small"),
    ((100, 193), False, "y too large"),
]
boundary_ok = True
for (x, y), expected_valid, desc in boundary_tests:
    is_valid, reason = env._check_placement_validity(x, y, default_rotation)
    if is_valid != expected_valid:
        print(f"  [FAIL] ({x},{y}) {desc}: expected {expected_valid}, got {is_valid}")
        boundary_ok = False
if boundary_ok:
    print("  [PASS] Boundary constraint validation correct")

# Test 10: Test spacing constraint validation
print("\n[Test 10] Testing spacing constraint validation...")
# First, place a building at (100, 100)
env.reset(seed=42)
env.buildings = [(100, 100, default_rotation)]  # Manually add a building for testing

# Spacing constraints (from building_layout_env.py):
# - E-W: When buildings are side-by-side (N-S projections overlap), 
#   E-W spacing >= MIN_SPACING_EW = 35m (building width)
#   center_distance >= BUILDING_WIDTH + MIN_SPACING_EW = 35 + 35 = 70m
# - N-S: When buildings are stacked (E-W projections overlap),
#   N-S spacing >= MIN_SPACING_NS = 64.8m
#   center_distance >= BUILDING_DEPTH + MIN_SPACING_NS = 16 + 64.8 = 80.8m
# - Corner: When diagonal (no axis overlap),
#   Euclidean distance between nearest corners >= MIN_SPACING_CORNER = 13m
#   corner_distance = sqrt(spacing_ew^2 + spacing_ns^2) >= 13m

spacing_tests = [
    # (new_center, expected_valid, description)
    # E-W tests (same y-level, testing E-W spacing)
    ((100 + 70, 100), True, "exactly E-W min center distance (70m apart)"),
    ((100 + 69, 100), False, "slightly less than E-W min center distance"),
    # N-S tests (same x-level, testing N-S spacing)
    ((100, 100 + 81), True, "N-S center distance 81m (> 80.8m required)"),
    ((100, 100 + 80), False, "N-S center distance 80m (< 80.8m required)"),
    # Diagonal/corner cases (Euclidean distance between corners)
    ((100 + 50, 100 + 50), True, "diagonal - corner dist sqrt(15^2+34^2)=37.2m >= 13m"),
    ((100 + 45, 100 + 26), True, "diagonal - corner dist sqrt(10^2+10^2)=14.1m >= 13m"),
    ((100 + 40, 100 + 20), False, "diagonal - corner dist sqrt(5^2+4^2)=6.4m < 13m"),
    ((100 + 38, 100 + 19), False, "diagonal - corner dist sqrt(3^2+3^2)=4.2m < 13m"),
    # Overlap cases
    ((100 + 10, 100 + 10), False, "overlapping buildings"),
]
spacing_ok = True
for (x, y), expected_valid, desc in spacing_tests:
    # Skip if coordinates are out of valid range
    if not (VALID_X_MIN <= x <= VALID_X_MAX and VALID_Y_MIN <= y <= VALID_Y_MAX):
        print(f"  [SKIP] ({x},{y}) {desc}: out of valid range")
        continue
    is_valid, reason = env._check_placement_validity(int(x), int(y), default_rotation)
    if is_valid != expected_valid:
        print(f"  [FAIL] ({x},{y}) {desc}: expected {expected_valid}, got {is_valid} (reason: {reason})")
        spacing_ok = False
if spacing_ok:
    print("  [PASS] Spacing constraint validation correct")

# Test 11: Test environment step
print("\n[Test 11] Testing environment step...")
env.reset(seed=42)
try:
    # Take a valid action (center of site)
    action = env._coords_to_action(100, 100, default_rotation)
    obs, reward, terminated, truncated, info = env.step(action)
    
    print(f"  Action: place building at (100, 100)")
    print(f"  Reward: {reward}")
    print(f"  Placement valid: {info.get('placement_valid')}")
    print(f"  Num buildings: {info.get('num_buildings')}")
    print(f"  Terminated: {terminated}")
    
    if info.get('placement_valid') and reward > 0:
        print("  [PASS] Valid placement received positive reward")
    else:
        print("  [WARN] Placement might have failed (check simulation)")
except Exception as e:
    print(f"  [FAIL] Step failed: {e}")

# Test 12: Test multiple placements respecting constraints
print("\n[Test 12] Testing multiple valid placements...")
env.reset(seed=42)
valid_placements = 0
invalid_placements = 0

# Try to place buildings that should satisfy spacing constraints
# E-W spacing: When side-by-side (N-S overlap), center distance >= 60m
# N-S spacing: When stacked (E-W overlap), center distance >= 80m (79.8 rounded up)
test_positions = [
    (50, 50),    # First building
    (150, 50),   # 100m east (satisfies 60m E-W spacing)
    (50, 130),   # 80m north (satisfies 79.8m N-S spacing)
    (150, 130),  # Should work - diagonal to first two
]

for x, y in test_positions:
    action = env._coords_to_action(x, y, default_rotation)
    obs, reward, terminated, truncated, info = env.step(action)
    if info.get('placement_valid'):
        valid_placements += 1
    else:
        invalid_placements += 1
        print(f"  Placement at ({x},{y}) failed: {info.get('failure_reason')}")

print(f"  Valid placements: {valid_placements}/{len(test_positions)}")
print(f"  Final building count: {len(env.buildings)}")
print(f"  Building positions: {env.buildings}")

if valid_placements >= 3:
    print("  [PASS] Multiple placements work correctly")
else:
    print("  [WARN] Some placements failed - check constraint logic")

# Test 13: Test CNN feature extractor
print("\n[Test 13] Testing CNN feature extractor...")
try:
    import torch
    
    # Create a dummy observation matching the environment's observation space
    dummy_obs = {
        "spatial": torch.zeros(1, *_spatial_space_shape(env)),
        "scalars": torch.zeros(1, env.observation_space.spaces["scalars"].shape[0]),
    }
    
    # Test CustomCNN
    cnn = CustomCNN(env.observation_space, features_dim=256)
    output = cnn(dummy_obs)
    print(f"  CustomCNN output shape: {output.shape}")
    assert output.shape == (1, 256), f"Wrong output shape: {output.shape}"
    
    # Test LightweightCNN
    light_cnn = LightweightCNN(env.observation_space, features_dim=128)
    output = light_cnn(dummy_obs)
    print(f"  LightweightCNN output shape: {output.shape}")
    assert output.shape == (1, 128), f"Wrong output shape: {output.shape}"
    
    print("  [PASS] CNN feature extractors work correctly")
except Exception as e:
    print(f"  [FAIL] CNN test failed: {e}")

# Test 14: Test action mask generation
print("\n[Test 14] Testing action mask generation...")
env.reset(seed=42)
try:
    # Initial state - all valid positions should be available
    mask = env.get_action_mask()
    initial_valid = np.sum(mask)
    print(f"  Initial valid actions: {initial_valid}")
    
    # Place a building and check mask updates
    action = env._coords_to_action(100, 100, default_rotation)
    env.step(action)
    mask_after = env.get_action_mask()
    valid_after = np.sum(mask_after)
    print(f"  Valid actions after 1 building: {valid_after}")
    
    if valid_after < initial_valid:
        print("  [PASS] Action mask updates after placement")
    else:
        print("  [WARN] Action mask may not be updating correctly")
except Exception as e:
    print(f"  [FAIL] Action mask test failed: {e}")

# Test 15: Test periodic evaluation visualization
print("\n[Test 15] Testing periodic evaluation visualization (5 episodes)...")
print("  NOTE: Using MOCK simulation. For real sunlight data, run with Grasshopper.")
try:
    from utils.visualize import visualize_placement_with_sunlight
    import os
    
    # Create output directory for test renders
    test_render_dir = "test_eval_renders/"
    os.makedirs(test_render_dir, exist_ok=True)
    
    # Run 5 episodes and visualize after each
    for episode in range(1, 6):
        print(f"\n  --- Episode {episode}/5 ---")
        env.reset(seed=42 + episode)
        
        episode_reward = 0.0
        steps = 0
        done = False
        
        # Run episode with random valid actions
        while not done and steps < 20:  # Limit steps for testing
            # Get valid action mask
            mask = env.get_action_mask()
            valid_actions = np.where(mask)[0]
            
            if len(valid_actions) == 0:
                print(f"    No valid actions remaining at step {steps}")
                break
            
            # Select random valid action
            action = np.random.choice(valid_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
        
        # Get final state
        buildings = list(env.buildings)
        num_buildings = len(buildings)
        
        # Get raw sunlight values (0-480 minutes) for visualization
        # In mock mode, create synthetic pattern; in real mode, get from simulator
        if env.use_mock_simulation:
            # Mock: create synthetic sunlight grid showing full sunlight (480 min)
            # with simple shadow approximation north of buildings
            sunlight_grid = np.full((200, 200), 480.0, dtype=np.float32)
            # Add simple shadow effect north of each building (for visual testing)
            for (bx, by, _rotation) in buildings:
                # Shadow extends north from building
                shadow_length = 54 * 1.2  # ~65m shadow based on building height
                x_start = max(0, int(bx - 15))
                x_end = min(200, int(bx + 15))
                y_start = int(by + 7.5)  # North edge of building
                y_end = min(200, int(by + 7.5 + shadow_length))
                # Gradient shadow: stronger near building, weaker far away
                for y in range(y_start, y_end):
                    shadow_factor = 1.0 - (y - y_start) / max(shadow_length, 1)
                    reduction = shadow_factor * 360  # Max reduction of 360 minutes
                    sunlight_grid[y, x_start:x_end] = np.minimum(
                        sunlight_grid[y, x_start:x_end],
                        480 - reduction
                    )
        else:
            # Real simulation: get raw matrix from simulator
            sunlight_grid = env.simulator.get_sunlight_matrix(buildings)
        
        # Print episode summary
        print(f"    Total Reward: {episode_reward:.2f}")
        print(f"    Steps: {steps}")
        print(f"    Buildings Placed: {num_buildings}")
        if buildings:
            print(f"    Building Centers: {buildings}")
        
        # Visualize and save
        save_path = os.path.join(test_render_dir, f"test_episode_{episode:02d}.png")
        visualize_placement_with_sunlight(
            buildings=buildings,
            sunlight_grid=sunlight_grid,
            episode_num=episode,
            save_path=save_path,
            show=False,
        )
        print(f"    Visualization saved: {save_path}")
    
    print("\n  [PASS] Periodic evaluation visualization test completed")
    print(f"  Images saved to: {test_render_dir}")
    
except Exception as e:
    print(f"  [FAIL] Periodic evaluation test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 16: Test environment with 400x400 scene (per-scene configurable map size)
print("\n[Test 16] Testing 400x400 scene (per-scene configurable map size)...")
try:
    from pathlib import Path
    
    # Find the scene file
    scene_path = Path("scenes/scene1_large/scene.yaml")
    if not scene_path.exists():
        # Try relative to project root
        scene_path = Path(__file__).parent.parent / "scenes/scene1_large/scene.yaml"
    
    if scene_path.exists():
        env_400 = BuildingLayoutEnv(
            max_buildings=20,
            min_daylight=120.0,
            use_mock_simulation=True,
            scene_path=str(scene_path),
        )
        
        obs_400, info_400 = env_400.reset(seed=42)
        
        # Verify dimensions
        assert env_400.site_width == 400, f"Expected site_width=400, got {env_400.site_width}"
        assert env_400.site_height == 400, f"Expected site_height=400, got {env_400.site_height}"
        assert _spatial_obs(obs_400).shape == env_400.observation_space.spaces["spatial"].shape, (
            f"Expected obs shape {env_400.observation_space.spaces['spatial'].shape}, "
            f"got {_spatial_obs(obs_400).shape}"
        )
        
        # Verify action space
        # With BUILDING_WIDTH=35: valid_x_max=383, num_valid_x=367
        expected_actions_400 = 367 * 385  # 141,295
        assert env_400.total_actions == expected_actions_400, \
            f"Expected {expected_actions_400} actions, got {env_400.total_actions}"
        assert env_400.action_space.n == expected_actions_400, \
            f"Action space mismatch: {env_400.action_space.n}"
        
        # Test that CNN works with the capped large-scene policy observation size.
        import torch
        dummy_obs_400 = {
            "spatial": torch.zeros((1, *env_400.observation_space.spaces["spatial"].shape)),
            "scalars": torch.zeros(1, env_400.observation_space.spaces["scalars"].shape[0]),
        }
        cnn_400 = CustomCNN(env_400.observation_space, features_dim=256)
        output_400 = cnn_400(dummy_obs_400)
        assert output_400.shape == (1, 256), f"CNN output wrong shape: {output_400.shape}"
        
        print(f"  [PASS] 400x400 environment created successfully")
        print(f"         Site dimensions: {env_400.site_width}m x {env_400.site_height}m")
        print(f"         Observation shape: {_spatial_obs(obs_400).shape}")
        print(f"         Action space: {env_400.action_space.n} actions")
        print(f"         CNN output shape: {output_400.shape}")
        
        env_400.close()
    else:
        print(f"  [SKIP] Scene file not found: {scene_path}")
except Exception as e:
    print(f"  [FAIL] 400x400 scene test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 17: Test visualization with REAL Grasshopper simulation (if available)
print("\n[Test 17] Testing real simulation visualization...")
print("  This test requires Grasshopper to be running with simulate.gh")
print("  Skipping by default. To run manually:")
print("    1. Start Grasshopper with simulate.gh")
print("    2. Run: python -c \"from test_rl_system import test_real_simulation; test_real_simulation()\"")

def test_real_simulation():
    """Test visualization with real Grasshopper simulation."""
    from envs.building_layout_env import BuildingLayoutEnv
    from utils.visualize import visualize_placement_with_sunlight
    import os
    
    print("Creating environment with REAL simulation...")
    env = BuildingLayoutEnv(
        max_buildings=10,
        min_daylight=120.0,
        use_mock_simulation=False,  # Use real Grasshopper simulation
    )
    
    test_render_dir = "test_eval_renders_real/"
    os.makedirs(test_render_dir, exist_ok=True)
    
    # Test with a specific building configuration
    env.reset(seed=42)
    
    # Place buildings in a pattern similar to reference image
    test_buildings = [
        (30, 180), (80, 180), (130, 180), (180, 180),  # Top row
        (30, 20), (80, 20), (130, 20), (180, 20),      # Bottom row
    ]
    
    for i, (x, y) in enumerate(test_buildings):
        action = env._coords_to_action(x, y, default_rotation)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  Placed building {i+1} at ({x}, {y}): valid={info.get('placement_valid')}")
        if terminated:
            break
    
    # Get real sunlight data
    buildings = list(env.buildings)
    sunlight_grid = env.simulator.get_sunlight_matrix(buildings)
    
    print(f"\n  Sunlight grid shape: {sunlight_grid.shape}")
    print(f"  Sunlight range: {sunlight_grid.min():.1f} - {sunlight_grid.max():.1f} minutes")
    
    # Save visualization
    save_path = os.path.join(test_render_dir, "real_simulation_test.png")
    visualize_placement_with_sunlight(
        buildings=buildings,
        sunlight_grid=sunlight_grid,
        episode_num=0,
        save_path=save_path,
        show=True,
    )
    print(f"  Visualization saved: {save_path}")
    
    env.close()


def run_real_training_5_episodes():
    """Run 5 episodes with REAL Grasshopper simulation and visualize each."""
    from envs.building_layout_env import BuildingLayoutEnv
    from utils.visualize import visualize_placement_with_sunlight
    import os
    import numpy as np
    
    print("=" * 70)
    print("REAL SIMULATION TEST - 5 Episodes")
    print("Coordinate system: (0,0) = Southwest corner")
    print("=" * 70)
    
    test_render_dir = "test_eval_renders_real/"
    os.makedirs(test_render_dir, exist_ok=True)
    
    for episode in range(1, 6):
        print(f"\n{'='*70}")
        print(f"EPISODE {episode}/5")
        print(f"{'='*70}")
        
        # Create fresh environment with REAL simulation
        env = BuildingLayoutEnv(
            max_buildings=10,
            min_daylight=120.0,
            use_mock_simulation=False,  # REAL Grasshopper simulation
        )
        
        env.reset(seed=42 + episode)
        
        episode_reward = 0.0
        steps = 0
        done = False
        
        # Run episode with random valid actions
        while not done and steps < 15:
            # Get valid action mask
            mask = env.get_action_mask()
            valid_actions = np.where(mask)[0]
            
            if len(valid_actions) == 0:
                print(f"  No valid actions remaining at step {steps}")
                break
            
            # Select random valid action
            action = np.random.choice(valid_actions)
            x, y, _rotation = env._action_to_coords(action)
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
            
            valid_str = "VALID" if info.get('placement_valid') else f"INVALID ({info.get('failure_reason')})"
            print(f"  Step {steps}: Building at ({x}, {y}) - {valid_str}, Reward: {reward:.2f}")
        
        # Get final state
        buildings = list(env.buildings)
        num_buildings = len(buildings)
        
        # Get real sunlight data from Grasshopper
        print(f"\n  Getting sunlight data from Grasshopper...")
        sunlight_grid = env.simulator.get_sunlight_matrix(buildings)
        
        # Print summary
        print(f"\n  --- Episode {episode} Summary ---")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Total Steps: {steps}")
        print(f"  Buildings Placed: {num_buildings}")
        print(f"  Sunlight Grid Shape: {sunlight_grid.shape}")
        print(f"  Sunlight Range: {sunlight_grid.min():.1f} - {sunlight_grid.max():.1f} minutes")
        
        if buildings:
            print(f"  Building Centers:")
            for i, (bx, by, _rotation) in enumerate(buildings):
                print(f"    B{i+1}: ({bx}, {by})")
        
        # Visualize and save
        save_path = os.path.join(test_render_dir, f"real_episode_{episode:02d}.png")
        visualize_placement_with_sunlight(
            buildings=buildings,
            sunlight_grid=sunlight_grid,
            episode_num=episode,
            save_path=save_path,
            show=False,
        )
        print(f"  Visualization saved: {save_path}")
        
        env.close()
    
    print(f"\n{'='*70}")
    print("REAL SIMULATION TEST COMPLETED")
    print(f"Images saved to: {test_render_dir}")
    print(f"{'='*70}")


# Run real training if this script is executed directly with --real flag
if __name__ == "__main__":
    import sys
    if "--real" in sys.argv:
        run_real_training_5_episodes()

# Summary
print("\n" + "=" * 60)
print("Test Summary")
print("=" * 60)
print("All core functionality tests completed.")
print("\nTo run training with mock simulation:")
print("  python scripts/train_ppo.py --mock --timesteps 10000")
print("\nTo run with real Grasshopper simulation:")
print("  1. Start Grasshopper with simulate.gh")
print("  2. python scripts/train_ppo.py --timesteps 100000")
print("=" * 60)

env.close()
