#!/usr/bin/env python3
"""Run simple rule-based baselines for building-layout comparison."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.batched_vec_env import BatchedSunlightVecEnv
from envs.building_layout_env import BuildingLayoutEnv, clear_static_scene_geometry_cache
from utils.scene_loader import Scene, load_scene
from utils.visualize import visualize_layout_with_quality


SUPPORTED_ALGORITHMS = (
    "random_valid",
    "row_sweep",
    "maxmin_distance",
    "daylight_greedy",
)
ROW_SWEEP_DIRECTIONS = (
    "y_asc_x_asc",
    "y_asc_x_desc",
    "y_desc_x_asc",
    "y_desc_x_desc",
    "x_asc_y_asc",
    "x_desc_y_asc",
    "x_asc_y_desc",
    "x_desc_y_desc",
)
DEFAULT_ATTEMPT_COUNT = 100
DEFAULT_TOP_K = 3
DEFAULT_SEED = 42
DEFAULT_MAX_STEPS = 512
DEFAULT_POLICY_OBSERVATION_MODE = "spatial"
DEFAULT_MAX_OBSERVATION_DIM = 200
DEFAULT_CANDIDATE_SAMPLE_SIZE = 4096
DEFAULT_BATCH_SIZE = 20
DEFAULT_DEVICE = "auto"


@dataclass(frozen=True)
class RuleBaselineRequest:
    """Resolved runtime configuration for rule baseline evaluation."""

    scene_paths: List[Path]
    output_dir: Path
    algorithms: List[str]
    attempt_count: int = DEFAULT_ATTEMPT_COUNT
    top_k: int = DEFAULT_TOP_K
    seed: int = DEFAULT_SEED
    use_mock_simulation: bool = False
    max_steps: int = DEFAULT_MAX_STEPS
    policy_observation_mode: str = DEFAULT_POLICY_OBSERVATION_MODE
    max_observation_dim: Optional[int] = DEFAULT_MAX_OBSERVATION_DIM
    candidate_sample_size: int = DEFAULT_CANDIDATE_SAMPLE_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = DEFAULT_DEVICE
    use_shadow_projection: bool = True


class RuleBaselineCaptureVecEnv(BatchedSunlightVecEnv):
    """Batched env that captures terminal rule-baseline layouts before reset."""

    def __init__(
        self,
        envs: List[BuildingLayoutEnv],
        *,
        candidate_metadata: List[Dict[str, Any]],
        run_started_at: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(envs, **kwargs)
        self.candidate_metadata = candidate_metadata
        self.completed_results: Dict[int, Dict[str, Any]] = {}
        self._capture_terminal_results = False
        self._run_started_at = run_started_at

    def reset(self) -> Any:
        self.completed_results = {}
        self._capture_terminal_results = False
        obs = super().reset()
        self._capture_terminal_results = True
        return obs

    def capture_env_result(
        self,
        env_idx: int,
        *,
        termination_reason: str,
    ) -> Dict[str, Any]:
        """Capture the current layout from one vectorized environment."""
        env = self.envs[env_idx]
        metadata = self.candidate_metadata[env_idx]
        quality, details = env.compute_layout_quality()
        result = {
            "attempt": int(metadata["attempt"]),
            "algorithm": str(metadata["algorithm"]),
            "seed": int(metadata["seed"]),
            "num_buildings": len(env.buildings),
            "quality": float(quality),
            "details": convert_to_native(details),
            "buildings": list(env.buildings),
            "sunlight_grid": (
                env.sunlight_grid.copy()
                if getattr(env, "sunlight_grid", None) is not None
                else None
            ),
            "steps": int(env.step_count),
            "elapsed_seconds": float(time.time() - self._run_started_at),
            "termination_reason": termination_reason,
        }
        self.completed_results[env_idx] = result
        return result

    def _reset_env(self, env_idx: int) -> Tuple[Any, Dict[str, Any]]:
        env = self.envs[env_idx]
        if (
            self._capture_terminal_results
            and env_idx not in self.completed_results
            and env.step_count > 0
        ):
            self.capture_env_result(env_idx, termination_reason="terminated")
        return super()._reset_env(env_idx)


def resolve_project_path(path_str: str) -> Path:
    """Resolve a path relative to the repository root."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def convert_to_native(obj: Any) -> Any:
    """Recursively convert numpy values into JSON-safe Python values."""
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {key: convert_to_native(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [convert_to_native(value) for value in obj]
    if isinstance(obj, tuple):
        return [convert_to_native(value) for value in obj]
    return obj


def create_baseline_env(
    *,
    scene_path: Path,
    use_mock_simulation: bool,
    policy_observation_mode: str,
    max_observation_dim: Optional[int],
) -> BuildingLayoutEnv:
    """Create the environment used by rule baselines."""
    return BuildingLayoutEnv(
        use_mock_simulation=use_mock_simulation,
        max_buildings=None,
        max_observation_dim=max_observation_dim,
        policy_observation_mode=policy_observation_mode,
        remain_threshold=0.001,
        render_mode="rgb_array",
        scene_path=str(scene_path),
        deferred_simulation=False,
        force_cpu=use_mock_simulation,
    )


def action_coords_array(env: BuildingLayoutEnv, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized conversion from action ids to x/y center coordinates."""
    position_idx = actions % env.num_positions
    xs = (position_idx % env.num_valid_x) + env.valid_x_min
    ys = (position_idx // env.num_valid_x) + env.valid_y_min
    return xs.astype(np.float32), ys.astype(np.float32)


def real_valid_actions(env: BuildingLayoutEnv) -> np.ndarray:
    """Return currently valid actions while still invoking the env mask API."""
    mask = env.get_action_mask()
    if getattr(env, "_no_valid_actions_state", False):
        return np.array([], dtype=np.int64)
    if env.action_mask_1d is not None and not np.any(env.action_mask_1d):
        return np.array([], dtype=np.int64)
    return np.flatnonzero(mask).astype(np.int64)


def ordered_valid_actions(
    env: BuildingLayoutEnv,
    mask: np.ndarray,
    *,
    direction: str,
    offset: int,
) -> np.ndarray:
    """Return valid actions sorted by a deterministic row/column sweep direction."""
    if direction not in ROW_SWEEP_DIRECTIONS:
        raise ValueError(f"Unsupported row-sweep direction: {direction}")

    actions = np.flatnonzero(mask).astype(np.int64)
    if len(actions) == 0:
        return actions

    xs, ys = action_coords_array(env, actions)
    key_parts: List[np.ndarray] = []
    for token in direction.split("_"):
        if token in {"x", "y"}:
            axis = xs if token == "x" else ys
            key_parts.append(axis)
        elif token == "asc":
            continue
        elif token == "desc":
            key_parts[-1] = -key_parts[-1]

    if not key_parts:
        return actions
    order = np.lexsort(tuple(reversed(key_parts)))
    ordered = actions[order]
    if len(ordered) > 0:
        shift = int(offset) % len(ordered)
        if shift:
            ordered = np.concatenate([ordered[shift:], ordered[:shift]])
    return ordered


def sample_candidate_actions(
    valid_actions: np.ndarray,
    *,
    rng: np.random.Generator,
    candidate_sample_size: int,
) -> np.ndarray:
    """Bound expensive heuristic scoring on large scenes."""
    if candidate_sample_size <= 0 or len(valid_actions) <= candidate_sample_size:
        return valid_actions
    sample_indices = rng.choice(len(valid_actions), size=candidate_sample_size, replace=False)
    return valid_actions[np.sort(sample_indices)]


def choose_random_valid_action(
    valid_actions: np.ndarray,
    *,
    rng: np.random.Generator,
    **_: Any,
) -> int:
    """Uniform random valid-action baseline."""
    return int(rng.choice(valid_actions))


def choose_row_sweep_action(
    env: BuildingLayoutEnv,
    valid_actions: np.ndarray,
    *,
    attempt_index: int,
    **_: Any,
) -> int:
    """Construction-style row/column sweep baseline."""
    direction = ROW_SWEEP_DIRECTIONS[attempt_index % len(ROW_SWEEP_DIRECTIONS)]
    offset = (attempt_index // len(ROW_SWEEP_DIRECTIONS)) * max(1, len(valid_actions) // 31)
    mask = np.zeros(env.total_actions, dtype=bool)
    mask[valid_actions] = True
    ordered = ordered_valid_actions(env, mask, direction=direction, offset=offset)
    return int(ordered[0])


def choose_maxmin_distance_action(
    env: BuildingLayoutEnv,
    valid_actions: np.ndarray,
    *,
    rng: np.random.Generator,
    attempt_index: int,
    candidate_sample_size: int,
    **_: Any,
) -> int:
    """Pick the valid action with maximum distance to existing buildings."""
    candidates = sample_candidate_actions(
        valid_actions,
        rng=rng,
        candidate_sample_size=candidate_sample_size,
    )
    xs, ys = action_coords_array(env, candidates)

    if not env.buildings:
        anchors = (
            (env.site_width * 0.5, env.site_height * 0.5),
            (env.valid_x_min, env.valid_y_min),
            (env.valid_x_max, env.valid_y_min),
            (env.valid_x_min, env.valid_y_max),
            (env.valid_x_max, env.valid_y_max),
            (env.site_width * 0.25, env.site_height * 0.25),
            (env.site_width * 0.75, env.site_height * 0.25),
            (env.site_width * 0.25, env.site_height * 0.75),
            (env.site_width * 0.75, env.site_height * 0.75),
        )
        anchor_x, anchor_y = anchors[attempt_index % len(anchors)]
        distances = (xs - anchor_x) ** 2 + (ys - anchor_y) ** 2
        return int(candidates[int(np.argmin(distances))])

    existing = np.asarray([(x, y) for x, y, _rot in env.buildings], dtype=np.float32)
    dx = xs[:, None] - existing[None, :, 0]
    dy = ys[:, None] - existing[None, :, 1]
    min_dist_sq = np.min(dx * dx + dy * dy, axis=1)
    south_bias = 1.0 - (ys - env.valid_y_min) / max(env.valid_y_max - env.valid_y_min, 1)
    scores = min_dist_sq + south_bias * 1e-3
    return int(candidates[int(np.argmax(scores))])


def choose_daylight_greedy_action(
    env: BuildingLayoutEnv,
    valid_actions: np.ndarray,
    *,
    rng: np.random.Generator,
    candidate_sample_size: int,
    **_: Any,
) -> int:
    """Greedy heuristic that favors south-to-north packing and spacing reserve."""
    candidates = sample_candidate_actions(
        valid_actions,
        rng=rng,
        candidate_sample_size=candidate_sample_size,
    )
    xs, ys = action_coords_array(env, candidates)
    south_priority = 1.0 - (ys - env.valid_y_min) / max(env.valid_y_max - env.valid_y_min, 1)
    x_balance = 1.0 - np.abs(xs - env.site_width / 2.0) / max(env.site_width / 2.0, 1.0)

    if env.buildings:
        existing = np.asarray([(x, y) for x, y, _rot in env.buildings], dtype=np.float32)
        dx = xs[:, None] - existing[None, :, 0]
        dy = ys[:, None] - existing[None, :, 1]
        spread = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
        spread = spread / max(float(np.max(spread)), 1.0)
    else:
        spread = np.ones_like(south_priority)

    scores = 0.50 * south_priority + 0.35 * spread + 0.15 * x_balance
    return int(candidates[int(np.argmax(scores))])


def choose_rule_action(
    algorithm: str,
    env: BuildingLayoutEnv,
    valid_actions: np.ndarray,
    *,
    rng: np.random.Generator,
    attempt_index: int,
    candidate_sample_size: int,
) -> int:
    """Dispatch one rule policy step."""
    if algorithm == "random_valid":
        return choose_random_valid_action(valid_actions, rng=rng)
    if algorithm == "row_sweep":
        return choose_row_sweep_action(
            env,
            valid_actions,
            attempt_index=attempt_index,
        )
    if algorithm == "maxmin_distance":
        return choose_maxmin_distance_action(
            env,
            valid_actions,
            rng=rng,
            attempt_index=attempt_index,
            candidate_sample_size=candidate_sample_size,
        )
    if algorithm == "daylight_greedy":
        return choose_daylight_greedy_action(
            env,
            valid_actions,
            rng=rng,
            candidate_sample_size=candidate_sample_size,
        )
    raise ValueError(f"Unsupported baseline algorithm: {algorithm}")


def serialize_buildings(buildings: Sequence[Sequence[float]]) -> List[Dict[str, float]]:
    """Serialize building tuples into stable coordinate dictionaries."""
    serialized = []
    for building in buildings:
        rotation_deg = float(building[2]) if len(building) >= 3 else 0.0
        serialized.append(
            {
                "x": int(building[0]),
                "y": int(building[1]),
                "rotation_deg": float(round(rotation_deg, 6)),
            }
        )
    return serialized


def validate_layout_geometry(
    *,
    scene_path: Path,
    buildings: Sequence[Sequence[float]],
    policy_observation_mode: str,
    max_observation_dim: Optional[int],
) -> Tuple[bool, Optional[str]]:
    """Replay a layout through environment geometry checks."""
    env = create_baseline_env(
        scene_path=scene_path,
        use_mock_simulation=True,
        policy_observation_mode=policy_observation_mode,
        max_observation_dim=max_observation_dim,
    )
    try:
        env.reset(seed=0)
        for building in buildings:
            rotation_deg = float(building[2]) if len(building) >= 3 else 0.0
            is_valid, reason = env._check_placement_validity(
                int(building[0]),
                int(building[1]),
                rotation_deg,
            )
            if not is_valid:
                return False, reason
            env.buildings.append((int(building[0]), int(building[1]), rotation_deg))
        return True, None
    finally:
        env.close()


def run_single_attempt(
    *,
    algorithm: str,
    scene_path: Path,
    attempt_index: int,
    seed: int,
    use_mock_simulation: bool,
    max_steps: int,
    policy_observation_mode: str,
    max_observation_dim: Optional[int],
    candidate_sample_size: int,
) -> Dict[str, Any]:
    """Run one rule-policy rollout and return an in-memory result."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    env = create_baseline_env(
        scene_path=scene_path,
        use_mock_simulation=use_mock_simulation,
        policy_observation_mode=policy_observation_mode,
        max_observation_dim=max_observation_dim,
    )
    started_at = time.time()
    termination_reason = "max_steps"
    try:
        env.reset(seed=seed)
        for _step_idx in range(max_steps):
            valid_actions = real_valid_actions(env)
            if len(valid_actions) == 0:
                termination_reason = "no_valid_actions"
                break
            action = choose_rule_action(
                algorithm,
                env,
                valid_actions,
                rng=rng,
                attempt_index=attempt_index,
                candidate_sample_size=candidate_sample_size,
            )
            _obs, _reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                termination_reason = str(info.get("termination_reason", "terminated"))
                break

        quality, details = env.compute_layout_quality()
        geometry_valid, geometry_reason = validate_layout_geometry(
            scene_path=scene_path,
            buildings=env.buildings,
            policy_observation_mode=policy_observation_mode,
            max_observation_dim=max_observation_dim,
        )
        return {
            "attempt": attempt_index + 1,
            "algorithm": algorithm,
            "seed": seed,
            "num_buildings": len(env.buildings),
            "quality": float(quality),
            "details": convert_to_native(details),
            "buildings": list(env.buildings),
            "sunlight_grid": (
                env.sunlight_grid.copy()
                if getattr(env, "sunlight_grid", None) is not None
                else None
            ),
            "steps": int(env.step_count),
            "elapsed_seconds": float(time.time() - started_at),
            "termination_reason": termination_reason,
            "geometry_valid": bool(geometry_valid),
            "geometry_validation_reason": geometry_reason,
        }
    finally:
        env.close()
        clear_static_scene_geometry_cache()


def resolve_device(device_arg: str) -> str:
    """Resolve runtime device for batched real-simulation baselines."""
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device_arg


def create_batched_baseline_envs(
    *,
    scene_path: Path,
    env_count: int,
    policy_observation_mode: str,
    max_observation_dim: Optional[int],
) -> List[BuildingLayoutEnv]:
    """Create deferred envs for batched real-simulation baseline attempts."""
    return [
        BuildingLayoutEnv(
            use_mock_simulation=False,
            max_buildings=None,
            max_observation_dim=max_observation_dim,
            policy_observation_mode=policy_observation_mode,
            remain_threshold=0.001,
            render_mode="rgb_array",
            scene_path=str(scene_path),
            deferred_simulation=True,
        )
        for _ in range(env_count)
    ]


def annotate_geometry_validity(
    *,
    scene_path: Path,
    results: List[Dict[str, Any]],
    policy_observation_mode: str,
    max_observation_dim: Optional[int],
) -> List[Dict[str, Any]]:
    """Add geometry replay validation fields to captured results."""
    annotated = []
    for result in results:
        geometry_valid, geometry_reason = validate_layout_geometry(
            scene_path=scene_path,
            buildings=result["buildings"],
            policy_observation_mode=policy_observation_mode,
            max_observation_dim=max_observation_dim,
        )
        enriched = dict(result)
        enriched["geometry_valid"] = bool(geometry_valid)
        enriched["geometry_validation_reason"] = geometry_reason
        annotated.append(enriched)
    return annotated


def run_attempt_batch(
    *,
    algorithm: str,
    scene_path: Path,
    attempt_indices: Sequence[int],
    seeds: Sequence[int],
    request: RuleBaselineRequest,
    device: str,
    run_started_at: float,
) -> List[Dict[str, Any]]:
    """Run one real-simulation batch through BatchedSunlightVecEnv."""
    env_count = len(attempt_indices)
    envs = create_batched_baseline_envs(
        scene_path=scene_path,
        env_count=env_count,
        policy_observation_mode=request.policy_observation_mode,
        max_observation_dim=request.max_observation_dim,
    )
    metadata = [
        {"attempt": attempt_index + 1, "seed": seed, "algorithm": algorithm}
        for attempt_index, seed in zip(attempt_indices, seeds)
    ]
    rngs = [np.random.default_rng(seed) for seed in seeds]
    vec_env = RuleBaselineCaptureVecEnv(
        envs,
        candidate_metadata=metadata,
        run_started_at=run_started_at,
        device=device,
        use_shadow_projection=request.use_shadow_projection,
    )
    try:
        vec_env.seed(min(seeds) if seeds else request.seed)
        vec_env.reset()
        step_idx = 0
        while len(vec_env.completed_results) < env_count and step_idx < request.max_steps:
            step_idx += 1
            masks = vec_env.get_action_masks()
            actions = np.zeros(env_count, dtype=np.int64)
            for env_idx, env in enumerate(vec_env.envs):
                valid_actions = np.flatnonzero(masks[env_idx]).astype(np.int64)
                if len(valid_actions) == 0:
                    actions[env_idx] = 0
                    continue
                actions[env_idx] = choose_rule_action(
                    algorithm,
                    env,
                    valid_actions,
                    rng=rngs[env_idx],
                    attempt_index=int(attempt_indices[env_idx]),
                    candidate_sample_size=request.candidate_sample_size,
                )
            vec_env.step(actions)

        for env_idx in range(env_count):
            if env_idx not in vec_env.completed_results:
                vec_env.capture_env_result(env_idx, termination_reason="max_steps")

        results = [vec_env.completed_results[idx] for idx in sorted(vec_env.completed_results)]
        return annotate_geometry_validity(
            scene_path=scene_path,
            results=results,
            policy_observation_mode=request.policy_observation_mode,
            max_observation_dim=request.max_observation_dim,
        )
    finally:
        vec_env.close()
        clear_static_scene_geometry_cache()


def run_algorithm_attempts_batched(
    *,
    algorithm: str,
    scene_path: Path,
    request: RuleBaselineRequest,
    algorithm_seed_base: int,
) -> List[Dict[str, Any]]:
    """Run all attempts for one algorithm using batched real simulation."""
    device = resolve_device(request.device)
    batch_size = max(1, min(request.batch_size, request.attempt_count))
    started_at = time.time()
    all_results: List[Dict[str, Any]] = []
    for batch_start in range(0, request.attempt_count, batch_size):
        attempt_indices = list(
            range(batch_start, min(batch_start + batch_size, request.attempt_count))
        )
        seeds = [algorithm_seed_base + attempt_index for attempt_index in attempt_indices]
        print(
            f"  batch {batch_start // batch_size + 1}: "
            f"attempts {attempt_indices[0] + 1}-{attempt_indices[-1] + 1}, "
            f"device={device}, shadow_projection={request.use_shadow_projection}",
            flush=True,
        )
        batch_results = run_attempt_batch(
            algorithm=algorithm,
            scene_path=scene_path,
            attempt_indices=attempt_indices,
            seeds=seeds,
            request=request,
            device=device,
            run_started_at=started_at,
        )
        all_results.extend(batch_results)
        for result in batch_results:
            print(
                f"  attempt {result['attempt']:03d}: "
                f"{result['num_buildings']} buildings, quality={result['quality']:.4f}, "
                f"termination={result['termination_reason']}",
                flush=True,
            )
    return all_results


def run_algorithm_attempts_sequential(
    *,
    algorithm: str,
    scene_path: Path,
    request: RuleBaselineRequest,
    algorithm_seed_base: int,
) -> List[Dict[str, Any]]:
    """Run all attempts for one algorithm through the single-env path."""
    results = []
    for attempt_index in range(request.attempt_count):
        attempt_seed = algorithm_seed_base + attempt_index
        result = run_single_attempt(
            algorithm=algorithm,
            scene_path=scene_path,
            attempt_index=attempt_index,
            seed=attempt_seed,
            use_mock_simulation=request.use_mock_simulation,
            max_steps=request.max_steps,
            policy_observation_mode=request.policy_observation_mode,
            max_observation_dim=request.max_observation_dim,
            candidate_sample_size=request.candidate_sample_size,
        )
        results.append(result)
        print(
            f"  attempt {attempt_index + 1:03d}: "
            f"{result['num_buildings']} buildings, quality={result['quality']:.4f}, "
            f"termination={result['termination_reason']}",
            flush=True,
        )
    return results


def rank_baseline_results(results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank stronger baseline outcomes first."""
    return sorted(
        results,
        key=lambda result: (
            -int(result["num_buildings"]),
            -float(result["quality"]),
            int(result["attempt"]),
        ),
    )


def serialize_result(
    result: Dict[str, Any],
    *,
    include_buildings: bool = False,
    render_path: Optional[Path] = None,
    rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Serialize one attempt result for JSON summaries."""
    payload = {
        "attempt": int(result["attempt"]),
        "algorithm": result["algorithm"],
        "seed": int(result["seed"]),
        "num_buildings": int(result["num_buildings"]),
        "quality": float(result["quality"]),
        "details": convert_to_native(result["details"]),
        "steps": int(result["steps"]),
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "termination_reason": result["termination_reason"],
        "geometry_valid": bool(result["geometry_valid"]),
        "geometry_validation_reason": result["geometry_validation_reason"],
    }
    if rank is not None:
        payload["rank"] = int(rank)
    if render_path is not None:
        payload["render_path"] = str(render_path)
    if include_buildings:
        payload["buildings"] = serialize_buildings(result["buildings"])
    return payload


def build_best_layout_coordinates_payload(
    *,
    scene: Scene,
    scene_path: Path,
    algorithm: str,
    best_result: Dict[str, Any],
    best_layout_path: Path,
) -> Dict[str, Any]:
    """Build a stable coordinate artifact for the best layout."""
    return {
        "algorithm": algorithm,
        "scene_name": scene.name,
        "scene_path": str(scene_path),
        "attempt": int(best_result["attempt"]),
        "seed": int(best_result["seed"]),
        "num_buildings": int(best_result["num_buildings"]),
        "quality": float(best_result["quality"]),
        "details": convert_to_native(best_result["details"]),
        "best_layout_path": str(best_layout_path),
        "buildings": serialize_buildings(best_result["buildings"]),
    }


def save_algorithm_outputs(
    *,
    scene: Scene,
    scene_path: Path,
    algorithm: str,
    results: List[Dict[str, Any]],
    output_dir: Path,
    top_k: int,
    use_mock_simulation: bool,
    elapsed_time_seconds: float,
) -> Dict[str, Any]:
    """Save JSON, Markdown-compatible metadata, and best-layout renders."""
    algorithm_dir = output_dir / scene_path.parent.name / algorithm
    algorithm_dir.mkdir(parents=True, exist_ok=True)

    ranked_results = rank_baseline_results(results)
    valid_results = [result for result in ranked_results if result["geometry_valid"]]
    rejected_results = [result for result in ranked_results if not result["geometry_valid"]]
    top_results = valid_results[:top_k]
    best_result = top_results[0] if top_results else None
    scene_mask = scene.get_buildable_mask() if (scene.has_boundary() or scene.has_cutouts()) else None

    top_results_payload = []
    best_layout_path: Optional[Path] = None
    coordinates_path: Optional[Path] = None
    if best_result is not None:
        for rank, result in enumerate(top_results, start=1):
            render_path = algorithm_dir / ("best_layout.png" if rank == 1 else f"layout_{rank:02d}.png")
            visualize_layout_with_quality(
                buildings=result["buildings"],
                quality_details=result["details"],
                sunlight_map=result["sunlight_grid"],
                obstacles=scene.obstacles,
                scene_mask=scene_mask,
                save_path=str(render_path),
                title=(
                    f"{algorithm} rank {rank}: {result['num_buildings']} buildings, "
                    f"Quality={result['quality']:.4f}"
                ),
                show=False,
                site_width=scene.site_width,
                site_height=scene.site_height,
            )
            if rank == 1:
                best_layout_path = render_path
                coordinates_path = algorithm_dir / "best_layout_coordinates.json"
                coordinates_path.write_text(
                    json.dumps(
                        build_best_layout_coordinates_payload(
                            scene=scene,
                            scene_path=scene_path,
                            algorithm=algorithm,
                            best_result=result,
                            best_layout_path=render_path,
                        ),
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            top_results_payload.append(
                serialize_result(result, rank=rank, render_path=render_path)
            )

    valid_buildings = [int(result["num_buildings"]) for result in valid_results]
    valid_qualities = [float(result["quality"]) for result in valid_results]
    summary_path = algorithm_dir / "rule_baseline_summary.json"
    summary = {
        "algorithm": algorithm,
        "scene_name": scene.name,
        "scene_path": str(scene_path),
        "use_mock_simulation": bool(use_mock_simulation),
        "attempt_count": len(results),
        "valid_attempt_count": len(valid_results),
        "rejected_attempt_count": len(rejected_results),
        "ranking_metric": "num_buildings_desc_then_quality_desc",
        "best_num_buildings": int(best_result["num_buildings"]) if best_result else None,
        "best_quality": float(best_result["quality"]) if best_result else None,
        "best_attempt": int(best_result["attempt"]) if best_result else None,
        "best_layout_path": str(best_layout_path) if best_layout_path is not None else None,
        "best_layout_coordinates_path": (
            str(coordinates_path) if coordinates_path is not None else None
        ),
        "mean_buildings": float(np.mean(valid_buildings)) if valid_buildings else None,
        "mean_quality": float(np.mean(valid_qualities)) if valid_qualities else None,
        "elapsed_time_seconds": float(elapsed_time_seconds),
        "average_time_per_attempt_seconds": float(elapsed_time_seconds / max(len(results), 1)),
        "top_results": top_results_payload,
        "all_results": [serialize_result(result) for result in sorted(results, key=lambda item: int(item["attempt"]))],
        "rejected_results": [serialize_result(result) for result in rejected_results],
    }
    summary["summary_path"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_algorithm_for_scene(
    *,
    request: RuleBaselineRequest,
    scene_path: Path,
    algorithm: str,
) -> Dict[str, Any]:
    """Run all attempts for one algorithm on one scene."""
    scene = load_scene(str(scene_path))
    print(
        f"\n[{scene_path.parent.name}] Running {algorithm}: "
        f"{request.attempt_count} attempts",
        flush=True,
    )
    started_at = time.time()
    algorithm_seed_base = request.seed + sum(ord(ch) for ch in algorithm) * 1000
    if request.use_mock_simulation:
        results = run_algorithm_attempts_sequential(
            algorithm=algorithm,
            scene_path=scene_path,
            request=request,
            algorithm_seed_base=algorithm_seed_base,
        )
    else:
        results = run_algorithm_attempts_batched(
            algorithm=algorithm,
            scene_path=scene_path,
            request=request,
            algorithm_seed_base=algorithm_seed_base,
        )

    return save_algorithm_outputs(
        scene=scene,
        scene_path=scene_path,
        algorithm=algorithm,
        results=results,
        output_dir=request.output_dir,
        top_k=request.top_k,
        use_mock_simulation=request.use_mock_simulation,
        elapsed_time_seconds=time.time() - started_at,
    )


def write_suite_report(summary: Dict[str, Any], output_dir: Path) -> Path:
    """Write a compact Markdown report for human comparison."""
    report_path = output_dir / "rule_baseline_report.md"
    lines = [
        "# 规则 baseline 报告",
        "",
        f"- 生成时间：{summary['generated_at']}",
        f"- 每个算法尝试次数：{summary['attempt_count']}",
        f"- 是否使用 mock simulation：{summary['use_mock_simulation']}",
        "",
        "| 场景 | 算法 | 最好建筑数 | 最好 quality | 合法尝试数 | 平均秒/次 | 渲染图 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for scene_summary in summary["scenes"]:
        for algorithm_summary in scene_summary["algorithms"]:
            lines.append(
                "| {scene} | {algorithm} | {best} | {quality} | {valid} | {time_per_attempt:.3f} | `{render}` |".format(
                    scene=scene_summary["scene_label"],
                    algorithm=algorithm_summary["algorithm"],
                    best=algorithm_summary["best_num_buildings"],
                    quality=(
                        f"{algorithm_summary['best_quality']:.4f}"
                        if algorithm_summary["best_quality"] is not None
                        else "n/a"
                    ),
                    valid=algorithm_summary["valid_attempt_count"],
                    time_per_attempt=algorithm_summary["average_time_per_attempt_seconds"],
                    render=algorithm_summary["best_layout_path"] or "",
                )
            )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_rule_baseline_suite(request: RuleBaselineRequest) -> Dict[str, Any]:
    """Run requested rule baselines across requested scenes."""
    request.output_dir.mkdir(parents=True, exist_ok=True)
    if request.attempt_count <= 0:
        raise ValueError("attempt_count must be >= 1")
    if request.top_k <= 0:
        raise ValueError("top_k must be >= 1")
    unsupported = sorted(set(request.algorithms) - set(SUPPORTED_ALGORITHMS))
    if unsupported:
        raise ValueError(f"Unsupported algorithms: {', '.join(unsupported)}")

    suite_summary: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(request.output_dir),
        "scene_count": len(request.scene_paths),
        "algorithms": list(request.algorithms),
        "attempt_count": request.attempt_count,
        "top_k": request.top_k,
        "seed": request.seed,
        "use_mock_simulation": request.use_mock_simulation,
        "policy_observation_mode": request.policy_observation_mode,
        "max_observation_dim": request.max_observation_dim,
        "candidate_sample_size": request.candidate_sample_size,
        "batch_size": request.batch_size,
        "device": request.device,
        "use_shadow_projection": request.use_shadow_projection,
        "scenes": [],
    }

    for scene_path in request.scene_paths:
        resolved_scene_path = scene_path.resolve()
        scene_summary = {
            "scene_label": resolved_scene_path.parent.name,
            "scene_path": str(resolved_scene_path),
            "algorithms": [],
        }
        for algorithm in request.algorithms:
            scene_summary["algorithms"].append(
                run_algorithm_for_scene(
                    request=request,
                    scene_path=resolved_scene_path,
                    algorithm=algorithm,
                )
            )
        suite_summary["scenes"].append(scene_summary)

    report_path = write_suite_report(suite_summary, request.output_dir)
    suite_summary["report_path"] = str(report_path)
    summary_path = request.output_dir / "rule_baseline_suite_summary.json"
    suite_summary["summary_path"] = str(summary_path)
    summary_path.write_text(json.dumps(suite_summary, indent=2), encoding="utf-8")
    return suite_summary


def parse_algorithm_list(value: str) -> List[str]:
    """Parse comma-separated algorithm names."""
    algorithms = [item.strip() for item in value.split(",") if item.strip()]
    if not algorithms:
        raise ValueError("At least one algorithm is required")
    if algorithms == ["all"]:
        return list(SUPPORTED_ALGORITHMS)
    return algorithms


def discover_scene_paths(
    *,
    scene_values: Optional[List[str]],
    scenes_dir: str,
    scene_glob: str,
    max_scenes: Optional[int],
) -> List[Path]:
    """Resolve explicit scenes or discover scenes by glob."""
    if scene_values:
        return [resolve_project_path(value) for value in scene_values]

    root = resolve_project_path(scenes_dir)
    discovered = []
    for candidate in sorted(root.glob(scene_glob)):
        scene_path = candidate / "scene.yaml" if candidate.is_dir() else candidate
        if scene_path.name == "scene.yaml" and scene_path.exists():
            discovered.append(scene_path)
    if max_scenes is not None:
        discovered = discovered[:max_scenes]
    if not discovered:
        raise FileNotFoundError(f"No scenes found under {root} with glob {scene_glob}")
    return discovered


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run rule-based building-layout baselines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_rule_baselines.py --scene scenes/scene1_large/scene.yaml
  python scripts/run_rule_baselines.py --scene-glob scene_mask_* --attempt-count 100
        """,
    )
    parser.add_argument(
        "--scene",
        action="append",
        default=None,
        help="Scene YAML path. Can be repeated. Defaults to scenes/scene1_large/scene.yaml",
    )
    parser.add_argument("--scenes-dir", default="scenes", help="Directory for scene discovery")
    parser.add_argument(
        "--scene-glob",
        default=None,
        help="Discover scene folders/files by glob, e.g. scene_mask_*",
    )
    parser.add_argument("--max-scenes", type=int, default=None, help="Cap discovered scenes")
    parser.add_argument(
        "--algorithms",
        default=",".join(SUPPORTED_ALGORITHMS),
        help="Comma-separated algorithms or `all`",
    )
    parser.add_argument("--attempt-count", type=int, default=DEFAULT_ATTEMPT_COUNT)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to results/rule_baselines_<timestamp>",
    )
    parser.add_argument("--use-mock-simulation", action="store_true")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument(
        "--policy-observation-mode",
        default=DEFAULT_POLICY_OBSERVATION_MODE,
    )
    parser.add_argument(
        "--max-observation-dim",
        type=int,
        default=DEFAULT_MAX_OBSERVATION_DIM,
    )
    parser.add_argument(
        "--candidate-sample-size",
        type=int,
        default=DEFAULT_CANDIDATE_SAMPLE_SIZE,
        help="Max legal actions scored per heuristic step; <=0 scores all valid actions",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Attempt batch size for real-simulation baselines",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default=DEFAULT_DEVICE,
        help="Batched simulation device for real-simulation baselines",
    )
    parser.add_argument(
        "--no-shadow-projection",
        dest="use_shadow_projection",
        action="store_false",
        help="Disable the fast shadow-projection path for batched real simulation",
    )
    parser.set_defaults(use_shadow_projection=True)
    return parser.parse_args()


def build_request(args: argparse.Namespace) -> RuleBaselineRequest:
    """Resolve CLI arguments into a request."""
    scene_values = args.scene
    scene_glob = args.scene_glob
    if scene_values is None and scene_glob is None:
        scene_values = ["scenes/scene1_large/scene.yaml"]
    scene_paths = discover_scene_paths(
        scene_values=scene_values,
        scenes_dir=args.scenes_dir,
        scene_glob=scene_glob or "scene1_large",
        max_scenes=args.max_scenes,
    )
    output_dir = (
        resolve_project_path(args.output_dir)
        if args.output_dir is not None
        else PROJECT_ROOT / "results" / f"rule_baselines_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    return RuleBaselineRequest(
        scene_paths=scene_paths,
        output_dir=output_dir,
        algorithms=parse_algorithm_list(args.algorithms),
        attempt_count=int(args.attempt_count),
        top_k=int(args.top_k),
        seed=int(args.seed),
        use_mock_simulation=bool(args.use_mock_simulation),
        max_steps=int(args.max_steps),
        policy_observation_mode=str(args.policy_observation_mode),
        max_observation_dim=(
            int(args.max_observation_dim)
            if args.max_observation_dim is not None and int(args.max_observation_dim) > 0
            else None
        ),
        candidate_sample_size=int(args.candidate_sample_size),
        batch_size=int(args.batch_size),
        device=str(args.device),
        use_shadow_projection=bool(args.use_shadow_projection),
    )


def main() -> None:
    """CLI entrypoint."""
    request = build_request(parse_args())
    summary = run_rule_baseline_suite(request)
    print("\nRule baseline suite complete", flush=True)
    print(f"Summary: {summary['summary_path']}", flush=True)
    print(f"Report: {summary['report_path']}", flush=True)


if __name__ == "__main__":
    main()
