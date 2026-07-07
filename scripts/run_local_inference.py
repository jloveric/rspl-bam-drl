#!/usr/bin/env python3
"""
Run local batched inference for a trained building-layout policy.

This script is designed for the current machine workflow:
1. Load a trained MaskablePPO checkpoint.
2. Load a target scene (including masked/cutout scenes).
3. Run stochastic or deterministic inference locally.
4. Save ranked layout renders and a JSON summary.

For large 400x400 scenes, the script uses batched inference in configurable
chunks so it stays within single-GPU memory limits while still evaluating a
larger candidate pool efficiently.
"""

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

from gymnasium import spaces
import numpy as np
from scipy.ndimage import binary_erosion
import torch
from sb3_contrib import MaskablePPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.batched_vec_env import BatchedSunlightVecEnv
from envs.building_layout_env import (
    BUILDING_DEPTH,
    BUILDING_WIDTH,
    BuildingLayoutEnv,
    clear_static_scene_geometry_cache,
)
from utils.sb3_compat import apply_maskable_categorical_simplex_patch
from utils.scene_loader import Scene, load_scene
from utils.visualize import visualize_layout_with_quality


DEFAULT_CANDIDATE_COUNT = 100
DEFAULT_TOP_K = 10
DEFAULT_BATCH_SIZE = 20
DEFAULT_SEED = 42
DEFAULT_MAX_BATCH_STEPS = 512
DEFAULT_REMAIN_THRESHOLD = 0.001
DEFAULT_POLICY_OBSERVATION_MODE = "spatial"
DEFAULT_GREEDY_PROBABILITY = 0.0
BOUNDARY_EPSILON = 0.5


@dataclass(frozen=True)
class InferenceRequest:
    """Resolved runtime configuration for one inference run."""

    model_path: Path
    scene_path: Path
    output_dir: Path
    candidate_count: int
    top_k: int
    batch_size: int
    seed: int
    deterministic: bool
    greedy_probability: float
    device: str
    policy_observation_mode: str
    max_observation_dim: Optional[int]
    use_shadow_projection: bool
    max_batch_steps: int


class TerminalCaptureBatchedVecEnv(BatchedSunlightVecEnv):
    """Capture final per-environment results before VecEnv auto-resets them."""

    def __init__(
        self,
        envs: List[BuildingLayoutEnv],
        *,
        candidate_offset: int,
        run_started_at: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(envs, **kwargs)
        self.candidate_offset = candidate_offset
        self.completed_results: Dict[int, Dict[str, Any]] = {}
        self._capture_terminal_results = False
        self._run_started_at = run_started_at

    def prepare_batch(self, *, candidate_offset: int, run_started_at: float) -> None:
        """Update batch-local metadata before the next reset."""
        self.candidate_offset = candidate_offset
        self._run_started_at = run_started_at

    def reset(self) -> Any:
        """Reset all envs and enable terminal-result capture afterwards."""
        self.completed_results = {}
        self._capture_terminal_results = False
        obs = super().reset()
        self._capture_terminal_results = True
        return obs

    def _reset_env(self, env_idx: int) -> Tuple[Any, Dict[str, Any]]:
        """Capture the terminal layout before the wrapped reset runs."""
        env = self.envs[env_idx]
        if (
            self._capture_terminal_results
            and env_idx not in self.completed_results
            and env.step_count > 0
        ):
            global_episode = self.candidate_offset + env_idx + 1
            quality, details = env.compute_layout_quality()
            elapsed_seconds = time.time() - self._run_started_at
            result = {
                "episode": global_episode,
                "buildings": list(env.buildings),
                "num_buildings": len(env.buildings),
                "quality": float(quality),
                "details": details,
                "sunlight_grid": (
                    env.sunlight_grid.copy() if env.sunlight_grid is not None else None
                ),
                "steps": int(env.step_count),
                "elapsed_seconds": float(elapsed_seconds),
            }
            self.completed_results[env_idx] = result
            print(
                f"  Candidate {global_episode:3d}: {result['num_buildings']} buildings, "
                f"Quality={result['quality']:.4f}, Steps={result['steps']}, "
                f"BatchCompleted={len(self.completed_results)}/{self.num_envs}",
                flush=True,
            )
        return super()._reset_env(env_idx)


def convert_to_native(obj: Any) -> Any:
    """Recursively convert numpy values into JSON-safe Python types."""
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


def serialize_result(
    result: Dict[str, Any],
    *,
    rank: Optional[int] = None,
    render_path: Optional[Path] = None,
    include_layout_coordinates: bool = True,
) -> Dict[str, Any]:
    """Convert an in-memory candidate result into a JSON-safe summary payload."""
    payload = {
        "episode": int(result["episode"]),
        "num_buildings": int(result["num_buildings"]),
        "quality": float(result["quality"]),
        "details": convert_to_native(result["details"]),
        "steps": int(result["steps"]),
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "boundary_clearance_valid": bool(result.get("boundary_clearance_valid", True)),
        "boundary_clearance_reason": result.get("boundary_clearance_reason"),
        "geometry_valid": bool(result.get("geometry_valid", True)),
        "geometry_validation_reason": result.get("geometry_validation_reason"),
    }
    if include_layout_coordinates:
        payload["buildings"] = serialize_layout_for_summary(result["buildings"])
    if result.get("boundary_failing_building_index") is not None:
        payload["boundary_failing_building_index"] = int(
            result["boundary_failing_building_index"]
        )
    if include_layout_coordinates and result.get("boundary_failing_building") is not None:
        payload["boundary_failing_building"] = convert_to_native(
            result["boundary_failing_building"]
        )
    if result.get("geometry_failing_building_index") is not None:
        payload["geometry_failing_building_index"] = int(
            result["geometry_failing_building_index"]
        )
    if include_layout_coordinates and result.get("geometry_failing_building") is not None:
        payload["geometry_failing_building"] = convert_to_native(
            result["geometry_failing_building"]
        )
    if rank is not None:
        payload["rank"] = int(rank)
    if render_path is not None:
        payload["render_path"] = str(render_path)
    return payload


def rank_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank layouts by buildings first, then quality, then earlier episodes."""
    return sorted(
        results,
        key=lambda result: (
            -int(result["num_buildings"]),
            -float(result["quality"]),
            int(result["episode"]),
        ),
    )


def predict_actions_with_greedy_probability(
    model: MaskablePPO,
    observations: Any,
    *,
    action_masks: np.ndarray,
    greedy_probability: float,
) -> np.ndarray:
    """Mix greedy and stochastic action selection using one per-env Bernoulli draw."""
    if greedy_probability >= 1.0:
        actions, _ = model.predict(
            observations,
            deterministic=True,
            action_masks=action_masks,
        )
        return np.asarray(actions)
    if greedy_probability <= 0.0:
        actions, _ = model.predict(
            observations,
            deterministic=False,
            action_masks=action_masks,
        )
        return np.asarray(actions)

    greedy_actions, _ = model.predict(
        observations,
        deterministic=True,
        action_masks=action_masks,
    )
    stochastic_actions, _ = model.predict(
        observations,
        deterministic=False,
        action_masks=action_masks,
    )
    choose_greedy = np.random.random(size=len(action_masks)) < greedy_probability
    return np.where(choose_greedy, greedy_actions, stochastic_actions)


def serialize_layout_for_summary(
    buildings: List[Tuple[int, ...]],
) -> List[List[float]]:
    """Serialize layout tuples while preserving rotation when present."""
    serialized: List[List[float]] = []
    for building in buildings:
        if len(building) >= 3:
            serialized.append([int(building[0]), int(building[1]), float(building[2])])
        else:
            serialized.append([int(building[0]), int(building[1])])
    return serialized


def build_best_layout_coordinates_payload(
    *,
    request: InferenceRequest,
    scene: Scene,
    best_result: Dict[str, Any],
    best_layout_path: Path,
) -> Dict[str, Any]:
    """Create the dedicated coordinate JSON payload for the best layout image."""
    layout_coordinates = [
        [int(building[0]), int(building[1])]
        for building in serialize_layout_for_summary(best_result["buildings"])
    ]
    return {
        "scene_name": scene.name,
        "scene_path": str(request.scene_path),
        "best_layout_path": str(best_layout_path),
        "best_layout_episode": int(best_result["episode"]),
        "num_buildings": int(best_result["num_buildings"]),
        "quality": float(best_result["quality"]),
        "layout_coordinates": layout_coordinates,
    }


def normalize_building_tuple(building: Tuple[int, ...]) -> Tuple[int, int, float]:
    """Normalize one layout entry to ``(x, y, rotation_deg)``."""
    if len(building) >= 3:
        return int(building[0]), int(building[1]), float(building[2])
    return int(building[0]), int(building[1]), 0.0


def canonicalize_layout(
    buildings: Sequence[Sequence[float]],
) -> Tuple[Tuple[int, int, float], ...]:
    """Normalize a layout into a sortable tuple that ignores building order."""
    normalized = []
    for building in buildings:
        if len(building) >= 3:
            rotation_deg = round(float(building[2]), 6)
        else:
            rotation_deg = 0.0
        normalized.append((int(building[0]), int(building[1]), rotation_deg))
    return tuple(sorted(normalized, key=lambda item: (item[0], item[1], item[2])))


def compute_best_result_hit_stats(
    *,
    candidate_count: int,
    valid_results: Sequence[Dict[str, Any]],
    best_result: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute hit-rate diagnostics before candidate coordinates are stripped from disk."""
    if best_result is None or not valid_results:
        return {
            "best_result_hit_count": 0,
            "best_result_hit_rate": 0.0,
            "best_result_valid_only_hit_rate": 0.0,
            "best_result_match_basis": "best_num_buildings",
            "exact_best_layout_hit_count": 0,
            "exact_best_layout_hit_rate": 0.0,
            "exact_best_layout_valid_only_hit_rate": 0.0,
            "exact_best_layout_match_basis": "exact_normalized_layout",
        }

    best_num_buildings = int(best_result["num_buildings"])
    valid_count = max(len(valid_results), 1)
    optimal_hit_count = sum(
        1 for result in valid_results if int(result["num_buildings"]) == best_num_buildings
    )
    best_layout_key = canonicalize_layout(best_result["buildings"])
    exact_layout_hit_count = sum(
        1
        for result in valid_results
        if canonicalize_layout(result["buildings"]) == best_layout_key
    )
    return {
        "best_result_hit_count": int(optimal_hit_count),
        "best_result_hit_rate": float(optimal_hit_count / max(candidate_count, 1)),
        "best_result_valid_only_hit_rate": float(optimal_hit_count / valid_count),
        "best_result_match_basis": "best_num_buildings",
        "exact_best_layout_hit_count": int(exact_layout_hit_count),
        "exact_best_layout_hit_rate": float(exact_layout_hit_count / max(candidate_count, 1)),
        "exact_best_layout_valid_only_hit_rate": float(exact_layout_hit_count / valid_count),
        "exact_best_layout_match_basis": "exact_normalized_layout",
    }


def compute_scene_constraint_summary(scene: Scene) -> Dict[str, Any]:
    """Summarize raw buildable area and footprint-safe center area for a scene."""
    buildable_mask = scene.get_buildable_mask()
    center_safe_mask = binary_erosion(
        buildable_mask,
        structure=np.ones((BUILDING_DEPTH + 1, BUILDING_WIDTH), dtype=bool),
    )
    site_area_cells = int(scene.site_width * scene.site_height)
    buildable_area_cells = int(np.count_nonzero(buildable_mask))
    center_safe_area_cells = int(np.count_nonzero(center_safe_mask))
    return {
        "site_area_cells": site_area_cells,
        "buildable_area_cells": buildable_area_cells,
        "center_safe_area_cells": center_safe_area_cells,
        "buildable_area_pct": (100.0 * buildable_area_cells / site_area_cells),
        "center_safe_area_pct": (100.0 * center_safe_area_cells / site_area_cells),
        "boundary_constraint_mode": "full_footprint_must_stay_inside_scene_mask",
    }


def validate_layout_boundary_clearance(
    env: BuildingLayoutEnv,
    buildings: List[Tuple[int, ...]],
) -> Dict[str, Any]:
    """Validate that no inferred footprint crosses the site or scenario boundary."""
    for building_idx, building in enumerate(buildings, start=1):
        x, y, rotation_deg = normalize_building_tuple(building)
        corners = env._get_rotated_corners(x, y, rotation_deg)
        min_x, max_x, min_y, max_y = env._compute_aabb(corners)
        if (
            min_x < -BOUNDARY_EPSILON
            or max_x > env.site_width + BOUNDARY_EPSILON
            or min_y < -BOUNDARY_EPSILON
            or max_y > env.site_height + BOUNDARY_EPSILON
        ):
            return {
                "valid": False,
                "reason": "out_of_bounds",
                "failing_building_index": building_idx,
                "failing_building": [x, y, rotation_deg],
            }
        if not env._footprint_within_scene_mask(corners):
            return {
                "valid": False,
                "reason": "scene_mask_violation",
                "failing_building_index": building_idx,
                "failing_building": [x, y, rotation_deg],
            }
    return {
        "valid": True,
        "reason": None,
        "failing_building_index": None,
        "failing_building": None,
    }


def validate_layout_geometry(
    env: BuildingLayoutEnv,
    buildings: List[Tuple[int, ...]],
) -> Dict[str, Any]:
    """Validate the full geometric legality of one inferred layout."""
    env.buildings = []
    for building_idx, building in enumerate(buildings, start=1):
        x, y, rotation_deg = normalize_building_tuple(building)
        is_valid, reason = env._check_placement_validity(x, y, rotation_deg)
        if not is_valid:
            return {
                "valid": False,
                "reason": reason,
                "failing_building_index": building_idx,
                "failing_building": [x, y, rotation_deg],
            }
        env.buildings.append((x, y, rotation_deg))
    return {
        "valid": True,
        "reason": None,
        "failing_building_index": None,
        "failing_building": None,
    }


def annotate_result_validations(
    request: InferenceRequest,
    results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate inferred layouts before ranking and split valid vs rejected candidates."""
    validation_env = BuildingLayoutEnv(
        use_mock_simulation=True,
        max_buildings=None,
        max_observation_dim=request.max_observation_dim,
        policy_observation_mode=request.policy_observation_mode,
        scene_path=str(request.scene_path),
    )
    try:
        valid_results: List[Dict[str, Any]] = []
        rejected_results: List[Dict[str, Any]] = []
        for result in results:
            annotated_result = dict(result)
            boundary_validation = validate_layout_boundary_clearance(
                validation_env,
                annotated_result["buildings"],
            )
            geometry_validation = validate_layout_geometry(
                validation_env,
                annotated_result["buildings"],
            )
            annotated_result["boundary_clearance_valid"] = bool(
                boundary_validation["valid"]
            )
            annotated_result["boundary_clearance_reason"] = boundary_validation["reason"]
            annotated_result["boundary_failing_building_index"] = boundary_validation[
                "failing_building_index"
            ]
            annotated_result["boundary_failing_building"] = boundary_validation[
                "failing_building"
            ]
            annotated_result["geometry_valid"] = bool(geometry_validation["valid"])
            annotated_result["geometry_validation_reason"] = geometry_validation["reason"]
            annotated_result["geometry_failing_building_index"] = geometry_validation[
                "failing_building_index"
            ]
            annotated_result["geometry_failing_building"] = geometry_validation[
                "failing_building"
            ]
            if (
                annotated_result["boundary_clearance_valid"]
                and annotated_result["geometry_valid"]
            ):
                valid_results.append(annotated_result)
            else:
                rejected_results.append(annotated_result)
        return valid_results, rejected_results
    finally:
        validation_env.close()


def resolve_model_observation_spec(
    model: MaskablePPO,
    requested_policy_observation_mode: str,
    requested_max_observation_dim: Optional[int],
) -> Tuple[str, Optional[int]]:
    """Infer the observation format and spatial size expected by the loaded model."""
    observation_space = getattr(model, "observation_space", None)
    resolved_policy_observation_mode = requested_policy_observation_mode
    resolved_max_observation_dim = requested_max_observation_dim
    spatial_space: Optional[spaces.Box] = None

    if isinstance(observation_space, spaces.Dict):
        candidate_space = observation_space.spaces.get("spatial")
        if isinstance(candidate_space, spaces.Box):
            spatial_space = candidate_space
            resolved_policy_observation_mode = "multi-input"
    elif isinstance(observation_space, spaces.Box):
        spatial_space = observation_space
        resolved_policy_observation_mode = "spatial"

    if spatial_space is not None and len(spatial_space.shape) >= 3:
        resolved_max_observation_dim = int(
            max(spatial_space.shape[-2], spatial_space.shape[-1])
        )

    return resolved_policy_observation_mode, resolved_max_observation_dim


def resolve_project_path(path_str: str) -> Path:
    """Resolve an input path relative to the repository root when needed."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def guess_run_dir(model_path: Path) -> Path:
    """Infer the training run directory from a checkpoint path."""
    if model_path.parent.name == "models":
        return model_path.parent.parent
    return model_path.parent


def load_training_config(model_path: Path) -> Dict[str, Any]:
    """Load sibling training config if the checkpoint belongs to a saved run."""
    config_path = guess_run_dir(model_path) / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_model_path(
    model: Optional[str],
    model_dir: Optional[str],
) -> Path:
    """Resolve a model checkpoint from either an explicit file or a models directory."""
    directory_candidate: Optional[Path] = None
    if model is not None:
        model_candidate = resolve_project_path(model)
        if model_candidate.is_dir():
            directory_candidate = model_candidate
        else:
            if not model_candidate.exists():
                raise FileNotFoundError(f"Model checkpoint not found: {model_candidate}")
            return model_candidate

    if directory_candidate is None and model_dir is not None:
        directory_candidate = resolve_project_path(model_dir)

    if directory_candidate is None:
        raise ValueError("Provide either --model or --model-dir")
    if not directory_candidate.exists():
        raise FileNotFoundError(f"Model directory not found: {directory_candidate}")
    if not directory_candidate.is_dir():
        raise ValueError(f"Model directory is not a directory: {directory_candidate}")

    best_model_path = directory_candidate / "best_model.zip"
    if best_model_path.exists():
        return best_model_path

    zip_paths = sorted(directory_candidate.glob("*.zip"))
    if len(zip_paths) == 1:
        return zip_paths[0]
    if not zip_paths:
        raise FileNotFoundError(
            f"No .zip checkpoint found in model directory: {directory_candidate}"
        )
    raise ValueError(
        "Multiple checkpoints found in model directory; pass --model explicitly:\n"
        + "\n".join(str(path) for path in zip_paths)
    )


def resolve_scene_path(scene: Optional[str], training_config: Dict[str, Any]) -> Path:
    """Resolve the target scene, falling back to the saved training config when available."""
    scene_value = scene or training_config.get("scene")
    if not scene_value:
        raise ValueError("Provide --scene or use a model with a sibling config.json that defines it")
    scene_path = resolve_project_path(scene_value)
    if not scene_path.exists():
        raise FileNotFoundError(f"Scene file not found: {scene_path}")
    return scene_path


def resolve_output_dir(
    output_dir: Optional[str],
    model_path: Path,
    scene_path: Path,
) -> Path:
    """Resolve the output directory, defaulting to a timestamped folder next to the run."""
    if output_dir is not None:
        return resolve_project_path(output_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = guess_run_dir(model_path)
    scene_label = scene_path.parent.name or scene_path.stem
    return run_dir / f"local_inference_{scene_label}_{timestamp}"


def resolve_device(device_arg: str) -> str:
    """Resolve the requested runtime device."""
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this machine")
    return device_arg


def resolve_top_k_count(candidate_count: int, top_k: int) -> int:
    """Clamp the saved-layout count to the evaluated candidate count."""
    if candidate_count <= 0:
        raise ValueError("--candidate-count must be >= 1")
    if top_k <= 0:
        raise ValueError("--top-k must be >= 1")
    return min(candidate_count, top_k)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the local inference runner."""
    parser = argparse.ArgumentParser(
        description="Run local batched inference for a trained building-layout model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_local_inference.py \\
      --model-dir results/scene1_train_20260328_001126/models \\
      --scene scenes/scene1_large/scene.yaml

  python scripts/run_local_inference.py \\
      --model-dir results/scene1_train_20260328_001126/models \\
      --scene scenes/scene_mask_13/scene.yaml \\
      --candidate-count 100 \\
      --top-k 10 \\
      --batch-size 20
        """,
    )
    parser.add_argument("--model", type=str, default=None, help="Path to a .zip checkpoint")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Directory containing best_model.zip (or a single .zip checkpoint)",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Target scene YAML. If omitted, falls back to sibling config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save ranked layout renders and summary JSON",
    )
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=DEFAULT_CANDIDATE_COUNT,
        help=f"Number of candidate layouts to evaluate (default: {DEFAULT_CANDIDATE_COUNT})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top-ranked layouts to save (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Candidate batch size for one VecEnv inference pass (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Base random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device for both model and batched simulation (default: auto)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic policy actions instead of stochastic inference",
    )
    parser.add_argument(
        "--greedy-probability",
        type=float,
        default=DEFAULT_GREEDY_PROBABILITY,
        help=(
            "Probability of taking greedy (deterministic) actions during inference; "
            f"0.0 means fully stochastic, 1.0 means fully greedy (default: {DEFAULT_GREEDY_PROBABILITY})"
        ),
    )
    parser.add_argument(
        "--policy-observation-mode",
        type=str,
        default=None,
        help="Requested policy observation mode override (e.g. spatial or multi-input)",
    )
    parser.add_argument(
        "--max-observation-dim",
        type=int,
        default=None,
        help="Requested max observation dimension override",
    )
    parser.add_argument(
        "--max-batch-steps",
        type=int,
        default=DEFAULT_MAX_BATCH_STEPS,
        help=f"Safety cap on rollout steps per batch (default: {DEFAULT_MAX_BATCH_STEPS})",
    )
    parser.add_argument(
        "--no-shadow-projection",
        dest="use_shadow_projection",
        action="store_false",
        help="Disable fast shadow-projection simulation path",
    )
    parser.set_defaults(use_shadow_projection=True)
    return parser.parse_args()


def build_request(args: argparse.Namespace) -> InferenceRequest:
    """Resolve validated CLI arguments into an executable inference request."""
    model_path = resolve_model_path(args.model, args.model_dir)
    training_config = load_training_config(model_path)
    scene_path = resolve_scene_path(args.scene, training_config)
    output_dir = resolve_output_dir(args.output_dir, model_path, scene_path)
    device = resolve_device(args.device)

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be >= 1")
    if args.max_batch_steps <= 0:
        raise ValueError("--max-batch-steps must be >= 1")
    if not 0.0 <= float(args.greedy_probability) <= 1.0:
        raise ValueError("--greedy-probability must be between 0.0 and 1.0")

    candidate_count = int(args.candidate_count)
    top_k = resolve_top_k_count(candidate_count, int(args.top_k))
    batch_size = min(int(args.batch_size), candidate_count)
    greedy_probability = 1.0 if bool(args.deterministic) else float(args.greedy_probability)
    requested_policy_observation_mode = (
        args.policy_observation_mode
        or training_config.get("policy_observation_mode")
        or DEFAULT_POLICY_OBSERVATION_MODE
    )
    requested_max_observation_dim = (
        args.max_observation_dim
        if args.max_observation_dim is not None
        else training_config.get("max_observation_dim")
    )

    return InferenceRequest(
        model_path=model_path,
        scene_path=scene_path,
        output_dir=output_dir,
        candidate_count=candidate_count,
        top_k=top_k,
        batch_size=batch_size,
        seed=int(args.seed),
        deterministic=bool(args.deterministic),
        greedy_probability=greedy_probability,
        device=device,
        policy_observation_mode=str(requested_policy_observation_mode),
        max_observation_dim=(
            int(requested_max_observation_dim)
            if requested_max_observation_dim is not None
            else None
        ),
        use_shadow_projection=bool(args.use_shadow_projection),
        max_batch_steps=int(args.max_batch_steps),
    )


def create_candidate_vec_env(
    request: InferenceRequest,
    *,
    env_count: int,
    candidate_offset: int,
    run_started_at: float,
) -> TerminalCaptureBatchedVecEnv:
    """Create one reusable batched inference runner for a fixed batch size."""
    envs = [
        BuildingLayoutEnv(
            use_mock_simulation=False,
            max_buildings=None,
            max_observation_dim=request.max_observation_dim,
            policy_observation_mode=request.policy_observation_mode,
            remain_threshold=DEFAULT_REMAIN_THRESHOLD,
            render_mode="rgb_array",
            scene_path=str(request.scene_path),
            deferred_simulation=True,
        )
        for _ in range(env_count)
    ]
    return TerminalCaptureBatchedVecEnv(
        envs,
        candidate_offset=candidate_offset,
        run_started_at=run_started_at,
        device=request.device,
        use_shadow_projection=request.use_shadow_projection,
    )


def get_or_create_candidate_vec_env(
    vec_env_pool: Dict[int, TerminalCaptureBatchedVecEnv],
    request: InferenceRequest,
    *,
    env_count: int,
    candidate_offset: int,
    run_started_at: float,
) -> TerminalCaptureBatchedVecEnv:
    """Reuse a batch runner for the same batch size when possible."""
    vec_env = vec_env_pool.get(env_count)
    if vec_env is None:
        vec_env = create_candidate_vec_env(
            request,
            env_count=env_count,
            candidate_offset=candidate_offset,
            run_started_at=run_started_at,
        )
        vec_env_pool[env_count] = vec_env
    return vec_env


def run_candidate_batch(
    model: MaskablePPO,
    request: InferenceRequest,
    *,
    vec_env: TerminalCaptureBatchedVecEnv,
    candidate_offset: int,
    current_batch_size: int,
    batch_seed: int,
    run_started_at: float,
) -> List[Dict[str, Any]]:
    """Run one batch of candidate episodes through the batched vector environment."""
    vec_env.prepare_batch(
        candidate_offset=candidate_offset,
        run_started_at=run_started_at,
    )
    vec_env.seed(batch_seed)
    observations = vec_env.reset()

    batch_step_idx = 0
    while len(vec_env.completed_results) < current_batch_size:
        batch_step_idx += 1
        if batch_step_idx > request.max_batch_steps:
            raise RuntimeError(
                f"Batch exceeded max-batch-steps={request.max_batch_steps}; "
                f"completed={len(vec_env.completed_results)}/{current_batch_size}"
            )

        action_masks = vec_env.get_action_masks()
        actions = predict_actions_with_greedy_probability(
            model,
            observations,
            action_masks=action_masks,
            greedy_probability=request.greedy_probability,
        )
        observations, _, _, _ = vec_env.step(actions)

        if batch_step_idx % 10 == 0 or len(vec_env.completed_results) == current_batch_size:
            print(
                f"Progress: batch-offset {candidate_offset + 1}, step {batch_step_idx}, "
                f"batch-completed {len(vec_env.completed_results)}/{current_batch_size}",
                flush=True,
            )

    return [vec_env.completed_results[idx] for idx in sorted(vec_env.completed_results)]


def save_ranked_outputs(
    *,
    request: InferenceRequest,
    scene: Scene,
    results: List[Dict[str, Any]],
    elapsed_time_seconds: float,
) -> Dict[str, Any]:
    """Save ranked layout renders plus a machine-readable JSON summary."""
    if not results:
        raise RuntimeError("No inference results were captured; no layouts are available to save")

    request.output_dir.mkdir(parents=True, exist_ok=True)
    scene_mask = scene.get_buildable_mask() if (scene.has_boundary() or scene.has_cutouts()) else None
    scene_constraint_summary = compute_scene_constraint_summary(scene)
    valid_results, rejected_results = annotate_result_validations(request, results)
    annotated_results = sorted(
        valid_results + rejected_results,
        key=lambda result: int(result["episode"]),
    )

    canonical_best_path = request.output_dir / "best_layout.png"
    legacy_final_path = request.output_dir / "final_inference_layout.png"
    best_coordinates_path = request.output_dir / "best_layout_coordinates.json"
    for existing_path in request.output_dir.glob("layout_*.png"):
        existing_path.unlink()
    for existing_path in (canonical_best_path, legacy_final_path, best_coordinates_path):
        if existing_path.exists():
            existing_path.unlink()

    ranked_results = rank_results(valid_results)
    top_results = ranked_results[: request.top_k]
    best_result = top_results[0] if top_results else None

    top_results_native = []
    best_save_path: Optional[Path] = None
    final_save_path: Optional[Path] = None
    best_layout_coordinates_path: Optional[Path] = None
    if best_result is not None:
        best_save_path = canonical_best_path
        visualize_layout_with_quality(
            buildings=best_result["buildings"],
            quality_details=best_result["details"],
            sunlight_map=best_result["sunlight_grid"],
            obstacles=scene.obstacles,
            scene_mask=scene_mask,
            save_path=str(best_save_path),
            title=(
                f"BEST Layout: {best_result['num_buildings']} buildings, "
                f"Quality={best_result['quality']:.4f}"
            ),
            show=False,
            site_width=scene.site_width,
            site_height=scene.site_height,
        )
        best_layout_coordinates_path = request.output_dir / "best_layout_coordinates.json"
        best_layout_coordinates_path.write_text(
            json.dumps(
                build_best_layout_coordinates_payload(
                    request=request,
                    scene=scene,
                    best_result=best_result,
                    best_layout_path=best_save_path,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        final_save_path = best_save_path
        top_results_native.append(
            serialize_result(
                best_result,
                rank=1,
                render_path=best_save_path,
                include_layout_coordinates=False,
            )
        )

    for rank, result in enumerate(top_results[1:], start=2):
        save_path = request.output_dir / f"layout_{rank:02d}.png"
        visualize_layout_with_quality(
            buildings=result["buildings"],
            quality_details=result["details"],
            sunlight_map=result["sunlight_grid"],
            obstacles=scene.obstacles,
            scene_mask=scene_mask,
            save_path=str(save_path),
            title=(
                f"Top {rank} (candidate {result['episode']}): "
                f"{result['num_buildings']} buildings, Quality={result['quality']:.4f}"
            ),
            show=False,
            site_width=scene.site_width,
            site_height=scene.site_height,
        )
        top_results_native.append(
            serialize_result(
                result,
                rank=rank,
                render_path=save_path,
                include_layout_coordinates=False,
            )
        )

    all_qualities = [result["quality"] for result in annotated_results]
    all_buildings = [result["num_buildings"] for result in annotated_results]
    valid_qualities = [result["quality"] for result in valid_results]
    valid_buildings = [result["num_buildings"] for result in valid_results]
    hit_stats = compute_best_result_hit_stats(
        candidate_count=request.candidate_count,
        valid_results=valid_results,
        best_result=best_result,
    )

    summary = {
        "model_path": str(request.model_path),
        "scene_path": str(request.scene_path),
        "scene_name": scene.name,
        "scene_has_boundary": scene.has_boundary(),
        "scene_has_cutouts": scene.has_cutouts(),
        "scene_constraints": scene_constraint_summary,
        "candidate_layouts": request.candidate_count,
        "valid_candidate_layouts": len(valid_results),
        "rejected_candidate_layouts": len(rejected_results),
        "batch_size": request.batch_size,
        "top_k": request.top_k,
        "seed": request.seed,
        "policy_observation_mode": request.policy_observation_mode,
        "max_observation_dim": request.max_observation_dim,
        "deterministic_policy": request.deterministic,
        "greedy_probability": request.greedy_probability,
        "device": request.device,
        "use_shadow_projection": request.use_shadow_projection,
        "ranking_metric": "num_buildings_desc_then_quality_desc",
        "best_quality": float(best_result["quality"]) if best_result is not None else None,
        "best_num_buildings": (
            int(best_result["num_buildings"]) if best_result is not None else None
        ),
        "best_layout_episode": (
            int(best_result["episode"]) if best_result is not None else None
        ),
        "best_layout_coordinates_path": (
            str(best_layout_coordinates_path)
            if best_layout_coordinates_path is not None
            else None
        ),
        "best_details": (
            convert_to_native(best_result["details"]) if best_result is not None else None
        ),
        "mean_quality": float(np.mean(valid_qualities)) if valid_qualities else None,
        "std_quality": float(np.std(valid_qualities)) if valid_qualities else None,
        "mean_buildings": float(np.mean(valid_buildings)) if valid_buildings else None,
        "mean_quality_all_candidates": float(np.mean(all_qualities)),
        "std_quality_all_candidates": float(np.std(all_qualities)),
        "mean_buildings_all_candidates": float(np.mean(all_buildings)),
        "best_layout_path": str(best_save_path) if best_save_path is not None else None,
        "final_layout_path": str(final_save_path) if final_save_path is not None else None,
        "elapsed_time_seconds": float(elapsed_time_seconds),
        "average_inference_time_per_candidate_seconds": float(
            elapsed_time_seconds / max(request.candidate_count, 1)
        ),
        "top_results": top_results_native,
        "all_results": [
            serialize_result(result, include_layout_coordinates=False)
            for result in annotated_results
        ],
        "valid_results": [
            serialize_result(result, include_layout_coordinates=False)
            for result in valid_results
        ],
        "rejected_results": [
            serialize_result(result, include_layout_coordinates=False)
            for result in rejected_results
        ],
        **hit_stats,
    }
    summary_path = request.output_dir / "layouts_summary.json"
    summary["summary_path"] = str(summary_path)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def run_inference(request: InferenceRequest) -> Dict[str, Any]:
    """Execute the full local inference workflow and persist ranked artifacts."""
    request.output_dir.mkdir(parents=True, exist_ok=True)
    apply_maskable_categorical_simplex_patch()

    print("=" * 60, flush=True)
    print("LOCAL INFERENCE", flush=True)
    print("=" * 60, flush=True)
    print(f"Model: {request.model_path}", flush=True)
    print(f"Scene: {request.scene_path}", flush=True)
    print(f"Output: {request.output_dir}", flush=True)
    print(f"Candidates: {request.candidate_count}", flush=True)
    print(f"Batch size: {request.batch_size}", flush=True)
    print(f"Top-K: {request.top_k}", flush=True)
    print(f"Device: {request.device}", flush=True)
    print(f"Deterministic policy: {request.deterministic}", flush=True)
    print(f"Greedy probability: {request.greedy_probability:.2f}", flush=True)
    if request.device == "cuda":
        print(f"CUDA device name: {torch.cuda.get_device_name(torch.cuda.current_device())}", flush=True)

    random.seed(request.seed)
    np.random.seed(request.seed)
    torch.manual_seed(request.seed)
    if request.device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(request.seed)

    print("Loading model...", flush=True)
    model = MaskablePPO.load(str(request.model_path), device=request.device)

    print("Loading scene...", flush=True)
    scene = load_scene(str(request.scene_path))
    resolved_policy_observation_mode, resolved_max_observation_dim = resolve_model_observation_spec(
        model=model,
        requested_policy_observation_mode=request.policy_observation_mode,
        requested_max_observation_dim=request.max_observation_dim,
    )
    resolved_request = InferenceRequest(
        model_path=request.model_path,
        scene_path=request.scene_path,
        output_dir=request.output_dir,
        candidate_count=request.candidate_count,
        top_k=request.top_k,
        batch_size=request.batch_size,
        seed=request.seed,
        deterministic=request.deterministic,
        greedy_probability=request.greedy_probability,
        device=request.device,
        policy_observation_mode=resolved_policy_observation_mode,
        max_observation_dim=resolved_max_observation_dim,
        use_shadow_projection=request.use_shadow_projection,
        max_batch_steps=request.max_batch_steps,
    )
    print(
        "Resolved policy observation mode: "
        f"{resolved_request.policy_observation_mode} "
        f"(max_observation_dim={resolved_request.max_observation_dim})",
        flush=True,
    )
    print(
        f"Scene name: {scene.name} | Site: {scene.site_width}x{scene.site_height} | "
        f"Cutouts: {len(scene.cutouts)} | Obstacles: {len(scene.obstacles)}",
        flush=True,
    )
    scene_constraint_summary = compute_scene_constraint_summary(scene)
    print(
        "Boundary-aware area: "
        f"raw buildable {scene_constraint_summary['buildable_area_pct']:.1f}% | "
        f"footprint-safe centers {scene_constraint_summary['center_safe_area_pct']:.1f}%",
        flush=True,
    )

    all_results: List[Dict[str, Any]] = []
    batch_count = math.ceil(resolved_request.candidate_count / resolved_request.batch_size)
    run_started_at = time.time()
    vec_env_pool: Dict[int, TerminalCaptureBatchedVecEnv] = {}
    try:
        for batch_idx in range(batch_count):
            batch_start = batch_idx * resolved_request.batch_size
            current_batch_size = min(
                resolved_request.batch_size,
                resolved_request.candidate_count - batch_start,
            )
            batch_seed = resolved_request.seed + batch_start
            print(
                f"\nStarting batch {batch_idx + 1}/{batch_count}: "
                f"candidates {batch_start + 1}-{batch_start + current_batch_size}",
                flush=True,
            )
            vec_env = get_or_create_candidate_vec_env(
                vec_env_pool,
                resolved_request,
                env_count=current_batch_size,
                candidate_offset=batch_start,
                run_started_at=run_started_at,
            )
            batch_results = run_candidate_batch(
                model,
                resolved_request,
                vec_env=vec_env,
                candidate_offset=batch_start,
                current_batch_size=current_batch_size,
                batch_seed=batch_seed,
                run_started_at=run_started_at,
            )
            all_results.extend(batch_results)
            print(
                f"Finished batch {batch_idx + 1}/{batch_count}; "
                f"total collected {len(all_results)}/{resolved_request.candidate_count}",
                flush=True,
            )
    finally:
        for vec_env in vec_env_pool.values():
            vec_env.close()
        if resolved_request.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        clear_static_scene_geometry_cache()

    elapsed_time_seconds = time.time() - run_started_at
    summary = save_ranked_outputs(
        request=resolved_request,
        scene=scene,
        results=all_results,
        elapsed_time_seconds=elapsed_time_seconds,
    )
    print("=" * 60, flush=True)
    print("INFERENCE SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(
        f"Fully valid candidates: {summary['valid_candidate_layouts']}/"
        f"{summary['candidate_layouts']}",
        flush=True,
    )
    if summary["best_layout_episode"] is not None:
        print(
            f"Best inference: candidate {summary['best_layout_episode']} with "
            f"{summary['best_num_buildings']} buildings "
            f"(quality {summary['best_quality']:.4f})",
            flush=True,
        )
    else:
        print(
            "No valid candidate layouts survived boundary and geometry validation.",
            flush=True,
        )
    print(f"Top layouts saved: {summary['top_k']}", flush=True)
    if summary["mean_quality"] is not None and summary["std_quality"] is not None:
        print(
            f"Mean quality: {summary['mean_quality']:.4f} +/- "
            f"{summary['std_quality']:.4f}",
            flush=True,
        )
    if summary["mean_buildings"] is not None:
        print(f"Mean buildings: {summary['mean_buildings']:.1f}", flush=True)
    print(
        f"Average inference time/candidate: "
        f"{summary['average_inference_time_per_candidate_seconds']:.2f}s",
        flush=True,
    )
    print(f"LOCAL_INFERENCE_OUTPUT_DIR={resolved_request.output_dir}", flush=True)
    print(f"LOCAL_INFERENCE_SUMMARY={summary['summary_path']}", flush=True)
    return summary


def main() -> Dict[str, Any]:
    """CLI entrypoint."""
    args = parse_args()
    request = build_request(args)
    return run_inference(request)


if __name__ == "__main__":
    main()
