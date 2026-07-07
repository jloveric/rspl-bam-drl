#!/usr/bin/env python3
"""
Run batched inference on specified scenes and export ALL candidate coordinates
and renders (not just top-k), then package results into a zip archive.

Uses the same inference engine as run_local_inference.py but persists every
single candidate's coordinates JSON and layout render.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sb3_contrib import MaskablePPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.building_layout_env import clear_static_scene_geometry_cache
from scripts.run_local_inference import (
    InferenceRequest,
    annotate_result_validations,
    compute_scene_constraint_summary,
    convert_to_native,
    create_candidate_vec_env,
    get_or_create_candidate_vec_env,
    normalize_building_tuple,
    predict_actions_with_greedy_probability,
    rank_results,
    resolve_model_observation_spec,
    run_candidate_batch,
    serialize_layout_for_summary,
)
from utils.sb3_compat import apply_maskable_categorical_simplex_patch
from utils.scene_loader import Scene, load_scene
from utils.visualize import visualize_layout_with_quality


def save_all_candidates(
    *,
    request: InferenceRequest,
    scene: Scene,
    all_results: List[Dict[str, Any]],
    elapsed_time_seconds: float,
) -> Dict[str, Any]:
    """Save coordinate JSONs and renders for every candidate, plus a summary."""
    request.output_dir.mkdir(parents=True, exist_ok=True)
    scene_mask = (
        scene.get_buildable_mask()
        if (scene.has_boundary() or scene.has_cutouts())
        else None
    )
    valid_results, rejected_results = annotate_result_validations(request, all_results)
    all_annotated = sorted(
        valid_results + rejected_results,
        key=lambda r: int(r["episode"]),
    )

    for result in all_annotated:
        episode = int(result["episode"])
        tag = f"candidate_{episode:03d}"
        buildings_serialized = serialize_layout_for_summary(result["buildings"])
        coords_payload = {
            "episode": episode,
            "num_buildings": int(result["num_buildings"]),
            "quality": float(result["quality"]),
            "details": convert_to_native(result["details"]),
            "boundary_clearance_valid": bool(
                result.get("boundary_clearance_valid", True)
            ),
            "geometry_valid": bool(result.get("geometry_valid", True)),
            "layout_coordinates": [
                [int(b[0]), int(b[1])] for b in buildings_serialized
            ],
            "buildings": buildings_serialized,
        }
        coords_path = request.output_dir / f"{tag}_coordinates.json"
        coords_path.write_text(
            json.dumps(coords_payload, indent=2), encoding="utf-8"
        )

        render_path = request.output_dir / f"{tag}_layout.png"
        title = (
            f"Candidate {episode}: {result['num_buildings']} buildings, "
            f"Quality={result['quality']:.4f}"
        )
        if not result.get("boundary_clearance_valid", True) or not result.get(
            "geometry_valid", True
        ):
            title += " [REJECTED]"
        visualize_layout_with_quality(
            buildings=result["buildings"],
            quality_details=result["details"],
            sunlight_map=result.get("sunlight_grid"),
            obstacles=scene.obstacles,
            scene_mask=scene_mask,
            save_path=str(render_path),
            title=title,
            show=False,
            site_width=scene.site_width,
            site_height=scene.site_height,
        )

    ranked = rank_results(valid_results)
    best = ranked[0] if ranked else None
    if best is not None:
        best_path = request.output_dir / "best_layout.png"
        visualize_layout_with_quality(
            buildings=best["buildings"],
            quality_details=best["details"],
            sunlight_map=best.get("sunlight_grid"),
            obstacles=scene.obstacles,
            scene_mask=scene_mask,
            save_path=str(best_path),
            title=(
                f"BEST Layout: {best['num_buildings']} buildings, "
                f"Quality={best['quality']:.4f}"
            ),
            show=False,
            site_width=scene.site_width,
            site_height=scene.site_height,
        )
        best_coords_path = request.output_dir / "best_layout_coordinates.json"
        best_coords_path.write_text(
            json.dumps(
                {
                    "scene_name": scene.name,
                    "scene_path": str(request.scene_path),
                    "best_layout_episode": int(best["episode"]),
                    "num_buildings": int(best["num_buildings"]),
                    "quality": float(best["quality"]),
                    "layout_coordinates": [
                        [int(b[0]), int(b[1])]
                        for b in serialize_layout_for_summary(best["buildings"])
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    valid_qualities = [float(r["quality"]) for r in valid_results]
    valid_buildings = [int(r["num_buildings"]) for r in valid_results]
    summary = {
        "scene_name": scene.name,
        "scene_path": str(request.scene_path),
        "model_path": str(request.model_path),
        "candidate_count": request.candidate_count,
        "valid_candidates": len(valid_results),
        "rejected_candidates": len(rejected_results),
        "greedy_probability": request.greedy_probability,
        "seed": request.seed,
        "device": request.device,
        "policy_observation_mode": request.policy_observation_mode,
        "max_observation_dim": request.max_observation_dim,
        "elapsed_time_seconds": float(elapsed_time_seconds),
        "best_num_buildings": int(best["num_buildings"]) if best else None,
        "best_quality": float(best["quality"]) if best else None,
        "best_episode": int(best["episode"]) if best else None,
        "mean_buildings": float(np.mean(valid_buildings)) if valid_buildings else None,
        "mean_quality": float(np.mean(valid_qualities)) if valid_qualities else None,
        "std_quality": float(np.std(valid_qualities)) if valid_qualities else None,
        "scene_constraints": compute_scene_constraint_summary(scene),
    }
    summary_path = request.output_dir / "inference_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_scene_inference(
    *,
    model: MaskablePPO,
    request: InferenceRequest,
    scene: Scene,
) -> Tuple[List[Dict[str, Any]], float]:
    """Run all candidate batches for one scene, return raw results and elapsed time."""
    all_results: List[Dict[str, Any]] = []
    batch_count = math.ceil(request.candidate_count / request.batch_size)
    run_started_at = time.time()
    vec_env_pool: Dict[int, Any] = {}
    try:
        for batch_idx in range(batch_count):
            batch_start = batch_idx * request.batch_size
            current_batch_size = min(
                request.batch_size,
                request.candidate_count - batch_start,
            )
            batch_seed = request.seed + batch_start
            print(
                f"\n  Batch {batch_idx + 1}/{batch_count}: "
                f"candidates {batch_start + 1}-{batch_start + current_batch_size}",
                flush=True,
            )
            vec_env = get_or_create_candidate_vec_env(
                vec_env_pool,
                request,
                env_count=current_batch_size,
                candidate_offset=batch_start,
                run_started_at=run_started_at,
            )
            batch_results = run_candidate_batch(
                model,
                request,
                vec_env=vec_env,
                candidate_offset=batch_start,
                current_batch_size=current_batch_size,
                batch_seed=batch_seed,
                run_started_at=run_started_at,
            )
            all_results.extend(batch_results)
    finally:
        for vec_env in vec_env_pool.values():
            vec_env.close()
    elapsed = time.time() - run_started_at
    return all_results, elapsed


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Full inference export: all candidate coordinates + renders, zipped"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to .zip model checkpoint",
    )
    parser.add_argument(
        "--scenes",
        type=str,
        nargs="+",
        required=True,
        help="Scene YAML paths to run inference on",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--candidate-count", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy-probability", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-observation-dim", type=int, default=None)
    parser.add_argument("--zip-path", type=str, default=None)
    args = parser.parse_args()

    apply_maskable_categorical_simplex_patch()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {model_path}", flush=True)
    model = MaskablePPO.load(str(model_path), device=device)

    scene_summaries: List[Dict[str, Any]] = []
    for scene_yaml in args.scenes:
        scene_path = Path(scene_yaml).resolve()
        if not scene_path.exists():
            raise FileNotFoundError(f"Scene not found: {scene_path}")
        scene = load_scene(str(scene_path))
        scene_folder = scene_path.parent.name
        scene_output = output_root / scene_folder

        resolved_obs_mode, resolved_obs_dim = resolve_model_observation_spec(
            model=model,
            requested_policy_observation_mode="spatial",
            requested_max_observation_dim=args.max_observation_dim,
        )

        request = InferenceRequest(
            model_path=model_path,
            scene_path=scene_path,
            output_dir=scene_output,
            candidate_count=args.candidate_count,
            top_k=args.candidate_count,
            batch_size=args.batch_size,
            seed=args.seed,
            deterministic=False,
            greedy_probability=args.greedy_probability,
            device=device,
            policy_observation_mode=resolved_obs_mode,
            max_observation_dim=resolved_obs_dim,
            use_shadow_projection=True,
            max_batch_steps=512,
        )

        print("=" * 60, flush=True)
        print(f"INFERENCE: {scene.name} ({scene_folder})", flush=True)
        print(f"  Site: {scene.site_width}x{scene.site_height}", flush=True)
        print(f"  Output: {scene_output}", flush=True)
        print(f"  Candidates: {request.candidate_count}", flush=True)
        print(f"  Greedy probability: {request.greedy_probability}", flush=True)
        print(f"  Observation: {resolved_obs_mode} dim={resolved_obs_dim}", flush=True)
        print("=" * 60, flush=True)

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        all_results, elapsed = run_scene_inference(
            model=model,
            request=request,
            scene=scene,
        )
        print(
            f"\n  Collected {len(all_results)} candidates in {elapsed:.1f}s",
            flush=True,
        )
        print("  Saving all coordinates and renders...", flush=True)
        summary = save_all_candidates(
            request=request,
            scene=scene,
            all_results=all_results,
            elapsed_time_seconds=elapsed,
        )
        scene_summaries.append(summary)
        print(
            f"  Best: {summary['best_num_buildings']} buildings "
            f"(quality={summary['best_quality']:.4f}, episode={summary['best_episode']})",
            flush=True,
        )
        print(
            f"  Valid: {summary['valid_candidates']}/{summary['candidate_count']}",
            flush=True,
        )

        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        clear_static_scene_geometry_cache()

    combined_summary_path = output_root / "combined_summary.json"
    combined_summary_path.write_text(
        json.dumps(
            {
                "model_path": str(model_path),
                "timestamp": datetime.now().isoformat(),
                "scenes": scene_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    zip_path = Path(args.zip_path) if args.zip_path else (PROJECT_ROOT / "inference_export.zip")
    print(f"\nCreating zip archive: {zip_path}", flush=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_root.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(output_root.parent)
                zf.write(file_path, arcname)
    print(f"Zip archive created: {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n" + "=" * 60)
    print("ALL SCENES COMPLETE")
    print("=" * 60)
    for s in scene_summaries:
        print(
            f"  {s['scene_name']}: best={s['best_num_buildings']} buildings, "
            f"quality={s['best_quality']:.4f}, "
            f"valid={s['valid_candidates']}/{s['candidate_count']}"
        )
    print(f"\nOutput directory: {output_root}")
    print(f"Zip archive: {zip_path}")


if __name__ == "__main__":
    main()
