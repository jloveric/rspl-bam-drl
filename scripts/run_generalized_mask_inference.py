#!/usr/bin/env python3
"""
Run one trained model across all generalized masked scenes.

This script sweeps the ``scene_mask_*`` scenarios, runs a fixed number of
inference candidates for each scene, and summarizes:
1. The best layout found on each masked scenario.
2. How often the best placement count is achieved across all inference attempts.
3. The overall best masked-scene result across the full sweep.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_local_inference import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CANDIDATE_COUNT,
    DEFAULT_GREEDY_PROBABILITY,
    DEFAULT_MAX_BATCH_STEPS,
    DEFAULT_POLICY_OBSERVATION_MODE,
    InferenceRequest,
    guess_run_dir,
    load_training_config,
    resolve_device,
    resolve_model_path,
    resolve_project_path,
    resolve_top_k_count,
    run_inference,
)


DEFAULT_SCENE_GLOB = "scene_mask_*"
DEFAULT_TOP_K = 1


@dataclass(frozen=True)
class MaskedSweepRequest:
    """Resolved configuration for a generalized masked-scene inference sweep."""

    model_path: Path
    output_dir: Path
    scene_paths: List[Path]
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


def _scene_sort_key(scene_path: Path) -> Tuple[int, str]:
    """Sort masked scenes by numeric suffix when available."""
    match = re.search(r"(\d+)$", scene_path.parent.name)
    if match is not None:
        return int(match.group(1)), scene_path.parent.name
    return sys.maxsize, scene_path.parent.name


def discover_masked_scene_paths(
    scenes_dir: Path,
    *,
    scene_glob: str = DEFAULT_SCENE_GLOB,
    max_scenes: Optional[int] = None,
) -> List[Path]:
    """Discover masked-scene YAML files under the requested scene directory."""
    if not scenes_dir.exists():
        raise FileNotFoundError(f"Scenes directory not found: {scenes_dir}")
    if not scenes_dir.is_dir():
        raise ValueError(f"Scenes path is not a directory: {scenes_dir}")
    if max_scenes is not None and max_scenes <= 0:
        raise ValueError("--max-scenes must be >= 1 when provided")

    discovered_paths: List[Path] = []
    for candidate in scenes_dir.glob(scene_glob):
        scene_path = candidate / "scene.yaml" if candidate.is_dir() else candidate
        if scene_path.name == "scene.yaml" and scene_path.exists():
            discovered_paths.append(scene_path.resolve())

    unique_paths = sorted(set(discovered_paths), key=_scene_sort_key)
    if max_scenes is not None:
        return unique_paths[:max_scenes]
    return unique_paths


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


def compute_best_result_hit_stats(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Compute optimal-count hit rate plus exact-layout repeat as a secondary metric."""
    has_precomputed_best = (
        "best_result_hit_count" in summary
        and "best_result_hit_rate" in summary
        and "best_result_valid_only_hit_rate" in summary
    )
    has_precomputed_exact = (
        "exact_best_layout_hit_count" in summary
        and "exact_best_layout_hit_rate" in summary
        and "exact_best_layout_valid_only_hit_rate" in summary
    )

    candidate_count = int(summary["candidate_layouts"])
    valid_results = summary.get("valid_results", [])
    best_num_buildings = summary.get("best_num_buildings")
    best_layout = summary.get("best_layout")
    if not has_precomputed_best and (best_num_buildings is None or not valid_results):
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

    valid_count = max(len(valid_results), 1)
    if has_precomputed_best:
        optimal_hit_count = int(summary.get("best_result_hit_count", 0))
        best_result_hit_rate = float(summary.get("best_result_hit_rate", 0.0))
        best_result_valid_only_hit_rate = float(
            summary.get("best_result_valid_only_hit_rate", 0.0)
        )
        best_result_match_basis = str(
            summary.get("best_result_match_basis", "best_num_buildings")
        )
    else:
        optimal_hit_count = sum(
            1
            for result in valid_results
            if int(result["num_buildings"]) == int(best_num_buildings)
        )
        best_result_hit_rate = float(optimal_hit_count / max(candidate_count, 1))
        best_result_valid_only_hit_rate = float(optimal_hit_count / valid_count)
        best_result_match_basis = "best_num_buildings"

    if has_precomputed_exact:
        exact_layout_hit_count = int(summary.get("exact_best_layout_hit_count", 0))
        exact_best_layout_hit_rate = float(summary.get("exact_best_layout_hit_rate", 0.0))
        exact_best_layout_valid_only_hit_rate = float(
            summary.get("exact_best_layout_valid_only_hit_rate", 0.0)
        )
    else:
        exact_layout_hit_count = 0
        valid_results_with_layouts = [
            result for result in valid_results if isinstance(result.get("buildings"), list)
        ]
        if best_layout is not None and valid_results_with_layouts:
            best_layout_key = canonicalize_layout(best_layout)
            exact_layout_hit_count = sum(
                1
                for result in valid_results_with_layouts
                if canonicalize_layout(result["buildings"]) == best_layout_key
            )
        exact_best_layout_hit_rate = float(exact_layout_hit_count / max(candidate_count, 1))
        exact_best_layout_valid_only_hit_rate = float(exact_layout_hit_count / valid_count)

    return {
        "best_result_hit_count": int(optimal_hit_count),
        "best_result_hit_rate": best_result_hit_rate,
        "best_result_valid_only_hit_rate": best_result_valid_only_hit_rate,
        "best_result_match_basis": best_result_match_basis,
        "exact_best_layout_hit_count": int(exact_layout_hit_count),
        "exact_best_layout_hit_rate": exact_best_layout_hit_rate,
        "exact_best_layout_valid_only_hit_rate": exact_best_layout_valid_only_hit_rate,
        "exact_best_layout_match_basis": str(
            summary.get("exact_best_layout_match_basis", "exact_normalized_layout")
        ),
    }


def build_scenario_summary(
    *,
    scene_path: Path,
    inference_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract the masked-sweep metrics from one single-scene inference summary."""
    hit_stats = compute_best_result_hit_stats(inference_summary)
    best_layout_coordinates_path = inference_summary.get("best_layout_coordinates_path")
    legacy_best_layout = (
        inference_summary.get("best_layout")
        if best_layout_coordinates_path is None
        else None
    )
    return {
        "scene_name": str(inference_summary["scene_name"]),
        "scene_path": str(scene_path),
        "candidate_layouts": int(inference_summary["candidate_layouts"]),
        "valid_candidate_layouts": int(inference_summary["valid_candidate_layouts"]),
        "rejected_candidate_layouts": int(inference_summary["rejected_candidate_layouts"]),
        "best_quality": (
            float(inference_summary["best_quality"])
            if inference_summary["best_quality"] is not None
            else None
        ),
        "best_num_buildings": (
            int(inference_summary["best_num_buildings"])
            if inference_summary["best_num_buildings"] is not None
            else None
        ),
        "best_layout_episode": (
            int(inference_summary["best_layout_episode"])
            if inference_summary["best_layout_episode"] is not None
            else None
        ),
        "best_layout_coordinates_path": best_layout_coordinates_path,
        "best_layout": legacy_best_layout,
        "best_details": inference_summary.get("best_details"),
        "scene_constraints": inference_summary.get("scene_constraints"),
        "best_layout_path": inference_summary.get("best_layout_path"),
        "summary_path": inference_summary.get("summary_path"),
        "greedy_probability": float(inference_summary.get("greedy_probability", 0.0)),
        "average_inference_time_per_candidate_seconds": float(
            inference_summary.get("average_inference_time_per_candidate_seconds", 0.0)
        ),
        "elapsed_time_seconds": float(inference_summary.get("elapsed_time_seconds", 0.0)),
        "policy_observation_mode": inference_summary.get("policy_observation_mode"),
        "max_observation_dim": inference_summary.get("max_observation_dim"),
        **hit_stats,
    }


def _scenario_rank_key(result: Dict[str, Any]) -> Tuple[float, int, float, str]:
    """Rank stronger masked-scene outcomes first."""
    num_buildings = (
        int(result["best_num_buildings"])
        if result["best_num_buildings"] is not None
        else -1
    )
    quality = (
        float(result["best_quality"])
        if result["best_quality"] is not None
        else float("-inf")
    )
    hit_rate = float(result["best_result_hit_rate"])
    return (-num_buildings, -quality, -hit_rate, str(result["scene_name"]))


def select_overall_best_scenario(
    scenario_summaries: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Select the strongest masked-scene result across the full sweep."""
    ranked = [
        summary
        for summary in scenario_summaries
        if summary.get("best_quality") is not None
    ]
    if not ranked:
        return None
    return sorted(ranked, key=_scenario_rank_key)[0]


def _format_float(value: Optional[float], *, digits: int = 4) -> str:
    """Format an optional float for Markdown tables."""
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def _format_percent(value: Optional[float], *, digits: int = 2) -> str:
    """Format an optional ratio as a percentage string."""
    if value is None:
        return "-"
    return f"{100.0 * float(value):.{digits}f}%"


def load_best_layout_coordinates(
    coordinates_path: Optional[str],
    *,
    fallback_layout: Optional[Sequence[Sequence[float]]] = None,
) -> Optional[List[List[float]]]:
    """Load the dedicated best-layout coordinate JSON when available."""
    if coordinates_path:
        path = Path(coordinates_path)
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            layout = payload.get("layout_coordinates")
            if isinstance(layout, list):
                return layout
    if fallback_layout is None:
        return None
    return [list(building) for building in fallback_layout]


def render_layout_centers_table(layout: Optional[Sequence[Sequence[float]]]) -> str:
    """Render one layout into a Markdown table of building center coordinates."""
    lines = [
        "| # | Center X | Center Y |",
        "|---|----------|----------|",
    ]
    if not layout:
        lines.append("| - | - | - |")
        return "\n".join(lines)

    for building_idx, building in enumerate(layout, start=1):
        lines.append(
            f"| {building_idx} | {int(building[0])} | {int(building[1])} |"
        )
    return "\n".join(lines)


def build_markdown_report(summary: Dict[str, Any]) -> str:
    """Create the Markdown experiment report requested by the user."""
    lines = [
        "# Generalized Masked Inference Report",
        "",
        "## Overview",
        "",
        f"- Model: `{summary['model_path']}`",
        f"- Scenes evaluated: {summary['scene_count']}",
        f"- Inferences per scene: {summary['candidate_count_per_scene']}",
        f"- Greedy probability: {summary['greedy_probability']:.2f}",
        f"- Device: `{summary['device']}`",
        f"- Ranking metric: `{summary['ranking_metric']}`",
        f"- Best-placement hit rate basis: `{summary['best_result_match_basis']}`",
        f"- Exact-layout repeat basis: `{summary['exact_best_layout_match_basis']}`",
        "",
        "## Scene Summary",
        "",
        "| Scene | Best Placements | Best Quality | Best-Placement Hit Rate | Greedy Probability | Avg Time / Round (s) | Render |",
        "|------|----------------:|-------------:|------------------------:|-------------------:|---------------------:|--------|",
    ]

    for scenario in summary["scenario_results"]:
        render_path = scenario["best_layout_path"] or "-"
        lines.append(
            "| "
            f"{scenario['scene_name']} | "
            f"{scenario['best_num_buildings'] if scenario['best_num_buildings'] is not None else '-'} | "
            f"{_format_float(scenario['best_quality'])} | "
            f"{_format_percent(scenario['best_result_hit_rate'])} | "
            f"{scenario['greedy_probability']:.2f} | "
            f"{_format_float(scenario['average_inference_time_per_candidate_seconds'], digits=2)} | "
            f"`{render_path}` |"
        )

    overall_best = summary.get("overall_best_scenario")
    lines.extend(
        [
            "",
            "## Overall Best",
            "",
        ]
    )
    if overall_best is None:
        lines.append("No valid result was found across the masked-scene sweep.")
    else:
        lines.extend(
            [
                f"- Scene: `{overall_best['scene_name']}`",
                f"- Best placements: {overall_best['best_num_buildings']}",
                f"- Best quality: {_format_float(overall_best['best_quality'])}",
                f"- Best-placement hit rate: {_format_percent(overall_best['best_result_hit_rate'])}",
                f"- Exact-layout repeat rate: {_format_percent(overall_best['exact_best_layout_hit_rate'])}",
                f"- Best-layout coordinates JSON: `{overall_best.get('best_layout_coordinates_path') or '-'}`",
                f"- Greedy probability: {overall_best['greedy_probability']:.2f}",
                f"- Average time per round: {_format_float(overall_best['average_inference_time_per_candidate_seconds'], digits=2)} s",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Scene Best Layout Coordinates",
            "",
        ]
    )
    for scenario in summary["scenario_results"]:
        best_layout_coordinates = load_best_layout_coordinates(
            scenario.get("best_layout_coordinates_path"),
            fallback_layout=scenario.get("best_layout"),
        )
        lines.extend(
            [
                f"### {scenario['scene_name']}",
                "",
                f"- Render: `{scenario['best_layout_path']}`",
                f"- Per-scene summary: `{scenario['summary_path']}`",
                f"- Best-layout coordinates JSON: `{scenario.get('best_layout_coordinates_path') or '-'}`",
                f"- Best placements: {scenario['best_num_buildings'] if scenario['best_num_buildings'] is not None else '-'}",
                f"- Best quality: {_format_float(scenario['best_quality'])}",
                f"- Best-placement hit rate: {_format_percent(scenario['best_result_hit_rate'])}",
                f"- Exact-layout repeat rate: {_format_percent(scenario['exact_best_layout_hit_rate'])}",
                f"- Greedy probability: {scenario['greedy_probability']:.2f}",
                f"- Average time per round: {_format_float(scenario['average_inference_time_per_candidate_seconds'], digits=2)} s",
                "",
                render_layout_centers_table(best_layout_coordinates),
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def build_inference_request(
    request: MaskedSweepRequest,
    *,
    scene_path: Path,
) -> InferenceRequest:
    """Build the single-scene inference request used by the batched runner."""
    return InferenceRequest(
        model_path=request.model_path,
        scene_path=scene_path,
        output_dir=request.output_dir / scene_path.parent.name,
        candidate_count=request.candidate_count,
        top_k=request.top_k,
        batch_size=request.batch_size,
        seed=request.seed,
        deterministic=request.deterministic,
        greedy_probability=request.greedy_probability,
        device=request.device,
        policy_observation_mode=request.policy_observation_mode,
        max_observation_dim=request.max_observation_dim,
        use_shadow_projection=request.use_shadow_projection,
        max_batch_steps=request.max_batch_steps,
    )


def run_masked_generalization_sweep(request: MaskedSweepRequest) -> Dict[str, Any]:
    """Run the trained model across all discovered masked scenes."""
    request.output_dir.mkdir(parents=True, exist_ok=True)
    scenario_summaries: List[Dict[str, Any]] = []

    print("=" * 70, flush=True)
    print("GENERALIZED MASKED INFERENCE SWEEP", flush=True)
    print("=" * 70, flush=True)
    print(f"Model: {request.model_path}", flush=True)
    print(f"Scenes: {len(request.scene_paths)}", flush=True)
    print(f"Candidates per scene: {request.candidate_count}", flush=True)
    print(f"Batch size: {request.batch_size}", flush=True)
    print(f"Top-K saved per scene: {request.top_k}", flush=True)
    print(f"Device: {request.device}", flush=True)
    print(f"Deterministic policy: {request.deterministic}", flush=True)
    print(f"Greedy probability: {request.greedy_probability:.2f}", flush=True)
    print(f"Output: {request.output_dir}", flush=True)
    print("=" * 70, flush=True)

    for scene_idx, scene_path in enumerate(request.scene_paths, start=1):
        print(
            f"\n[{scene_idx}/{len(request.scene_paths)}] Running masked scenario "
            f"{scene_path.parent.name}",
            flush=True,
        )
        inference_request = build_inference_request(request, scene_path=scene_path)
        inference_summary = run_inference(inference_request)
        scenario_summary = build_scenario_summary(
            scene_path=scene_path,
            inference_summary=inference_summary,
        )
        scenario_summaries.append(scenario_summary)
        best_quality_value = scenario_summary["best_quality"]
        best_quality_text = (
            f"{best_quality_value:.4f}"
            if best_quality_value is not None
            else "None"
        )
        print(
            f"[{scene_idx}/{len(request.scene_paths)}] {scenario_summary['scene_name']}: "
            f"best_buildings={scenario_summary['best_num_buildings']} "
            f"best_quality={best_quality_text} "
            f"optimal_hit_rate={scenario_summary['best_result_hit_rate']:.2%} "
            f"greedy_probability={scenario_summary['greedy_probability']:.2f} "
            f"avg_time={scenario_summary['average_inference_time_per_candidate_seconds']:.2f}s "
            f"({scenario_summary['best_result_hit_count']}/"
            f"{scenario_summary['candidate_layouts']})",
            flush=True,
        )

    overall_best = select_overall_best_scenario(scenario_summaries)
    resolved_policy_observation_mode = (
        scenario_summaries[0]["policy_observation_mode"]
        if scenario_summaries
        else request.policy_observation_mode
    )
    resolved_max_observation_dim = (
        scenario_summaries[0]["max_observation_dim"]
        if scenario_summaries
        else request.max_observation_dim
    )
    summary = {
        "model_path": str(request.model_path),
        "output_dir": str(request.output_dir),
        "scene_count": len(request.scene_paths),
        "scene_paths": [str(scene_path) for scene_path in request.scene_paths],
        "candidate_count_per_scene": request.candidate_count,
        "top_k_per_scene": request.top_k,
        "batch_size": request.batch_size,
        "seed": request.seed,
        "deterministic_policy": request.deterministic,
        "greedy_probability": request.greedy_probability,
        "device": request.device,
        "requested_policy_observation_mode": request.policy_observation_mode,
        "requested_max_observation_dim": request.max_observation_dim,
        "policy_observation_mode": resolved_policy_observation_mode,
        "max_observation_dim": resolved_max_observation_dim,
        "use_shadow_projection": request.use_shadow_projection,
        "ranking_metric": "num_buildings_desc_then_quality_desc",
        "best_result_match_basis": "best_num_buildings",
        "exact_best_layout_match_basis": "exact_normalized_layout",
        "overall_best_scenario": overall_best,
        "scenario_results": scenario_summaries,
        "timestamp": datetime.now().isoformat(),
    }

    summary_path = request.output_dir / "masked_generalization_summary.json"
    report_path = request.output_dir / "masked_generalization_report.md"
    summary["summary_path"] = str(summary_path)
    summary["report_path"] = str(report_path)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    report_text = build_markdown_report(summary)
    report_path.write_text(report_text, encoding="utf-8")

    print("\n" + "=" * 70, flush=True)
    print("MASKED SWEEP SUMMARY", flush=True)
    print("=" * 70, flush=True)
    if overall_best is None:
        print("No valid best result was found across the masked-scene sweep.", flush=True)
    else:
        print(
            f"Overall best: {overall_best['scene_name']} | "
            f"Buildings={overall_best['best_num_buildings']} | "
            f"Quality={overall_best['best_quality']:.4f} | "
            f"Optimal hit rate={overall_best['best_result_hit_rate']:.2%} | "
            f"Exact-layout repeat={overall_best['exact_best_layout_hit_rate']:.2%} | "
            f"Greedy probability={overall_best['greedy_probability']:.2f} | "
            f"Avg time={overall_best['average_inference_time_per_candidate_seconds']:.2f}s "
            f"({overall_best['best_result_hit_count']}/"
            f"{overall_best['candidate_layouts']})",
            flush=True,
        )
    print(f"MASKED_SWEEP_SUMMARY={summary_path}", flush=True)
    print(f"MASKED_SWEEP_REPORT={report_path}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the generalized masked-scene sweep."""
    parser = argparse.ArgumentParser(
        description=(
            "Run one trained model across all generalized masked scenarios and "
            "report optimal-placement hit rates after repeated inference"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_generalized_mask_inference.py \\
      --model results/scene1_train_20260329_041809/best_model.zip

  python scripts/run_generalized_mask_inference.py \\
      --model results/scene1_train_20260329_041809 \\
      --candidate-count 100 \\
      --batch-size 20 \\
      --top-k 1
        """,
    )
    parser.add_argument("--model", type=str, default=None, help="Path to a .zip checkpoint or run directory")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Directory containing best_model.zip (or a single .zip checkpoint)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Root directory to save per-scene outputs and aggregate summary JSON",
    )
    parser.add_argument(
        "--scenes-dir",
        type=str,
        default="scenes",
        help="Directory that contains masked scene folders (default: scenes)",
    )
    parser.add_argument(
        "--scene-glob",
        type=str,
        default=DEFAULT_SCENE_GLOB,
        help=f"Glob used to discover masked scenes (default: {DEFAULT_SCENE_GLOB})",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of discovered masked scenes (for smoke tests)",
    )
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=DEFAULT_CANDIDATE_COUNT,
        help=f"Number of inference attempts per scene (default: {DEFAULT_CANDIDATE_COUNT})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top layouts to save per scene (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Candidate batch size for one VecEnv pass (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed used for every scene sweep (default: 42)",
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
            "Probability of greedy (deterministic) action selection during inference; "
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


def build_request(args: argparse.Namespace) -> MaskedSweepRequest:
    """Resolve CLI arguments into a validated masked-sweep request."""
    model_path = resolve_model_path(args.model, args.model_dir)
    training_config = load_training_config(model_path)
    scenes_dir = resolve_project_path(args.scenes_dir)
    scene_paths = discover_masked_scene_paths(
        scenes_dir,
        scene_glob=str(args.scene_glob),
        max_scenes=args.max_scenes,
    )
    if not scene_paths:
        raise FileNotFoundError(
            f"No masked scenes matching `{args.scene_glob}` were found under {scenes_dir}"
        )

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be >= 1")
    if args.max_batch_steps <= 0:
        raise ValueError("--max-batch-steps must be >= 1")
    if not 0.0 <= float(args.greedy_probability) <= 1.0:
        raise ValueError("--greedy-probability must be between 0.0 and 1.0")

    candidate_count = int(args.candidate_count)
    top_k = resolve_top_k_count(candidate_count, int(args.top_k))
    batch_size = min(int(args.batch_size), candidate_count)
    device = resolve_device(str(args.device))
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

    if args.output_dir is not None:
        output_dir = resolve_project_path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = guess_run_dir(model_path) / f"masked_generalization_{timestamp}"

    return MaskedSweepRequest(
        model_path=model_path,
        output_dir=output_dir,
        scene_paths=scene_paths,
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


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    request = build_request(args)
    run_masked_generalization_sweep(request)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
