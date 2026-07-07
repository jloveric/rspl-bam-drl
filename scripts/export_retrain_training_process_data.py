#!/usr/bin/env python3
"""Export detailed training-process data for the 400x400 empty-scene retrain."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


DEFAULT_RUN_ROOT = Path(
    "results/review_supplement_20260522/scene1_400_empty_retrain_20260525"
)
DEFAULT_RUN_DIR = DEFAULT_RUN_ROOT / "train_output"

CUSTOM_PREFIXES = ("buildings/", "progress/", "training/")
STANDARD_RL_PREFIXES = ("rollout/", "train/", "time/")
EXPECTED_CUSTOM_TAGS = [
    "buildings/per_episode",
    "buildings/best",
    "buildings/curriculum_target",
    "buildings/mean_100",
    "progress/curriculum_pct",
    "progress/best_pct",
    "progress/near_target_curriculum_pct",
    "progress/near_target_best_pct",
    "progress/curriculum_stagnation",
    "training/entropy_coef",
    "training/plateau_rescue_active",
]
EXPECTED_STANDARD_RL_TAGS = [
    "rollout/ep_rew_mean",
    "rollout/ep_len_mean",
    "time/fps",
    "time/iterations",
    "time/total_timesteps",
    "train/loss",
    "train/policy_gradient_loss",
    "train/value_loss",
    "train/entropy_loss",
    "train/approx_kl",
    "train/clip_fraction",
    "train/clip_range",
    "train/explained_variance",
    "train/learning_rate",
]
PLOT_COLORS = ["#7F8F84", "#8A9199", "#B7A99A", "#B88C8C", "#6F7D8C"]


def make_curve_plot_specs() -> List[Dict[str, Any]]:
    return [
        {
            "filename": "ppo_loss_curves.png",
            "title": "PPO Loss Curves",
            "tags": ["train/loss", "train/value_loss"],
            "yscale": "log",
        },
        {
            "filename": "ppo_policy_diagnostics.png",
            "title": "PPO Policy Diagnostics",
            "tags": [
                "train/policy_gradient_loss",
                "train/entropy_loss",
                "train/approx_kl",
                "train/clip_fraction",
                "train/explained_variance",
            ],
        },
        {
            "filename": "rollout_metrics.png",
            "title": "Rollout Metrics",
            "tags": ["rollout/ep_rew_mean", "rollout/ep_len_mean", "time/fps"],
        },
        {
            "filename": "custom_building_progress.png",
            "title": "Building Progress",
            "tags": [
                "buildings/per_episode",
                "buildings/mean_100",
                "buildings/best",
                "buildings/curriculum_target",
            ],
        },
        {
            "filename": "curriculum_progress.png",
            "title": "Curriculum Progress",
            "tags": [
                "progress/curriculum_pct",
                "progress/best_pct",
                "progress/curriculum_stagnation",
                "training/entropy_coef",
            ],
        },
        {
            "filename": "stdout_time_progress.png",
            "title": "Stdout Time Progress",
            "tags": ["time/total_timesteps", "time/iterations", "time/time_elapsed"],
        },
    ]


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def jsonish(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.dumps(value, ensure_ascii=False)


def flatten_mapping(
    data: Mapping[str, Any],
    *,
    prefix: str = "",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key in sorted(data):
        value = data[key]
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            rows.extend(flatten_mapping(value, prefix=full_key))
        else:
            rows.append({"key": full_key, "value": jsonish(value)})
    return rows


def normalize_history_rows(raw: Mapping[str, Any]) -> List[Dict[str, Any]]:
    history = raw.get("history")
    if not isinstance(history, list):
        return []
    return [dict(row) for row in history if isinstance(row, Mapping)]


def ordered_fieldnames(rows: Sequence[Mapping[str, Any]], priority: Sequence[str]) -> List[str]:
    fields = set()
    for row in rows:
        fields.update(row.keys())
    ordered = [field for field in priority if field in fields]
    ordered.extend(sorted(fields.difference(ordered)))
    return ordered


def categorize_tag(tag: str) -> str:
    if tag.startswith(CUSTOM_PREFIXES):
        return "custom"
    if tag.startswith(STANDARD_RL_PREFIXES):
        return "standard_rl"
    return "other"


def safe_tag_filename(tag: str) -> str:
    safe = []
    for char in tag:
        if char.isalnum() or char in ("-", "_", "."):
            safe.append(char)
        else:
            safe.append("__")
    return "".join(safe).strip("_") or "scalar"


def summarize_scalar_rows(tag: str, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "tag": tag,
            "category": categorize_tag(tag),
            "count": 0,
        }
    sorted_rows = sorted(rows, key=lambda row: (int(row["step"]), float(row["wall_time"])))
    values = [float(row["value"]) for row in sorted_rows]
    steps = [int(row["step"]) for row in sorted_rows]
    wall_times = [float(row["wall_time"]) for row in sorted_rows]
    return {
        "tag": tag,
        "category": categorize_tag(tag),
        "count": len(sorted_rows),
        "first_step": steps[0],
        "last_step": steps[-1],
        "first_wall_time": wall_times[0],
        "last_wall_time": wall_times[-1],
        "first_value": values[0],
        "last_value": values[-1],
        "min_value": min(values),
        "max_value": max(values),
        "mean_value": statistics.fmean(values),
    }


def parse_float(value: str) -> Optional[float]:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def parse_stdout_table_rows(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    current_table: List[str] = []
    table_index = 0

    def flush_table(table_lines: Sequence[str]) -> None:
        nonlocal table_index
        if not table_lines:
            return
        table_index += 1
        category: Optional[str] = None
        table_rows: List[Dict[str, Any]] = []
        table_step: Optional[int] = None

        for line in table_lines:
            parts = [part.strip() for part in line.strip().strip("|").split("|")]
            if len(parts) < 2:
                continue
            key, raw_value = parts[0], parts[1]
            if not key:
                continue
            if key.endswith("/") and not raw_value:
                category = key.rstrip("/")
                continue
            if category is None or not raw_value:
                continue
            numeric_value = parse_float(raw_value)
            if numeric_value is None:
                continue
            tag = f"{category}/{key}"
            row = {
                "table_index": table_index,
                "category": category,
                "tag": tag,
                "key": key,
                "raw_value": raw_value,
                "value": numeric_value,
                "step": None,
            }
            table_rows.append(row)
            if tag == "time/total_timesteps":
                table_step = int(numeric_value)

        for row in table_rows:
            row["step"] = table_step
        rows.extend(table_rows)

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            current_table.append(stripped)
            continue
        if current_table:
            flush_table(current_table)
            current_table = []

    if current_table:
        flush_table(current_table)

    return rows


def summarize_stdout_rows(tag: str, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "tag": tag,
            "category": categorize_tag(tag),
            "count": 0,
        }
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            -1 if row.get("step") is None else int(row["step"]),
            int(row["table_index"]),
        ),
    )
    values = [float(row["value"]) for row in sorted_rows]
    steps = [row.get("step") for row in sorted_rows if row.get("step") is not None]
    return {
        "tag": tag,
        "category": categorize_tag(tag),
        "count": len(sorted_rows),
        "first_step": steps[0] if steps else None,
        "last_step": steps[-1] if steps else None,
        "first_value": values[0],
        "last_value": values[-1],
        "min_value": min(values),
        "max_value": max(values),
        "mean_value": statistics.fmean(values),
    }


def find_tensorboard_event_files(run_dir: Path) -> List[Path]:
    tensorboard_dir = run_dir / "tensorboard"
    if tensorboard_dir.exists():
        return sorted(tensorboard_dir.rglob("events.out.tfevents*"))
    return sorted(run_dir.rglob("events.out.tfevents*"))


def export_tensorboard_scalars(run_dir: Path, output_dir: Path) -> Dict[str, Any]:
    event_files = find_tensorboard_event_files(run_dir)
    if not event_files:
        return {
            "status": "missing_event_files",
            "event_files": [],
            "tag_count": 0,
            "scalar_count": 0,
            "tag_summaries": [],
        }

    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as exc:
        return {
            "status": "tensorboard_import_failed",
            "error": str(exc),
            "event_files": [str(path) for path in event_files],
            "tag_count": 0,
            "scalar_count": 0,
            "tag_summaries": [],
        }

    scalar_rows: List[Dict[str, Any]] = []
    rows_by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen = set()
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file))
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            for event in accumulator.Scalars(tag):
                dedupe_key = (tag, int(event.step), float(event.wall_time), float(event.value))
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                row = {
                    "tag": tag,
                    "category": categorize_tag(tag),
                    "step": int(event.step),
                    "wall_time": float(event.wall_time),
                    "value": float(event.value),
                    "source_file": str(event_file),
                }
                scalar_rows.append(row)
                rows_by_tag[tag].append(row)

    scalar_rows.sort(key=lambda row: (row["tag"], row["step"], row["wall_time"]))
    long_csv = output_dir / "tensorboard_scalars_long.csv"
    write_csv(
        long_csv,
        ["tag", "category", "step", "wall_time", "value", "source_file"],
        scalar_rows,
    )

    per_tag_dir = output_dir / "tensorboard_scalars_by_tag"
    per_tag_paths: Dict[str, str] = {}
    for tag, tag_rows in sorted(rows_by_tag.items()):
        path = per_tag_dir / f"{safe_tag_filename(tag)}.csv"
        write_csv(path, ["step", "wall_time", "value"], tag_rows)
        per_tag_paths[tag] = str(path)

    tag_summaries = [
        summarize_scalar_rows(tag, tag_rows)
        for tag, tag_rows in sorted(rows_by_tag.items())
    ]
    index_csv = output_dir / "tensorboard_scalar_index.csv"
    write_csv(
        index_csv,
        [
            "tag",
            "category",
            "count",
            "first_step",
            "last_step",
            "first_wall_time",
            "last_wall_time",
            "first_value",
            "last_value",
            "min_value",
            "max_value",
            "mean_value",
        ],
        tag_summaries,
    )

    return {
        "status": "exported",
        "event_files": [str(path) for path in event_files],
        "tag_count": len(rows_by_tag),
        "scalar_count": len(scalar_rows),
        "long_csv": str(long_csv),
        "index_csv": str(index_csv),
        "per_tag_paths": per_tag_paths,
        "tag_summaries": tag_summaries,
    }


def export_episode_history(run_dir: Path, output_dir: Path) -> Dict[str, Any]:
    history_path = run_dir / "episode_history.json"
    raw = read_json(history_path)
    rows = normalize_history_rows(raw)
    if rows:
        fieldnames = ordered_fieldnames(
            rows,
            [
                "episode",
                "buildings",
                "curriculum_target",
                "reward",
                "best_buildings",
                "curriculum_success_pct",
                "best_success_pct",
                "near_target_curriculum_pct",
                "near_target_best_pct",
                "plateau_rescue_active",
            ],
        )
    else:
        fieldnames = ["episode", "buildings", "curriculum_target"]
    history_csv = output_dir / "episode_history.csv"
    write_csv(history_csv, fieldnames, rows)
    metadata_rows = flatten_mapping({k: v for k, v in raw.items() if k != "history"})
    metadata_csv = output_dir / "episode_history_metadata.csv"
    write_csv(metadata_csv, ["key", "value"], metadata_rows)
    return {
        "source": str(history_path),
        "row_count": len(rows),
        "csv": str(history_csv),
        "metadata_csv": str(metadata_csv),
    }


def export_stdout_tables(run_root: Path, output_dir: Path) -> Dict[str, Any]:
    log_path = run_root / "train_stdout.log"
    if not log_path.exists():
        stdout_csv = output_dir / "stdout_metrics.csv"
        index_csv = output_dir / "stdout_metric_index.csv"
        write_csv(
            stdout_csv,
            ["table_index", "step", "category", "tag", "key", "raw_value", "value"],
            [],
        )
        write_csv(
            index_csv,
            [
                "tag",
                "category",
                "count",
                "first_step",
                "last_step",
                "first_value",
                "last_value",
                "min_value",
                "max_value",
                "mean_value",
            ],
            [],
        )
        return {
            "source": str(log_path),
            "exists": False,
            "row_count": 0,
            "tag_count": 0,
            "csv": str(stdout_csv),
            "index_csv": str(index_csv),
            "tag_summaries": [],
        }

    rows = parse_stdout_table_rows(log_path.read_text(encoding="utf-8", errors="replace"))
    stdout_csv = output_dir / "stdout_metrics.csv"
    write_csv(
        stdout_csv,
        ["table_index", "step", "category", "tag", "key", "raw_value", "value"],
        rows,
    )

    rows_by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_tag[str(row["tag"])].append(row)
    tag_summaries = [
        summarize_stdout_rows(tag, tag_rows)
        for tag, tag_rows in sorted(rows_by_tag.items())
    ]
    index_csv = output_dir / "stdout_metric_index.csv"
    write_csv(
        index_csv,
        [
            "tag",
            "category",
            "count",
            "first_step",
            "last_step",
            "first_value",
            "last_value",
            "min_value",
            "max_value",
            "mean_value",
        ],
        tag_summaries,
    )
    return {
        "source": str(log_path),
        "exists": True,
        "row_count": len(rows),
        "tag_count": len(rows_by_tag),
        "csv": str(stdout_csv),
        "index_csv": str(index_csv),
        "tag_summaries": tag_summaries,
    }


def read_metric_rows(path: Path, source: str) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            tag = row.get("tag")
            value = row.get("value")
            if not tag or value in (None, ""):
                continue
            try:
                numeric_value = float(value)
            except ValueError:
                continue
            step_value = row.get("step")
            try:
                step = int(float(step_value)) if step_value not in (None, "") else len(rows)
            except ValueError:
                step = len(rows)
            rows.append(
                {
                    "tag": tag,
                    "step": step,
                    "value": numeric_value,
                    "source": source,
                }
            )
    return rows


def collect_curve_rows(
    tensorboard_status: Mapping[str, Any],
    stdout_status: Mapping[str, Any],
) -> Dict[str, List[Dict[str, Any]]]:
    rows_by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tensorboard_csv = tensorboard_status.get("long_csv")
    if tensorboard_csv:
        for row in read_metric_rows(Path(str(tensorboard_csv)), "tensorboard"):
            rows_by_tag[row["tag"]].append(row)

    stdout_csv = stdout_status.get("csv")
    if stdout_csv:
        for row in read_metric_rows(Path(str(stdout_csv)), "stdout"):
            if row["tag"] not in rows_by_tag:
                rows_by_tag[row["tag"]].append(row)

    return {
        tag: sorted(rows, key=lambda row: row["step"])
        for tag, rows in rows_by_tag.items()
    }


def export_curve_plots(
    output_dir: Path,
    tensorboard_status: Mapping[str, Any],
    stdout_status: Mapping[str, Any],
) -> Dict[str, Any]:
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    specs = make_curve_plot_specs()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        manifest = {
            "status": "matplotlib_import_failed",
            "error": str(exc),
            "plot_dir": str(plot_dir),
            "plots": [],
        }
        (plot_dir / "plot_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest

    rows_by_tag = collect_curve_rows(tensorboard_status, stdout_status)
    plots: List[Dict[str, Any]] = []
    for spec in specs:
        present_tags = [tag for tag in spec["tags"] if rows_by_tag.get(tag)]
        if not present_tags:
            plots.append(
                {
                    "filename": spec["filename"],
                    "status": "missing_tags",
                    "tags": spec["tags"],
                    "path": None,
                }
            )
            continue

        fig, axes = plt.subplots(
            len(present_tags),
            1,
            figsize=(8.0, max(2.2, 1.8 * len(present_tags))),
            sharex=True,
            constrained_layout=True,
        )
        if len(present_tags) == 1:
            axes = [axes]
        fig.suptitle(spec["title"], fontsize=12, fontweight="bold")
        for index, (axis, tag) in enumerate(zip(axes, present_tags)):
            tag_rows = rows_by_tag[tag]
            steps = [row["step"] for row in tag_rows]
            values = [row["value"] for row in tag_rows]
            axis.plot(
                steps,
                values,
                color=PLOT_COLORS[index % len(PLOT_COLORS)],
                linewidth=1.5,
            )
            if spec.get("yscale") == "log" and all(value > 0 for value in values):
                axis.set_yscale("log")
            axis.set_ylabel(tag, fontsize=8)
            axis.grid(True, color="#E6E2DC", linewidth=0.6)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        axes[-1].set_xlabel("step")
        fig.patch.set_facecolor("#FFFFFF")
        path = plot_dir / spec["filename"]
        fig.savefig(path, dpi=160)
        plt.close(fig)
        plots.append(
            {
                "filename": spec["filename"],
                "status": "exported",
                "tags": present_tags,
                "path": str(path),
            }
        )

    manifest = {
        "status": "exported",
        "plot_dir": str(plot_dir),
        "plots": plots,
    }
    (plot_dir / "plot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def export_key_value_files(run_root: Path, run_dir: Path, output_dir: Path) -> Dict[str, Any]:
    sources = {
        "training_config": run_dir / "config.json",
        "training_summary": run_dir / "models" / "training_summary.json",
        "launch_manifest": run_root / "launch_manifest.json",
        "launcher_status": run_root / "launcher_status.json",
    }
    exports: Dict[str, Any] = {}
    for name, path in sources.items():
        data = read_json(path)
        rows = flatten_mapping(data)
        csv_path = output_dir / f"{name}_key_values.csv"
        write_csv(csv_path, ["key", "value"], rows)
        exports[name] = {
            "source": str(path),
            "exists": path.exists(),
            "row_count": len(rows),
            "csv": str(csv_path),
        }
    return exports


def make_coverage_rows(
    tensorboard_status: Mapping[str, Any],
    stdout_status: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    tensorboard_counts = {
        summary["tag"]: summary.get("count", 0)
        for summary in tensorboard_status.get("tag_summaries", [])
    }
    stdout_counts = {
        summary["tag"]: summary.get("count", 0)
        for summary in (stdout_status or {}).get("tag_summaries", [])
    }
    rows: List[Dict[str, Any]] = []
    for tag in EXPECTED_CUSTOM_TAGS:
        tensorboard_count = int(tensorboard_counts.get(tag, 0))
        stdout_count = int(stdout_counts.get(tag, 0))
        rows.append(
            {
                "tag": tag,
                "category": "custom",
                "present": tensorboard_count > 0 or stdout_count > 0,
                "count": tensorboard_count + stdout_count,
                "tensorboard_count": tensorboard_count,
                "stdout_count": stdout_count,
            }
        )
    for tag in EXPECTED_STANDARD_RL_TAGS:
        tensorboard_count = int(tensorboard_counts.get(tag, 0))
        stdout_count = int(stdout_counts.get(tag, 0))
        rows.append(
            {
                "tag": tag,
                "category": "standard_rl",
                "present": tensorboard_count > 0 or stdout_count > 0,
                "count": tensorboard_count + stdout_count,
                "tensorboard_count": tensorboard_count,
                "stdout_count": stdout_count,
            }
        )
    return rows


def write_report(
    *,
    run_root: Path,
    run_dir: Path,
    output_dir: Path,
    tensorboard_status: Mapping[str, Any],
    stdout_status: Mapping[str, Any],
    plot_status: Mapping[str, Any],
    episode_status: Mapping[str, Any],
    key_value_exports: Mapping[str, Any],
    coverage_rows: Sequence[Mapping[str, Any]],
) -> Path:
    summary = read_json(run_dir / "models" / "training_summary.json")
    config = read_json(run_dir / "config.json")
    launch_manifest = read_json(run_root / "launch_manifest.json")
    missing_tags = [row["tag"] for row in coverage_rows if not row.get("present")]
    custom_count = sum(
        int(row.get("count", 0))
        for row in coverage_rows
        if row.get("category") == "custom"
    )
    standard_count = sum(
        int(row.get("count", 0))
        for row in coverage_rows
        if row.get("category") == "standard_rl"
    )

    data_files = [
        "`tensorboard_scalars_long.csv`：所有 TensorBoard scalar 的长表，包含 tag、类别、step、wall_time、value 和来源 event file。",
        "`tensorboard_scalar_index.csv`：每个 TensorBoard tag 的 count、first/last、min/max、mean 汇总。",
        "`tensorboard_scalars_by_tag/`：每个 tag 单独一个 CSV，便于后续按需画 loss、reward、KL、clip 等曲线。",
        "`stdout_metrics.csv`：从 `train_stdout.log` 解析出的 SB3 控制台表格，补充 `time/iterations`、`time/total_timesteps` 等未写入 TensorBoard 的训练进度字段。",
        "`stdout_metric_index.csv`：stdout 表格指标的 count、first/last、min/max、mean 汇总。",
        "`episode_history.csv`：训练回调保留的逐 episode 过程数据。",
        "`episode_history_metadata.csv`：episode history 顶层状态和摘要字段。",
        "`training_config_key_values.csv`、`training_summary_key_values.csv`、`launch_manifest_key_values.csv`、`launcher_status_key_values.csv`：配置、摘要和启动信息。",
        "`metric_coverage.csv`：本次需求中的自定义指标和一般 RL 指标是否存在及样本数量。",
    ]
    if plot_status.get("status") != "skipped":
        data_files.append(
            "`plots/`：可选派生 PNG 曲线；原始数据包默认不依赖这些图片。"
        )

    lines = [
        "# 400x400 空场景复跑训练过程数据说明",
        "",
        f"- 导出时间：{datetime.now(timezone.utc).isoformat()}",
        f"- 训练目录：`{run_dir}`",
        f"- 导出目录：`{output_dir}`",
        f"- 当前训练状态：`{summary.get('status', 'unknown')}`",
        f"- 结束原因：`{summary.get('completion_reason', 'unknown')}`",
        f"- 当前/最终 timestep：{summary.get('total_timesteps')} / {summary.get('total_timesteps_target')}",
        f"- 当前/最终 episode 数：{summary.get('total_episodes')}",
        f"- 训练期间最高建筑数：{summary.get('best_buildings')}",
        f"- 旧参考 run：`{launch_manifest.get('reference_run', 'unknown')}`",
        "",
        "## 超参数可比性",
        "",
        f"- 场景：`{config.get('scene')}`",
        f"- 随机种子：`{config.get('seed')}`",
        f"- 学习率：`{config.get('lr')}`",
        f"- 熵系数：`{config.get('ent_coef')}`",
        f"- GAE lambda：`{config.get('gae_lambda')}`",
        f"- PPO epochs：`{config.get('n_epochs')}`",
        f"- rollout：`n_envs={config.get('n_envs')}`, `n_steps={config.get('n_steps')}`, `batch_size={config.get('batch_size')}`",
        f"- 训练预算：`total_timesteps_target={summary.get('total_timesteps_target')}`",
        "",
        "The retraining run used the available experiment-host GPU allocation while keeping PPO, curriculum learning, reward shaping, random seed, scene, and training budget aligned with the reference run.",
        "",
        "## 已导出的数据文件",
        "",
        *(f"- {item}" for item in data_files),
        "",
        "## 指标覆盖",
        "",
        f"- 自定义指标样本数合计：{custom_count}",
        f"- 一般 RL 指标样本数合计：{standard_count}",
        f"- TensorBoard 导出状态：`{tensorboard_status.get('status')}`",
        f"- TensorBoard tag 数：{tensorboard_status.get('tag_count')}",
        f"- TensorBoard scalar 总数：{tensorboard_status.get('scalar_count')}",
        f"- stdout 表格指标行数：{stdout_status.get('row_count')}",
        f"- 曲线图导出状态：`{plot_status.get('status')}`",
        f"- episode history 行数：{episode_status.get('row_count')}",
        "",
    ]
    if missing_tags:
        lines.extend(
            [
                "以下预期 tag 当前尚未出现；如果训练仍在运行，最终导出时会重新检查：",
                "",
            ]
        )
        lines.extend(f"- `{tag}`" for tag in missing_tags)
        lines.append("")
    else:
        lines.extend(["所有预期自定义指标和一般 RL 指标都已经出现。", ""])

    report_path = output_dir / "training_process_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def export_training_process(
    *,
    run_root: Path,
    run_dir: Path,
    output_dir: Path,
    include_plots: bool = False,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_status = export_tensorboard_scalars(run_dir, output_dir)
    stdout_status = export_stdout_tables(run_root, output_dir)
    if include_plots:
        plot_status = export_curve_plots(output_dir, tensorboard_status, stdout_status)
    else:
        plot_status = {"status": "skipped", "plot_dir": str(output_dir / "plots"), "plots": []}
    episode_status = export_episode_history(run_dir, output_dir)
    key_value_exports = export_key_value_files(run_root, run_dir, output_dir)
    coverage_rows = make_coverage_rows(tensorboard_status, stdout_status)
    coverage_csv = output_dir / "metric_coverage.csv"
    write_csv(
        coverage_csv,
        ["tag", "category", "present", "count", "tensorboard_count", "stdout_count"],
        coverage_rows,
    )
    report_path = write_report(
        run_root=run_root,
        run_dir=run_dir,
        output_dir=output_dir,
        tensorboard_status=tensorboard_status,
        stdout_status=stdout_status,
        plot_status=plot_status,
        episode_status=episode_status,
        key_value_exports=key_value_exports,
        coverage_rows=coverage_rows,
    )

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root),
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "tensorboard": tensorboard_status,
        "stdout_tables": stdout_status,
        "plots": plot_status,
        "episode_history": episode_status,
        "key_value_exports": key_value_exports,
        "metric_coverage_csv": str(coverage_csv),
        "report": str(report_path),
    }
    manifest_path = output_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RUN_ROOT / "training_process_export",
    )
    parser.add_argument(
        "--include-plots",
        action="store_true",
        help="Also render derived PNG plots. Disabled by default for raw-data packages.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = export_training_process(
        run_root=args.run_root,
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        include_plots=args.include_plots,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
