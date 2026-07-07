#!/usr/bin/env python3
"""Export available training-process data to CSV for review supplements."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = "results/scene1_train_20260329_041809"
DEFAULT_OUTPUT_DIR = "results/review_supplement_20260522/training_process"


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def normalize_history(raw_history: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the retained per-episode history rows."""
    history = raw_history.get("history")
    if isinstance(history, list):
        return [row for row in history if isinstance(row, dict)]
    return []


def rolling_rate(values: Sequence[int], *, index: int, window: int) -> float:
    start = max(0, index - window + 1)
    subset = values[start : index + 1]
    if not subset:
        return 0.0
    return float(sum(subset) / len(subset))


def build_curriculum_rows(history_rows: Sequence[Dict[str, Any]], *, window: int = 50) -> List[Dict[str, Any]]:
    """Build derived curriculum progress rows from retained episode history."""
    hit_target_flags = [
        int(int(row.get("buildings", 0)) >= int(row.get("curriculum_target", 0)))
        for row in history_rows
    ]
    best_so_far = 0
    rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(history_rows):
        buildings = int(row.get("buildings", 0))
        curriculum_target = int(row.get("curriculum_target", 0))
        best_so_far = max(best_so_far, buildings)
        rows.append(
            {
                "episode": int(row.get("episode", idx + 1)),
                "buildings": buildings,
                "curriculum_target": curriculum_target,
                "curriculum_gap": int(curriculum_target - buildings),
                "hit_curriculum_target": int(buildings >= curriculum_target),
                "best_buildings_so_far_retained_window": best_so_far,
                "rolling_target_success_rate_50": rolling_rate(
                    hit_target_flags,
                    index=idx,
                    window=window,
                ),
            }
        )
    return rows


def flatten_summary(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten scalar summary values into key/value rows."""
    rows: List[Dict[str, Any]] = []
    for key in sorted(summary):
        value = summary[key]
        if isinstance(value, (str, int, float, bool)) or value is None:
            rows.append({"key": key, "value": value})
    return rows


def find_tensorboard_event_files(run_dir: Path) -> List[Path]:
    """Find TensorBoard event files if the original logs were preserved."""
    patterns = ("events.out.tfevents*", "*.tfevents*")
    files: List[Path] = []
    for pattern in patterns:
        files.extend(run_dir.rglob(pattern))
    return sorted(set(files))


def export_tensorboard_scalars_if_available(event_files: Sequence[Path], output_dir: Path) -> Dict[str, Any]:
    """Export TensorBoard scalars when tensorboard is installed and files exist."""
    if not event_files:
        return {
            "status": "missing_original_log",
            "message": "No TensorBoard event files were found in the retained training run.",
            "exported_csvs": [],
        }
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as exc:  # pragma: no cover - depends on optional local package
        return {
            "status": "tensorboard_unavailable",
            "message": f"TensorBoard event files exist, but tensorboard import failed: {exc}",
            "event_files": [str(path) for path in event_files],
            "exported_csvs": [],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    exported: List[str] = []
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file))
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            safe_tag = tag.replace("/", "__").replace(" ", "_")
            rows = [
                {"wall_time": event.wall_time, "step": event.step, "value": event.value}
                for event in accumulator.Scalars(tag)
            ]
            if not rows:
                continue
            csv_path = output_dir / f"tensorboard__{safe_tag}.csv"
            write_csv(csv_path, ["wall_time", "step", "value"], rows)
            exported.append(str(csv_path))
    return {
        "status": "exported",
        "event_files": [str(path) for path in event_files],
        "exported_csvs": exported,
    }


def write_notes(
    *,
    output_dir: Path,
    run_dir: Path,
    summary: Dict[str, Any],
    history_rows: Sequence[Dict[str, Any]],
    tensorboard_status: Dict[str, Any],
) -> Path:
    """Write a review-facing note about what training-process data exists."""
    note_path = output_dir / "training_process_data_notes.md"
    lines = [
        "# 训练过程数据说明",
        "",
        f"- 来源训练目录：`{run_dir}`",
        f"- 训练过程中记录到的最高建筑数量：{summary.get('best_buildings')}",
        f"- 总训练步数：{summary.get('total_timesteps')}",
        f"- 当前保留的 episode 历史行数：{len(history_rows)}",
        f"- TensorBoard/loss 导出状态：`{tensorboard_status['status']}`",
        "",
        "当前保留的训练目录包含 `episode_history.json`、`config.json` 和 "
        "`models/training_summary.json`。因此本实验包能够真实导出课程学习进度、"
        "每个 episode 的建筑数量变化以及训练配置摘要。",
        "",
        "已导出的 CSV 文件含义如下：",
        "",
        "- `episode_history.csv`：训练回调保留下来的逐 episode 记录，包含 episode 编号、"
        "该 episode 结束时的建筑数量以及当时的课程目标。",
        "- `curriculum_progress.csv`：在 `episode_history.csv` 基础上派生的课程学习进度表，"
        "包含是否达到课程目标、距离目标差值、保留窗口内的历史最好值和 50 episode 滚动达成率。",
        "- `training_summary_key_values.csv`：训练结束摘要，包括 `best_buildings=42`、"
        "最终推理结果、训练时间、终止原因等标量字段。",
        "- `training_config_key_values.csv`：训练配置摘要，包括学习率、并行环境数、课程阈值、"
        "窗口大小、奖励 shaping 参数和模型结构设置。",
        "",
    ]
    if tensorboard_status["status"] == "missing_original_log":
        lines.extend(
            [
                "需要特别说明：当前同步得到的训练归档中没有原始 TensorBoard event 文件，"
                "也没有逐步 PPO loss 原始日志。因此本实验包不会重建、插值或猜测 loss 曲线。"
                "论文回复中应如实说明：可恢复的训练过程数据包括课程目标、放置数量、训练配置和训练摘要；"
                "loss 曲线因原始日志未保留而不可恢复。",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "已从保留的 TensorBoard event 文件导出 scalar CSV。若论文需要 loss 曲线，"
                "应以这些 CSV 作为唯一来源。",
                "",
            ]
        )
    note_path.write_text("\n".join(lines), encoding="utf-8")
    return note_path


def write_curriculum_method_note(output_dir: Path) -> Path:
    """Write a paper-facing curriculum-learning method note."""
    note_path = output_dir / "curriculum_learning_method.md"
    lines = [
        "# 基于目标建筑数量的课程学习机制",
        "",
        "## 问题定义",
        "",
        "给定场景 \\(s\\)，策略在每个时间步从当前合法动作集合中选择一个建筑放置动作。"
        "动作可写为 \\(a_t=(x_t,y_t,r_t)\\)，其中 \\((x_t,y_t)\\) 是建筑中心位置，"
        "\\(r_t\\) 是旋转角。环境根据场地边界、障碍物、建筑间距和日照约束生成动作掩码 "
        "\\(M_s(h_t)\\)，其中 \\(h_t=\\{a_1,\\ldots,a_{t-1}\\}\\) 表示当前已经放置的建筑序列。"
        "策略只能在 \\(M_s(h_t)=1\\) 的动作中采样，因此课程学习改变的是训练目标难度，"
        "而不是放宽几何或日照约束。",
        "",
        "一个 episode 结束后得到建筑数量 \\(N_i\\)。如果第 \\(i\\) 个 episode 的课程目标为 "
        "\\(c_i\\)，则课程成功指示函数定义为：",
        "",
        "$$",
        "\\mathbb{I}_i(c_i)=\\mathbf{1}[N_i\\ge c_i].",
        "$$",
        "",
        "也就是说，只有实际放置建筑数量不小于当前目标时，才认为该 episode 对当前课程阶段是成功的。",
        "",
        "## 课程推进规则",
        "",
        "训练从较低的目标建筑数开始。设最近窗口大小为 \\(W\\)，推进阈值为 \\(\\tau\\)，"
        "第 \\(i\\) 个 episode 后的窗口成功率为：",
        "",
        "$$",
        "\\rho_i(c_i)=\\frac{1}{W}\\sum_{j=i-W+1}^{i}\\mathbf{1}[N_j\\ge c_i].",
        "$$",
        "",
        "当最近窗口中成功率达到阈值时，课程目标提高一个阶段：",
        "",
        "$$",
        "c_{i+1}=\\min(c_i+\\Delta c, c_{\\max}),\\quad \\text{if }\\rho_i(c_i)\\ge \\tau.",
        "$$",
        "",
        "否则目标保持不变：",
        "",
        "$$",
        "c_{i+1}=c_i,\\quad \\text{if }\\rho_i(c_i)<\\tau.",
        "$$",
        "",
        "本次保留训练配置中，窗口大小为 \\(W=50\\)，推进阈值为 \\(\\tau=0.7\\)，"
        "课程步长为 \\(\\Delta c=1\\)。训练摘要中最终课程目标达到 42，"
        "训练过程记录到的最高建筑数量为 42。",
        "",
        "## 奖励 shaping",
        "",
        "课程学习通过 episode 结束时的目标达成情况对奖励进行修正。设基础环境奖励为 "
        "\\(R_{env}\\)，课程修正项为 \\(R_{cur}\\)。当前实现使用分段函数：",
        "",
        "$$",
        "R_{cur}(N_i,c_i)=\\begin{cases}",
        "\\beta_{excess}(N_i-c_i), & N_i>c_i,\\\\",
        "\\beta_{meet}, & N_i=c_i,\\\\",
        "-\\beta_{miss}(c_i-N_i), & N_i<c_i.",
        "\\end{cases}",
        "$$",
        "",
        "最终用于 PPO 更新的 episode 终端奖励可理解为：",
        "",
        "$$",
        "R_i=R_{env,i}+R_{cur}(N_i,c_i)+R_{guide,i}.",
        "$$",
        "",
        "其中 \\(R_{guide,i}\\) 是经验引导项：当训练过程中出现更好的布局时，系统会保存该布局作为参考；"
        "后续 episode 有一定概率从该参考布局的前缀开始，或对靠近参考位置的放置给出小额相似性奖励。"
        "这部分不是手工指定最终答案，而是把训练中已经发现的可行高质量布局作为探索引导，减少策略在早期阶段反复探索明显无效区域。",
        "",
        "## 方法作用",
        "",
        "该课程机制的核心作用是把一个高难度组合布局问题分解成一系列逐步提高的目标："
        "先学习少量建筑的合法放置，再逐步要求更高密度的放置。这样可以降低早期稀疏奖励带来的训练不稳定，"
        "同时保持最终评价指标不变：推理阶段仍然只统计真实约束下最终成功放置的建筑数量。",
        "",
        "## 对应数据文件",
        "",
        "- `episode_history.csv`：记录 \\(i,N_i,c_i\\)。",
        "- `curriculum_progress.csv`：记录 \\(N_i-c_i\\)、\\(\\mathbb{I}_i(c_i)\\) 和滚动成功率 \\(\\rho_i\\)。",
        "- `training_config_key_values.csv`：记录 \\(W\\)、\\(\\tau\\)、\\(\\Delta c\\) 和奖励 shaping 系数。",
        "- `training_summary_key_values.csv`：记录最终课程目标、最高训练建筑数和最终推理摘要。",
        "",
    ]
    note_path.write_text("\n".join(lines), encoding="utf-8")
    return note_path


def export_training_process_csvs(run_dir: Path, output_dir: Path) -> Dict[str, Any]:
    """Export all available training process CSV files and notes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "models" / "training_summary.json"
    history_path = run_dir / "episode_history.json"
    config_path = run_dir / "config.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing training summary: {summary_path}")
    if not history_path.exists():
        raise FileNotFoundError(f"Missing episode history: {history_path}")

    summary = read_json(summary_path)
    raw_history = read_json(history_path)
    history_rows = normalize_history(raw_history)
    curriculum_rows = build_curriculum_rows(history_rows)

    episode_csv = output_dir / "episode_history.csv"
    write_csv(
        episode_csv,
        ["episode", "buildings", "curriculum_target"],
        history_rows,
    )
    curriculum_csv = output_dir / "curriculum_progress.csv"
    write_csv(
        curriculum_csv,
        [
            "episode",
            "buildings",
            "curriculum_target",
            "curriculum_gap",
            "hit_curriculum_target",
            "best_buildings_so_far_retained_window",
            "rolling_target_success_rate_50",
        ],
        curriculum_rows,
    )
    summary_csv = output_dir / "training_summary_key_values.csv"
    write_csv(summary_csv, ["key", "value"], flatten_summary(summary))

    exported = [str(episode_csv), str(curriculum_csv), str(summary_csv)]
    if config_path.exists():
        config = read_json(config_path)
        config_csv = output_dir / "training_config_key_values.csv"
        write_csv(config_csv, ["key", "value"], flatten_summary(config))
        exported.append(str(config_csv))

    tensorboard_status = export_tensorboard_scalars_if_available(
        find_tensorboard_event_files(run_dir),
        output_dir,
    )
    exported.extend(tensorboard_status.get("exported_csvs", []))
    notes_path = write_notes(
        output_dir=output_dir,
        run_dir=run_dir,
        summary=summary,
        history_rows=history_rows,
        tensorboard_status=tensorboard_status,
    )
    method_path = write_curriculum_method_note(output_dir)

    manifest = {
        "source_run_dir": str(run_dir),
        "summary_path": str(summary_path),
        "history_path": str(history_path),
        "config_path": str(config_path) if config_path.exists() else None,
        "csv_files": exported,
        "notes_path": str(notes_path),
        "curriculum_method_path": str(method_path),
        "tensorboard": tensorboard_status,
    }
    manifest_path = output_dir / "training_process_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export training process CSVs")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = export_training_process_csvs(
        run_dir=(PROJECT_ROOT / args.run_dir).resolve(),
        output_dir=(PROJECT_ROOT / args.output_dir).resolve(),
    )
    print(f"Exported {len(manifest['csv_files'])} CSV files")
    print(f"Manifest: {Path(manifest['notes_path']).parent / 'training_process_manifest.json'}")


if __name__ == "__main__":
    main()
