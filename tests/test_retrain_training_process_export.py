import math

from scripts.export_retrain_training_process_data import (
    categorize_tag,
    export_training_process,
    flatten_mapping,
    make_coverage_rows,
    make_curve_plot_specs,
    normalize_history_rows,
    parse_stdout_table_rows,
    summarize_scalar_rows,
)


def test_categorize_tag_separates_custom_and_standard_rl_metrics() -> None:
    assert categorize_tag("buildings/per_episode") == "custom"
    assert categorize_tag("progress/curriculum_pct") == "custom"
    assert categorize_tag("training/entropy_coef") == "custom"
    assert categorize_tag("rollout/ep_rew_mean") == "standard_rl"
    assert categorize_tag("train/value_loss") == "standard_rl"
    assert categorize_tag("time/fps") == "standard_rl"
    assert categorize_tag("debug/sync_failures") == "other"


def test_summarize_scalar_rows_reports_count_range_and_mean() -> None:
    rows = [
        {"tag": "train/loss", "step": 10, "wall_time": 100.0, "value": 9.0},
        {"tag": "train/loss", "step": 20, "wall_time": 101.0, "value": 3.0},
        {"tag": "train/loss", "step": 30, "wall_time": 102.0, "value": 6.0},
    ]

    summary = summarize_scalar_rows("train/loss", rows)

    assert summary["tag"] == "train/loss"
    assert summary["category"] == "standard_rl"
    assert summary["count"] == 3
    assert summary["first_step"] == 10
    assert summary["last_step"] == 30
    assert summary["first_value"] == 9.0
    assert summary["last_value"] == 6.0
    assert summary["min_value"] == 3.0
    assert summary["max_value"] == 9.0
    assert math.isclose(summary["mean_value"], 6.0)


def test_normalize_history_rows_accepts_history_payload_only() -> None:
    raw = {
        "status": "running",
        "history": [
            {"episode": 1, "buildings": 25},
            "bad-row",
            {"episode": 2, "buildings": 26, "curriculum_target": 1},
        ],
    }

    rows = normalize_history_rows(raw)

    assert rows == [
        {"episode": 1, "buildings": 25},
        {"episode": 2, "buildings": 26, "curriculum_target": 1},
    ]


def test_flatten_mapping_preserves_nested_scalar_paths() -> None:
    rows = flatten_mapping(
        {
            "status": "running",
            "hardware_adjustment": {
                "new_n_envs": 60,
                "new_worker_gpus": "1,2,3",
            },
            "expected_tensorboard_tags": ["train/loss", "rollout/ep_rew_mean"],
        }
    )

    assert {"key": "status", "value": "running"} in rows
    assert {"key": "hardware_adjustment.new_n_envs", "value": 60} in rows
    assert {"key": "hardware_adjustment.new_worker_gpus", "value": "1,2,3"} in rows
    assert {
        "key": "expected_tensorboard_tags",
        "value": '["train/loss", "rollout/ep_rew_mean"]',
    } in rows


def test_parse_stdout_table_rows_exports_sb3_tables_as_metrics() -> None:
    text = """
---------------------------------
| rollout/           |          |
|    ep_len_mean     | 28.8     |
|    ep_rew_mean     | 82.4     |
| time/              |          |
|    fps             | 78       |
|    iterations      | 1        |
|    total_timesteps | 78720    |
---------------------------------
----------------------------------------
| rollout/                |            |
|    ep_len_mean          | 28.9       |
|    ep_rew_mean          | 82.1       |
| time/                   |            |
|    fps                  | 71         |
|    iterations           | 2          |
|    total_timesteps      | 76800      |
| train/                  |            |
|    approx_kl            | 0.06319246 |
|    loss                 | 15.4       |
----------------------------------------
"""

    rows = parse_stdout_table_rows(text)

    assert {
        "table_index": 1,
        "category": "time",
        "tag": "time/total_timesteps",
        "key": "total_timesteps",
        "raw_value": "78720",
        "value": 78720.0,
        "step": 78720,
    } in rows
    assert {
        "table_index": 2,
        "category": "train",
        "tag": "train/loss",
        "key": "loss",
        "raw_value": "15.4",
        "value": 15.4,
        "step": 76800,
    } in rows


def test_parse_stdout_table_rows_tolerates_repeated_separator_lines() -> None:
    text = """
---------------------------------
---------------------------------
| rollout/           |          |
|    ep_len_mean     | 28.3     |
| time/              |          |
|    iterations      | 1        |
|    total_timesteps | 1920     |
---------------------------------
"""

    rows = parse_stdout_table_rows(text)

    assert {
        "table_index": 1,
        "category": "time",
        "tag": "time/iterations",
        "key": "iterations",
        "raw_value": "1",
        "value": 1.0,
        "step": 1920,
    } in rows


def test_make_coverage_rows_accepts_stdout_only_time_metrics() -> None:
    tensorboard_status = {
        "tag_summaries": [
            {"tag": "train/loss", "count": 2},
            {"tag": "rollout/ep_rew_mean", "count": 3},
        ]
    }
    stdout_status = {
        "tag_summaries": [
            {"tag": "time/iterations", "count": 4},
            {"tag": "time/total_timesteps", "count": 4},
        ]
    }

    rows = make_coverage_rows(tensorboard_status, stdout_status)

    by_tag = {row["tag"]: row for row in rows}
    assert by_tag["time/iterations"]["present"] is True
    assert by_tag["time/iterations"]["tensorboard_count"] == 0
    assert by_tag["time/iterations"]["stdout_count"] == 4
    assert by_tag["time/total_timesteps"]["present"] is True
    assert by_tag["train/loss"]["tensorboard_count"] == 2


def test_make_curve_plot_specs_include_loss_progress_and_stdout_time_curves() -> None:
    specs = make_curve_plot_specs()

    by_name = {spec["filename"]: spec for spec in specs}
    assert "ppo_loss_curves.png" in by_name
    assert "rollout_metrics.png" in by_name
    assert "custom_building_progress.png" in by_name
    assert "stdout_time_progress.png" in by_name
    assert "train/loss" in by_name["ppo_loss_curves.png"]["tags"]
    assert "train/value_loss" in by_name["ppo_loss_curves.png"]["tags"]
    assert by_name["ppo_loss_curves.png"]["yscale"] == "log"
    assert "buildings/per_episode" in by_name["custom_building_progress.png"]["tags"]
    assert "time/total_timesteps" in by_name["stdout_time_progress.png"]["tags"]


def test_export_training_process_defaults_to_raw_data_without_plots(tmp_path) -> None:
    run_root = tmp_path / "run_root"
    run_dir = run_root / "train_output"
    (run_dir / "models").mkdir(parents=True)
    (run_dir / "models" / "training_summary.json").write_text(
        '{"status": "running", "total_timesteps": 0}',
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text('{"scene": "scene.yaml"}', encoding="utf-8")
    (run_dir / "episode_history.json").write_text('{"history": []}', encoding="utf-8")

    manifest = export_training_process(
        run_root=run_root,
        run_dir=run_dir,
        output_dir=run_root / "export",
    )

    assert manifest["plots"]["status"] == "skipped"
    assert not (run_root / "export" / "plots").exists()
