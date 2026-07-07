#!/usr/bin/env python3
"""Sweep PPO batch size on a 2-GPU setup (1 learner + 1 worker).

This script intentionally exercises the real MaskablePPO training path to
surface learner-GPU memory limits that env-step-only benchmarks cannot detect.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sb3_contrib import MaskablePPO

from envs.batched_vec_env import MultiGPUBatchedVecEnv
from rl.networks import CustomCNN
from utils.sb3_compat import ensure_maskable_categorical_simplex_patch

ensure_maskable_categorical_simplex_patch()


@dataclass
class SweepResult:
    batch_size: int
    status: str
    oom: bool
    error_type: Optional[str]
    error_message: Optional[str]
    traceback_tail: Optional[str]
    elapsed_s: Optional[float]
    effective_timesteps: Optional[int]
    rollout_updates: Optional[float]
    avg_update_s: Optional[float]
    env_steps_per_second: Optional[float]
    peak_allocated_gb: Optional[float]
    peak_reserved_gb: Optional[float]
    learner_total_gb: Optional[float]
    learner_headroom_ratio: Optional[float]
    divisible_by_8card_buffer: bool
    eight_card_buffer: int


def parse_batch_sizes(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError(f"Invalid batch size {value}; must be positive.")
        values.append(value)
    if not values:
        raise ValueError("No batch sizes provided.")
    return values


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "cuda oom" in text or "cuda out of memory" in text


def run_one_case(
    *,
    batch_size: int,
    n_envs: int,
    n_steps: int,
    total_timesteps: int,
    n_epochs: int,
    lr: float,
    ent_coef: float,
    gae_lambda: float,
    seed: int,
    learner_gpu: int,
    worker_gpu: int,
    scene_path: str,
    use_shadow_projection: bool,
) -> SweepResult:
    max_batch = n_envs * n_steps
    eight_card_buffer = 63 * n_steps
    if batch_size > max_batch:
        return SweepResult(
            batch_size=batch_size,
            status="invalid",
            oom=False,
            error_type="ValueError",
            error_message=f"batch_size={batch_size} exceeds n_envs*n_steps={max_batch}",
            traceback_tail=None,
            elapsed_s=None,
            effective_timesteps=None,
            rollout_updates=None,
            avg_update_s=None,
            env_steps_per_second=None,
            peak_allocated_gb=None,
            peak_reserved_gb=None,
            learner_total_gb=None,
            learner_headroom_ratio=None,
            divisible_by_8card_buffer=(eight_card_buffer % batch_size == 0),
            eight_card_buffer=eight_card_buffer,
        )

    env = None
    model = None
    peak_allocated_gb: Optional[float] = None
    peak_reserved_gb: Optional[float] = None
    learner_total_gb: Optional[float] = None
    learner_headroom_ratio: Optional[float] = None

    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(learner_gpu)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            learner_total_gb = (
                torch.cuda.get_device_properties(learner_gpu).total_memory / (1024**3)
            )

        env = MultiGPUBatchedVecEnv(
            gpu_ids=[worker_gpu],
            envs_per_gpu=[n_envs],
            scene_path=scene_path,
            max_buildings=None,
            base_seed=seed,
            use_shadow_projection=use_shadow_projection,
        )

        model = MaskablePPO(
            "MultiInputPolicy",
            env,
            learning_rate=lr,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=gae_lambda,
            clip_range=0.2,
            ent_coef=ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=0,
            seed=seed + batch_size,
            tensorboard_log=None,
            policy_kwargs={
                "features_extractor_class": CustomCNN,
                "features_extractor_kwargs": {"features_dim": 256},
                "normalize_images": False,
            },
            device=f"cuda:{learner_gpu}" if torch.cuda.is_available() else "cpu",
        )

        t0 = time.perf_counter()
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        elapsed = time.perf_counter() - t0

        effective_timesteps = int(model.num_timesteps)
        rollout_size = n_envs * n_steps
        rollout_updates = effective_timesteps / rollout_size if rollout_size > 0 else math.nan
        avg_update_s = elapsed / rollout_updates if rollout_updates > 0 else None
        env_steps_per_second = effective_timesteps / elapsed if elapsed > 0 else None

        if torch.cuda.is_available():
            torch.cuda.set_device(learner_gpu)
            peak_allocated_gb = torch.cuda.max_memory_allocated() / (1024**3)
            peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
            if learner_total_gb and learner_total_gb > 0 and peak_reserved_gb is not None:
                learner_headroom_ratio = max(0.0, 1.0 - (peak_reserved_gb / learner_total_gb))

        return SweepResult(
            batch_size=batch_size,
            status="ok",
            oom=False,
            error_type=None,
            error_message=None,
            traceback_tail=None,
            elapsed_s=elapsed,
            effective_timesteps=effective_timesteps,
            rollout_updates=rollout_updates,
            avg_update_s=avg_update_s,
            env_steps_per_second=env_steps_per_second,
            peak_allocated_gb=peak_allocated_gb,
            peak_reserved_gb=peak_reserved_gb,
            learner_total_gb=learner_total_gb,
            learner_headroom_ratio=learner_headroom_ratio,
            divisible_by_8card_buffer=(eight_card_buffer % batch_size == 0),
            eight_card_buffer=eight_card_buffer,
        )

    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        if torch.cuda.is_available():
            torch.cuda.set_device(learner_gpu)
            peak_allocated_gb = torch.cuda.max_memory_allocated() / (1024**3)
            peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
            if learner_total_gb and learner_total_gb > 0 and peak_reserved_gb is not None:
                learner_headroom_ratio = max(0.0, 1.0 - (peak_reserved_gb / learner_total_gb))

        return SweepResult(
            batch_size=batch_size,
            status="error",
            oom=_is_oom_error(exc),
            error_type=type(exc).__name__,
            error_message=str(exc),
            traceback_tail="\n".join(tb.strip().splitlines()[-8:]),
            elapsed_s=None,
            effective_timesteps=None,
            rollout_updates=None,
            avg_update_s=None,
            env_steps_per_second=None,
            peak_allocated_gb=peak_allocated_gb,
            peak_reserved_gb=peak_reserved_gb,
            learner_total_gb=learner_total_gb,
            learner_headroom_ratio=learner_headroom_ratio,
            divisible_by_8card_buffer=(eight_card_buffer % batch_size == 0),
            eight_card_buffer=eight_card_buffer,
        )
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="64,96,112,126,144,168,192,224,256",
        help="Comma-separated batch sizes to test.",
    )
    parser.add_argument("--n-envs", type=int, default=9)
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=288,
        help="Short run to trigger PPO update(s).",
    )
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.02)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260303)
    parser.add_argument("--learner-gpu", type=int, default=0)
    parser.add_argument("--worker-gpu", type=int, default=1)
    parser.add_argument("--scene", type=str, default="scenes/scene1_large/scene.yaml")
    parser.add_argument("--shadow-projection", action="store_true", default=True)
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/batch_size_sweep_two_card.json",
    )
    args = parser.parse_args()

    if args.n_envs <= 0 or args.n_steps <= 0:
        raise ValueError("n-envs and n-steps must be positive.")

    batch_sizes = parse_batch_sizes(args.batch_sizes)
    results: List[dict] = []

    meta = {
        "machine": "two-card-calibration",
        "learner_gpu": args.learner_gpu,
        "worker_gpu": args.worker_gpu,
        "scene": args.scene,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "total_timesteps": args.total_timesteps,
        "gae_lambda": args.gae_lambda,
        "n_epochs": args.n_epochs,
        "batch_sizes": batch_sizes,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    print("Starting two-card PPO batch-size sweep...")
    print(json.dumps(meta, indent=2))

    for i, batch_size in enumerate(batch_sizes, start=1):
        print(f"\n[{i}/{len(batch_sizes)}] Testing batch_size={batch_size} ...", flush=True)
        result = run_one_case(
            batch_size=batch_size,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            total_timesteps=args.total_timesteps,
            n_epochs=args.n_epochs,
            lr=args.lr,
            ent_coef=args.ent_coef,
            gae_lambda=args.gae_lambda,
            seed=args.seed,
            learner_gpu=args.learner_gpu,
            worker_gpu=args.worker_gpu,
            scene_path=args.scene,
            use_shadow_projection=args.shadow_projection,
        )
        result_dict = asdict(result)
        results.append(result_dict)
        print(json.dumps(result_dict, indent=2), flush=True)

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "results": results}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved sweep results to: {output_path}")


if __name__ == "__main__":
    main()
