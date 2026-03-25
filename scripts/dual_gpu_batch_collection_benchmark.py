#!/usr/bin/env python3
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from envs.batched_vec_env import MultiGPUBatchedVecEnv


def parse_env_options(raw: str) -> List[List[int]]:
    options: List[List[int]] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [int(x.strip()) for x in item.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid env option '{item}', expected 'a,b'")
        options.append(parts)
    if not options:
        raise ValueError("No env options found")
    return options


def run_collection_case(
    envs_per_gpu: List[int],
    target_env_steps: int,
    warmup_steps: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    env = MultiGPUBatchedVecEnv(
        gpu_ids=[0, 1],
        envs_per_gpu=envs_per_gpu,
        scene_path="scenes/scene1_large/scene.yaml",
        phase2=False,
        use_shadow_projection=True,
    )
    env.reset()

    # Warmup to reduce startup bias.
    for _ in range(warmup_steps):
        masks = env.get_action_masks()
        actions = np.zeros(env.num_envs, dtype=np.int64)
        for i, m in enumerate(masks):
            valid = np.flatnonzero(m)
            actions[i] = int(rng.choice(valid)) if valid.size > 0 else 0
        env.step(actions)

    steps_needed = int(math.ceil(target_env_steps / env.num_envs))
    collected = steps_needed * env.num_envs

    t0 = time.perf_counter()
    for _ in range(steps_needed):
        masks = env.get_action_masks()
        actions = np.zeros(env.num_envs, dtype=np.int64)
        for i, m in enumerate(masks):
            valid = np.flatnonzero(m)
            actions[i] = int(rng.choice(valid)) if valid.size > 0 else 0
        env.step(actions)
    elapsed = time.perf_counter() - t0
    env.close()

    return {
        "envs_per_gpu": envs_per_gpu,
        "total_envs": int(sum(envs_per_gpu)),
        "target_env_steps": target_env_steps,
        "actual_collected_env_steps": int(collected),
        "steps_needed": steps_needed,
        "collection_time_s": float(elapsed),
        "env_steps_per_second": float(collected / elapsed) if elapsed > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-options", type=str, default="1,1;2,2;3,3;4,4")
    parser.add_argument("--target-env-steps", type=int, default=160)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/dual_gpu_batch_collection_benchmark.json",
    )
    parser.add_argument("--seed", type=int, default=20260302)
    args = parser.parse_args()

    options = parse_env_options(args.env_options)
    results = []
    for envs_per_gpu in options:
        case_seed = args.seed + envs_per_gpu[0] * 10 + envs_per_gpu[1]
        try:
            result = run_collection_case(
                envs_per_gpu=envs_per_gpu,
                target_env_steps=args.target_env_steps,
                warmup_steps=args.warmup_steps,
                seed=case_seed,
            )
            result["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {
                "envs_per_gpu": envs_per_gpu,
                "total_envs": int(sum(envs_per_gpu)),
                "status": "error",
                "error": repr(exc),
            }
        results.append(result)
        print(result, flush=True)

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved batch benchmark results to: {out_path}")


if __name__ == "__main__":
    main()

