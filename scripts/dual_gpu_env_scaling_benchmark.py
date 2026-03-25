#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path
from typing import List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(PROJECT_ROOT))

from envs.batched_vec_env import MultiGPUBatchedVecEnv


def parse_env_options(raw: str) -> List[List[int]]:
    options: List[List[int]] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        pair = [int(x.strip()) for x in item.split(",")]
        if len(pair) != 2:
            raise ValueError(f"Invalid env option '{item}', expected 'a,b'")
        options.append(pair)
    if not options:
        raise ValueError("No valid env options provided")
    return options


def run_case(
    envs_per_gpu: List[int],
    max_steps: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    t_init = time.perf_counter()
    env = MultiGPUBatchedVecEnv(
        gpu_ids=[0, 1],
        envs_per_gpu=envs_per_gpu,
        scene_path="scenes/scene1_large/scene.yaml",
        phase2=False,
        use_shadow_projection=True,
    )
    init_s = time.perf_counter() - t_init

    t_reset = time.perf_counter()
    env.reset()
    reset_s = time.perf_counter() - t_reset

    done_times = [None] * env.num_envs
    done_steps = [None] * env.num_envs
    step_times = []

    t0 = time.perf_counter()
    last_step = 0
    for step in range(1, max_steps + 1):
        t_step0 = time.perf_counter()
        masks = env.get_action_masks()
        actions = np.zeros(env.num_envs, dtype=np.int64)
        for i, mask in enumerate(masks):
            valid = np.flatnonzero(mask)
            actions[i] = int(rng.choice(valid)) if valid.size > 0 else 0

        _, _, dones, _infos = env.step(actions)
        t_step1 = time.perf_counter()
        step_times.append(t_step1 - t_step0)

        elapsed = t_step1 - t0
        last_step = step
        for i, done in enumerate(dones):
            if done and done_times[i] is None:
                done_times[i] = elapsed
                done_steps[i] = step

        if all(v is not None for v in done_times):
            break

    env.close()

    finished = [v for v in done_times if v is not None]
    finished_steps = [v for v in done_steps if v is not None]
    total_envs = int(sum(envs_per_gpu))
    avg_step_s = float(np.mean(step_times)) if step_times else None

    return {
        "envs_per_gpu": envs_per_gpu,
        "total_envs": total_envs,
        "init_s": float(init_s),
        "reset_s": float(reset_s),
        "steps_executed": int(last_step),
        "avg_step_s": avg_step_s,
        "steps_per_second": (1.0 / avg_step_s) if avg_step_s and avg_step_s > 0 else None,
        "env_steps_per_second": (total_envs / avg_step_s) if avg_step_s and avg_step_s > 0 else None,
        "episodes_finished": len(finished),
        "first_round_s": float(min(finished)) if finished else None,
        "avg_round_s": float(np.mean(finished)) if finished else None,
        "avg_steps_to_round": float(np.mean(finished_steps)) if finished_steps else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-options", type=str, default="1,1;2,2;3,3;4,4")
    parser.add_argument("--max-steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20260302)
    parser.add_argument("--output", type=str, default="artifacts/dual_gpu_env_scaling_benchmark.json")
    args = parser.parse_args()

    options = parse_env_options(args.env_options)

    results = []
    for envs_per_gpu in options:
        case_seed = args.seed + sum(envs_per_gpu)
        try:
            result = run_case(
                envs_per_gpu=envs_per_gpu,
                max_steps=args.max_steps,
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

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved benchmark results to: {output_path}")


if __name__ == "__main__":
    main()

