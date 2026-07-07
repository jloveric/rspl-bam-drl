# Rule Baselines Plan

## Requirements

- Compare the trained Building Sunlight policy against simple rule baselines.
- Reuse `BuildingLayoutEnv.get_action_mask()` and the real environment step path.
- Do not create a separate geometry or scene-mask implementation.
- Save machine-readable metrics, layout coordinates, and best-layout renders.
- Treat actual inference placement count as the comparison metric; training counters are not evaluation results.

## Route

- Implement local rule baselines in `scripts/run_rule_baselines.py`.
- Baseline variants:
  - `random_valid`: sample uniformly from current valid actions.
  - `row_sweep`: follow deterministic construction-style row/column sweeps.
  - `maxmin_distance`: prefer legal placements far from existing buildings.
  - `daylight_greedy`: prefer legal south-to-north placements while retaining spacing.
- Primary comparison scene: `scenes/scene1_large/scene.yaml`.
- Optional generalization scene set: `scenes/scene_mask_01` through `scenes/scene_mask_30`.

## Expected Outputs

- Per-scene summary JSON with best placement count, quality, runtime, valid/rejected counts, and all attempts.
- Best-layout coordinate JSON.
- Best-layout PNG.
- Markdown report with per-baseline summary table.

## Acceptance

- Unit tests prove output schema and valid-layout behavior.
- A smoke run completes on `scene0_empty_200` before the 400x400 run.
- Experiment-host sync confirms 32 scenes and latest best-model artifacts before real inference.
