# Reproduce Table 9 on Cube and PushT

Run from `rewm/` with the [training environment](installation.md) and
[prepared datasets](data.md). Select `--protocol table9` for **both** training
and evaluation. Passing only `--lr` to the standard controlled run leaves its
other settings unchanged.

## Training

The [preset](../configs/table9.json) uses the same optimizer for the reference
and insertion within each task. AdamW uses LR 0.00035, betas (0.9, 0.98) and
8 warmup updates. Each update processes 896 sequences. The cosine schedule
spans 100 epochs even when the run stops early.

| Task | Encoder seeds in table order | GPUs × batch | Weight decay | Updates per epoch | Saved updates | Table updates |
|---|---|---|---|---:|---|---|
| Cube | 60105, 60106, 60107 | 7 × 128 | 0.003 | 1828 | 0, 64, 128, 256, 512 | 64, 256, 512 |
| PushT | 76104, 76105, 76106 | 8 × 112 | 0.001 | 1990 | 0, 995, 1990, 3980, 5970 | 995, 1990, 3980, 5970 |

PushT budgets represent 0.5, 1, 2 and 3 epochs. Each training run saves a
launch plan and records its actual optimizer groups and schedule. Use a fresh
output directory per run. Only load trusted step-zero objects. The second arm
starts from the paired reference weights. A successful pair writes
`PAIR_VALIDATED.json` after checking initial tensors, the first two batches on
each rank and the learning rate at every update.

## Run all reported budgets

Set `DATA` to your dataset root. These commands preview all 12 training runs and
42 evaluations without touching the data. Change `flags=(--dry-run)` to
`flags=()` when ready to train. Run each task on a node with its listed GPUs.

```bash
set -eu
DATA=/path/to/data
flags=(--dry-run)
for task in cube pusht; do
  if [[ $task == cube ]]; then
    seeds=(60105 60106 60107)
    steps=(64 256 512)
  else
    seeds=(76104 76105 76106)
    steps=(995 1990 3980 5970)
  fi
  for seed in "${seeds[@]}"; do
    run="../runs/table9/$task/$seed"
    train=(python -B scripts/train_comparison.py --protocol table9 --task "$task"
           --seed "$seed" --data-root "$DATA" "${flags[@]}")
    "${train[@]}" --arm reference --output "$run/reference"
    "${train[@]}" --arm lewm_moda --reference-run "$run/reference" --output "$run/lewm_moda"
    for arm in reference lewm_moda; do
      for step in "${steps[@]}"; do
        python -B scripts/evaluate.py --protocol table9 --task "$task" \
          --checkpoint "$run/$arm/checkpoints/step_${step}_object.ckpt" \
          --data-root "$DATA" --output "$run/eval/$arm/$step" --gpu 0 "${flags[@]}"
      done
    done
  done
done
```

## Evaluation and aggregation

Both tasks use all frames and one shared bank of 100 rollouts (seed 42)
per encoder seed, arm and checkpoint. The GC-IDM planner uses a maximum
goal horizon of 50, goal offset 25 and action budget 50. Its controller trains
for 300 epochs with seed 42. Table 9 defaults to the historical mean of
validation batch MSEs. To measure sensitivity, pass
`--validation-reduction sample` with a separate output directory and label
those results separately. [Controller settings](evaluation.md) describe both
selection rules. The standard PushT comparison uses three banks and a training
goal horizon of 25.

For each task, arm and update, read `success_percent` from each of the three
seed-specific `summary.json` files. Report their arithmetic mean to one decimal
place. These commands configure new runs. They do not bundle historical weights
or reconstruct rollout outcomes from the paper.
