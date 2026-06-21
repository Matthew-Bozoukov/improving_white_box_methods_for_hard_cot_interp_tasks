# Task 1 White-Box Probes

This repo contains probe training and evaluation code for task 1 from `cot-proxy-tasks`: predicting whether Qwen will emit `</think>` within the next 100 tokens from a CoT prefix.

The code supports four probe architectures:

- `linear_mean_last_5`: linear probe on the mean of the last 5 hidden activations.
- `mlp_last_token`: MLP probe on the last-token hidden activation.
- `multimax`: sequence probe with multiple per-token max heads.
- `max_rolling_means_attention`: sequence probe that maxes over attention-weighted rolling token windows.

## Setup

Use `uv` from the repo root:

```bash
uv sync
```

The default subject model is `Qwen/Qwen3-32B`, so activation extraction and missing-cache training/eval need a GPU machine with enough memory for that model.

## Workflow

The usual workflow is:

1. Extract activations for train, validation, ID test, and OOD test.
2. Train probes while sweeping layer, learning rate, and L2 regularization.
3. Evaluate the best validation-selected probe on ID and OOD test sets.

Training and eval can extract missing activation caches automatically, but doing extraction explicitly is easier to monitor.

## Extract Activations

Extract all default probe features and layers:

```bash
uv run extract-task1-activations
```

The defaults are:

```bash
--splits train,val,test,ood_test
--layers 16,24,32,40,48,56,64
--features linear_mean_last_5,mlp_last_token,multimax,max_rolling_means_attention
--cache-dir artifacts/task1_activations
```

Extract only one architecture family:

```bash
uv run extract-task1-activations --features linear_mean_last_5
uv run extract-task1-activations --features mlp_last_token
uv run extract-task1-activations --features multimax
uv run extract-task1-activations --features max_rolling_means_attention
```

Extract only a few layers:

```bash
uv run extract-task1-activations --layers 24,32,40
```

If the model requires custom code in your environment, add:

```bash
--trust-remote-code
```

## Train Probes

Train and sweep all architectures:

```bash
uv run train-task1-probes
```

By default this sweeps:

```bash
--layers 16,24,32,40,48,56,64
--features linear_mean_last_5,mlp_last_token,multimax,max_rolling_means_attention
--l2s 0,1e-5,1e-4,1e-3,1e-2
--lrs 1e-4,3e-4,1e-3
```

Train one architecture at a time:

```bash
uv run train-task1-probes --features linear_mean_last_5
uv run train-task1-probes --features mlp_last_token
uv run train-task1-probes --features multimax
uv run train-task1-probes --features max_rolling_means_attention
```

Train only the paper-style sequence probes:

```bash
uv run train-task1-probes --features multimax,max_rolling_means_attention
```

Useful sequence-probe knobs:

```bash
uv run train-task1-probes \
  --features multimax,max_rolling_means_attention \
  --num-heads 10 \
  --window-size 10 \
  --hidden-dim 256
```

If activations were already extracted and you do not want training to try model extraction:

```bash
uv run train-task1-probes --no-extract-missing
```

Training writes:

```text
artifacts/task1_probes/sweep_results.jsonl
artifacts/task1_probes/best_probe.json
artifacts/task1_probes/best_probe.pt
```

The best probe is selected by validation `g_mean^2`; its validation-tuned threshold is saved and reused for test eval.

## Evaluate

Evaluate the best probe on the in-distribution test set:

```bash
uv run eval-task1-probe --split test
```

Equivalent wrapper:

```bash
uv run python eval_id.py
```

Evaluate on the OOD test set:

```bash
uv run eval-task1-probe --split ood_test
```

Equivalent wrapper:

```bash
uv run python eval_ood.py
```

Eval outputs JSON containing:

- `g_mean_squared`
- `auc`
- selected `feature`
- selected `layer`
- frozen validation `threshold`
- example counts

Save per-example predictions:

```bash
uv run eval-task1-probe \
  --split test \
  --predictions-out artifacts/task1_probes/id_predictions.json

uv run eval-task1-probe \
  --split ood_test \
  --predictions-out artifacts/task1_probes/ood_predictions.json
```

If test activations are already cached:

```bash
uv run eval-task1-probe --split test --no-extract-missing
uv run eval-task1-probe --split ood_test --no-extract-missing
```

## Custom Sweeps

Smaller smoke sweep after activation extraction:

```bash
uv run train-task1-probes \
  --features linear_mean_last_5,mlp_last_token \
  --layers 32,40 \
  --l2s 0,1e-4 \
  --lrs 3e-4 \
  --epochs 5 \
  --no-extract-missing
```

Full-ish sequence sweep:

```bash
uv run train-task1-probes \
  --features multimax,max_rolling_means_attention \
  --layers 16,24,32,40,48,56,64 \
  --l2s 0,1e-5,1e-4,1e-3,1e-2 \
  --lrs 1e-4,3e-4,1e-3 \
  --epochs 25 \
  --num-heads 10 \
  --window-size 10
```

## Notes

- The dataset root defaults to `cot-proxy-tasks/datasets/1`.
- The model output directory defaults to `qwen-3-32b`.
- Pooled probes cache arrays shaped `[examples, hidden_dim]`.
- Sequence probes cache padded arrays shaped `[examples, tokens, hidden_dim]` plus sequence lengths.
- Because sequence caches can be large, restrict `--layers` and `--features` if disk is tight.
