# Cai MHA-ResNet Descriptor Baseline

This package implements a Cai et al. JMCA 2025-style MHA-ResNet descriptor-rich scalar voltage regressor as an external baseline for PBERA. It does not modify existing PBERA training, evaluation, or screening code.

Main Cai-specific module:

```text
battery_crystalformer/descriptor_baselines/cai_mha_resnet/
```

The goal is to compare:

```text
descriptor-rich scalar voltage regression
vs
endpoint-structure PBERA residual learning / screening
```

These baselines are not endpoint reaction-pair screening models. They predict `average_voltage` for a given row and should not be interpreted as generating discharged structures or classifying endpoint-pair validity.

## What Is Implemented

Model:

- `cai_mha_resnet`: 1D descriptor sequence, Conv1d stem, residual Conv1d blocks, multi-head attention, regression head.

Hossain-style DNN validation is intentionally not included because its complete public code is not available in this workspace. We do not present it as a reproduced baseline.

Feature modes:

- `cai_official`: Cai-paper-aligned fields: `formula_charge` 118-d encoding, `formula_discharge` 118-d encoding, metal-ion categorical encoding, charge/discharge space-group embeddings, charge/discharge crystal-system categories, `num_steps`, `capacity_grav`, `energy_grav`, and charge/discharge space-group numbers. Volume fields are not included in this mode.
- `cai_strict_basic`: `cai_official` plus project endpoint-pair fields needed for unified strict evaluation, currently `delta_x` and `ion_charge_z`.

All feature scalers and target scalers are fit on the training fold only, then applied to validation folds. Do not use full-data feature normalization.

Legacy alias `descriptor_basic` is accepted by the CLI for compatibility, but new runs should use `cai_strict_basic`.

The old thermo-enhanced strict config was removed because it mixes project-side physical descriptors into the Cai baseline. For Cai alignment we keep only the official descriptor set, with a controlled switch for dropping target-derived leakage fields.

## Unified Strict-Split Evaluation

Run a smoke test first:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_strict_splits `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_basic_strict_matrix.json `
  --device cpu `
  --max-folds 1 `
  --max-samples 500 `
  --epochs 2 `
  --patience 1 `
  --no-progress `
  --out-dir outputs\descriptor_baselines_smoke\cai_mha_resnet_basic
```

Run the first Cai strict matrix:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_strict_splits `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_basic_strict_matrix.json `
  --device cuda
```

The runner prints stable JSON status lines such as `descriptor_fold_start`, `descriptor_fold_epoch`, and `descriptor_fold_done`. If you want less output, add for example:

```powershell
--progress-log-interval 10
```

Run the no-target-derived Cai strict matrix:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_strict_splits `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_no_target_derived_strict_matrix.json `
  --device cuda
```

If CUDA is not available, use:

```powershell
--device cpu --no-progress
```

## Random CV / Near-Faithful Reproduction

The strict configs above are the main unified comparison. Faithful Cai reproduction uses official repository contents mirrored from GitHub official archive, without git history, in `external/cai_mha_resnet/`; it should still be reported separately from unified strict-split results.

This local module is for Cai-style MHA-ResNet on this project's unified 7620 endpoint-pair data and strict GF / ED / FW / CS / LOIO splits.

Run official-data random 90/10 reproduction with:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_reproduction `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_official_random_leaky.json
```

## Outputs

- `metrics_summary.csv/json`: macro-over-folds and pooled micro metrics by split.
- `metrics_per_fold.csv/json`: fold-level MAE/RMSE/R2/bias.
- `loio_per_ion.csv/json`: held-out ion results for LOIO.
- `feature_audit.csv/json`: `cai_official` and `cai_strict_basic` feature source audit.
- `feature_audit_actual_run.csv`: feature source/thermo-like audit for the selected run mode.
- `pca_dim_per_fold.csv/json`: PCA(0.99) component counts fitted on each train fold.
- `loio_encoding_audit.csv/json`: held-out ion, fixed ion vocabulary, and train-only scaler/PCA/target-scaler fit confirmation.
- `comparison_ready.csv/json`: compact method rows for paper tables. This is only emitted for complete non-smoke runs; `--max-folds`, `--max-samples`, or `--epochs 0` suppress it.
- `predictions.json`: validation predictions for audit.
- `scalers.json`: train-fold feature and target scaler payloads.

Merge finished descriptor runs with the current PBERA strict-split reference rows:

```powershell
python -m battery_crystalformer.descriptor_baselines.merge_comparison `
  --descriptor-root outputs\descriptor_baselines `
  --out outputs\descriptor_baselines\comparison_ready_with_pbera.csv
```

Paper table guidance:

- Use strict split rows from `metrics_summary.csv` for fair comparison with PBERA.
- Do not compare external Cai original-data random/CV MAE directly against PBERA strict-split MAE as if they used the same protocol.
- Keep Cai strict rows separated by leakage mode: `cai_mha_resnet_basic_strict_matrix` is the already-run official-feature/leaky strict baseline, while `cai_mha_resnet_no_target_derived_strict_matrix` removes `capacity_grav` and `energy_grav`.
