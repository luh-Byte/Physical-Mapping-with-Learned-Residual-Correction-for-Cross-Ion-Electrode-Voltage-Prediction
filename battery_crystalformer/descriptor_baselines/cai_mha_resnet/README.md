# Cai MHA-ResNet Baseline

This module is the Cai et al. JMCA 2025 MHA-ResNet descriptor-rich baseline.

## Stage 1: Faithful Reproduction

Official repository contents are mirrored from GitHub official archive, without git history:

```text
external/cai_mha_resnet/
```

Run official-data random 90/10 reproduction with multiple seeds:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_reproduction `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_official_random_leaky.json
```

By default this preserves Cai et al.'s official input table exactly after removing only `average_voltage`.
That means `capacity_grav` and `energy_grav` remain in the model inputs. In the public `Data/data.csv`,
these two fields reconstruct the label:

```text
average_voltage ~= energy_grav / capacity_grav
```

The runner therefore supports a controlled no-target-derived mode:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_reproduction `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_official_random_no_target_derived.json
```

This keeps the same model, random 90/10 protocol, PCA and scaler flow, but removes:

```text
capacity_grav
energy_grav
```

This produces:

```text
cai_reproduction_random_split.csv
cai_reproduction_random_split.json
cai_reproduction_random_split_per_seed.csv
random_split_leakage_diagnostics.csv
random_split_leakage_diagnostics.json
pca_dim_per_fold.csv
pca_dim_per_fold.json
target_derived_leakage_diagnostics.json
```

The reproduction runner uses official `Data/data.csv`, official `formulaencoding.py`, random 90/10 splitting, PCA(0.99), MinMaxScaler, and the notebook ResNet + multi-head-attention architecture. It fixes notebook-global references so the official architecture can run as a script.

Do not mix Cai original-data random split metrics with PBERA strict-split metrics as a fair comparison.

## Stage 2: Strict-Split Re-Evaluation

Use this project's unified endpoint-pair data and GF / ED / FW / CS / LOIO folds:

```powershell
python -m battery_crystalformer.descriptor_baselines.cai_mha_resnet.run_strict_splits `
  --config battery_crystalformer\descriptor_baselines\configs\cai_mha_resnet_no_target_derived_strict_matrix.json `
  --device cuda
```

There are four Cai alignment configs. The leaky configs are retained for reproducing already completed leakage baselines; the no-target-derived configs use the same model and split protocol but remove `capacity_grav` and `energy_grav`.

```text
cai_mha_resnet_official_random_leaky.json
  out_dir = outputs/descriptor_baselines/cai_reproduction_random_split_official_best_observed_parallel
  drop_target_derived_fields = false

cai_mha_resnet_official_random_no_target_derived.json
  out_dir = outputs/descriptor_baselines/cai_reproduction_random_split_no_target_derived
  drop_target_derived_fields = true

cai_mha_resnet_basic_strict_matrix.json
  out_dir = outputs/descriptor_baselines/cai_mha_resnet_basic_loio_best_observed_parallel
  drop_target_derived_fields = false

cai_mha_resnet_no_target_derived_strict_matrix.json
  out_dir = outputs/descriptor_baselines/cai_mha_resnet_no_target_derived_strict_matrix
  drop_target_derived_fields = true
```

The no-target-derived config removes `capacity_grav` and `energy_grav` before PCA/scaling. The official-leaky config keeps them only for controlled leakage ablation.

For a quick local smoke test, add:

```powershell
--device cpu --max-folds 1 --max-samples 500 --epochs 1 --patience 1 --no-progress
```

The strict runner prints JSON status lines for visibility:

```text
descriptor_fold_start
descriptor_fold_epoch
descriptor_fold_done
```

Use `--progress-log-interval 10` to print every 10 epochs instead of every epoch, or `--progress-log-interval 0` to silence epoch status lines.

The old thermo-enhanced strict config was removed. It mixes additional project-side physical descriptors into the Cai baseline, so it is not a clean Cai-method alignment.

Outputs include:

```text
feature_audit.csv/json
feature_audit_actual_run.csv
metrics_summary.csv/json
metrics_per_fold.csv/json
loio_per_ion.csv/json
pca_dim_per_fold.csv/json
loio_encoding_audit.csv/json
comparison_ready.csv/json
predictions.json
scalers.json
```

`comparison_ready.csv/json` is emitted only for complete non-smoke strict runs. It is intentionally suppressed when `--max-folds`, `--max-samples`, or `--epochs 0` is used.
