# Crystalformer Paired Endpoint Evaluation

This folder is intentionally separate from the main trainer. It provides strict split protocols and a reusable runner for evaluating any supported paired-endpoint architecture config.

## Split Protocols

Supported split names:

- `random`
- `group_formula`
- `endpoint_disjoint`
- `framework_disjoint`
- `chemsys_disjoint`
- `leave_one_ion_out`

Every split writes:

- `{split_name}_folds.json`
- `{split_name}_stats.json`
- `{split_name}_leakage_report.json`

Hard leakage is checked per protocol:

- `group_formula`: discharged formula overlap must be zero.
- `endpoint_disjoint`: charged/discharged endpoint material id overlap must be zero.
- `framework_disjoint`: framework formula overlap must be zero.
- `chemsys_disjoint`: chemical system overlap must be zero.
- `leave_one_ion_out`: working ion overlap must be zero.

## Metrics

The evaluation runner reports physical-unit metrics after target inverse transform:

- MAE
- RMSE
- R2
- bias

It writes `metrics_per_fold.json`, `metrics_per_fold.csv`, and `metrics_summary.json`.

## Crystalformer 5-Fold Commands

Run from the repository root with the torch2 environment:

```powershell
python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/crystalformer/best_model_group_formula_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/crystalformer/best_model_endpoint_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/crystalformer/best_model_framework_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/crystalformer/best_model_chemsys_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/crystalformer/best_model_leave_one_ion_out.json
```

## CHGNet 5-Fold Commands

Use these after `data/chgnet/endpoint_embeddings.npz` has been cached:

```powershell
python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/chgnet/best_model_group_formula_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/chgnet/best_model_endpoint_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/chgnet/best_model_framework_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/chgnet/best_model_chemsys_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/chgnet/best_model_leave_one_ion_out.json
```

Recommended order:

1. `group_formula`
2. `endpoint_disjoint`
3. `framework_disjoint`
4. `chemsys_disjoint`
5. `leave_one_ion_out`

`leave_one_ion_out` is leave-one-group-out by working ion, not a normal 5-fold split. The `folds` field is retained in the config for schema consistency, but the actual fold count is determined by the number of working ions.

For a quick runner check, append:

```powershell
--epochs 1 --max-folds 1 --device cpu --no-amp
```

## ALIGNN 5-Fold Commands

Use these after `data/alignn/endpoint_embeddings.npz` has been cached from official `mp_e_form_alignn`:

```powershell
python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/alignn/best_model_group_formula_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/alignn/best_model_endpoint_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/alignn/best_model_framework_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/alignn/best_model_chemsys_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/alignn/best_model_leave_one_ion_out.json
```

## Matformer 5-Fold Commands

Use these after `data/matformer/endpoint_embeddings.npz` has been cached from a checkpointed Matformer model:

```powershell
python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/matformer/best_model_group_formula_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/matformer/best_model_endpoint_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/matformer/best_model_framework_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/matformer/best_model_chemsys_disjoint_5fold.json

python -m battery_crystalformer.evaluation.evaluate_model `
  --config configs/evaluation/matformer/best_model_leave_one_ion_out.json
```
