# Voltage-Decision Screening

This package now implements **voltage-decision screening under strict splits**.

It no longer builds discharged-endpoint decoy pools, no longer ranks candidates by "higher predicted voltage is better", and no longer treats unrecorded endpoint pairs as negatives.

The core question is:

```text
For held-out known endpoint reaction pairs, which route makes reliable voltage decisions?
```

Compared methods:

```text
formula: native energy formula voltage
direct:  direct endpoint relation prediction
pbera:   V_hybrid = V_formula + residual_pred
```

## Experiments

### A. High-Voltage Threshold Decision

For thresholds:

```text
T = 3.0, 3.5, 4.0, 4.5 V
```

Labels:

```text
y_true = 1[V_true >= T]
y_pred = 1[V_pred >= T]
```

Outputs:

```text
high_voltage_decision_per_fold.csv/json
high_voltage_decision_summary.csv/json
table_screening_1_high_voltage_4p0.csv/json
```

Important metric:

```text
false_high_voltage_rate = P(V_true < T | V_pred >= T)
```

This is equivalent to false discovery rate for high-voltage threshold decisions and directly penalizes positive voltage bias.

Every threshold row also reports:

```text
n_total
n_positive
positive_rate
n_pred_positive
pred_positive_rate
```

These fields make class imbalance explicit, especially for high thresholds such as `V >= 4.5 V`.

### B. Target Voltage Window Decision

For windows:

```text
[2.0, 4.5] V
[2.5, 4.5] V
[3.0, 4.5] V
[3.0, 5.0] V
```

Labels:

```text
y_true = 1[L <= V_true <= U]
y_pred = 1[L <= V_pred <= U]
```

Outputs:

```text
target_window_decision_per_fold.csv/json
target_window_decision_summary.csv/json
table_screening_2_window_3p0_4p5.csv/json
```

### C. Bias And Mis-Screening

Outputs:

```text
bias_miscreen_per_fold.csv/json
bias_miscreen_summary.csv/json
```

Metrics:

```text
MAE
RMSE
bias
overestimation_rate
mean_overestimation
high_voltage_false_positive_count
high_voltage_false_negative_count
```

## Quick Start

Smoke test:

```powershell
python -m battery_crystalformer.screening.run_voltage_decision_screening `
  --config battery_crystalformer\screening\configs\crystalformer_endpoint_disjoint_voltage_decision.json `
  --device cpu `
  --no-amp `
  --max-folds 1 `
  --batch-size 256 `
  --out-dir outputs\screening_smoke\voltage_decision_crystalformer_ed
```

Full run:

```powershell
python -m battery_crystalformer.screening.run_voltage_decision_screening `
  --config battery_crystalformer\screening\configs\crystalformer_endpoint_disjoint_voltage_decision.json `
  --device cuda `
  --out-dir outputs\screening\voltage_decision_crystalformer_ed
```

Full completed matrix:

```powershell
$configs = @(
  "crystalformer_endpoint_disjoint_voltage_decision",
  "crystalformer_leave_one_ion_voltage_decision",
  "chgnet_endpoint_disjoint_voltage_decision",
  "chgnet_leave_one_ion_voltage_decision",
  "alignn_endpoint_disjoint_voltage_decision",
  "alignn_leave_one_ion_voltage_decision",
  "m3gnet_endpoint_disjoint_voltage_decision",
  "m3gnet_leave_one_ion_voltage_decision"
)

foreach ($name in $configs) {
  python -m battery_crystalformer.screening.run_voltage_decision_screening `
    --config "battery_crystalformer\screening\configs\$name.json" `
    --device cuda `
    --out-dir "outputs\screening\voltage_decision\$name"
}
```

M3GNet configs require matching direct and residual checkpoints:

```text
m3gnet_endpoint_disjoint_voltage_decision.json
m3gnet_leave_one_ion_voltage_decision.json
```

## Outputs

```text
voltage_predictions.csv/json
high_voltage_decision_per_fold.csv/json
high_voltage_decision_summary.csv/json
target_window_decision_per_fold.csv/json
target_window_decision_summary.csv/json
bias_miscreen_per_fold.csv/json
bias_miscreen_summary.csv/json
paired_comparison_high_voltage.csv
paired_comparison_target_window.csv
paired_bootstrap_high_voltage.csv
paired_bootstrap_target_window.csv
alignment_audit.csv/json
table_screening_1_high_voltage_4p0.csv/json
table_screening_2_window_3p0_4p5.csv/json
metadata.json
```

Use these for main paper tables:

```text
table_screening_1_high_voltage_4p0.csv
table_screening_2_window_3p0_4p5.csv
```

Use these for supplement:

```text
high_voltage_decision_summary.csv
target_window_decision_summary.csv
bias_miscreen_summary.csv
paired_comparison_high_voltage.csv
paired_comparison_target_window.csv
paired_bootstrap_high_voltage.csv
paired_bootstrap_target_window.csv
```

Current aggregate result files under `outputs/screening_voltage_decision/`:

```text
screening_voltage_decision_all_main_tables.csv
screening_voltage_decision_all_thresholds.csv
screening_voltage_decision_all_windows.csv
screening_voltage_decision_full_condition_tables.md
screening_voltage_decision_alignment_overview.csv
```

The full threshold matrix has:

```text
4 thresholds x 4 backbones x 2 splits x 3 methods = 96 rows
```

The full window matrix has:

```text
4 windows x 4 backbones x 2 splits x 3 methods = 96 rows
```

The evaluated threshold conditions are:

```text
V >= 3.0
V >= 3.5
V >= 4.0
V >= 4.5
```

The evaluated window conditions are:

```text
[2.0, 4.5]
[2.5, 4.5]
[3.0, 4.5]
[3.0, 5.0]
```

## Interpretation

PBERA does not aim to maximize predicted voltage. It aims to reduce voltage reconstruction error and suppress false high-voltage recommendations.

Therefore, this benchmark evaluates:

```text
reliable voltage decisions
not aggressive high-voltage ranking
```

If formula-only or direct has high recall but low precision / high false-high-voltage rate, it is mainly over-screening by positive bias.

If PBERA improves precision, F1, balanced accuracy, false-high-voltage rate, false discovery rate, bias, and MAE, it is the more reliable screening model even when recall is not always highest.

## Alignment And Statistics

Formula-only, direct, and PBERA are compared on the same fold and same pair rows. The runner filters to a common finite prediction set per fold and writes:

```text
alignment_audit.csv/json
```

If a requested checkpoint is missing, the runner fails instead of silently changing sample counts.

Significance outputs are intentionally conservative:

```text
mean ± std over folds
paired bootstrap over samples
Wilcoxon signed-rank p-value over folds
effect_size_pbera_minus_baseline
```

Wilcoxon p-values are supplementary because ED has only five folds and LOIO has ten ion folds. Use paired bootstrap and effect size as the main statistical evidence.

