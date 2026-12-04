# Physical Mapping with Learned Residual Correction for Cross-Ion Electrode Voltage Prediction (PBERA)

> **中文摘要**
> 电极平均电压由充放电端点结构的能量差、工作离子价态与嵌脱量，经热力学电压公式定义。预训练晶体模型只掌握单结构能量知识，不能直接迁移到端点反应对这一过程量。本工作把单结构能量模型向端点对过程性质的迁移形式化，提出 PBERA 框架：热力学电压公式作为物理桥梁，把冻结的端点能量预测转换为电压先验；端点残差适配器学习公式迁移后残留的结构化误差；最终预测由公式主项与残差校正组合而成。在 Materials Project Battery 的 7620 个端点反应对上，跨五个严格划分、四个预训练骨干（Crystalformer、CHGNet、ALIGNN、M3GNet），PBERA 把公式基线 MAE 从 0.21–0.39 V 降到 0.18–0.28 V。留一离子外推（LOIO）下无公式锚定的 Direct 路线失效（宏平均 MAE 0.3511–0.5393 V），PBERA 把跨离子 MAE 保持在 0.18–0.25 V。

> **Abstract**
> Electrode average voltage is defined by the energy difference between charge and discharge endpoints, together with the working-ion valence and insertion-change factor through a thermodynamic formula. Pretrained crystal models learn single-structure energies, which do not transfer directly to the endpoint-pair-level voltage quantity. We formalize this transfer and propose the physics-bridged endpoint residual adaptation (PBERA) framework. The voltage formula acts as a physical bridge that converts frozen endpoint-energy predictions into a voltage prior; an endpoint residual adapter learns the structured residual remaining after formula transfer; the final prediction combines the formula main term and the residual correction. On 7620 endpoint reaction pairs from the Materials Project Battery dataset, across five strict splits and four pretrained backbones (Crystalformer, CHGNet, ALIGNN, M3GNet), PBERA lowers the formula-baseline MAE from 0.21–0.39 V to 0.18–0.28 V. Under leave-one-ion-out (LOIO) extrapolation, the formula-free Direct route degrades (macro MAE 0.3511–0.5393 V), while PBERA keeps the cross-ion MAE at 0.18–0.25 V.

- Repository: <https://github.com/luh-Byte/Physical-Mapping-with-Learned-Residual-Correction-for-Cross-Ion-Electrode-Voltage-Prediction>
- License: MIT (see [LICENSE](LICENSE))

---

## 1. Key results / 关键结果

| Setting / 设置 | Crystalformer | CHGNet | ALIGNN | M3GNet |
|---|---|---|---|---|
| Direct LOIO macro MAE (V) | 0.3511 | 0.5393 | 0.5040 | 0.5202 |
| PBERA LOIO macro MAE (V) | 0.1820 | 0.1857 | 0.2081 | 0.2523 |
| Formula residual vs. endpoint energy-error difference, Pearson *r* | 0.951 | 0.987 | 0.957 | 0.962 |

- Formula-baseline MAE: 0.2307–0.3926 V (closed-set, GF); PBERA: 0.1853–0.2515 V.
- LOIO high-voltage threshold task (`V ≥ 4.0 V`): false high-voltage rate (FHVR) drops from 0.26–0.32 (Direct) to 0.05–0.12 (PBERA).
- 7620 aligned endpoint reaction pairs, 12636 deduplicated endpoints, ten working ions.

> 上表数字来自论文主稿 Table 4 / Table 6 / Table 9 与正文相关性分析；完整五划分结果见论文 Supporting Information。

## 2. Repository layout / 仓库结构

```text
.
├── battery_crystalformer/      # 核心源码：骨干适配、缓存、训练、残差校正、评估、基线、筛选、归因
│   ├── data_download/          # MP 数据拉取、端点对构建、公式 sanity
│   ├── evaluation/             # 划分协议、模型评估、原生能量公式重构
│   ├── descriptor_baselines/  # 描述符基线与 Cai MHA-ResNet 对照复现
│   ├── screening/              # 高压阈值 / 目标电压窗口决策评估
│   └── analysis/               # 残差物理归因分析
├── configs/                    # 各骨干、各划分的训练 / 残差校正 / 评估配置
├── data/                       # 派生端点对表与骨干 embedding / 能量缓存
├── figures/                    # 代表性结果图 PNG 预览
├── scripts/                    # 诊断与辅助脚本
├── paper_figures/              # 论文图件绘图脚本（数据可视化 + 工作流示意 + 残差诊断）
├── requirements.txt
├── pyproject.toml
├── .env.example
└── README.md
```

The derived endpoint-pair dataset and the backbone embedding / native-energy caches are shipped under `data/`. The following are **not** tracked: raw MP downloads, processed flat tables, trained weights, run outputs, reports, vendored third-party backbones, and paper drafts. See [§5](#5-data-preparation--数据准备) for reproduction details.

## 3. Environment / 运行环境

- Python 3.10 (`>=3.10,<3.11`)
- PyTorch 2.2.2 (CUDA build recommended; CPU fallback is automatic)
- PyTorch Geometric stack (`torch-geometric`, `torch-sparse`, `torch-scatter`) matching the torch/CUDA build

### 3.1 Install / 安装

Create a virtual environment, then install the core dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:       source .venv/bin/activate

pip install -r requirements.txt
```

Alternatively, editable install with the project metadata:

```bash
pip install -e .
```

### 3.2 Backbone-specific extras / 骨干可选依赖

Install only the extras for the backbones you run. The PyG sparse/scatter wheels must match your torch and CUDA version; install them from the PyG wheel index rather than plain `pip` if the default wheels fail.

| Backbone | Extra / 依赖 |
|---|---|
| ALIGNN | `alignn`, `dgl`, `jarvis-tools`, `requests` |
| M3GNet (MatGL) | `matgl`, `dgl`, `huggingface-hub` |
| Matformer | `jarvis-tools`, `pydantic-settings` |
| CHGNet | `chgnet` (or use the vendored external source) |

```bash
pip install -e ".[alignn]"      # ALIGNN
pip install -e ".[m3gnet]"       # M3GNet / MatGL
pip install -e ".[matformer]"    # Matformer
pip install -e ".[chgnet]"       # CHGNet
```

## 4. Quick start / 快速开始

All commands below are run from the repository root. The interpreter is the activated virtualenv (`python`); no machine-specific path is assumed.

### 4.1 Configure the Materials Project API key / 配置 MP 密钥

Copy the example file and fill in your own Materials Project API key:

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

```text
MP_API_KEY=your_materials_project_api_key_here
```

The scripts also read `MP_API_KEY` from the environment.

### 4.2 Prepare third-party backbone source and weights / 准备骨干源码与权重

Third-party backbones are cloned separately into `external/` (not vendored in this repo):

```bash
git clone https://github.com/omron-sinicx/crystalformer external/crystalformer
git clone https://github.com/CederGroupHub/chgnet external/chgnet
git clone https://github.com/usnistgov/alignn external/alignn
git clone https://github.com/YKQ98/Matformer external/matformer
```

- Crystalformer: download the official Latticeformer checkpoint and place it under `external/crystalformer/weights/`.
- CHGNet: the official `0.3.0` MPtrj checkpoint loads through `CHGNet.load(...)`; other official checkpoints can be passed with `--checkpoint`.
- ALIGNN: the official `mp_e_form_alignn` model downloads from Figshare; see [alignn_backbone.py](battery_crystalformer/alignn_backbone.py).
- M3GNet/MatGL: uses `materialyze/M3GNet-Eform-MP-2018.6.1` from HuggingFace; manual download fallback is in [matgl_m3gnet_backbone.py](battery_crystalformer/matgl_m3gnet_backbone.py).
- Matformer: no public pretrained MP formation-energy checkpoint is shipped; supply your own checkpoint (see §7).

### 4.3 End-to-end pipeline / 端到端流程

The pipeline has four stages. Replace `<backbone>` with `crystalformer`, `chgnet`, `alignn`, or `m3gnet` (matformer requires a custom checkpoint).

**Stage 1 — Download MP insertion-electrode data / 拉取 MP 原始数据**

```bash
python -m battery_crystalformer.data_download.mp_battery \
  --batch-size 500 --sleep-seconds 0.2 --max-retries 3 --out-dir .
```

**Stage 2 — Build aligned endpoint pairs / 构建端点反应对**

```bash
python -m battery_crystalformer.data_download.eform_data \
  --raw-jsonl data/raw/insertion_electrodes_raw.jsonl \
  --energy-source mp-summary \
  --out-pairs data/eform/battery_endpoint_pairs_eform.jsonl \
  --out-endpoints data/eform/endpoint_structures.jsonl \
  --sanity-report reports/eform/eform_voltage_sanity.json
```

**Stage 3 — Cache frozen backbone endpoint embeddings / 缓存骨干端点 embedding**

```bash
# Crystalformer
python -m battery_crystalformer.cache_crystalformer_embeddings \
  --endpoint-jsonl data/eform/endpoint_structures.jsonl \
  --checkpoint external/crystalformer/weights/<your-checkpoint>.ckpt \
  --out data/crystalformer/endpoint_embeddings.npz --device cuda

# CHGNet
python -m battery_crystalformer.cache_chgnet_endpoint_embeddings \
  --endpoint-jsonl data/eform/endpoint_structures.jsonl \
  --official-root external/chgnet \
  --out data/chgnet/endpoint_embeddings_030.npz --device cuda

# ALIGNN
python -m battery_crystalformer.cache_alignn_endpoint_embeddings \
  --endpoint-jsonl data/eform/endpoint_structures.jsonl \
  --official-root external/alignn \
  --model-name mp_e_form_alignn \
  --out data/alignn/endpoint_embeddings.npz --device cuda

# M3GNet (MatGL)
python -m battery_crystalformer.cache_m3gnet_endpoint_embeddings \
  --endpoint-jsonl data/eform/endpoint_structures.jsonl \
  --out data/m3gnet/endpoint_embeddings.npz \
  --model-name materialyze/M3GNet-Eform-MP-2018.6.1 --device cuda
```

On a small GPU, use `--batch-size 1` or `--device cpu`; embedding caching falls back to CPU on CUDA OOM.

**Stage 4 — Formula baseline, Direct training, residual correction, evaluation**

Zero-training native-energy formula baseline (no trained adapter):

```bash
python -m battery_crystalformer.evaluation.native_energy_reconstruct \
  --config configs/<backbone>/native_energy_reconstruct*.json
```

Direct route (formula-free endpoint regression):

```bash
python -m battery_crystalformer.train_single_task \
  --config configs/<backbone>/best_model_voltage_group_formula.json
```

Residual correction (PBERA):

```bash
python -m battery_crystalformer.train_residual_correction \
  --config configs/<backbone>/residual_correction/<split>.json
```

Evaluate a trained checkpoint on a split:

```bash
python -m battery_crystalformer.evaluation.evaluate_model \
  --config configs/evaluation/<backbone>/best_model_<split>.json
```

## 5. Data preparation / 数据准备

### 5.1 Data snapshot in this repository / 仓库内数据快照

The derived endpoint-pair dataset and the frozen backbone embedding / native-energy caches are shipped under `data/`. Raw MP downloads and processed flat tables are regenerated by the pipeline and are not tracked.

| Artifact | Location | Status |
|---|---|---|
| Aligned 7620 endpoint pairs | `data/eform/battery_endpoint_pairs_eform.jsonl` | Shipped |
| Endpoint structures (12636 deduplicated endpoints) | `data/eform/endpoint_structures.jsonl` | Shipped |
| MP summary formation-energy reference | `data/eform/mp_summary_formation_energy.json`, `data/eform/endpoint_total_energy_reference.csv` | Shipped |
| Frozen backbone endpoint embeddings | `data/<backbone>/endpoint_embeddings*.npz` | Shipped |
| Native endpoint energy cache | `data/<backbone>/endpoint_native_*energy.npz` | Shipped |
| MP raw insertion-electrode records | `data/raw/` | Regenerated via `data_download.mp_battery` (needs your MP API key) |
| Processed flat tables | `data/processed/` | Regenerated via `data_download.eda` |
| Trained checkpoints, metrics, predictions | `runs/`, `outputs/` | Produced by training/evaluation; not tracked |

### 5.2 Split protocols / 划分协议

| Split key | Grouping unit | Tested generalization |
|---|---|---|
| `group_formula` (GF) | Formula pair | Closed-set baseline |
| `endpoint_disjoint` (ED) | Endpoint connected component | Endpoint isolation |
| `framework_disjoint` (FW) | Structure framework | Family transfer |
| `chemsys_disjoint` (CS) | Chemical system | Chemical-system transfer |
| `leave_one_ion_out` (LOIO) | Working ion | Cross-working-ion extrapolation |

Every split runs a hard-leakage check: train and validation do not overlap on the grouping key.

## 6. Figures / 图件

`paper_figures/` holds the plotting and residual-diagnostic scripts; the rendered preview PNGs are under `figures/` (vector PDF/SVG sources stay with the manuscript). Scripts that read experiment caches render after the corresponding outputs are produced.

| Script | Figure |
|---|---|
| `fig2_working_ion_distribution.py` | Working-ion sample distribution |
| `fig3_voltage_distribution.py` | Average-voltage distribution |
| `fig5_voltage_decision_workflow.py` | Voltage-decision evaluation workflow |
| `figS1_endpoint_statistics_by_ion.py` | Per-ion endpoint statistics (supplementary) |
| `plot_energy_error_propagation_all_backbones.py` | Endpoint energy-error propagation vs. residual |
| `plot_loio_improvement_by_ion_grid.py` | Per-ion LOIO improvement grid |
| `plot_loio_macro_mae_comparison.py` | LOIO macro MAE comparison |
| `plot_per_ion_improvement_vs_formula_error.py` | Per-ion improvement vs. formula error |
| `plot_residual_scatter_by_backbone.py` | Residual scatter by backbone |
| `plot_token_occlusion_all_backbones.py` | Inference-level token occlusion |
| `run_residual_diagnostics.py` | Residual diagnostics that produce the aligned prediction cache used by the scatter/occlusion plots |

## 7. Notes on the backbones / 骨干说明

- **Energy conventions:** Crystalformer, ALIGNN, M3GNet output formation energy per atom; CHGNet outputs total energy per atom and uses the MP-entry ion reference in the voltage formula. The two routes are handled separately in the energy-error-propagation analysis.
- **Matformer:** the official repo does not ship a pretrained MP formation-energy checkpoint. This adapter accepts a user-supplied checkpoint; pass `--output-mean` / `--output-std` if the checkpoint outputs standardized targets.
- **DGL on Windows:** a plain `pip install dgl` may install the CPU build; `--device cuda` then falls back to CPU with a warning. A CUDA-enabled DGL build matching your torch/CUDA is required for GPU training on the ALIGNN/M3GNet routes.

## 8. Citation / 引用

If you use this code, please cite the accompanying manuscript.

<!-- TODO(citation): add DOI and BibTeX entry once the paper is published. -->

```bibtex
@article{leng2026pera,
  title   = {Physical Mapping with Learned Residual Correction for Cross-Ion Electrode Voltage Prediction},
  author  = {Leng, Xinyang and Xiao, Shouzhen and Liu, Yuhe and Hu, Zhenyu and Lv, Peng and Li, Xinyi and Xia, Yunhao and Ma, Zhen},
  year    = {2026}
}
```

## 9. License / 许可证

Released under the MIT License. See [LICENSE](LICENSE).
