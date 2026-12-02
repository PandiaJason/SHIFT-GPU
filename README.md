# SHIFT-GPU: Shift-Aware, Risk-Calibrated and Physics-Guided Learning for Reliable LLM Inference Hardware Selection

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org)
[![Target Journal](https://img.shields.io/badge/Target%20Journal-Elsevier%20SUSCOM%20(Q1)-purple.svg)](https://www.sciencedirect.com/journal/sustainable-computing-informatics-and-systems)

## Overview

**SHIFT-GPU** is an applied systems framework centered on **SLA-constrained GPU selection under latency uncertainty on held-out hardware** for Large Language Model (LLM) serving.

Prior work such as [WattGPU](https://ceur-ws.org/Vol-4275/paper7.pdf) predicts power and latency for unseen GPUs and LLMs, [Imai et al.](https://research.ibm.com/publications/predicting-llm-inference-latency-a-roofline-driven-ml-method) combine analytical Roofline estimates with learned latency corrections, [FlexLLM](https://doi.org/10.1109/MASCOTS67699.2025.11283352) optimizes deployment cost over profiled heterogeneous GPUs under latency SLOs, and [Rif'an et al.](https://doi.org/10.3390/network6040108) apply split-conformal latency bounds to route across pre-deployed endpoints. SHIFT-GPU targets **power-minimizing GPU placement on completely held-out, unprofiled GPUs**, turning calibrated estimates of mean inter-token latency into SLA-constrained hardware selections and measuring the resulting trade-offs across observed violations, workload acceptance, and power draw:

1. **Constrained SLA GPU Selector (`src/decision_engine.py`):** Minimizes predicted cluster power $\hat{P}(x, g)$ over candidates whose shift-calibrated upper latency bound satisfies $\hat{T}_{\text{upper}}(x, g) \le T_{\max}$, recording **0 / 125 observed SLA violations and 0 abstentions** across all five evaluated thresholds $T_{\max} \in \{20, 25, 30, 35, 40\}$ ms.
2. **Covariate-Shift Conformal Latency Calibration (`src/risk_calibration.py`):** Combines heteroscedastic Gaussian NLL variance and 5-seed ensemble epistemic disagreement ($\hat{\sigma}_{\text{total}}$) with a Mahalanobis hardware-distance heuristic ($\gamma_{\text{shift}} = 0.15, d_{\max} = 5.0$), reaching **86.8%** held-out upper latency coverage.
3. **Roofline-Guided Neural Predictors (`src/models/pican.py`):** Couples a deterministic Roofline latency floor ($T_{\text{roof}}$) with smooth multiplicative residuals ($\hat{T} = T_{\text{roof}} \cdot \exp(\mathrm{softplus}(r_\theta))$), achieving **6.83%** ITL MdAPE (5-seed PICAN) and **6.42%** (flat Roofline MLP) vs. **10.68%** (Roofline-augmented XGBoost) and **11.98%** (matched XGBoost)—supporting Roofline-guided neural prediction while leaving any cross-attention advantage unestablished.
4. **Empirical Few-Shot FiLM Probing Audit (`src/active_learning.py`):** Benchmarks $k \in \{1, 3, 5\}$ FiLM adaptation across Uniform Random, K-Means Diversity, Max Uncertainty, and ROAA heuristics, finding transparently that small-shot probes increase median latency error (`7.37%–8.10%`) relative to the zero-shot 5-seed ensemble (`6.83%`).

---

## Repository Structure

```text
.
├── experiments/
│   ├── figures/                        # Publication-grade figures (300 DPI PNG)
│   └── results/                        # Authoritative CSV outputs (5-seed LOGO & 42-fold LOLO)
│       ├── table_e1_e2_overall.csv
│       ├── table_e2_seed_stats.csv
│       ├── table_e2_lolo_summary.csv
│       ├── table_e2_logo_pican_itl.csv
│       ├── table_e2_logo_pican_power.csv
│       ├── table_e3_calibration.csv
│       ├── table_e5_active_few_shot.csv
│       ├── table_e6_decision_recommendations.csv
│       ├── table_e6_sla_sensitivity.csv
│       └── table_e7_ablations.csv
├── paper/                              # Elsevier SUSCOM manuscript & submission artifacts
│   ├── main.tex                        # Primary elsarticle LaTeX source
│   ├── main.pdf                        # Compiled journal PDF
│   ├── references.bib                  # Verified BibTeX bibliography
│   ├── cover_letter.tex                # Cover letter to Editor-in-Chief
│   ├── highlights.tex                  # Research highlights
│   ├── graphical_abstract.tex          # Graphical abstract (TeX/PDF/PNG)
│   ├── FULL_PAPER.md                   # Complete Markdown manuscript mirror
│   └── figures/                        # Architecture diagram (fig1) and result panels (fig2–fig7)
├── scripts/
│   ├── reproduce_baseline.py           # WattGPU data ingestion & baseline pipeline
│   ├── run_strict_leakage_free_experiments.py  # Authoritative 5-seed NaN-blinded benchmark suite
│   ├── generate_simpat_style_figures.py         # Publication figure generator (fig2–fig7)
│   ├── generate_paper_pdf.py           # Pandoc + Chrome PDF builder
│   └── build_submission_zip.py         # Elsevier submission packager
├── src/
│   ├── data_loader.py                  # Data ingestion and zero-leakage preprocessing
│   ├── physics_engine.py               # Deterministic microarchitectural Roofline engine
│   ├── active_learning.py              # Uniform Random, K-Means, Uncertainty & ROAA policies
│   ├── risk_calibration.py             # Mahalanobis-scaled conformal risk calibrator
│   ├── decision_engine.py              # Constrained SLA regret & hardware selection engine
│   └── models/
│       └── pican.py                    # PICAN PyTorch neural architecture
└── wattgpu_upstream/                   # Upstream WattGPU benchmark dataset repository
```

---

## Quickstart & Reproduction

### 1. Environment Setup
The project requires Python 3.12 and [uv](https://github.com/astral-sh/uv):

```bash
# Clone the repository
git clone https://github.com/PandiaJason/SHIFT-GPU.git
cd SHIFT-GPU

# Create virtual environment and install dependencies
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r wattgpu_upstream/requirements.txt
uv pip install torch pandas scikit-learn xgboost matplotlib seaborn tqdm
```

*Note for macOS users:* Ensure OpenMP runtime is available (`brew install libomp`) for XGBoost.

### 2. Run the Authoritative Zero-Leakage 5-Seed Benchmark (E1 – E7)
To run the full NaN-blinded benchmark suite (5-seed LOGO ensemble across 8 NVIDIA GPUs, 42-fold LOLO generalization, conformal calibration, few-shot FiLM probing, multi-SLA decision simulation, and systematic ablations):

```bash
PYTHONPATH=. python scripts/run_strict_leakage_free_experiments.py
```

Outputs are written directly to `experiments/results/`.

### 3. Generate Publication Figures
To regenerate all multi-panel publication figures (`fig2`–`fig7`) into both `experiments/figures/` and `paper/figures/`:

```bash
python scripts/generate_simpat_style_figures.py
```

### 4. Compile LaTeX Manuscript
Using [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd paper && tectonic -X compile main.tex
```

---

## Verified Benchmark Summary (4,163 Configurations, 42 LLMs, 8 GPUs)

1. **SLA-Constrained GPU Selection (Lead Contribution):** Turning calibrated upper latency bounds into hardware placement choices on held-out GPUs under predefined `mean` group aggregation across 778 `(model, scenario, GPU)` groups records **0 / 125 (0.0%) observed SLA violations** and **0.0% abstentions** across all five tested thresholds $T_{\max} \in \{20, 25, 30, 35, 40\}$ ms (mean power **123.2 W** at 35 ms, **129.3 W** at 20 ms), remaining violation-free across `median`, `worst_itl`, and `last_row` replay checks (`table_e6_replay_sensitivity.csv`), whereas Naive Minimum TDP incurs **32.0%–51.2%** violations, Roofline Minimum TDP incurs **5.6%–24.8%**, uncalibrated point predictors incur up to **2.4%**, and conformal-calibrated XGBoost incurs **2 / 125 violations (129.1 W)** at 20 ms while matching **0 violations at 113.7 W** at 35 ms. Single-query scheduling evaluation across all 10 ensemble models and 8 GPUs on CPU completes in **8.61 ms median (10.35 ms mean, 18.08 ms p95)** (`table_scheduler_timing.csv`).
2. **Conformal Coverage under Hardware Shift:** Mahalanobis shift-adjusted conformal bounds attain **86.8%** held-out upper latency coverage (vs. **82.8%** uncalibrated Gaussian).
3. **Roofline-Guided Neural vs. Tree Accuracy (LOGO & LOLO):** Across 4,163 configs, 5-seed PICAN reaches **6.83% ITL MdAPE** and the flat Roofline MLP reaches **6.42%**, both outperforming Roofline-augmented XGBoost (**10.68%**) and matched XGBoost (**11.98%**), while leaving any advantage of PICAN's cross-attention unestablished ($L_k=1$ softmax degeneracy). Under 42-fold LOLO, SHIFT-GPU achieves **6.21%** vs. **7.72%** for matched XGBoost.
4. **FiLM Probing Transparency:** Small-shot FiLM adaptation ($k \in \{1, 3, 5\}$) slightly increases median latency error (`7.37%–8.10%`) relative to the zero-shot 5-seed ensemble (`6.83%`).

---

## Citation

If you build upon or reference SHIFT-GPU in your research, please cite:

```bibtex
@article{pandian2026shiftgpu,
  title     = {SHIFT-GPU: Shift-Aware, Risk-Calibrated and Physics-Guided Learning for Reliable LLM Inference Hardware Selection},
  author    = {Jason Pandian},
  journal   = {Sustainable Computing: Informatics and Systems},
  year      = {2026},
  note      = {Manuscript Submitted; Code: https://github.com/PandiaJason/SHIFT-GPU}
}
```
