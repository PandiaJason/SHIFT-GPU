# SHIFT-GPU: Shift-Aware, Risk-Calibrated and Physics-Guided Learning for Reliable LLM Inference Hardware Selection

**Target Journal:** *Sustainable Computing: Informatics and Systems* (Elsevier, Q1, ISSN: 2210-5379)  
**Author:** **Jason Pandian**$^{1,*}$  
$^1$ *Department of Information Technology, Nehru Institute of Technology, Coimbatore, Tamil Nadu, 641105, India*  
$^*$ *Corresponding Author: pandiajason@gmail.com*  

---

## Highlights

* Selects GPUs under latency uncertainty on held-out hardware with 0/125 violations.
* Measures violation, workload acceptance, and power trade-offs across 20–40 ms.
* Couples Mahalanobis shift-adjusted conformal bounds with 5-seed NLL ensembles.
* Roofline neural models achieve 6.42%–6.83% ITL MdAPE vs. 10.68%–11.98% trees.
* Validates 4,163 configs across 42 LLMs and 8 GPUs with open code and benchmarks.

---

## Abstract

Selecting GPUs for Large Language Model (LLM) inference under Service Level Agreement (SLA) constraints typically requires profiling every candidate accelerator. While recent methods predict unseen-GPU latency and power, optimize serving cost across profiled heterogeneous GPUs, or route across pre-deployed endpoints using conformal bounds, operators still lack a calibrated selector that minimizes power draw on held-out, unprofiled GPUs.

We introduce **SHIFT-GPU**, an applied systems framework that converts calibrated estimates of mean inter-token latency (ITL) into power-minimizing GPU placement decisions on unseen hardware. Its selector combines five Roofline-guided neural ensemble members trained with Gaussian negative log-likelihood and conformal intervals scaled by a Mahalanobis hardware-distance heuristic, picking the lowest-predicted-power GPU whose empirical upper latency bound meets the SLA. Evaluated via leave-one-GPU-out validation across 4,163 configurations covering 42 LLMs and eight NVIDIA GPUs, SHIFT-GPU reduces ITL median absolute percentage error (MdAPE) to **6.83%** versus 11.98% for matched XGBoost and 10.68% for Roofline-augmented XGBoost; a flat Roofline MLP achieves 6.42%, leaving any cross-attention advantage unestablished. The shift-scaled upper bound reaches 86.8% held-out empirical coverage. In offline replay over 125 workloads across five thresholds (20–40 ms), calibrated SHIFT-GPU accepts all workloads with zero observed SLA violations under mean, median, worst-case, and last-row aggregation (123.2 W at 35 ms; 129.3 W at 20 ms). At 20 ms, conformal-calibrated XGBoost incurs 2 violations at nearly identical power (129.1 W), whereas at 35 ms it matches zero violations at lower power (113.7 W). In leave-one-LLM-out validation, SHIFT-GPU reaches 6.21% versus 7.72% for matched XGBoost, while small-shot FiLM probing increases median error relative to the zero-shot ensemble. Code and benchmarks are publicly available at `https://github.com/PandiaJason/SHIFT-GPU`.

**Keywords:** Large Language Models, GPU Infrastructure, Physics-Informed Neural Networks, Conformal Prediction, Active Learning, Sustainable Computing.

---

## 1. Introduction

Large Language Model (LLM) inference is a growing driver of data center energy demand and operating cost [1, 2, 3]. In production deployments, inference dominates lifecycle energy, and operators must meet latency Service Level Agreements (SLAs)—typically specified on mean Inter-Token Latency (ITL) or Time to First Token (TTFT)—while keeping cluster power low [4, 5].

To balance speed and power, cloud clusters mix GPUs across NVIDIA generations (Volta V100, Turing T4, Ampere A100/A30, Ada L4/L40S, and Hopper H100/H200). Matching each LLM to the lowest-power SLA-compliant GPU typically requires exhaustive physical profiling across batch sizes and arrival rates, which wastes energy and delays deployment.

Recent sustainable computing studies tackle hardware allocation through server consolidation [5, 6], power capping coordination [7], multi-objective configuration optimization [8], and predictive serving layers [9], while queueing analyses examine power versus response-time trade-offs [10] and empirical surveys track inference energy trends beyond parameter counts [3].

To bypass exhaustive profiling, WattGPU [11] trained XGBoost [12] on public LLM metadata and GPU specifications to predict power and ITL on unseen GPUs, while Imai et al. [13] paired analytical Roofline bounds [14] with learned ML latency corrections for vLLM and Triton serving. Closer to hardware selection, FlexLLM [15] optimizes deployment cost on heterogeneous GPUs via lightweight profiling and Linear Correction Functions, and Rif'an et al. [16] apply split-conformal bounds to route requests across pre-deployed endpoints under stale telemetry. However, existing methods either stop at point predictions or optimize cost and routing on profiled, already-deployed hardware rather than minimizing power draw on held-out, unprofiled GPUs—an open direction explicitly noted in WattGPU [11]. Under our zero-leakage Leave-One-GPU-Out (LOGO) rerun dropping identifier columns, matched XGBoost ITL error jumps from 2.84% in-distribution to 11.98% on unseen GPUs (10.68% with Roofline residual targets).

### 1.1 Research Contributions
We present **SHIFT-GPU**, a framework centered on **calibrated, power-minimizing GPU selection under mean ITL constraints on held-out hardware**. Relative to unseen-GPU prediction (WattGPU [11]), Roofline-driven ML latency estimation (Imai et al. [13]), heterogeneous cost optimization (FlexLLM [15]), and conformal routing over live endpoints (Rif'an et al. [16]), our main contributions are:

1. **Uncertainty-Aware GPU Selection on Held-Out Hardware:** Formulates an SLA-constrained hardware selector that converts calibrated upper latency bounds ($\hat{T}_{\text{upper}} \le T_{\max}$) and power estimates ($\hat{P}$) into placement and abstention decisions, measuring trade-offs across observed SLA violations, workload acceptance, regret, and cluster power over $T_{\max} \in \{20, 25, 30, 35, 40\}$ ms (0 observed violations among 125 accepted workloads at every threshold).
2. **Covariate-Shift Conformal Latency Calibration:** Combines heteroscedastic Gaussian NLL variance and 5-seed epistemic ensemble disagreement ($\hat{\sigma}_{\text{total}}$) with a Mahalanobis hardware-distance heuristic, raising held-out upper latency coverage from 82.8% to 86.8%.
3. **Empirical Comparison of Roofline-Guided Neural Predictors (PICAN vs. Flat MLP):** Evaluates dual-encoder PICAN (**6.83%** ITL MdAPE, 0.0% SLA violations) and a flat concatenated Roofline MLP (**6.42%** ITL MdAPE, 0.8% violations) alongside Roofline-augmented XGBoost (10.68%) and matched XGBoost (11.98%), showing mathematically and empirically that $L_k=1$ softmax degenerates to 1.0—supporting Roofline-guided neural prediction while leaving any cross-attention advantage unestablished.
4. **Transparent Audit of Few-Shot FiLM Probing:** Evaluates few-shot FiLM adaptation ($k \in \{1, 3, 5\}$) across uniform random, K-Means diversity, maximal uncertainty, and ROAA heuristics, showing that small-shot probes increase median latency error (7.37%–8.10%) relative to the zero-shot 5-seed ensemble (6.83%).
5. **Reproducible Zero-Leakage LOGO and LOLO Validation:** Releases complete code, NaN-blinded verification checks, 5-seed LOGO (4,163 configs, 8 GPUs) and 42-fold LOLO (**6.21%** vs. 7.72% MdAPE) scripts, and decision-replay tables.

---

## 2. Related Work

### 2.1 Inference Sustainability and Resource Management in Sustainable Computing
Sustainable computing literature has extensively studied the dual challenges of performance assurance and energy minimization in cloud infrastructure. Foundational work by Malekloo et al. [5] established the mathematical principles of SLA-compliant, energy-efficient resource allocation in virtualized environments. Expanding upon these principles, Kumar et al. [6] provided a comprehensive survey of machine learning methods for cloud workflow scheduling, virtual machine placement, and energy-aware server consolidation, highlighting that black-box regression models are vulnerable to severe prediction collapse when operating outside their training distributions. At the physical node level, Azimi et al. [7] introduced PowerCoord, demonstrating coordinated dynamic power capping across heterogeneous multi-CPU and multi-GPU architectures using reinforcement learning under thermal design boundaries.

With the advent of deep learning and LLMs, Desislavov et al. [3] demonstrated that inference-energy consumption trends diverge from naive parameter-versus-performance scaling laws. Addressing configuration selection, Castaño et al. [8] proposed data-driven multi-objective optimization frameworks to navigate Pareto trade-offs across energy, performance, and financial cost, identifying zero-shot transfer to newly released hardware accelerators as a vital open problem. Complementing these empirical systems, Yao et al. [10] studied power consumption and response-time trade-offs from a queueing perspective, while Aguirre-Usandizaga et al. [9] developed a forecasting-based perception layer for energy-aware LLM serving on HPC clusters. SHIFT-GPU builds upon this lineage by grounding held-out GPU latency prediction [3, 8, 9] in the analytical Roofline model [14] paired with learned residual corrections [13], addressing the out-of-distribution vulnerability highlighted by Kumar et al. [6] with Mahalanobis-scaled conformal intervals, and evaluating power-minimizing GPU selection under empirical bounds on mean inter-token latency [5, 10].

### 2.2 LLM Serving Systems and Performance Characterization
Autoregressive LLM inference consists of two distinct operational phases: the compute-bound prefill phase and the memory-bandwidth-bound decode phase [4]. Modern serving frameworks employ specialized runtime mechanisms such as vLLM [4] (PagedAttention and continuous batching) and DeepSpeed-Inference [17] (customized transformer kernels and tensor slicing), yet hardware efficiency remains bounded by the classical Roofline model [14]. Building on Roofline bounds, Imai et al. [13] combined analytical Roofline performance estimates with ML regression corrections to capture serving runtime overheads across vLLM and Triton Inference Server. In parallel, WattGPU [11] trained XGBoost [12] on LLM metadata and GPU specifications to predict inference power and latency for unseen GPUs and LLMs. Closer to cluster placement, FlexLLM [15] optimizes latency-constrained deployment cost across heterogeneous GPUs using lightweight target profiling and Linear Correction Functions. SHIFT-GPU differs along two axes: it targets zero-shot placement on completely held-out, unprofiled GPUs and optimizes operational GPU power draw (Watts) rather than profiled deployment cost.

### 2.3 Conformal Prediction and Covariate Shift
Conformal prediction constructs predictive intervals with finite-sample marginal coverage guarantees under exchangeability [18]. When evaluating an unseen accelerator architecture, calibration and test examples come from distinct hardware populations, so exchangeability cannot be assumed. Tibshirani et al. [19] established weighted conformal prediction under covariate shift using likelihood-ratio density re-weighting, which cannot be reliably estimated across sparse discrete hardware specifications. In LLM serving, Rif'an et al. [16] apply split-conformal latency bounds to freshness-aware SLO-risk routing across pre-deployed cloud-edge endpoints under stale telemetry. By contrast, when onboarding unprofiled GPUs no target telemetry exists; SHIFT-GPU scales offline conformal intervals empirically by Mahalanobis distance under hardware discrepancy to select power-minimal GPUs.

### 2.4 Active Learning and Few-Shot Adaptation
Active learning aims to maximize predictive accuracy while minimizing labeling budgets [20]. Because passive variance sampling ignores asymmetric SLA decision boundaries, we formulate and empirically test Regret-Oriented Active Acquisition (ROAA) against uniform random, diversity, and uncertainty baselines for ultra-low-shot FiLM adaptation [21].

---

## 3. Problem Formulation

### 3.1 Inference Workload and Hardware Specification Spaces
Let an LLM inference workload be defined as $x = (m, s) \in \mathcal{X}$, where $m \in \mathcal{M}$ contains parameter count $N_{\text{params}}$, hidden dimension $H$, layer count $L$, attention head count $N_h$, key-value head count $N_{kv}$, and KV-cache footprint $C_{kv}$, and $s \in \{\text{offline}, \text{server\_low}, \text{server\_high}\}$ specifies the arrival and batching scenario.

Let a candidate hardware accelerator be defined as $g \in \mathcal{G}$, characterized by memory bandwidth $B_{\text{mem}}$ (GB/s), peak FP16 compute $F_{\text{peak}}$ (TFLOPS), memory capacity $M_{\text{size}}$ (GB), Thermal Design Power $TDP$ (Watts), base clock $f_{\text{base}}$ (MHz), boost ratio $\kappa_{\text{boost}}$, transistor count $C_{\text{trans}}$, and architectural generation $A_{\text{gen}} \in \{\text{Volta}, \text{Turing}, \text{Ampere}, \text{Ada}, \text{Hopper}\}$. Each $(x, g)$ pair exhibits ground-truth Inter-Token Latency $T(x, g) \in \mathbb{R}^+$ (seconds/token) and Mean Operational Power Draw $P(x, g) \in \mathbb{R}^+$ (Watts).

### 3.2 The Constrained Hardware Selection Problem
Given target workload $x \in \mathcal{X}$ and SLA latency threshold $T_{\max} \in \mathbb{R}^+$, the scheduler seeks the power-minimal accelerator satisfying the SLA with confidence $1 - \alpha$:
$$g^* = \arg\min_{g \in \mathcal{G}} P(x, g) \quad \text{subject to} \quad \mathbb{P}\left(T(x, g) \le T_{\max}\right) \ge 1 - \alpha$$

### 3.3 Operational Regret Formulation
Relative to the true empirical Oracle accelerator $g_{\text{oracle}}$, operational deployment regret is defined as:
$$\begin{aligned}
\mathcal{R}(g^* \mid x) &= \max\left(0, P(x, g^*) - P(x, g_{\text{oracle}})\right) \\
&\quad + \lambda_{\text{SLA}} \cdot P(x, g^*) \cdot \mathbb{I}\left(T(x, g^*) > T_{\max}\right)
\end{aligned}$$
where $\lambda_{\text{SLA}} = 5.0$ penalizes SLA breaches. If a risk-calibrated policy abstains from admission despite $\mathcal{G}_{\text{feas}}^{\text{oracle}} \neq \emptyset$, a fixed abstention penalty of 50.0 is assessed.

---

## 4. The SHIFT-GPU Methodology

![Figure 1: Architecture and SLA-constrained decision pipeline of the SHIFT-GPU framework (5-seed physics recombination, empirical shift-scaled mean-ITL bound, power-minimizing GPU selection, and optional few-shot calibration probing).](figures/fig1_architecture.png)

### 4.1 Component A: Deterministic Microarchitectural Roofline Base
Embedding the analytical execution floor of the Roofline model [14] and pairing it with learned residual corrections [13], and accounting for sequence parallelism $B(s)$ ($B(\text{server}) = 1.0$, $B(\text{offline}) = 256.0$), the deterministic Roofline latency lower bound is:
$$T_{\text{roof}}(x, g) = \max\left( \frac{2 \cdot N_{\text{params}}}{B_{\text{mem}}(g) \cdot B(s)}, \frac{2 \cdot N_{\text{params}}}{F_{\text{peak}}(g)} \right)$$
and physical power is bounded from above by Thermal Design Power $TDP(g)$.

### 4.2 Component B: PICAN (Physics-Informed Cross-Attention Network)
PICAN couples decoupled workload and hardware encoders ($w_x, h_g \in \mathbb{R}^d$):
$$\begin{aligned}
w_x &= \text{MLP}_W\left( [x_{\text{cont}} \parallel \text{Embed}(s) \parallel \text{Embed}(A_{\text{model}})] \right), \\
h_g &= \text{MLP}_H\left( [g_{\text{cont}} \parallel \text{Embed}(M_{\text{type}}) \parallel \text{Embed}(A_{\text{gen}})] \right)
\end{aligned}$$
$$Q = W_q w_x, \quad K = W_k h_g, \quad V = W_v h_g$$
$$z_{\text{mca}} = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V, \quad z = \text{LayerNorm}(w_x + z_{\text{mca}})$$

*Mathematical Qualification on Pairwise Attention Dynamics:* In pairwise evaluation ($L_q = 1, L_k = 1$), the softmax over a scalar equals $\mathrm{Softmax}([s]) = 1.0$, so $z_{\text{mca}} = V = W_v h_g$ and gradients to $W_q$ and $K$ through softmax vanish. Consequently, under single-pair inputs the cross-GPU gain over XGBoost (11.98%) and XGBoost+Roofline (10.68%) stems from continuous neural residual interpolation over the Roofline prior rather than cross-token attention filtering, as confirmed by Ablation B (6.42% MLP+Roofline vs. 6.83% PICAN).

Predictions are bounded physically using smooth multiplicative residuals:
$$\hat{T}(x, g) = T_{\text{roof}}(x, g) \cdot \exp\left(\mathrm{softplus}(r_\theta(z))\right), \quad \hat{P}(x, g) = TDP(g) \cdot \sigma\left(p_\theta(z)\right)$$

Each model outputs log-variance $s_\theta(z) \in [-6, 4]$ trained jointly with Smooth L1 regression and Gaussian NLL across $M=5$ seeds ($\{42, 123, 456, 789, 2026\}$) for 150 epochs with cosine annealing:
$$\begin{aligned}
\mathcal{L}_{\text{ITL}} &= \mathrm{SmoothL1}_{\beta=0.05}\!\left(\tilde{r}_\theta, r_{\text{true}}\right) \\
&\quad + \frac{1}{10}\,\mathbb{E}\!\left[\frac{1}{2} e^{-s_\theta} (r_{\text{true}} - \tilde{r}_\theta)^2 + \frac{1}{2} s_\theta\right]
\end{aligned}$$
where $\tilde{r}_\theta = \mathrm{softplus}(r_\theta)$ and $r_{\text{true}} = \log(T / T_{\text{roof}})$. At ensemble inference, aleatoric NLL variance and inter-seed epistemic variance combine as:
$$\begin{aligned}
\hat{T}(x, g) &= T_{\text{roof}}(x, g)\cdot \exp\!\left(\frac{1}{M}\sum_{m=1}^M \tilde{r}_\theta^{(m)}\right), \\
\hat{\sigma}_{\text{total}}(x, g) &= \hat{T}(x, g)\sqrt{\frac{1}{M}\sum_{m=1}^M e^{s_\theta^{(m)}} + \mathrm{Var}_m\!\left(\tilde{r}_\theta^{(m)}\right)}
\end{aligned}$$

### 4.3 Component C: Microarchitectural Covariate Shift Quantification
Covariate discrepancy between an unseen GPU $g_{\text{target}}$ and training hardware manifold $\mathcal{D}_{\text{train}}$ is quantified by regularized Mahalanobis distance:
$$d_{\text{shift}}(g_{\text{target}}, \mathcal{D}_{\text{train}}) = \sqrt{(g_{\text{target}} - \mu_{\text{train}})^T \Sigma_{\text{train}}^{-1} (g_{\text{target}} - \mu_{\text{train}})}$$

### 4.4 Component D: Group-Calibrated Conformal Risk Calibration
On an in-distribution calibration split, normalized residuals $s_i = |y_i - \hat{T}_i| / \hat{\sigma}_{\text{total}}(x_i, g_i)$ yield base quantile $\hat{q}_{1-\alpha}$ ($\alpha = 0.10$), scaled by clipped hardware distance ($\gamma_{\text{shift}} = 0.15, d_{\max} = 5.0$):
$$\hat{q}_{\text{shift}}(g) = \hat{q}_{1-\alpha} \cdot \left(1 + \gamma_{\text{shift}} \cdot \min\left(d_{\text{shift}}(g, \mathcal{D}_{\text{train}}), d_{\max}\right)\right)$$
$$\hat{T}_{\text{upper}}(x, g) = \hat{T}(x, g) + \hat{q}_{\text{shift}}(g) \cdot \hat{\sigma}_{\text{total}}(x, g)$$

### 4.5 Component E: Active Few-Shot Calibration and Boundary Heuristic (ROAA)
To explore SLA boundary sensitivity under small probing budgets $k \in \{1, 3, 5\}$, we define the ROAA heuristic alongside uniform random, K-Means diversity, and maximal uncertainty policies:
$$\alpha_{\text{ROAA}}(x) = \hat{\sigma}_{\text{total}}(x, g) \cdot \exp\left( - \frac{(\hat{T}(x, g) - T_{\max})^2}{2 \hat{\sigma}_{\text{total}}^2(x, g)} \right) \cdot \left(\frac{\hat{P}(x, g)}{TDP(g)}\right)$$
Given $k$ probed points, each ensemble member's FiLM parameters ($z_{\text{adapted}} = \gamma_k \odot z + \beta_k$) are optimized for 35 Adam steps with identity ridge regularization $10^{-2}(\|\gamma_k - \mathbf{1}\|^2 + \|\beta_k\|^2)$.

```
Algorithm 1: SHIFT-GPU Admission Control, Conformal Risk Calibration, and Active Adaptation
Require: Workload x = (m, s), Candidates G, Target SLA T_max, Confidence 1 - alpha, Budget k
Ensure: Optimal Hardware Accelerator g*
1: for all g in G do
2:    Compute deterministic Roofline floor T_roof(x, g)
3:    Evaluate microarchitectural Mahalanobis shift d_shift(g, D_train)
4:    if g is unseen and profiling budget k > 0 then
5:       Select k calibration workloads {x_1, ..., x_k} maximizing acquisition score (e.g., ROAA or Random)
6:       Profile {x_j} on g to measure ground-truth {T_j, P_j}
7:       Calibrate FiLM latent modulation parameters [gamma_k, beta_k]
8:    end if
9:    Infer ensemble prediction T_hat(x, g), power P_hat(x, g), and sigma_total(x, g)
10:   Compute empirical upper latency bound T_upper(x, g) = T_hat(x, g) + q_shift(g) * sigma_total(x, g)
11: end for
12: Determine feasible set G_feasible = {g in G | T_upper(x, g) <= T_max}
13: if G_feasible is non-empty then
14:    return g* = argmin_{g in G_feasible} P_hat(x, g)
15: else
16:    return Abstain or Flag Cluster Capacity Deficit
17: end if
```

---

## 5. Experimental Setup

Evaluations use the public WattGPU repository [11] derived from Watt Counts [22], comprising 4,163 validated vLLM executions across 42 open-source LLMs (124M–27B parameters) and 8 NVIDIA GPUs (V100, T4, A100, A30, L40S, L4, H100, H200). Under our strict **NaN-blinded zero-leakage protocol**, each LOGO fold splits the 7 training GPUs into 80% Train and 20% Calibration, wipes all held-out targets to NaN before feature extraction and inference, and verifies $\max|\hat{y}_{\text{blinded}} - \hat{y}_{\text{eval}}| \le 10^{-7}$. We additionally run 42-fold Leave-One-LLM-Out (LOLO) validation across all distinct foundation models.

---

## 6. Experimental Results and Analysis

### 6.1 E1 & E2: Unseen Hardware (LOGO) and Unseen Model (LOLO) Generalization

#### Table 1: Zero-shot LOGO generalization across 4,163 configurations (8 GPUs)
| Target Metric | Model Architecture | MdAPE (%) | Pearson $r$ | GPU $\tau$ | LLM $\tau$ |
|---|---|---|---|---|---|
| **Inter-Token Latency (ITL)** | Non-Learning Roofline [14] | 38.10 | 0.992 | **0.822** | 0.908 |
| | Matched XGBoost Rerun [11] | 11.98 | 0.983 | 0.676 | 0.922 |
| | XGBoost + Roofline Baseline | 10.68 | 0.992 | 0.687 | 0.933 |
| | **SHIFT-GPU (5-Seed PICAN Ensemble)** | **6.83** (7.22$\pm$0.75) | **0.995** | 0.757 | **0.943** |
| **Mean Power Draw (W)** | Non-Learning TDP Duty Base | 27.35 | 0.834 | 0.616 | 0.768 |
| | **Matched XGBoost Rerun** [11] | **12.52** | 0.973 | 0.681 | **0.812** |
| | SHIFT-GPU (5-Seed PICAN Ensemble) | 13.44 (14.00$\pm$1.56) | **0.978** | **0.707** | **0.812** |

#### Table 1b: 42-fold Leave-One-LLM-Out (LOLO) ITL generalization
| Model Architecture | MdAPE (%) | Pearson $r$ | GPU $\tau$ | LLM $\tau$ |
|---|---|---|---|---|
| Matched XGBoost Rerun [11] | 7.72 | 0.992 | 0.874 | 0.903 |
| XGBoost + Roofline Baseline | 6.72 | **0.996** | 0.881 | 0.906 |
| **SHIFT-GPU (PICAN)** | **6.21** | 0.995 | **0.885** | **0.917** |

#### Table 2: Per-GPU zero-shot LOGO Inter-Token Latency error across 8 GPUs
| Held-Out GPU | Arch. | Shift $d_{\text{shift}}$ | XGBoost | XGB+Roof | SHIFT-GPU | Red. vs. XGB | 2-Sided Cov. | Upper Cov. |
|---|---|---|---|---|---|---|---|---|
| A100 SXM4 40 GB | Ampere | 1.42 | **8.95%** | 12.27% | 11.87% | -32.6% | 62.8% | 100.0% |
| A30 PCIe | Ampere | 3.41 | 17.15% | 5.33% | **5.03%** | +70.7% | 82.9% | 82.9% |
| H100 NVL 94 GB | Hopper | 6.25 | 8.36% | 7.18% | **4.49%** | +46.2% | 65.4% | 65.6% |
| H200 NVL | Hopper | 17.03 | 16.73% | 7.08% | **6.55%** | +60.9% | 75.0% | 100.0% |
| L4 | Ada | 4.95 | 17.39% | 15.98% | **3.31%** | +81.0% | 99.1% | 100.0% |
| L40S | Ada | 10.61 | 10.21% | 7.20% | **4.50%** | +55.9% | 98.5% | 98.7% |
| Tesla T4 | Turing | 2.55 | 13.65% | **11.18%** | 13.42% | +1.7% | 73.2% | 95.1% |
| Tesla V100 SXM2 | Volta | 4.30 | 11.74% | 16.89% | **10.21%** | +13.0% | 68.8% | 68.8% |
| **Overall Population** | **8 GPUs** | **4.95** | **11.98%** | **10.68%** | **6.83%** | **+43.0%** | **77.0%** | **86.8%** |

![Figure 2: Zero-shot prediction calibration and error CDF across 4,163 configurations.](figures/fig2_temporal_dynamics_panel.png)

### 6.2 E3 & E4: Microarchitectural Covariate Shift and Conformal Calibration
Under LOGO evaluation, uncalibrated Gaussian intervals ($\hat{T} \pm 1.645\,\hat{\sigma}_{\text{total}}$) attain 69.5% two-sided (82.8% upper-bound) coverage against the nominal 90% target. Shift-adjusted conformal calibration lifts two-sided empirical coverage to **77.0%** and upper-bound coverage to **86.8%** (reaching 95.1%–100.0% on A100, H200, L4, L40S, and T4), though H100 (65.6%) and V100 (68.8%) remain below 90% because distinct GPU populations violate strict exchangeability.

![Figure 3: Per-GPU LOGO prediction error and shift scaling across 8 accelerators.](figures/fig3_accuracy_efficiency_panel.png)

### 6.3 E5: Active Few-Shot Hardware Profiling Benchmark

#### Table 3: Few-shot FiLM adaptation benchmark strictly on untouched test workloads ($D_{\text{test}} \setminus D_{\text{probe}}$)
| Profiling Budget ($k$) | Acquisition Policy | MdAPE (%) | Pearson $r$ |
|---|---|---|---|
| $k = 0$ (Zero-Shot Ensemble) | Untrained Target Baseline | **6.83** | 0.995 |
| $k = 1$ (One-Shot) | Uniform Random | 7.62 | 0.997 |
| | K-Means Feature Diversity | 10.13 | 0.997 |
| | Maximal Predictive Uncertainty | 7.86 | 0.997 |
| | Boundary Heuristic (ROAA) | 7.93 | 0.996 |
| $k = 3$ (Three-Shot) | Uniform Random | 7.37 | 0.997 |
| | K-Means Feature Diversity | 7.78 | 0.997 |
| | Maximal Predictive Uncertainty | 7.95 | 0.997 |
| | Boundary Heuristic (ROAA) | 8.00 | 0.996 |
| $k = 5$ (Five-Shot) | Uniform Random | 7.38 | **0.997** |
| | K-Means Feature Diversity | 9.11 | **0.997** |
| | Maximal Predictive Uncertainty | 7.98 | **0.997** |
| | Boundary Heuristic (ROAA) | 8.10 | 0.996 |

Uniform Random probing outperforms K-Means diversity, maximal uncertainty, and ROAA across every tested budget ($k \in \{1, 3, 5\}$), while the zero-shot 5-seed ensemble already anchors lower global median error (6.83%).

![Figure 4: Few-shot FiLM adaptation curves and 0.12B–27B parameter scalability.](figures/fig4_computational_performance_panel.png)

### 6.4 E6: SLA-Constrained GPU Selection and Operational Trade-Offs

Unlike prior predictors that evaluate latency or power regression accuracy alone (WattGPU [11], Imai et al. [13]), heterogeneous cost optimizers calibrated on profiled GPUs (FlexLLM [15]), or split-conformal routers over pre-deployed endpoints (Rif'an et al. [16]), this experiment evaluates the end-to-end decision step on held-out hardware: using calibrated latency bounds to choose lower-power GPUs under a mean inter-token latency SLA and measuring the resulting trade-offs in observed violations, workload acceptance, and cluster power draw across 125 cluster workloads.

Because the 4,163 evaluation rows form 778 unique $(\text{model}, \text{scenario}, \text{GPU})$ groups with repeated trials (3–15 repeats per group, mean 5.35 runs; systematic ordering drift in power draw where first-minus-last group rows differ by $+9.86$~W on average), Tables 4 and 4b aggregate repeated measurements per group using a predefined arithmetic `mean` rule, and Table 4c evaluates replay sensitivity across `mean`, `median`, `worst_itl` ($\max T_{\text{true}}$), and chronological `last_row` overwrite rules.

#### Table 4: Production hardware recommendation benchmark under 35 ms latency SLA (predefined mean aggregation)
| Selection Policy | Accepted Workloads | Abstention (%) | SLA Violations | Mean Power (W) | Mean Regret |
|---|---|---|---|---|---|
| Minimum TDP (Naive) | 125 / 125 | 0.0 | 44 / 125 (35.2%) | **107.3** | 151.9 |
| Minimum TDP + Roofline | 125 / 125 | 0.0 | 12 / 125 (9.6%) | 113.2 | 69.7 |
| Point Estimate (Matched XGBoost) | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 113.0 | **2.3** |
| Point Estimate (XGBoost + Roofline) | 125 / 125 | 0.0 | 1 / 125 (0.8%) | 113.0 | 4.9 |
| Calibrated Conformal (Matched XGBoost) | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 113.7 | 3.0 |
| Point Estimate (SHIFT-GPU PICAN) | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 123.4 | 12.7 |
| **SHIFT-GPU (Risk-Calibrated)** | **125 / 125** | **0.0** | **0 / 125 (0.0%)** | 123.2 | 12.5 |
| True Empirical Oracle | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 110.7 | 0.0 |

#### Table 4b: Multi-SLA sensitivity across latency thresholds $T_{\max} \in \{20, 25, 30, 35, 40\}$ ms (predefined mean aggregation)
| Latency SLA | Policy | Accepted | Abstain (%) | SLA Violations | Mean Power (W) | Mean Regret |
|---|---|---|---|---|---|---|
| **$T_{\max} = 20$ ms** | Minimum TDP (Naive) | 125 / 125 | 0.0 | 64 / 125 (51.2%) | 107.3 | 198.6 |
| | Minimum TDP + Roofline | 125 / 125 | 0.0 | 31 / 125 (24.8%) | 112.4 | 111.0 |
| | Matched XGBoost Point | 125 / 125 | 0.0 | 2 / 125 (1.6%) | 126.6 | 12.6 |
| | XGBoost + Roofline Point | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 121.2 | 3.5 |
| | Matched XGBoost (Calibrated) | 125 / 125 | 0.0 | 2 / 125 (1.6%) | 129.1 | 15.1 |
| | SHIFT-GPU PICAN Point | 125 / 125 | 0.0 | 3 / 125 (2.4%) | 126.4 | 15.7 |
| | **SHIFT-GPU (Risk-Calibrated)** | **125 / 125** | **0.0** | **0 / 125 (0.0%)** | **129.3** | **11.6** |
| | True Empirical Oracle | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 117.7 | 0.0 |
| **$T_{\max} = 25$ ms** | Minimum TDP (Naive) | 125 / 125 | 0.0 | 58 / 125 (46.4%) | 107.3 | 189.5 |
| | Minimum TDP + Roofline | 125 / 125 | 0.0 | 12 / 125 (9.6%) | 111.1 | 24.2 |
| | Matched XGBoost Point | 125 / 125 | 0.0 | 3 / 125 (2.4%) | 117.1 | 11.3 |
| | XGBoost + Roofline Point | 125 / 125 | 0.0 | 2 / 125 (1.6%) | 114.6 | 5.9 |
| | Matched XGBoost (Calibrated) | 125 / 125 | 0.0 | 2 / 125 (1.6%) | 124.6 | 16.0 |
| | SHIFT-GPU PICAN Point | 125 / 125 | 0.0 | 3 / 125 (2.4%) | 124.5 | 17.5 |
| | **SHIFT-GPU (Risk-Calibrated)** | **125 / 125** | **0.0** | **0 / 125 (0.0%)** | **125.5** | **13.0** |
| | True Empirical Oracle | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 112.5 | 0.0 |
| **$T_{\max} = 30$ ms** | Minimum TDP (Naive) | 125 / 125 | 0.0 | 49 / 125 (39.2%) | 107.3 | 171.7 |
| | Minimum TDP + Roofline | 125 / 125 | 0.0 | 7 / 125 (5.6%) | 112.0 | 31.9 |
| | Matched XGBoost Point | 125 / 125 | 0.0 | 1 / 125 (0.8%) | 113.7 | 4.9 |
| | XGBoost + Roofline Point | 125 / 125 | 0.0 | 1 / 125 (0.8%) | 113.2 | 4.5 |
| | Matched XGBoost (Calibrated) | 125 / 125 | 0.0 | 1 / 125 (0.8%) | 114.7 | 6.0 |
| | SHIFT-GPU PICAN Point | 125 / 125 | 0.0 | 2 / 125 (1.6%) | 123.8 | 16.4 |
| | **SHIFT-GPU (Risk-Calibrated)** | **125 / 125** | **0.0** | **0 / 125 (0.0%)** | **124.3** | **13.0** |
| | True Empirical Oracle | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 111.3 | 0.0 |
| **$T_{\max} = 35$ ms** | Minimum TDP (Naive) | 125 / 125 | 0.0 | 44 / 125 (35.2%) | 107.3 | 151.9 |
| | Minimum TDP + Roofline | 125 / 125 | 0.0 | 12 / 125 (9.6%) | 113.2 | 69.7 |
| | Matched XGBoost Point | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 113.0 | 2.3 |
| | XGBoost + Roofline Point | 125 / 125 | 0.0 | 1 / 125 (0.8%) | 113.0 | 4.9 |
| | Matched XGBoost (Calibrated) | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 113.7 | 3.0 |
| | SHIFT-GPU PICAN Point | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 123.4 | 12.7 |
| | **SHIFT-GPU (Risk-Calibrated)** | **125 / 125** | **0.0** | **0 / 125 (0.0%)** | **123.2** | **12.5** |
| | True Empirical Oracle | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 110.7 | 0.0 |
| **$T_{\max} = 40$ ms** | Minimum TDP (Naive) | 125 / 125 | 0.0 | 40 / 125 (32.0%) | 107.3 | 129.4 |
| | Minimum TDP + Roofline | 125 / 125 | 0.0 | 12 / 125 (9.6%) | 112.3 | 55.6 |
| | Matched XGBoost Point | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 112.7 | 2.0 |
| | XGBoost + Roofline Point | 125 / 125 | 0.0 | 0 / 125 (0.0\%) | 112.7 | 2.0 |
| | Matched XGBoost (Calibrated) | 125 / 125 | 0.0 | 1 / 125 (0.8%) | 113.0 | 4.9 |
| | SHIFT-GPU PICAN Point | 125 / 125 | 0.0 | 3 / 125 (2.4%) | 122.3 | 20.2 |
| | **SHIFT-GPU (Risk-Calibrated)** | **125 / 125** | **0.0** | **0 / 125 (0.0%)** | **123.4** | **12.7** |
| | True Empirical Oracle | 125 / 125 | 0.0 | 0 / 125 (0.0%) | 110.6 | 0.0 |

#### Table 4c: Replay aggregation sensitivity across all 778 repeated-measurement groups (0 abstentions across all cells)
| Rule | SLA | Min-TDP+Roof | XGB Point | XGB+Roof | XGB Calibrated | PICAN Point | SHIFT-GPU (Cal.) |
|---|---|---|---|---|---|---|---|
| `mean` | 20–40 ms | 31, 12, 7, 12, 12 / 125 | 2, 3, 1, 0, 0 / 125 | 0, 2, 1, 1, 0 / 125 | 2, 2, 1, 0, 1 / 125 (113.0–129.1 W) | 3, 3, 2, 0, 3 / 125 | **0 / 125 everywhere (123.2–129.3 W)** |
| `median` | 20–40 ms | 31, 12, 7, 12, 12 / 125 | 2, 3, 1, 0, 0 / 125 | 0, 2, 1, 1, 0 / 125 | 2, 2, 1, 0, 1 / 125 (114.4–130.5 W) | 3, 3, 2, 0, 3 / 125 | **0 / 125 everywhere (124.7–130.7 W)** |
| `worst_itl` | 20–40 ms | 31, 12, 8, 12, 12 / 125 | 2, 3, 1, 0, 0 / 125 | 0, 2, 1, 1, 0 / 125 | 2, 2, 1, 0, 1 / 125 (113.0–129.1 W) | 3, 4, 2, 0, 3 / 125 | **0 / 125 everywhere (123.2–129.3 W)** |
| `last_row` | 20–40 ms | 31, 11, 7, 12, 11 / 125 | 2, 3, 1, 0, 0 / 125 | 0, 1, 1, 1, 0 / 125 | 2, 1, 1, 0, 0 / 125 (105.7–120.7 W) | 3, 3, 2, 0, 2 / 125 | **0 / 125 everywhere (115.0–121.1 W)** |

Across all five evaluated thresholds, **risk-calibrated SHIFT-GPU is the only evaluated non-oracle policy maintaining 0 / 125 (0.0%) SLA violations with 0 abstentions**, whereas conformal-calibrated XGBoost incurs 2 violations at 20 ms for nearly identical power (129.06 W vs. 129.32 W) while matching 0 violations at lower power under the relaxed 35 ms threshold (113.65 W vs. 123.15 W). Table 4c confirms SHIFT-GPU's zero-violation rate holds invariantly across `mean`, `median`, `worst_itl`, and `last_row` rules.

![Figure 5: Empirical relative error distributions across NVIDIA GPU microarchitectural families.](figures/fig5_per_architecture_error_panel.png)

![Figure 6: Cumulative operational deployment regret over 125 workloads at T_max = 20 ms, 30 ms, and 35 ms.](figures/fig6_cumulative_regret_panel.png)

### 6.5 E7: Systematic Ablation Study

#### Table 5: Systematic ablation study across identical 5-seed LOGO folds
| Model Architecture / Variant | ITL MdAPE (%) | Upper Coverage (%) | SLA Violation Rate (35 ms) |
|---|---|---|---|
| **Full Proposed SHIFT-GPU (PICAN + Roofline + Conformal)** | **6.83** | **86.8** | **0 / 125 (0.0%)** |
| Ablation A: Without Physics Roofline (Pure Attention) | 31.70 | 90.9 | 5 / 125 (4.0%) |
| Ablation B: Without Cross-Attention (Flat MLP + Roofline) | 6.42 | 87.4 | 1 / 125 (0.8%) |
| Baseline C: XGBoost + Roofline | 10.68 | 83.8 | 1 / 125 (0.8%) |
| Baseline D: Matched XGBoost [11] | 11.98 | 84.5 | 0 / 125 (0.0%) |

Ablating the Roofline base (Ablation A) surges zero-shot latency error from 6.83% to 31.70% (+364%, $4.64\times$) and elevates SLA violations to 4.0% (5 / 125). Both smooth neural Roofline-residual models (PICAN 6.83% with 0.0% SLA violations, Flat MLP+Roofline 6.42% with 0.8% violations) fall within single-seed variation ($\pm 0.75\%$) and substantially outperform XGBoost+Roofline (10.68%) and Matched XGBoost (11.98%). These comparisons support the use of neural Roofline-residual models under the evaluated GPU holdouts.

![Figure 7: Systematic component ablation and 35 ms selection frontier.](figures/fig7_summary_heatmap.png)

---

## 7. Discussion and Systems Implications

### 7.1 Operational Energy vs. Instantaneous Power
Total request energy depends on execution time as well as instantaneous power draw: $E = \int_0^T P(t) dt \approx P_{\text{mean}} \cdot T_{\text{total}}$. Higher-throughput GPUs finishing inference bursts faster frequently consume less total Joules than low-TDP accelerators running slowly.

### 7.2 Integration into Cloud Schedulers (Kubernetes / Slurm)
SHIFT-GPU integrates into cluster orchestrators as a lightweight admission controller alongside node-level power coordination [5, 6, 7]. While queueing-theoretic studies analyze end-to-end power versus response-time trade-offs under active queueing [10], SHIFT-GPU targets offline placement and calibrates empirical upper bounds specifically on **mean inter-token latency** rather than measuring queueing delay or tail percentiles (p95/p99 ITL). In a dedicated CPU timing benchmark (`table_scheduler_timing.csv`) spanning 250 post-warmup single-query evaluations over the 10-model ensemble (five ITL + five power), conformal upper bounds, and feasibility ranking over 8 candidate GPUs, placement inference completes in **8.61 ms median (10.35 ms mean, 18.08 ms p95)**. When unfamiliar hardware is encountered ($d_{\text{shift}} > 3.0$), the scheduler widens conformal bounds automatically via Mahalanobis distance and can optionally trigger uniform random probing once larger calibration batches are justified.

---

## 8. Threats to Validity and Limitations

* **Calibration under hardware shift:** Split conformal prediction requires exchangeability, which distinct GPU populations violate. Shift-adjusted calibration lifts coverage to 86.8% (upper) and 77.0% (two-sided), vs. 82.8% and 69.5% uncalibrated, both below the nominal 90% target. Coverage varies by GPU, including H100 NVL (65.6%) and V100 (68.8%).
* **Workload-hardware attention dynamics:** Under pairwise inputs ($L_k = 1$), $\mathrm{softmax}=1.0$, making dual-encoder PICAN (6.83%, 0.0% SLA violations) and concatenated MLP+Roofline (6.42%, 0.8% violations) empirically comparable within single-seed spread ($\pm 0.75\%$). Extending to list-wise multi-GPU sequences ($L_k > 1$) is left for future work.
* **Power prediction and conservative hedging:** In leave-one-GPU-out evaluation, 5-seed PICAN records 13.44% power MdAPE, compared with 12.52% for matched XGBoost. At the 35 ms threshold under predefined mean group aggregation, matched XGBoost point prediction (113.0 W), conformal-calibrated XGBoost (113.65 W), and calibrated SHIFT-GPU (123.15 W) all record zero observed violations in offline replay (vs. 105.7 W, 106.3 W, and 115.0 W under last-row selection); under the tighter 20 ms SLA, calibrated SHIFT-GPU eliminates calibrated XGBoost's 2 violations at nearly identical power (129.32 W vs. 129.06 W). Calibrated SHIFT-GPU records zero observed violations and zero abstentions at each of the five tested thresholds.
* **Few-shot acquisition:** Uniform Random (7.37%–7.62%) outperformed ROAA (7.93%–8.10%) at $k \in \{1, 3, 5\}$, while zero-shot 5-seed ensembles already reached 6.83%.
* **Hardware & software scope:** Evaluation spans 8 NVIDIA GPUs running vLLM under FP16/BF16 precision.

---

## 9. Conclusion

We presented SHIFT-GPU, an applied framework that converts calibrated estimates of mean inter-token latency on held-out GPUs into power-minimizing, SLA-constrained hardware selections and quantifies the resulting trade-offs. Distinct from unseen-GPU regression models (WattGPU [11]), Roofline latency correctors (Imai et al. [13]), heterogeneous cost optimizers over profiled GPUs (FlexLLM [15]), and conformal routers over pre-deployed endpoints (Rif'an et al. [16]), calibrated SHIFT-GPU achieves **zero observed violations and zero abstentions among 125 workloads at each of five thresholds** ($T_{\max} \in \{20, 25, 30, 35, 40\}$ ms) across mean, median, worst-case, and chronological last-row aggregation. At 20 ms under mean aggregation, calibrated SHIFT-GPU eliminates conformal-calibrated XGBoost's 2 violations (1.6%) at nearly identical power (129.32 W vs. 129.06 W), whereas at 35 ms calibrated XGBoost matches zero violations at lower power (113.65 W vs. 123.15 W). The empirical upper latency bound reaches 86.8% held-out coverage.

Under NaN-blinded LOGO evaluation across 4,163 configurations (42 LLMs, 8 NVIDIA GPUs), SHIFT-GPU lowers ITL MdAPE from 11.98% (matched XGBoost) and 10.68% (Roofline XGBoost) to **6.83%**, and reaches **6.21%** under 42-model LOLO validation (vs. 7.72%). Removing the Roofline floor degrades MdAPE to 31.70%, while a flat Roofline MLP reaches 6.42%—confirming the value of Roofline-guided neural prediction while leaving any cross-attention gain unestablished. Small-shot FiLM probing ($k \in \{1, 3, 5\}$) increases median latency error relative to the zero-shot ensemble. Together, these findings establish the practical accuracy, safety margins, and power trade-offs of uncertainty-aware GPU selection on unseen hardware.

---

## Data and Code Availability

All source code, deterministic Roofline engine, 5-seed evaluation pipelines, NaN-blinded verification checks, and figure/table generation scripts are publicly available at: `https://github.com/PandiaJason/SHIFT-GPU`. The underlying empirical profiling dataset builds upon WattGPU [11].

---

## References

1. Strubell, E., Ganesh, A., McCallum, A., 2019. Energy and policy considerations for deep learning in NLP. In: Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL), pp. 3645–3650. https://doi.org/10.18653/v1/P19-1355.
2. Patterson, D., Gonzalez, J., Le, Q., Liang, C., Munguia, L.-M., Rothchild, D., So, D., Texier, M., Dean, J., 2021. Carbon Emissions and Large Neural Network Training. arXiv preprint arXiv:2104.10350. https://arxiv.org/abs/2104.10350.
3. Desislavov, R., Martínez-Plumed, F., Hernández-Orallo, J., 2023. Trends in AI inference energy consumption: Beyond the performance-vs-parameter laws of deep learning. Sustainable Computing: Informatics and Systems 38, 100857. https://doi.org/10.1016/j.suscom.2023.100857.
4. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., Stoica, I., 2023. Efficient memory management for large language model serving with PagedAttention. In: Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP), pp. 611–626. https://doi.org/10.1145/3600006.3613165.
5. Malekloo, M.-H., Kara, N., El Barachi, M., 2018. An energy efficient and SLA compliant approach for resource allocation and consolidation in cloud computing environments. Sustainable Computing: Informatics and Systems 17, 9–24. https://doi.org/10.1016/j.suscom.2018.02.001.
6. Kumar, Y., Kaul, S., Hu, Y.-C., 2022. Machine learning for energy-resource allocation, workflow scheduling and live migration in cloud computing: State-of-the-art survey. Sustainable Computing: Informatics and Systems 36, 100780. https://doi.org/10.1016/j.suscom.2022.100780.
7. Azimi, R., Jing, C., Reda, S., 2020. PowerCoord: Power capping coordination for multi-CPU/GPU servers using reinforcement learning. Sustainable Computing: Informatics and Systems 28, 100412. https://doi.org/10.1016/j.suscom.2020.100412.
8. Castaño, J., Bustillo, J., Franch, X., Martínez-Fernández, S., 2026. Data-driven multi-objective optimization of ML inference hardware configurations for energy, performance and cost. Sustainable Computing: Informatics and Systems 50, 101347. https://doi.org/10.1016/j.suscom.2026.101347.
9. Aguirre-Usandizaga, J., Torre-Bastida, A. I., Linares de la Puerta, M., Almeida, A., 2026. A forecasting-based perception layer for energy-aware resource management in LLM serving deployed on high-performance computing clusters. Sustainable Computing: Informatics and Systems 50, 101333. https://doi.org/10.1016/j.suscom.2026.101333.
10. Yao, Y., Zhu, B., Xiao, Y., Liu, H., 2025. Trade-offs between power consumption and response time in deep learning systems: A queueing model perspective. Sustainable Computing: Informatics and Systems 48, 101220. https://doi.org/10.1016/j.suscom.2025.101220.
11. Fadel Argerich, M., Fürst, J., Patiño-Martínez, M., 2026. WattGPU: Predicting inference power and latency on unseen GPUs and LLMs. In: Proceedings of the 1st Workshop on Sustainability and Resource-Efficiency of Artificial Intelligence @ IJCAI 2026, CEUR Workshop Proceedings, vol. 4275, CEUR-WS.org; arXiv:2607.02391. https://ceur-ws.org/Vol-4275/paper7.pdf.
12. Chen, T., Guestrin, C., 2016. XGBoost: A scalable tree boosting system. In: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), ACM, pp. 785–794. https://doi.org/10.1145/2939672.2939785.
13. Imai, S., Nakazawa, R., Amaral, M., Choochotkaew, S., Chiba, T., 2024. Predicting LLM Inference Latency: A Roofline-Driven ML Method. In: Workshop on Machine Learning for Systems at NeurIPS. https://research.ibm.com/publications/predicting-llm-inference-latency-a-roofline-driven-ml-method.
14. Williams, S., Waterman, A., Patterson, D., 2009. Roofline: An insightful visual performance model for multicore architectures. Communications of the ACM 52 (4), 65–76. https://doi.org/10.1145/1498765.1498785.
15. Kim, K., Kim, J., Kim, J. J., Li, D., Kim, Y., 2025. FlexLLM: Flexible and cost-efficient LLM serving with heterogeneous GPUs. In: Proceedings of the IEEE 33rd International Symposium on Modeling, Analysis and Simulation of Computer and Telecommunication Systems (MASCOTS), IEEE, pp. 1–8. https://doi.org/10.1109/MASCOTS67699.2025.11283352.
16. Rif'an, M., Billiranto, M. N., Basri, H., 2026. Freshness-aware LLM inference routing across heterogeneous cloud-edge domains: Empirical evaluation of SLO-risk calibration under stale telemetry. Network 6 (4), 108. https://doi.org/10.3390/network6040108.
17. Aminabadi, R. Y., Rajbhandari, S., Awan, A. A., Li, C., Li, D., Zheng, E., Ruwase, O., Smith, S., Zhang, M., Rasley, J., He, Y., 2022. DeepSpeed-Inference: Enabling efficient inference of transformer models at unprecedented scale. In: Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC), pp. 1–15. https://doi.org/10.1109/SC41404.2022.00051.
18. Angelopoulos, A. N., Bates, S., 2023. Conformal Prediction: A Gentle Introduction. Foundations and Trends in Machine Learning 16 (4), 494–591. https://doi.org/10.1561/2200000101.
19. Tibshirani, R. J., Barber, R. F., Candès, E., Ramdas, A., 2019. Conformal prediction under covariate shift. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 32, pp. 2526–2536.
20. Settles, B., 2009. Active learning literature survey. Computer Sciences Technical Report 1648, University of Wisconsin–Madison.
21. Perez, E., Strub, F., de Vries, H., Dumoulin, V., Courville, A., 2018. FiLM: Visual reasoning with a general conditioning layer. In: Proceedings of the AAAI Conference on Artificial Intelligence, vol. 32, pp. 3942–3951. https://doi.org/10.1609/aaai.v32i1.11671.
22. Fadel Argerich, M., Fürst, J., Patiño-Martínez, M., 2026. Watt Counts: Energy-Aware Benchmark for Sustainable LLM Inference on Heterogeneous GPU Architectures. arXiv preprint arXiv:2604.09048. https://arxiv.org/abs/2604.09048.
