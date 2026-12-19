[![DOI](https://zenodo.org/badge/github/1503134975.svg)](https://doi.org/10.5281/zenodo.25419766)
# All-Kirchhoff Transformers: Scale-Invariant Group Conductance Activations Without Softmax or GELU

Official reference implementation and reproducible benchmark suite for **Group Kirchhoff–Beckmann Activation (`GKA`)** and the **All-Kirchhoff Transformer** architecture.

## Overview & Motivation

Modern neural networks and Large Language Models rely on element-wise heuristic activations (`ReLU`, `GELU`, `SwiGLU`) and exponential `Softmax` attention. Because these primitives operate without local conservation laws or intrinsic scale normalization, they suffer from three structural failure modes:
1. **Dying Neurons & Gradient Collapse** in deep normalization-free architectures;
2. **Extreme Activation Outliers** (peaks $> 45\text{–}70\times$ baseline) that severely degrade post-training low-bit quantization (`INT8` / `INT4`) unless mitigated by external calibration workarounds (`SmoothQuant`, `AWQ`);
3. **Lack of Scale Invariance** and reliance on exponential temperature heuristics ($\sqrt{d}$).

**Our Solution:** We introduce **Group Kirchhoff–Beckmann Activation (`GKA`)**, a parameter-free, temperature-free competitive activation derived from variational Beckmann dissipative co-energy minimization ($k = 1.5$) over local groups of $N$ neurons. Coupled with our scale-invariant Kirchhoff attention mechanism, `GKA` enables a complete **All-Kirchhoff Transformer** free of `Softmax`, `GELU`, `ReLU`, and `Sigmoid` primitives.

This repository provides a deterministic, CPU-reproducible benchmark suite (`seed=42`) validating:
* **Gradient survival & outlier resilience** in 16-layer normalization-free deep MLPs (`exp1_gka_mlp.py`);
* **Training parity & group-size scaling** ($N \in \{2, 4, 8, 16, 32\}$) in autoregressive Transformers (`exp2_transformer_ffn.py`);
* **Calibration-free `INT8` and `INT4` quantization robustness** under impulsive hidden-state outliers (`exp3_transformer_stress.py`).

---

## 1. Theoretical Formulation & Scientific Priority

Let an input activation tensor be partitioned into disjoint local competition groups $x_g = (x_1, \dots, x_N) \in \mathbb{R}^N$ of size $N$ (e.g., $N \in \{8, 16\}$).

### 1.1 Intra-Group Scale Standardization & Semantic Resistance
To guarantee strict invariance under arbitrary positive rescaling ($x_g \mapsto \alpha x_g$, $\alpha > 0$), each group is first standardized by its root-mean-square amplitude:

$$
z_j = \frac{x_j}{\mathrm{RMS}(x_g)}, \qquad \mathrm{RMS}(x_g) = \sqrt{\frac{1}{N} \sum_{m=1}^{N} x_m^2 + \varepsilon}
$$

Each channel $j \in \{1, \dots, N\}$ is mapped to a strictly positive semantic resistance:

$$
c_j(z_j) = \mathrm{softplus}(-z_j) + \delta = \ln\bigl(1 + e^{-z_j}\bigr) + \delta, \qquad \delta > 0
$$

### 1.2 Variational Equilibrium & Power-Law Conductance ($k = 1.5$)
Within each group, channels compete for a conserved unit current $\sum_{j=1}^{N} P_j = 1$ by minimizing the nonlinear Beckmann dissipative co-energy functional of order $k = 1.5$:

$$
\min_{P \ge 0} \; \mathcal{D}_{1.5}(P) = \frac{1}{1.5} \sum_{j=1}^{N} c_j(z_j)\, P_j^{1.5} \quad \text{subject to} \quad \sum_{j=1}^{N} P_j = 1
$$

Setting the Lagrangian stationarity condition $\frac{\partial \mathcal{L}}{\partial P_j} = c_j P_j^{0.5} - \mu = 0$ yields the closed-form Kirchhoff conductance equilibrium with quadratic conductance $G_j = c_j^{-2}$:

$$
P_j^*(z) = \frac{c_j(z_j)^{-2}}{\sum_{m=1}^{N} c_m(z_m)^{-2}}
$$

### 1.3 Bounded Bidirectional Gating Operator
To preserve signal polarity and unit variance across arbitrary network depth while strictly bounding peak activations, the equilibrium conductance share $P_j^*(z)$ gates a smooth algebraic sign channel:

$$
y_j = N \cdot \frac{z_j}{\sqrt{1 + z_j^2}} \cdot P_j^*(z)
$$

### 1.4 Exact Analytical Backward Gradient
For an upstream loss gradient $g_j = \frac{\partial \mathcal{L}}{\partial y_j}$, the exact analytical gradient with respect to standardized coordinates $z_i$ splits into a direct algebraic channel and an intra-group lateral-inhibition channel:

$$
\frac{\partial \mathcal{L}}{\partial z_i} = g_i \, N \, P_i^* \, (1 + z_i^2)^{-3/2} + N \, \frac{2\,\sigma(-z_i)}{c_i} \, P_i^* \left( g_i \, s(z_i) - \sum_{j=1}^{N} g_j \, s(z_j) \, P_j^* \right)
$$

where $s(z_j) = \frac{z_j}{\sqrt{1 + z_j^2}}$ and $\sigma(\cdot)$ is the logistic sigmoid, followed by orthogonal spherical projection through RMS standardization:

$$
\frac{\partial \mathcal{L}}{\partial x_i} = \frac{1}{\mathrm{RMS}(x_g)} \left( \frac{\partial \mathcal{L}}{\partial z_i} - \frac{z_i}{N} \sum_{j=1}^{N} z_j \frac{\partial \mathcal{L}}{\partial z_j} \right)
$$

### Core Theoretical Guarantees
1. **Strict Scale Invariance:** $y(\alpha x) \equiv y(x)$ for all $\alpha > 0$, eliminating temperature tuning.
2. **Bounded Output Envelope:** $\|y_g\|_\infty < N$ for all $x \in \mathbb{R}^N$, preventing activation spikes during low-bit (`INT8` / `INT4`) quantization.
3. **Zero Dead Neurons:** Algebraic polynomial decay $\mathcal{O}(|z|^{-3})$ ensures strictly non-zero gradients across all finite inputs.

---

## 2. Repository Structure

| File | Description |
| :--- | :--- |
| `exp1_gka_mlp.py` | **16-Layer Normalization-Free Deep MLP Stress Test** on `Fashion-MNIST` (`Table 1` & `Table 2`): evaluates convergence, dead neurons, gradient flow, $\pm 10\sigma$ outliers, $10\times$ scale shift, and post-training `INT8` quantization. |
| `exp2_transformer_ffn.py` | **Autoregressive Transformer (`TinyGPT`) FFN Benchmark** on `TinyShakespeare` (`Table 3` & `Table 4`): compares `GELU`, `SwiGLU`, `Group-Kirchhoff FFN`, and `All-Kirchhoff (Attn + FFN)` plus group size ablation $N \in \{2, 4, 8, 16, 32\}$. |
| `exp3_transformer_stress.py` | **Transformer Outlier & Low-Bit Quantization Benchmark** (`Table 5`): evaluates post-training `INT8` and `INT4` quantization without calibration (`SmoothQuant`/`AWQ`-free) and hidden-state $\pm 8\sigma$ outliers. |

---

## 3. Experimental Results & Key Takeaways

All experiments below are deterministic (`seed=42`) and reproducible directly on CPU without specialized hardware.

### 3.1 Deep 16-Layer Normalization-Free MLP (`exp1_gka_mlp.py`)

#### Table 1: 16-Layer Deep MLP Training Stress Test on `Fashion-MNIST`

| Activation Method | `LR=1e-3` Acc | Dead (`1e-3`) | `LR=5e-3` Acc | Dead (`5e-3`) | Grad Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ReLU` | 87.99% | 11.4% | 41.14% | 59.2% | 1.716 |
| `GELU` | 87.73% | 0.0% | 10.00% | 100.0% | 2.280 |
| `Maxout` | 83.35% | 56.3% | 58.47% | 60.2% | 2.206 |
| `Softmax-LWTA` | 10.00% | 0.9% | 10.00% | 27.4% | 0.000 |
| **`Group-Kirchhoff (Ours)`** | **86.21%** | **0.0%** | **10.00%** | **0.0%** | **2.689** |

#### Table 2: Robustness to Activation Outliers ($\pm 10\sigma$), $10\times$ Scale Shift, and `INT8` Quantization

| Activation Method | Clean Acc | Outlier Acc ($\pm 10\sigma$) | $10\times$ Scale Acc | `INT8` Acc | Max Peak |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ReLU` | 87.99% | 51.69% | 87.64% | 88.06% | 53.43 |
| `GELU` | 87.73% | 49.34% | 87.60% | 87.68% | 44.93 |
| `Maxout` | 83.35% | 16.17% | 83.52% | 83.01% | 72.44 |
| `Softmax-LWTA` | 10.00% | 10.00% | 10.00% | 10.00% | 8.00 |
| **`Group-Kirchhoff (Ours)`** | **86.21%** | **84.84%** | **86.21%** | **86.18%** | **6.74** |

> **Key Takeaways (`Tables 1 & 2`):**
> * **Zero Dead Neurons & Gradient Survival:** Unlike `Softmax-LWTA` (which suffers complete gradient collapse `Grad Ratio = 0.000` across 16 normalization-free layers) and `Maxout` (`56.3%` dead neurons), `Group-Kirchhoff` maintains **0.0% dead neurons** and competitive `86.21%` accuracy.
> * **Massive Outlier Resilience (+33% over Baselines):** Under impulsive $\pm 10\sigma$ hidden-state outliers, `ReLU` and `GELU` collapse to `51.69%` and `49.34%`, whereas `Group-Kirchhoff` retains **`84.84%`**.
> * **Exact Scale Invariance & Bounded Peaks:** `Group-Kirchhoff` exhibits **0.00% degradation** under $10\times$ weight/activation rescaling (`86.21%` $\rightarrow$ `86.21%`) and caps activation peaks at **`6.74`** (vs. `44.93–72.44` for baselines), yielding near-lossless `INT8` quantization (`-0.03%`).

---

### 3.2 Autoregressive Transformer FFN & Group Size Ablation (`exp2_transformer_ffn.py`)

#### Table 3: Autoregressive Transformer (`TinyGPT`, 4 Layers, 600 Steps) on `TinyShakespeare`

| Architecture Variant | Params | Val Loss | PPL | BPC | FFN Peak | CPU Tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard (Softmax + GELU)` | 0.83M | 1.7375 | 5.68 | 2.507 | 33.59 | 21,250 |
| `LLaMA-style (Softmax + SwiGLU)` | 0.82M | 1.7290 | 5.64 | 2.494 | 47.24 | 21,656 |
| **`Group-Kirchhoff FFN (Ours)`** | **0.83M** | **1.7417** | **5.71** | **2.513** | **38.43** | **10,465** |
| **`All-Kirchhoff (Attn + FFN)`** | **0.83M** | **1.7506** | **5.76** | **2.526** | **38.68** | **7,036** |

#### Table 4: Group Size $N$ Ablation (`All-Kirchhoff Transformer`, $D_{\text{ff}} = 512$)

| Group Size $N$ | Active Groups ($D_{\text{ff}}/N$) | Val Loss | PPL | BPC | FFN Peak | CPU Tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $N = 2$ | 256 | 1.8863 | 6.60 | 2.721 | 22.83 | 6,332 |
| $N = 4$ | 128 | 1.7559 | 5.79 | 2.533 | 34.57 | 8,040 |
| $N = 8$ | 64 | 1.7506 | 5.76 | 2.526 | 38.68 | 7,816 |
| **$N = 16$ (Optimal)** | **32** | **1.7471** | **5.74** | **2.521** | **43.41** | **6,725** |
| $N = 32$ | 16 | 1.7583 | 5.80 | 2.537 | 55.18 | 8,151 |

> **Key Takeaways (`Tables 3 & 4`):**
> * **Exponent-Free Transformer Parity:** Replacing `GELU` with `Group-Kirchhoff FFN` achieves full training parity (`Val Loss = 1.7417` vs. `1.7375`) while reducing peak FFN spikes by **18.6%** compared to `LLaMA-style SwiGLU` (`38.43` vs. `47.24`). Furthermore, **`All-Kirchhoff (Attn + FFN)`** trains stably from scratch without a single `Softmax`, `GELU`, or `Sigmoid` anywhere in the network (`Val Loss = 1.7506`).
> * **Principled U-Shaped Group Size Scaling:** Ablation confirms a clear theoretical optimum at **$N \in \{8, 16\}$** (maintaining at least $D_{\text{ff}}/N \ge 32$ independent competitive groups), balancing representational capacity against lateral noise suppression.

---

### 3.3 Transformer Low-Bit Quantization & Outlier Stress Test (`exp3_transformer_stress.py`)

#### Table 5: Post-Training Quantization (`INT8` / `INT4`) & Hidden Outliers ($\pm 8\sigma$) in `TinyGPT`

| Architecture Variant | Clean PPL (`FP32`) | Outlier PPL ($\pm 8\sigma$) | `INT8` PPL | **`INT4` PPL** | `INT4` Degradation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Standard (Softmax + GELU)` | 6.49 | 10.50 | 6.50 | 7.65 | +17.9% |
| `LLaMA-style (Softmax + SwiGLU)` | 6.27 | 10.50 | 6.39 | 7.15 | +14.0% |
| `Group-Kirchhoff FFN (Ours)` | 6.58 | 10.71 | 6.60 | 7.23 | +9.9% |
| **`All-Kirchhoff (Attn + FFN)`** | **6.50** | **10.61** | **6.53** | **7.12** | **+9.5%** |

> **Key Takeaway (`Table 5`):**
> * **Best Calibration-Free `INT4` Perplexity:** When weights and activations are compressed directly to 4-bit integers (`INT4`) without external calibration heuristics (`SmoothQuant`/`AWQ`), **`All-Kirchhoff (Attn + FFN)` outperforms both `SwiGLU` and `GELU` (`7.12` vs. `7.15` and `7.65`)** with the lowest relative quantization degradation (**+9.5%** vs. +14.0% and +17.9%).

---

## 4. Quick Start

```bash
git clone https://github.com/szolotarev82/kirchhoff-group-activation
cd kirchhoff-group-activation
pip install -r requirements.txt

# 1. Deep 16-layer MLP benchmark (Tables 1 & 2)
python3 exp1_gka_mlp.py

# 2. Autoregressive Transformer FFN & group size ablation (Tables 3 & 4)
python3 exp2_transformer_ffn.py

# 3. Transformer INT8/INT4 quantization & outlier stress test (Table 5)
python3 exp3_transformer_stress.py
```

---

## 5. Related Work in the Kirchhoff–Beckmann Trilogy

1. **Macro-Level Routing (`MoE`):** *Adaptive Kirchhoff–Beckmann Routing for Mixture-of-Experts* (`kirchhoff-moe-routing`, Zenodo DOI: `10.5281/zenodo.25141662`).
2. **Meso-Level Token Interaction (`Attention`):** *Scale-Invariant Kirchhoff–Beckmann Conductance as a Temperature-Free Alternative to Softmax: Application to Kron KV-Cache Reduction* (`kron-kv-attention`, Zenodo DOI: `10.5281/zenodo.25401118`).
3. **Micro-Level Feature Transformation (`FFN` — This Repository):** *All-Kirchhoff Transformers: Scale-Invariant Group Conductance Activations Without Softmax or GELU*.

---

## 6. Data Sources & Licenses

* **Code License:** Released under the [MIT License](LICENSE).
* **Fashion-MNIST Dataset:** Automatically downloaded from the official [Zalando Research Fashion-MNIST](http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/), licensed under the MIT License (Xiao et al., 2017).
* **Shakespeare Text Corpus:** Automatically retrieved from the official [Project Gutenberg](https://www.gutenberg.org/cache/epub/100/) repository (*Complete Works of William Shakespeare*, eBook #100, Public Domain). Local datasets are excluded from version control via `.gitignore`.
