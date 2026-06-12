# DeepONet for the Fractional Bessel Operator with Drift

**Operator learning for** $\tilde{T} = (I - \Delta)^s + \nu(x) \cdot \nabla$ **via DeepONet — numerical study of approximation degradation near the characteristic set.**

> *This project sits at the intersection of microlocal analysis and scientific machine learning. It is part of an ongoing research program on the mathematics of neural operators for PDEs.*

---

## Mathematical context

This repository implements a neural operator surrogate for the solution operator of the boundary value problem

$$\tilde{T} u := (I - \Delta)^s u + \nu(x) \cdot u' = f, \qquad x \in (0,1), \quad u(0) = u(1) = 0,$$

where $s \in (0, \tfrac{1}{2})$ is the fractional exponent and $\nu(x) = \cos(\pi x)$ is the drift coefficient.

**Why this operator?**

The operator $\tilde{T}$ combines two qualitatively different contributions:

- $(I - \Delta)^s$ is a **non-local pseudo-differential operator** of order $2s$, defined spectrally via the Dirichlet–Laplacian eigenbasis $\{\varphi_k = \sqrt{2}\sin(k\pi x)\}$:
$$
(I-\Delta)^s \varphi_k = (1 + (k\pi)^2)^s \varphi_k.
$$
- $\nu(x) \cdot \partial_x$ is a **first-order transport term** that introduces anisotropy. The drift $\nu(x) = \cos(\pi x)$ vanishes at $x = \tfrac{1}{2}$, which defines the **characteristic set** $\Sigma = \{x = \tfrac{1}{2}\}$ of the transport component.

**The key singularity.** In the supercritical regime $s \in (0, \tfrac{1}{2})$, the full symbol of $\tilde{T}$ has order $1$ away from $\Sigma$, but degenerates to order $2s < 1$ along the characteristic hyperplane $\{\nu(x) \cdot \xi = 0\}$. This **anisotropic loss of ellipticity** was established in [Gbaguidi, AIMS essay, 2025] and is the central object of study here.

**Research question.** This project investigates **whether DeepONet's approximation error concentrates near the characteristic set** $\Sigma$, providing numerical evidence that microlocal structure controls operator-learning rates beyond the elliptic setting.

---

## Project structure

```
deeponet-fractional-bessel/
│
├── data_generation.py     # Operator assembly, data generation, diagnostics
├── deeponet.py            # DeepONet architecture, training loop           [coming]
├── analysis.py            # Error analysis vs s, local error near Σ        [coming]
│
├── data/
│   └── deeponet_data_s045.npz  # Reference dataset (s=0.45, 1000 train + 200 test)
│
├── figures/
│   ├── cross_s_comparison.png
│   ├── sample_pairs_s*.png
│   ├── spectrum_s*.png
│   └── solution_stats_s*.png
│
└── README.md
```

---

## Day 1 — Operator assembly and data generation

### Numerical scheme

| Component | Method | Justification |
|---|---|---|
| $(I-\Delta)^s$ | Spectral (DST-I) | Exact on the Dirichlet eigenbasis; $O(N\log N)$ cost |
| $\nu(x)\cdot\partial_x$ | Upwind finite differences | Respects transport direction; avoids oscillations near $\nu = 0$ |
| System solve | LAPACK `dgesv` (LU) | Machine-precision reference solutions ($\|Au - f\|/\|f\| \sim 10^{-14}$) |

The upwind scheme adapts to the sign of $\nu$: backward differences where $\nu > 0$, forward where $\nu < 0$, and zero contribution exactly at the characteristic $x = \tfrac{1}{2}$.

### Source function families

Three families are mixed to prevent the network from overfitting a single basis:

1. **Random sine superpositions** — $f = \sum_{k=1}^{8} a_k \sin(k\pi x)$, coefficients $a_k \sim \mathcal{N}(0, k^{-2})$ (smooth, decaying spectrum).
2. **Gaussian bumps** — random superpositions of localised bumps, testing the network's ability to resolve pointwise features.
3. **Broad-spectrum functions** — slower spectral decay $a_k \sim \mathcal{N}(0, k^{-1})$, increasing diversity near the characteristic.

All sources are $L^2$-normalised before solving.

### Results

| $s$ | $\kappa(A)$ | $\|u\|_{L^\infty}$ (train) |
|---|---|---|
| 0.30 | 7.50 × 10¹ | 0.624 |
| 0.45 | 1.00 × 10² | 0.394 |
| 0.50 | 1.28 × 10² | 0.353 |

The dataset for $s = 0.45$ (1 000 training pairs, 200 test pairs, grid $N = 128$) is saved as `deeponet_data_s045.npz`.

---

## DeepONet architecture and training *(in progress)*

The DeepONet approximates the solution operator $G: f \mapsto u$ as

$$
G(f)(x) \approx \sum_{j=1}^{p} b_j(f|_{\text{grid}}) \cdot t_j(x),
$$

where the **Branch net** $b: \mathbb{R}^m \to \mathbb{R}^p$ encodes the input function $f$ evaluated on $m = 64$ sensor points, and the **Trunk net** $t: \mathbb{R} \to \mathbb{R}^p$ encodes the query location $x$.

Architecture: `Branch = MLP(64 → 128 → 128 → p)`, `Trunk = MLP(1 → 64 → 64 → p)`, with $p = 64$ basis functions, trained with MSE loss and Adam optimiser.

---

## Approximation analysis near the characteristic set *(planned)*

The core scientific experiment varies $s \in [0.1, 0.5]$ and measures:

- **Global $L^2$ error**: $E_{\text{global}} = \|u_{\text{pred}} - u_{\text{ref}}\|_{L^2(0,1)}$
- **Local error near** $\Sigma$: $E_{\text{loc}}(\delta) = \|u_{\text{pred}} - u_{\text{ref}}\|_{L^2(|x - 1/2| < \delta)}$

The hypothesis, motivated by the microlocal analysis of $\tilde{T}$, is:

> *As $s \downarrow \tfrac{1}{4}$, the ratio $E_{\mathrm{loc}} / E_{\mathrm{global}}$ increases, indicating that DeepONet's approximation error concentrates near the characteristic set $\Sigma$ — consistent with the anisotropic regularity loss of the solution operator.*

This would provide the first numerical evidence linking pseudo-differential degeneracy to neural operator approximation rates in a non-elliptic setting.

---

## Dependencies

```bash
pip install numpy scipy matplotlib torch
```

Tested with: Python 3.11 · NumPy 2.4 · SciPy 1.17 · PyTorch 2.12.
