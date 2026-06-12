"""
Data generation for operator learning of the fractional Bessel operator with drift

    T̃ u  :=  (I - Δ)^s u  +  ν(x) · u'  =  f,    x ∈ (0,1),    u(0) = u(1) = 0.

We learn the solution operator  G : f ↦ u,  i.e. a map between function spaces,
using DeepONet (Lu et al., Nature Machine Intelligence, 2021).

Mathematical context
--------------------
The operator (I - Δ)^s is defined spectrally on the Dirichlet-Laplacian eigenbasis
  {φ_k(x) = √2 · sin(kπx), k ≥ 1},
where  -Δ φ_k = (kπ)² φ_k,  so that
  (I - Δ)^s φ_k = (1 + (kπ)²)^s φ_k.

The drift  ν(x) = cos(πx)  vanishes at  x = 1/2,  which is the characteristic set
  Σ = {(x,ξ) : ν(x)·ξ = 0}  (in phase space, for all ξ).
Near x = 1/2 the operator loses directional ellipticity (Gbaguidi, AIMS essay, 2025):
the symbol drops from order 1 to order 2s < 1 when s ∈ (0, 1/2).
This anisotropic regularity loss is what we aim to detect in the DeepONet
approximation error.

Numerical scheme
----------------
(I - Δ)^s :  spectral method via DST-I  (discrete sine transform, exact on eigenbasis)
ν(x)·u'   :  upwind finite differences  (sign-adapted to preserve transport direction)
Linear system  A u = f  solved with  scipy.linalg.solve  (dense, N=128, exact up to
machine precision).

Author : Mannondé Descos Gbaguidi  —  AIMS South Africa / Ghent Analysis & PDE Center
"""

import numpy as np
from scipy.fft import dst, idst
import scipy.linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------------------------
# 0.  Global parameters
# ---------------------------------------------------------------------------
N        = 128          # interior grid points  (x_1, ..., x_N)
N_TRAIN  = 1000         # training pairs (f, u)
N_TEST   = 200          # test pairs
S_VALUES = [0.3, 0.45, 0.5]   # fractional exponents to study
S_REF    = 0.45         # exponent used to generate the main dataset
SEED     = 42
RNG      = np.random.default_rng(SEED)

h    = 1.0 / (N + 1)               # mesh step
xgrd = np.linspace(h, 1 - h, N)    # interior grid  x_i = i·h,  i=1..N


# ---------------------------------------------------------------------------
# 1.  Spectral matrix for  (I - Δ)^s
# ---------------------------------------------------------------------------
def build_fractional_laplacian(n: int, h: float, s: float) -> np.ndarray:
    """
    Build the N×N matrix of  (I - Δ)^s  on the uniform Dirichlet grid.

    Strategy: diagonalise in the DST-I basis.
      eigenvalues of  -Δ_h  (discrete):  λ_k = (2/h²)(1 - cos(kπh)),  k=1..N
      We use the *continuous* eigenvalues  (kπ)²  for consistency with the
      pseudo-differential theory (the discrete correction is O(h²) and
      irrelevant at N=128).
    """
    k        = np.arange(1, n + 1, dtype=float)
    eigvals  = (1.0 + (k * np.pi) ** 2) ** s   # (1 + (kπ)²)^s

    # DST-I diagonalises -Δ with Dirichlet BC: A = Q diag(eigvals) Q^T,
    # where  Q_{ij} = √(2/(n+1)) sin(ijπ/(n+1)).
    # We never form Q explicitly; we use scipy's dst/idst instead.
    # Return the full matrix for upwind assembly (we add drift separately).
    Q      = np.sqrt(2.0 / (n + 1)) * np.sin(
        np.outer(np.arange(1, n + 1), k) * np.pi / (n + 1)
    )
    A_frac = Q @ np.diag(eigvals) @ Q.T
    return A_frac


def apply_fractional_laplacian_spectral(u: np.ndarray, s: float) -> np.ndarray:
    """
    Apply  (I - Δ)^s  to a grid vector u via DST-I (O(N log N)).
    This is the fast version used during data generation inner loop.
    """
    n      = len(u)
    u_hat  = dst(u, type=1, norm="ortho")           # DST-I coefficients
    k      = np.arange(1, n + 1, dtype=float)
    eigv   = (1.0 + (k * np.pi) ** 2) ** s
    return idst(eigv * u_hat, type=1, norm="ortho")


# ---------------------------------------------------------------------------
# 2.  Upwind finite-difference matrix for  ν(x)·∂_x
# ---------------------------------------------------------------------------
def build_upwind_drift(n: int, h: float, x: np.ndarray, nu_func) -> np.ndarray:
    """
    Build the N×N upwind matrix for the transport term  ν(x)·u'(x).

    For each grid point i:
      if  ν(x_i) > 0 :  u'(x_i) ≈ (u_i - u_{i-1}) / h   (backward)
      if  ν(x_i) < 0 :  u'(x_i) ≈ (u_{i+1} - u_i) / h   (forward)
      if  ν(x_i) = 0 :  u'(x_i) = 0  (no transport at the characteristic)

    Boundary: u_0 = u_{N+1} = 0  (Dirichlet, already enforced by ghost values).

    Physical motivation: upwind respects the direction of information propagation
    for hyperbolic-type terms and avoids spurious oscillations near x=1/2 where
    ν changes sign.
    """
    nu   = nu_func(x)
    D    = np.zeros((n, n))
    for i in range(n):
        if nu[i] > 0:
            D[i, i]     =  nu[i] / h
            if i > 0:
                D[i, i - 1] = -nu[i] / h
            # if i==0: ghost node u_0 = 0, contributes nothing
        elif nu[i] < 0:
            D[i, i]     = -nu[i] / h
            if i < n - 1:
                D[i, i + 1] =  nu[i] / h
            # if i==N-1: ghost node u_{N+1} = 0
    return D


def nu(x: np.ndarray) -> np.ndarray:
    """
    Drift coefficient  ν(x) = cos(πx).

    Vanishes at x = 1/2  →  characteristic set  Σ = {x=1/2, ξ arbitrary}.
    Sign change at x=1/2 creates an anisotropic region of directional
    degeneracy for the full operator T̃.
    """
    return np.cos(np.pi * x)


# ---------------------------------------------------------------------------
# 3.  Full operator matrix  A = (I - Δ)^s + D_upwind
# ---------------------------------------------------------------------------
def build_operator(n: int, h: float, x: np.ndarray, s: float) -> np.ndarray:
    """
    Assemble  A = (I-Δ)^s + D_ν  as a dense N×N matrix.
    """
    A_frac  = build_fractional_laplacian(n, h, s)
    D_drift = build_upwind_drift(n, h, x, nu)
    return A_frac + D_drift


# ---------------------------------------------------------------------------
# 4.  Source function generators
# ---------------------------------------------------------------------------
def gen_random_sines(rng, n_samples: int, x: np.ndarray,
                     n_modes: int = 8) -> np.ndarray:
    """
    Random superpositions of sine modes:  f(x) = Σ_{k=1}^{K} a_k sin(kπx).
    Coefficients a_k ~ N(0, k^{-2}) (decaying spectrum → smooth functions).
    """
    k    = np.arange(1, n_modes + 1, dtype=float)
    a    = rng.normal(0, 1.0 / k**2, size=(n_samples, n_modes))
    F    = np.sin(np.outer(x, k * np.pi))   # shape (N, n_modes)
    return (a @ F.T).T.copy()               # shape (N, n_samples), then transpose


def gen_gaussian_bumps(rng, n_samples: int, x: np.ndarray,
                       n_bumps: int = 3) -> np.ndarray:
    """
    Random sums of Gaussian bumps:
      f(x) = Σ_j  a_j · exp(-(x - μ_j)² / (2σ_j²))
    with μ_j ~ U(0,1),  σ_j ~ U(0.05, 0.2),  a_j ~ N(0,1).
    """
    F = np.zeros((len(x), n_samples))
    for j in range(n_samples):
        mu    = rng.uniform(0.05, 0.95, n_bumps)
        sigma = rng.uniform(0.05, 0.20, n_bumps)
        amp   = rng.standard_normal(n_bumps)
        for b in range(n_bumps):
            F[:, j] += amp[b] * np.exp(-0.5 * ((x - mu[b]) / sigma[b]) ** 2)
    return F


def gen_broad_spectrum(rng, n_samples: int, x: np.ndarray,
                       n_modes: int = 20) -> np.ndarray:
    """
    Broader Fourier spectrum: a_k ~ N(0, 1/k) (slower decay).
    Generates less smooth but more varied sources.
    """
    k = np.arange(1, n_modes + 1, dtype=float)
    a = rng.normal(0, 1.0 / k, size=(n_samples, n_modes))
    F = np.sin(np.outer(x, k * np.pi))
    return (a @ F.T).T.copy()


def normalise_L2(F: np.ndarray, h: float) -> np.ndarray:
    """
    Normalise each column of F to unit L² norm on the grid.
    Avoids scale issues during training and makes error analysis cleaner.
    """
    norms = np.sqrt(h * np.sum(F ** 2, axis=0))
    norms = np.where(norms < 1e-12, 1.0, norms)   # guard against zero
    return F / norms


# ---------------------------------------------------------------------------
# 5.  Solve  T̃ u = f  for a batch of right-hand sides
# ---------------------------------------------------------------------------
def solve_batch(A: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Solve  A U = F  for all columns of F simultaneously.
    A : (N, N) dense matrix (factored once via LU)
    F : (N, n_samples) matrix of source terms
    U : (N, n_samples) matrix of solutions
    """
    # scipy.linalg.solve uses LAPACK dgesv (LU with partial pivoting).
    # For N=128 this is essentially exact.
    return scipy.linalg.solve(A, F)


# ---------------------------------------------------------------------------
# 6.  Full data generation pipeline
# ---------------------------------------------------------------------------
def generate_dataset(n: int, h: float, x: np.ndarray, s: float,
                     n_train: int, n_test: int,
                     rng: np.random.Generator) -> dict:
    """
    Generate a complete (F_train, U_train, F_test, U_test) dataset for
    the operator T̃ at fractional exponent s.

    Returns a dict with keys: x, s, F_train, U_train, F_test, U_test,
    and metadata (norms, operator condition number estimate).
    """
    total = n_train + n_test

    # Operator matrix (assembled once)
    print(f"  Assembling operator matrix  A  for s={s:.2f} ...", end=" ", flush=True)
    A = build_operator(n, h, x, s)
    print("done.")

    # Condition number estimate (largest/smallest singular value via power iter)
    cond_est = np.linalg.cond(A)
    print(f"  Condition number estimate: {cond_est:.2e}")

    # Generate source functions (three families, mixed)
    n1 = total // 3
    n2 = total // 3
    n3 = total - n1 - n2

    print(f"  Generating {total} source functions ...", end=" ", flush=True)
    F1 = gen_random_sines(rng, n1, x)
    F2 = gen_gaussian_bumps(rng, n2, x)
    F3 = gen_broad_spectrum(rng, n3, x)
    F  = np.hstack([F1, F2, F3])          # (N, total)
    F  = normalise_L2(F, h)
    print("done.")

    # Solve for all u's
    print(f"  Solving {total} linear systems ...", end=" ", flush=True)
    U = solve_batch(A, F)
    print("done.")

    # Shuffle and split
    idx = rng.permutation(total)
    F, U = F[:, idx], U[:, idx]

    return {
        "x"       : x,
        "h"       : h,
        "s"       : s,
        "A"       : A,
        "cond"    : cond_est,
        "F_train" : F[:, :n_train],
        "U_train" : U[:, :n_train],
        "F_test"  : F[:, n_train:],
        "U_test"  : U[:, n_train:],
    }


# ---------------------------------------------------------------------------
# 7.  Diagnostics and plots
# ---------------------------------------------------------------------------
def plot_sample_pairs(data: dict, n_show: int = 4, outdir: str = ".") -> None:
    """
    Plot n_show (f, u) pairs with ν(x) overlay to visualise the degeneracy
    near x=1/2.
    """
    x  = data["x"]
    s  = data["s"]
    nu_x = nu(x)

    fig, axes = plt.subplots(2, n_show, figsize=(4 * n_show, 6), constrained_layout=True)
    fig.suptitle(
        rf"Sample pairs $(f, u)$ for $\tilde{{T}}$ with $s={s}$"
        + r",  $\nu(x)=\cos(\pi x)$",
        fontsize=13
    )

    for j in range(n_show):
        f = data["F_train"][:, j]
        u = data["U_train"][:, j]

        ax_f = axes[0, j]
        ax_f.plot(x, f, color="#185FA5", lw=1.5, label=r"$f$")
        ax_f.axvline(0.5, color="#E24B4A", lw=0.8, ls="--", alpha=0.7)
        ax_f.set_title(f"Source $f_{j+1}$", fontsize=11)
        ax_f.set_xlabel(r"$x$"); ax_f.set_ylim([-3, 3])
        ax_f.legend(fontsize=9)

        ax_u = axes[1, j]
        ax_u.plot(x, u, color="#1D9E75", lw=1.5, label=r"$u = Gf$")
        ax_u2 = ax_u.twinx()
        ax_u2.plot(x, nu_x, color="#BA7517", lw=0.8, ls=":", alpha=0.6, label=r"$\nu(x)$")
        ax_u2.set_ylim([-1.5, 1.5]); ax_u2.tick_params(labelsize=8)
        ax_u.axvline(0.5, color="#E24B4A", lw=0.8, ls="--", alpha=0.7,
                     label=r"$\nu=0$ (characteristic)")
        ax_u.set_title(f"Solution $u_{j+1} = Gf_{j+1}$", fontsize=11)
        ax_u.set_xlabel(r"$x$"); ax_u.legend(fontsize=9)

    path = os.path.join(outdir, f"sample_pairs_s{s:.2f}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Plot saved → {path}")


def plot_solution_statistics(data: dict, outdir: str = ".") -> None:
    """
    Plot mean ± std of u over the test set, and pointwise L² error profile.
    Highlights the characteristic zone x=1/2.
    """
    x       = data["x"]
    s       = data["s"]
    U_test  = data["U_test"]

    u_mean  = U_test.mean(axis=1)
    u_std   = U_test.std(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    fig.suptitle(
        rf"Solution statistics — $s={s}$,  $n_{{test}}={U_test.shape[1]}$",
        fontsize=13
    )

    ax = axes[0]
    ax.fill_between(x, u_mean - u_std, u_mean + u_std,
                    alpha=0.3, color="#185FA5", label=r"mean $\pm$ std")
    ax.plot(x, u_mean, color="#185FA5", lw=1.5, label="mean $u$")
    ax.axvline(0.5, color="#E24B4A", lw=1, ls="--", label=r"$\nu(x)=0$")
    ax.set_xlabel(r"$x$"); ax.set_title("Mean solution on test set")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.semilogy(x, u_std, color="#D85A30", lw=1.5)
    ax.axvline(0.5, color="#E24B4A", lw=1, ls="--", label=r"$\nu(x)=0$")
    ax.set_xlabel(r"$x$")
    ax.set_title("Pointwise std of $u$ (log scale)")
    ax.legend(fontsize=9)

    path = os.path.join(outdir, f"solution_stats_s{s:.2f}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Plot saved → {path}")


def plot_operator_spectrum(data: dict, outdir: str = ".") -> None:
    """
    Plot the singular value spectrum of the operator matrix A to visualise
    the spectral gap and its dependence on s.
    Also plot the fractional eigenvalues (1+(kπ)²)^s vs k.
    """
    s = data["s"]
    A = data["A"]

    sv   = np.linalg.svd(A, compute_uv=False)
    k    = np.arange(1, len(A) + 1, dtype=float)
    eigv = (1.0 + (k * np.pi) ** 2) ** s   # eigenvalues of (I-Δ)^s alone

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    fig.suptitle(
        rf"Spectral analysis of $\tilde{{T}}$ — $s={s}$",
        fontsize=13
    )

    axes[0].semilogy(k, sv, color="#534AB7", lw=1.2, label="singular values of $\\tilde{T}$")
    axes[0].semilogy(k, eigv, color="#D85A30", lw=1, ls="--",
                     label=r"eigenvalues of $(I-\Delta)^s$")
    axes[0].set_xlabel("mode $k$"); axes[0].set_title("Singular/eigenvalue spectrum")
    axes[0].legend(fontsize=9)

    # Effective order: slope of log(sv) vs log(k)
    logk   = np.log(k[5:50])
    logsv  = np.log(sv[5:50])
    slope  = np.polyfit(logk, logsv, 1)[0]
    axes[1].loglog(k, sv, color="#534AB7", lw=1.2)
    axes[1].loglog(k, eigv, color="#D85A30", lw=1, ls="--",
                   label=r"$(I-\Delta)^s$ eigenvalues")
    axes[1].set_xlabel("mode $k$ (log)"); axes[1].set_title(
        rf"Log-log spectrum  (effective order $\approx {slope:.2f}$)"
    )
    axes[1].legend(fontsize=9)

    path = os.path.join(outdir, f"spectrum_s{s:.2f}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Plot saved → {path}")


def compute_local_error_profile(U_ref: np.ndarray, U_pred: np.ndarray,
                                x: np.ndarray, h: float) -> np.ndarray:
    """
    Pointwise RMS error over the test set:
      E(x_i) = √(mean_j (u_pred_j(x_i) - u_ref_j(x_i))²)

    Used in to detect error concentration near the characteristic x=1/2.
    """
    return np.sqrt(np.mean((U_pred - U_ref) ** 2, axis=1))


def local_L2_error(U_ref: np.ndarray, U_pred: np.ndarray,
                   x: np.ndarray, h: float, delta: float = 0.1) -> float:
    """
    Local L² error near the characteristic set {x=1/2}:
      E_loc = ||u_pred - u_ref||_{L²(|x-1/2|<δ)}

    As discussed in the research plan:  if this grows faster than global error
    as s↓1/4,  it provides numerical evidence that DeepONet approximation
    degrades near the degenerate characteristic — consistent with microlocal theory.
    """
    mask = np.abs(x - 0.5) < delta
    diff = (U_pred[mask, :] - U_ref[mask, :]) ** 2
    return float(np.sqrt(h * diff.sum() / diff.shape[1]))


# ---------------------------------------------------------------------------
# 8.  Main routine
# ---------------------------------------------------------------------------
def main():
    outdir = "/mnt/user-data/outputs"
    os.makedirs(outdir, exist_ok=True)

    print("=" * 60)
    print("— Data generation")
    print(f"Grid: N={N}, h={h:.4f}, x ∈ (0,1)")
    print(f"Samples: {N_TRAIN} train + {N_TEST} test")
    print(f"Fractional exponents: {S_VALUES}")
    print("=" * 60)

    # --- Generate datasets for all s values ---
    datasets = {}
    for s in S_VALUES:
        print(f"\n--- s = {s} ---")
        data = generate_dataset(N, h, xgrd, s, N_TRAIN, N_TEST, RNG)
        datasets[s] = data

        plot_sample_pairs(data, n_show=4, outdir=outdir)
        plot_solution_statistics(data, outdir=outdir)
        plot_operator_spectrum(data, outdir=outdir)

    # --- Save reference dataset (s=S_REF) as .npz 
    ref = datasets[S_REF]
    save_path = os.path.join(outdir, "deeponet_data_s045.npz")
    np.savez(
        save_path,
        x        = ref["x"],
        h        = np.array([ref["h"]]),
        s        = np.array([ref["s"]]),
        F_train  = ref["F_train"],
        U_train  = ref["U_train"],
        F_test   = ref["F_test"],
        U_test   = ref["U_test"],
    )
    print(f"\nDataset saved → {save_path}")

    # --- Summary statistics ---
    print("\n" + "=" * 60)
    print("Summary statistics")
    print("=" * 60)
    print(f"{'s':>6}  {'cond(A)':>12}  {'||U_train||_∞':>14}  {'||U_test||_∞':>13}")
    for s, data in datasets.items():
        u_inf_train = np.max(np.abs(data["U_train"]))
        u_inf_test  = np.max(np.abs(data["U_test"]))
        print(f"{s:>6.2f}  {data['cond']:>12.3e}  {u_inf_train:>14.4f}  {u_inf_test:>13.4f}")

    # --- Verify solver: residual check on 5 random test examples ---
    print("\nResidual check  ||A u - f|| / ||f||  (should be ~1e-14):")
    ref_data = datasets[S_REF]
    A        = ref_data["A"]
    for j in range(5):
        f   = ref_data["F_test"][:, j]
        u   = ref_data["U_test"][:, j]
        res = np.linalg.norm(A @ u - f) / np.linalg.norm(f)
        print(f"  example {j+1}: {res:.3e}")

    # --- Cross-s comparison: how much does u change as s varies? ---
    print("\nCross-s solution comparison (same f, different s):")
    # Take one fixed f from the first test batch and solve with each s
    f0 = datasets[S_VALUES[0]]["F_test"][:, 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#185FA5", "#1D9E75", "#D85A30"]
    for idx, s in enumerate(S_VALUES):
        A_s = datasets[s]["A"]
        u_s = scipy.linalg.solve(A_s, f0)
        ax.plot(xgrd, u_s, color=colors[idx], lw=1.5, label=rf"$s={s}$")
    ax.plot(xgrd, f0, "k--", lw=1, alpha=0.4, label=r"$f$ (source)")
    ax.axvline(0.5, color="#E24B4A", lw=0.8, ls=":", label=r"$\nu(x)=0$")
    ax.set_xlabel(r"$x$")
    ax.set_title(
        r"Effect of $s$ on solution: $\tilde{T}_s u = f$,  same $f$",
        fontsize=12
    )
    ax.legend(fontsize=9)
    path = os.path.join(outdir, "cross_s_comparison.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Cross-s plot saved → {path}")


if __name__ == "__main__":
    main()
