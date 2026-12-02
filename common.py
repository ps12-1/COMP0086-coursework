"""Shared utilities for the COMP0086 summative solutions (Python 3, NumPy/SciPy/Matplotlib)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Folders: data/ holds the course data files, fig/ the figures and out/ the numerical results.
# All paths are relative to this file, so the scripts can be run from any working directory.
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "fig")
OUT = os.path.join(ROOT, "out")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# Common Matplotlib style for every figure in the report: large fonts (figures are printed at
# about half a page), light grid, no top/right spines.
plt.rcParams.update({
    "figure.dpi": 170, "savefig.bbox": "tight", "font.size": 12,
    "axes.titlesize": 12.5, "axes.labelsize": 12.5, "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25,
})


def load_digits():
    """N x D binary matrix (N=100, D=64)."""
    return np.loadtxt(os.path.join(DATA, "binarydigits.txt")).astype(int)


def as_image(v):
    """Reshape a length-64 vector to 8x8 exactly as the course script bindigit.py does (row-major)."""
    return np.reshape(v, (8, 8))


def show_vectors(V, titles=None, ncol=None, fname=None, vmin=0.0, vmax=1.0, size=1.1):
    """Display rows of V (each length 64) as 8x8 grey-scale images."""
    # one sub-plot per vector; unused cells of the last row stay blank
    V = np.atleast_2d(V)
    n = V.shape[0]
    ncol = ncol or n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(size * ncol, size * nrow + 0.15 * (titles is not None)))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            # gray_r: probability 1 (ink) is black, 0 (paper) is white
            ax.imshow(as_image(V[i]), cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="nearest")
            if titles is not None:
                ax.set_title(titles[i], fontsize=10)
    if fname:
        fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def logsumexp(a, axis=None, keepdims=False):
    """Numerically stable log(sum(exp(a))) along an axis.

    The maximum is subtracted before exponentiating, so no term overflows and at least one term
    equals exp(0) = 1 (no underflow to log 0). Infinite maxima (all entries -inf) are handled by
    replacing the shift with 0."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return s if keepdims else np.squeeze(s, axis=axis)
