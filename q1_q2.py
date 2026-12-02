"""Q1 (ML / MAP multivariate Bernoulli) and Q2 (Bayesian model selection)."""
import json
import numpy as np
from scipy.special import betaln
from common import load_digits, show_vectors, as_image, FIG, OUT
import matplotlib.pyplot as plt
import os

# ---------------- data: N = 100 binary images with D = 64 pixels each -----------------
X = load_digits()
N, D = X.shape
S = X.sum(axis=0)                       # S_d = number of images with pixel d "on"

# ---------------- Q1(d): maximum-likelihood estimate ------------------------
p_ml = S / N                            # \hat p_d = S_d / N

# ---------------- Q1(e): MAP estimate under Beta(alpha, beta) prior ---------
alpha = beta = 3.0
# posterior mode of Beta(alpha + S_d, beta + N - S_d): (S_d + alpha - 1)/(N + alpha + beta - 2) = (S_d + 2)/(N + 4)
p_map = (S + alpha - 1.0) / (N + alpha + beta - 2.0)

# the first 20 images and the two estimates shown as 8x8 images
show_vectors(X[:20], ncol=10, fname="q1_data.png", size=0.8)
show_vectors(np.vstack([p_ml, p_map]), titles=["ML", r"MAP ($\alpha=\beta=3$)"],
             fname="q1_ml_map.png", size=1.8)

# side-by-side figure with colour bars + scatter of ML vs MAP
# report figure (Q1(d,e)): the ML and MAP estimates as images (top) and MAP against ML per pixel (bottom)
fig = plt.figure(figsize=(9, 7.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
for a, v, t in zip(ax[:2], [p_ml, p_map], ["ML: $\\hat p_d=S_d/N$", "MAP ($\\alpha=\\beta=3$): $\\hat p_d=(S_d+2)/(N+4)$"]):
    im = a.imshow(as_image(v), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    a.set_title(t); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.colorbar(im, ax=a, fraction=0.046).set_label("$\\hat p_d$ (probability that pixel $d$ is black)")
ax[2].plot(p_ml, p_map, "o", ms=5)
ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[2].set_xlabel("ML estimate $\\hat p_d^{\\,\\mathrm{ML}}$"); ax[2].set_ylabel("MAP estimate $\\hat p_d^{\\,\\mathrm{MAP}}$")
ax[2].set_title("MAP vs ML for each of the 64 pixels (dashed: $y=x$): shrinkage towards 1/2")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q1_ml_map_panel.png")); plt.close(fig)

# held-out (leave-one-out) predictive log-likelihood: ML vs MAP
def loo_loglik(a, b):
    """Leave-one-out predictive log-likelihood; returns (total, #images with zero probability)."""
    tot, n_inf = 0.0, 0
    for n in range(N):
        # estimate p from the other N-1 images (with a Beta(a, b) prior; a = b = 1 gives ML) ...
        Sm = S - X[n]
        p = (Sm + a - 1) / (N - 1 + a + b - 2)
        # ... and score the left-out image; log 0 = -inf when ML gives probability 0 to an observed pixel value
        with np.errstate(divide="ignore"):
            ll = np.sum(np.where(X[n] == 1, np.log(p), np.log1p(-p)))
        if np.isfinite(ll):
            tot += ll
        else:
            n_inf += 1
    return tot, n_inf

# ML (flat prior), MAP with alpha = beta = 3 (as in Q1(e)) and Laplace smoothing (alpha = beta = 2)
loo_ml, loo_ml_inf = loo_loglik(1, 1)
loo_map, _ = loo_loglik(3, 3)
loo_lap, _ = loo_loglik(2, 2)
print("LOO: ML finite part", loo_ml, "images with p=0:", loo_ml_inf, "| MAP(3,3)", loo_map, "| Laplace", loo_lap)
n_zero_or_one = int(np.sum((p_ml == 0) | (p_ml == 1)))

# ---------------- Q2: model evidences ---------------------------------------
S_tot = S.sum()
logE = {
    "a": N * D * np.log(0.5),                         # p_d = 1/2 fixed
    "b": betaln(S_tot + 1, N * D - S_tot + 1),        # shared unknown p ~ U(0,1)
    "c": np.sum(betaln(S + 1, N - S + 1)),            # separate p_d ~ U(0,1)
}
L = np.array([logE[k] for k in "abc"])
# posterior model probabilities, normalised in the log domain (the evidences are ~e^-4000 and would underflow)
logpost = L - (np.max(L) + np.log(np.sum(np.exp(L - np.max(L)))))   # equal prior 1/3 cancels
post = np.exp(logpost)

# ---------------- save the numbers used in the report ----------------
res = dict(N=int(N), D=int(D), S_tot=int(S_tot), n_ml_degenerate=n_zero_or_one,
           p_ml_min=float(p_ml.min()), p_ml_max=float(p_ml.max()),
           p_map_min=float(p_map.min()), p_map_max=float(p_map.max()),
           loo_ml_finite=float(loo_ml), loo_ml_n_inf=int(loo_ml_inf), loo_map=float(loo_map), loo_laplace=float(loo_lap),
           logE={k: float(v) for k, v in logE.items()},
           log10E={k: float(v / np.log(10)) for k, v in logE.items()},
           logpost={k: float(v) for k, v in zip("abc", logpost)},
           log10post={k: float(v / np.log(10)) for k, v in zip("abc", logpost)},
           post={k: float(v) for k, v in zip("abc", post)})
np.savetxt(os.path.join(OUT, "q1_p_ml.txt"), as_image(p_ml), fmt="%.2f")
np.savetxt(os.path.join(OUT, "q1_p_map.txt"), as_image(p_map), fmt="%.3f")
json.dump(res, open(os.path.join(OUT, "q1_q2.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
