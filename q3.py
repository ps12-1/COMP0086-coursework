"""Q3: EM for mixtures of multivariate Bernoullis on binarydigits.txt (+ bonus 3f, 3g)."""
import os, json, gzip, bz2, lzma, zlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import load_digits, show_vectors, as_image, FIG, OUT, DATA
from em_bernoulli import em_bernoulli_mixture

X = load_digits().astype(float)
N, D = X.shape
KS = [2, 3, 4, 7, 10]
# MAP-EM (stated in the report): pseudo-counts keep every p_kd away from 0 and 1 and every pi_k > 0
PRIOR = dict(a=2.0, b=2.0, gamma=2.0)     # weak priors: Beta(2,2) on p_kd, Dir(2,...,2) on pi
MAXIT, TOL = 1000, 1e-9  # stop after MAXIT iterations or when the objective increases by less than TOL per pixel
res = {}

# ------------------------------------------------------------------ 3(d) ----
fig, axes = plt.subplots(2, 1, figsize=(9, 7.6), sharex=True)
single = {}
for K in KS:
    # one EM run per K from a random start; EM must never decrease the objective (checked below)
    out = em_bernoulli_mixture(X, K, max_iter=MAXIT, tol=TOL, rng=np.random.default_rng(K), **PRIOR)
    single[K] = out
    assert np.all(np.diff(out["trace_obj"]) > -1e-8), "objective decreased!"
    axes[0].plot(np.arange(out["n_iter"]), out["trace_obj"], label=f"K={K}")
    axes[1].plot(np.arange(out["n_iter"]), out["trace_ll"], label=f"K={K}")
    # display the components as 8x8 images, sorted by mixing proportion
    order = np.argsort(-out["pi"])
    show_vectors(out["P"][order], titles=[f"$\\pi_{{{j + 1}}}={out['pi'][k]:.2f}$" for j, k in enumerate(order)],
                 ncol=min(K, 7) if K < 10 else 5, fname=f"q3_params_K{K}.png", size=1.1)
axes[0].set_title(r"log posterior $\log P(X\mid\boldsymbol{\theta})+\log P(\boldsymbol{\theta})$"); axes[1].set_title(r"log-likelihood $\log P(X\mid\boldsymbol{\theta})$")
for ax in axes:
    ax.set_ylabel("nats"); ax.legend(ncol=2); ax.set_xlim(0, None)
    ax.set_ylim(-4500, -2400)
axes[1].set_xlabel("EM iteration")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3_loglik_traces.png")); plt.close(fig)
res["single_run"] = {K: dict(obj=float(o["obj"]), loglik=float(o["loglik"]), n_iter=int(o["n_iter"]),
                             pi=[round(float(v), 3) for v in np.sort(o["pi"])[::-1]]) for K, o in single.items()}

# ------------------------------------------------------------------ 3(e) ----
def matched_distance(P1, P2):
    """Mean |p1 - p2| per pixel after optimally permuting the components (Hungarian algorithm)."""
    C = np.abs(P1[:, None, :] - P2[None, :, :]).mean(axis=2)
    r, c = linear_sum_assignment(C)
    return C[r, c].mean()

# 20 random restarts per K: do we always find the same solution (up to permutation)?
N_RESTART = 20
restarts = {}
fig, axes = plt.subplots(2, 3, figsize=(10, 7.2), sharey=False)
axes = axes.ravel(); axes[-1].axis("off")
for j, K in enumerate(KS):
    runs = [em_bernoulli_mixture(X, K, max_iter=MAXIT, tol=TOL, rng=np.random.default_rng(1000 * K + s), **PRIOR)
            for s in range(N_RESTART)]
    objs = np.array([r["obj"] for r in runs])
    best = runs[int(np.argmax(objs))]
    # how different each restart is from the best one, after matching components; and how many reach the best value
    dists = np.array([matched_distance(best["P"], r["P"]) for r in runs])
    same = np.sum(np.abs(objs - objs.max()) < 1e-3)
    restarts[K] = dict(runs=runs, best=best)
    res.setdefault("restarts", {})[K] = dict(
        obj_max=float(objs.max()), obj_min=float(objs.min()), obj_mean=float(objs.mean()), obj_std=float(objs.std()),
        n_distinct=int(len(np.unique(np.round(objs, 2)))), n_reach_best=int(same),
        dist_to_best_median=float(np.median(dists)), dist_to_best_max=float(dists.max()),
        best_loglik=float(best["loglik"]), mean_iters=float(np.mean([r["n_iter"] for r in runs])))
    for r in runs:
        axes[j].plot(r["trace_obj"], lw=0.7, alpha=0.8)
    axes[j].set_title(f"K = {K}"); axes[j].set_xlabel("EM iteration"); axes[j].set_xlim(0, None)
    axes[j].set_ylim(objs.min() - 60, objs.max() + 15)
axes[0].set_ylabel("log posterior (nats)"); axes[3].set_ylabel("log posterior (nats)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3_restarts_traces.png")); plt.close(fig)

# final-objective spread across restarts
fig, ax = plt.subplots(figsize=(8.5, 6))
for j, K in enumerate(KS):
    objs = [r["obj"] for r in restarts[K]["runs"]]
    ax.plot(np.full(len(objs), j) + np.random.default_rng(0).uniform(-0.12, 0.12, len(objs)), objs, "o", ms=6, alpha=0.7)
ax.set_xticks(range(len(KS))); ax.set_xticklabels([f"K = {K}" for K in KS]); ax.set_ylabel("final log posterior (nats)"); ax.set_xlabel("number of components (20 random restarts each)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3_restart_spread.png")); plt.close(fig)

# three different restarts for K = 3 and K = 7, aligned to the best run by the Hungarian algorithm
for K in [3, 7]:
    runs = sorted(restarts[K]["runs"], key=lambda r: -r["obj"])
    picks = [runs[0], runs[len(runs) // 2], runs[-1]]
    rows, titles = [], []
    for r in picks:
        # align the components of this restart to those of the best restart before displaying them
        C = np.abs(picks[0]["P"][:, None, :] - r["P"][None, :, :]).mean(axis=2)
        _, c = linear_sum_assignment(C)
        rows.append(r["P"][c]); lab = ["best", "median", "worst"][len(rows) - 1]
        titles += [f"{lab}: {r['obj']:.1f}" if k == 0 else "" for k in range(K)]
    show_vectors(np.vstack(rows), titles=titles, ncol=K, fname=f"q3_restarts_K{K}.png", size=1.2)

# responsibilities of the best K = 7 solution
best7 = restarts[7]["best"]
order = np.argsort(-best7["pi"])
R = best7["R"][:, order]
hard = R.argmax(axis=1)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_axes([0.07, 0.08, 0.36, 0.84]); cax = fig.add_axes([0.445, 0.08, 0.012, 0.84])
# sort images by their most responsible component (then by confidence) so each component forms a block
srt = np.lexsort((-R.max(axis=1), hard))
im = ax.imshow(R[srt].T, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0, vmax=1)
ax.set_xlabel(r"images, sorted by most responsible component $\mathrm{argmax}_k\, r_{nk}$"); ax.set_ylabel(r"component $k$ (ordered by $\pi_k$)"); ax.grid(False)
ax.set_yticks(range(7)); ax.set_yticklabels([str(k + 1) for k in range(7)])
ax.set_title("responsibilities $r_{nk}$ ($K=7$, best restart)")
fig.colorbar(im, cax=cax).set_label("$r_{nk}$")
fig.text(0.58, 0.975, r"mean $\mathbf{p}_k$", ha="center", va="bottom", fontsize=11)
fig.text(0.81, 0.975, r"first six images with $\mathrm{argmax}_k\, r_{nk}=k$", ha="center", va="bottom", fontsize=11)
# examples of members for each cluster
for k in range(7):
    members = np.where(hard == k)[0][:6]
    axk = fig.add_axes([0.55, 0.86 - k * 0.125, 0.06, 0.11]); axk.axis("off")
    fig.text(0.545, 0.86 - k * 0.125 + 0.055, f"k={k + 1}", ha="right", va="center", fontsize=10)
    axk.imshow(as_image(best7["P"][order[k]]), cmap="gray_r", vmin=0, vmax=1)
    for m, n in enumerate(members):
        a2 = fig.add_axes([0.625 + m * 0.061, 0.86 - k * 0.125, 0.055, 0.11]); a2.axis("off")
        a2.imshow(as_image(X[n]), cmap="gray_r", vmin=0, vmax=1)
fig.savefig(os.path.join(FIG, "q3_responsibilities_K7.png")); plt.close(fig)
res["resp_K7"] = dict(mean_max_r=float(R.max(axis=1).mean()), frac_r_gt_099=float(np.mean(R.max(axis=1) > 0.99)),
                      cluster_sizes=[int(np.sum(hard == k)) for k in range(7)])
for K in KS:
    Rk = restarts[K]["best"]["R"]
    res.setdefault("resp_hardness", {})[K] = float(Rk.max(axis=1).mean())

# 5-fold cross-validated held-out log-likelihood per pixel (model-order selection)
# 5-fold cross-validated held-out log-likelihood for choosing K (best of 8 restarts per fold)
rng = np.random.default_rng(7)
folds = np.array_split(rng.permutation(N), 5)
cv = {}
for K in [1, 2, 3, 4, 5, 7, 10, 15]:
    tot = 0.0
    for f in folds:
        tr = np.setdiff1d(np.arange(N), f)
        best = max((em_bernoulli_mixture(X[tr], K, max_iter=MAXIT, tol=TOL, rng=np.random.default_rng(s), **PRIOR)
                    for s in range(8)), key=lambda r: r["obj"])
        # log P(x_n | theta) of the held-out images, by log-sum-exp over the components
        A = np.log(best["pi"])[None] + X[f] @ np.log(best["P"]).T + (1 - X[f]) @ np.log1p(-best["P"]).T
        m = A.max(1, keepdims=True)
        tot += float(np.sum(m.ravel() + np.log(np.exp(A - m).sum(1))))
    cv[K] = tot
res["cv_heldout_loglik"] = cv
fig, ax = plt.subplots(figsize=(4, 2.6))
ax.plot(list(cv), list(cv.values()), "o-")
ax.set_xlabel("K"); ax.set_ylabel("5-fold held-out log-lik"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "q3_cv.png")); plt.close(fig)

# ------------------------------------------------- 3(f), 3(g) bonus ----------
# maximum-likelihood fits (flat priors) for code-length computations
bits = {}
for K in [1, 2, 3, 4, 5, 7, 10, 15, 20]:
    best = max((em_bernoulli_mixture(X, K, max_iter=MAXIT, tol=TOL, rng=np.random.default_rng(50 + s))
                for s in range(10)), key=lambda r: r["loglik"])
    # code length of the data given the parameters: -log2 P(X | theta) bits (Shannon, Q3(f))
    nbits = -best["loglik"] / np.log(2)
    n_par = (K - 1) + K * D
    bits[K] = dict(data_bits=float(nbits), n_params=n_par,
                   param_bits_bic=float(0.5 * n_par * np.log2(N)),       # MDL / BIC precision ~ 1/sqrt(N)
                   param_bits_8=float(8 * n_par),                         # 8-bit quantised parameters
                   param_bits_32=float(32 * n_par))                       # single-precision floats
    bits[K]["total_bic"] = bits[K]["data_bits"] + bits[K]["param_bits_bic"]
    bits[K]["total_8"] = bits[K]["data_bits"] + bits[K]["param_bits_8"]

# general-purpose compressors on the text file and on the bit-packed data (1 bit per pixel) for comparison
raw = open(os.path.join(DATA, "binarydigits.txt"), "rb").read()
packed = np.packbits(X.astype(np.uint8).ravel()).tobytes()          # 6400 bits -> 800 bytes
comp = {}
for name, fn in [("gzip", lambda s: gzip.compress(s, 9)), ("bzip2", lambda s: bz2.compress(s, 9)),
                 ("lzma/xz", lambda s: lzma.compress(s, preset=9 | lzma.PRESET_EXTREME)),
                 ("zlib (no header)", lambda s: zlib.compress(s, 9)[2:-4])]:
    comp[name] = dict(text_bits=8 * len(fn(raw)), packed_bits=8 * len(fn(packed)))
res["bits"] = bits
res["compression"] = comp
res["naive_bits"] = N * D
res["raw_text_bits"] = 8 * len(raw)

fig, ax = plt.subplots(figsize=(9, 6.4))
# figure Q3(f,g): code lengths against K
Ks = list(bits)
ax.plot(Ks, [bits[k]["data_bits"] for k in Ks], "o-", label=r"data given parameters, $-\log_2 P(X\mid\hat{\boldsymbol{\theta}}_{\mathrm{ML}})$")
ax.plot(Ks, [bits[k]["total_bic"] for k in Ks], "s-", label=r"data + parameters ($\frac{1}{2}\log_2 N$ bits each)")
ax.plot(Ks, [bits[k]["total_8"] for k in Ks], "^-", label="data + parameters (8 bits each)")
ax.axhline(N * D, color="k", ls="--", lw=0.8, label=r"naive code: $N\cdot D=6400$ bits")
for name, c in zip(["gzip", "bzip2", "lzma/xz"], ["C3", "C4", "C5"]):
    ax.axhline(comp[name]["packed_bits"], color=c, ls=":", lw=1, label=f"{name} (packed bits)")
ax.set_xlabel("number of components $K$"); ax.set_ylabel("code length (bits)"); ax.set_ylim(2000, 12000); ax.set_xticks(Ks); ax.legend(fontsize=10, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q3_bits.png")); plt.close(fig)

json.dump(res, open(os.path.join(OUT, "q3.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float))
