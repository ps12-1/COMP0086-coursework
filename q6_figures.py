"""Q6: figures drawn from the saved results, and the topic-stability analysis of Q6(f).

Reads out/q6_toy.json, out/q6_nips_runs.json, out/q6_nips_long.json (written by q6_toy.py, q6_nips.py and
q6_nips_long.py) and the averaged topic-word counts of the two long NeurIPS chains. No sampling is done here.
Writes fig/q6_toy_grid.png, fig/q6_nips_traces.png, fig/q6_nips_grid.png and out/q6_topic_stability.json.
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import FIG, OUT

toy = json.load(open(os.path.join(OUT, "q6_toy.json")))
runs = json.load(open(os.path.join(OUT, "q6_nips_runs.json")))
LONG = json.load(open(os.path.join(OUT, "q6_nips_long.json")))


def get(K, a, b, smp="col", seed=0):
    """Look up the NeurIPS run with the given setting (K, alpha, beta, sampler, seed)."""
    return next(r for r in runs if (r["K"], r["alpha"], r["beta"], r["sampler"], r["seed"]) == (K, a, b, smp, seed))


# ------------------------------------------------------------------ Q6(d): toy data, alpha x beta x K grid
# posterior predictive per held-out word for all 64 settings; dotted line: ln(1/4), the value obtained when
# every test document spreads its probability equally over its four training words
G = {(g["K"], g["alpha"], g["beta"]): g for g in toy["d_grid"]}
KS_T, AL_T, BE_T = [2, 3, 4, 6], [0.01, 0.1, 1.0, 10.0], [0.01, 0.1, 1.0, 10.0]
fig, ax = plt.subplots(2, 2, figsize=(10, 7.6), sharey=True)
for a_, Kd in zip(ax.ravel(), KS_T):
    for b, mk in zip(BE_T, ["o", "s", "^", "D"]):
        a_.plot(AL_T, [G[(Kd, al, b)]["post_pred_per_tok"] for al in AL_T], marker=mk, ms=7, label=f"β = {b:g}")
    a_.set_xscale("log"); a_.set_title(f"K = {Kd}"); a_.set_xlabel("α")
    a_.axhline(np.log(0.25), color="k", ls=":", lw=1)
for a_ in ax[:, 0]:
    a_.set_ylabel("log predictive per held-out word")
h, l = ax[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.legend(h + [plt.Line2D([], [], color="k", ls=":")], l + [r"$\ln\frac{1}{4}$"], loc="lower center", ncol=5, frameon=False,
           title=r"topic prior $\beta$", title_fontsize=11)
fig.savefig(os.path.join(FIG, "q6_toy_grid.png")); plt.close(fig)

# ------------------------------------------------------------------ Q6(c,f): NeurIPS traces
# two 3000-sweep collapsed chains (different seeds) and one 300-sweep standard chain, K = 20, alpha = 0.1, beta = 0.01
std = get(20, 0.1, 0.01, "std")
fig, ax = plt.subplots(2, 1, figsize=(9, 7.6))
for r, c, ls in [(LONG[0], "C3", "-"), (LONG[1], "C1", "--")]:
    L = np.array(r["L"])
    ax[0].plot(np.arange(1, len(L)), L[1:] / 1e6, color=c, ls=ls, label=f"collapsed, seed {r['seed']}")
    ax[1].plot(np.arange(1, len(r["P"])), np.array(r["P"][1:]) / r["n_test"], color=c, ls=ls,
               label=f"collapsed, seed {r['seed']} ({r['seconds'] / r['n_iter']:.2f} s/sweep)")
ax[1].plot(np.arange(1, len(std["P"])), np.array(std["P"][1:]) / std["n_test"], color="C0",
           label=f"standard, seed 0 ({std['seconds'] / std['n_iter']:.2f} s/sweep)")
ax[0].set_ylabel(r"$\log p(x,z)$  [$\times10^6$ nats]"); ax[0].set_title("collapsed log joint")
ax[1].set_ylabel("log predictive per held-out word"); ax[1].set_title("held-out log predictive (current sample)")
lo = np.array(LONG[0]["L"]); ax[0].set_ylim(lo[20] / 1e6, lo.max() / 1e6 + 0.003)
ax[1].set_ylim(-5.6, -5.38)
for a_ in ax:
    a_.set_xscale("log"); a_.set_xlim(1, 3000); a_.set_xlabel("sweep (log scale)"); a_.legend(loc="lower right")
    a_.axvline(300, color="k", ls=":", lw=1)                      # burn-in of 300 sweeps
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_nips_traces.png")); plt.close(fig)

# ------------------------------------------------------------------ Q6(f): NeurIPS hyper-parameter grid
# first three panels: posterior predictive per held-out word against alpha for K = 10, 20, 50 and three betas;
# last panel: effective number of topics per paper (exp of the entropy of its topic proportions)
fig, ax = plt.subplots(2, 2, figsize=(10, 7.8))
axs = ax.ravel()
for a_, K in zip(axs[:3], [10, 20, 50]):
    for b, mk in zip([0.01, 0.1, 1.0], ["o", "s", "^"]):
        rr = [get(K, al, b) for al in [0.01, 0.1, 1.0]]
        a_.plot([0.01, 0.1, 1.0], [r["post_pred_per_tok"] for r in rr], marker=mk, ms=7, label=f"β = {b:g}")
    a_.set_xscale("log"); a_.set_title(f"K = {K}"); a_.set_xlabel("α"); a_.set_ylabel("log predictive per held-out word")
h0, l0 = axs[0].get_legend_handles_labels()
for K, c in zip([10, 20, 50], ["C0", "C1", "C2"]):
    rr = [get(K, al, 0.01) for al in [0.01, 0.1, 1.0]]
    axs[3].plot([0.01, 0.1, 1.0], [r["stats"]["eff_topics_doc"] for r in rr], "o-", color=c, ms=7, label=f"K = {K}")
axs[3].set_xscale("log"); axs[3].set_xlabel("α"); axs[3].set_ylabel("effective topics per paper"); axs[3].set_title("topics per paper (β = 0.01)")
axs[3].legend()
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.legend(h0, l0, loc="lower center", ncol=3, frameon=False, title=r"topic prior $\beta$ (first three panels)", title_fontsize=11)
fig.savefig(os.path.join(FIG, "q6_nips_grid.png")); plt.close(fig)

# ------------------------------------------------------------------ Q6(f): are the topics reproducible across seeds?
# match the 20 topics of the two long chains by the Hungarian algorithm on the total-variation distance between their
# word distributions, then count how many of their top-10 words the matched topics share
B0 = np.load(os.path.join(OUT, "q6_nips_B_K20_a0.1_b0.01_s0_3000.npy"))
B1 = np.load(os.path.join(OUT, "q6_nips_B_K20_a0.1_b0.01_s1_3000.npy"))
P0, P1 = B0 / B0.sum(1, keepdims=True), B1 / B1.sum(1, keepdims=True)
C = 0.5 * np.abs(P0[:, None, :] - P1[None, :, :]).sum(-1)
ri, ci = linear_sum_assignment(C)
ov = np.array([len(set(np.argsort(-P0[i])[:10]) & set(np.argsort(-P1[j])[:10])) for i, j in zip(ri, ci)])
stability = dict(top10_overlap_sorted=sorted(int(v) for v in ov), n_topics_overlap_ge8=int((ov >= 8).sum()),
                 n_topics_overlap_ge5=int((ov >= 5).sum()), median_tv_distance=float(np.median(C[ri, ci])),
                 # held-out log predictive per word: average over sweeps 301-1000 and over sweeps 2001-3000
                 logpred_early=[float(np.mean(np.array(r["P"][301:1001]) / r["n_test"])) for r in LONG],
                 logpred_late=[float(np.mean(np.array(r["P"][2001:]) / r["n_test"])) for r in LONG],
                 posterior_predictive_per_word=[float(r["post_pred_per_tok"]) for r in LONG])
json.dump(stability, open(os.path.join(OUT, "q6_topic_stability.json"), "w"), indent=1)
print(json.dumps(stability, indent=1))
