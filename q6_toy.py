"""Q6(a)-(d): standard and collapsed Gibbs sampling for LDA on the course data toyexample.data.

All sampling uses the completed course framework gibbs_sampler.py.
(a) toyexample.m: K = 3, alpha = beta = 1, 200 iterations from a shared random initial assignment.
(b) burn-in from 1,000 independent chains per sampler; autocorrelation, integrated autocorrelation time
    and effective sample size of the log joint and log predictive from long runs.
(c) comparison of the two samplers.
(d) effect of alpha, beta and K on the posterior and on the predictive performance.
"""
import os, json, time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import FIG, OUT, DATA
from gibbs_sampler import GibbsSampler, GibbsSamplerCollapsed, read_data

X, Xt = read_data(os.path.join(DATA, "toyexample.data"))
D, W = X.shape
N, NT = int(X.sum()), int(Xt.sum())
PHI_TRUE = np.kron(np.eye(3), [0.5, 0.5])            # stated in toyexample.m
SAMPLERS = {"std": GibbsSampler, "col": GibbsSamplerCollapsed}
NAME = {"std": "standard Gibbs", "col": "collapsed Gibbs"}
COL = {"std": "C0", "col": "C3"}
res = dict(data=dict(D=D, W=W, n_train=N, n_test=NT, docs_with_test=int((Xt.sum(1) > 0).sum())))


def autocorr(x, max_lag):
    """Normalised autocorrelation rho_0..rho_max_lag of a trace, computed with the FFT (zero-padded)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac[:max_lag + 1] / ac[0]


def iact(x, c=5.0):
    """Integrated autocorrelation time tau = 1 + 2 sum_t rho_t with Sokal's automatic window
    (smallest M with M >= c tau(M))."""
    rho = autocorr(x, len(x) - 1)
    tau = 2.0 * np.cumsum(rho) - 1.0
    m = np.arange(len(tau))
    ok = m >= c * tau
    M = int(np.argmax(ok)) if ok.any() else len(tau) - 1
    return float(tau[M]), M


# =============================================================================== (a) toyexample.m
K, ALPHA, BETA, NUMITER = 3, 1.0, 1.0, 200
z0 = np.random.RandomState(0).randint(K, size=N)          # lda_randstate: one shared initial state  # shared initial assignment for both samplers, as lda_randstate.m is called once in toyexample.m
runs_a = {}
for s, cls in SAMPLERS.items():
    smp = cls(D, K, W, ALPHA, BETA, random_seed=0)
    smp.run(X, Xt, n_iter=NUMITER, save_loglike=True, z_init=z0)
    L, P = smp.get_loglike()
    th, ph = smp.current_theta_phi()
    runs_a[s] = dict(L=L, P=P, phi=ph, B=smp.B_kw.copy())

it = np.arange(1, NUMITER + 2)
fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True)
for r, s in enumerate(["std", "col"]):
    ax[r, 0].plot(it, runs_a[s]["P"], color=COL[s]); ax[r, 0].set_title(f"{NAME[s]}: log predictive")
    ax[r, 1].plot(it, runs_a[s]["L"], color=COL[s]); ax[r, 1].set_title(f"{NAME[s]}: log joint")
for a in ax[1]:
    a.set_xlabel("iteration")
ax[0, 0].set_ylabel(r"$\log p(x^{\mathrm{test}}\mid\boldsymbol{\theta},\boldsymbol{\Phi})$"); ax[1, 0].set_ylabel(r"$\log p(x^{\mathrm{test}}\mid\hat{\boldsymbol{\theta}},\hat{\boldsymbol{\Phi}})$")
ax[0, 1].set_ylabel(r"$\log p(x,z,\boldsymbol{\theta},\boldsymbol{\Phi})$"); ax[1, 1].set_ylabel(r"$\log p(x,z)$")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_toy_traces.png")); plt.close(fig)


def align(phi_est, phi_ref):
    """permutation of the rows of phi_est that best matches phi_ref (Hungarian algorithm, L1 cost)"""
    C = np.abs(phi_est[:, None, :] - phi_ref[None, :, :]).sum(-1)
    r, c = linear_sum_assignment(C)
    out = np.zeros_like(phi_ref); out[c] = phi_est[r]
    return out


# figure Q6(a): true topics and the topics of both samplers after 200 iterations, aligned to the true ones
fig, ax = plt.subplots(1, 3, figsize=(10, 4.4))
mats = [("true topics (toyexample.m)", PHI_TRUE), (r"standard Gibbs: sample $\boldsymbol{\phi}_k$, it. 200", align(runs_a["std"]["phi"], PHI_TRUE)),
        (r"collapsed Gibbs: $\hat{\boldsymbol{\phi}}_k=\mathrm{E}[\boldsymbol{\phi}_k\mid z]$, it. 200", align(runs_a["col"]["phi"], PHI_TRUE))]
for a, (t, M) in zip(ax, mats):
    im = a.imshow(M, cmap="Greys", vmin=0, vmax=0.6)
    for k in range(3):
        for w in range(6):
            a.text(w, k, f"{M[k, w]:.2f}", ha="center", va="center", fontsize=10, color="w" if M[k, w] > 0.3 else "k")
    a.set_xticks(range(6)); a.set_xticklabels([f"w{w + 1}" for w in range(6)]); a.set_yticks(range(3))
    a.set_yticklabels([f"topic {k + 1}" for k in range(3)]); a.set_title(t, fontsize=11); a.grid(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_toy_phi.png")); plt.close(fig)
res["a"] = dict(final_L={s: float(runs_a[s]["L"][-1]) for s in SAMPLERS}, final_P={s: float(runs_a[s]["P"][-1]) for s in SAMPLERS},
                init_L={s: float(runs_a[s]["L"][0]) for s in SAMPLERS}, init_P={s: float(runs_a[s]["P"][0]) for s in SAMPLERS},
                phi_std=align(runs_a["std"]["phi"], PHI_TRUE).round(3).tolist(),
                phi_col=align(runs_a["col"]["phi"], PHI_TRUE).round(3).tolist(),
                B_col=runs_a["col"]["B"].astype(int).tolist())

# =============================================================================== (b) burn-in: many chains
N_CHAINS, T_SHORT = 1000, 300
LONG, BURN_LONG = 100_000, 1000
long_runs = {}
# 100,000-sweep runs: stationary mean/sd of the monitored quantities and the autocorrelation analysis
for s, cls in SAMPLERS.items():                          # long runs give the stationary reference
    smp = cls(D, K, W, ALPHA, BETA, random_seed=12345)
    t0 = time.time()
    smp.run(X, Xt, n_iter=LONG, save_loglike=True)
    L, P = smp.get_loglike()
    long_runs[s] = dict(L=L[BURN_LONG + 1:], P=P[BURN_LONG + 1:], sec=time.time() - t0)
    np.save(os.path.join(OUT, f"q6_toy_long_{s}.npy"), np.vstack([L, P]))

# 1,000 independent short chains per sampler from random initial states, for the burn-in estimate
chains = {}
for s, cls in SAMPLERS.items():
    Ls, Ps = [], []
    for c in range(N_CHAINS):
        smp = cls(D, K, W, ALPHA, BETA, random_seed=1000 + c)
        smp.run(X, Xt, n_iter=T_SHORT, save_loglike=True)
        L, P = smp.get_loglike(); Ls.append(L); Ps.append(P)
    chains[s] = dict(L=np.array(Ls), P=np.array(Ps))


def burn_in(ens, ref, tol=0.1, smooth=5):
    """first t after which the across-chain mean (moving average over `smooth` iterations) stays within
    tol stationary standard deviations of the stationary mean, i.e. the remaining initialisation bias is
    negligible compared with the posterior spread"""
    mu, sd = ref.mean(), ref.std()
    m = np.convolve(ens.mean(0), np.ones(smooth) / smooth, mode="same")
    m[:smooth // 2] = ens.mean(0)[:smooth // 2]; m[-(smooth // 2):] = ens.mean(0)[-(smooth // 2):]
    bad = np.where(np.abs(m - mu) > tol * sd)[0]
    return int(bad[-1] + 1) if len(bad) else 0


res["b_burnin"] = {}
fig, ax = plt.subplots(2, 2, figsize=(10, 7.6), sharex=True)
for r, s in enumerate(["std", "col"]):
    for j, (key, lab) in enumerate([("L", "log joint"), ("P", "log predictive")]):
        a = ax[r, j]; E = chains[s][key]; ref = long_runs[s][key]
        for c in range(20):
            a.plot(np.arange(T_SHORT + 1), E[c], color=COL[s], lw=0.5, alpha=0.35)
        a.plot(np.arange(T_SHORT + 1), E.mean(0), color="k", lw=2, label=f"mean of {N_CHAINS} chains (20 shown)")
        a.axhspan(ref.mean() - ref.std(), ref.mean() + ref.std(), color="0.6", alpha=0.35, label="stationary mean ± 1 sd")
        a.set_ylabel(lab)
        b = burn_in(E, ref)
        res["b_burnin"][f"{s}_{key}"] = b
        a.axvline(b, color="k", ls="--", lw=1.2, label=f"burn-in estimate: {b}")
        a.set_title(f"{NAME[s]}: {lab}"); a.legend(loc="lower right", fontsize=9.5)
        a.set_ylim(np.percentile(E[:, :3], 5) if key == "L" else np.percentile(E, 1), ref.max() + 0.2 * ref.std())
        a.set_xscale("symlog", linthresh=10)
for a in ax[1]:
    a.set_xlabel("iteration")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_toy_burnin.png")); plt.close(fig)

# =============================================================================== (b, c) autocorrelation
# autocorrelation, integrated autocorrelation time (IACT) and effective sample size after burn-in
MAXLAG = 60
res["b_ac"] = {}
fig, ax = plt.subplots(2, 1, figsize=(9, 7.4))
for j, (key, lab) in enumerate([("L", "log joint"), ("P", "log predictive")]):
    for s in SAMPLERS:
        x = long_runs[s][key]
        rho = autocorr(x, MAXLAG)
        tau, M = iact(x)
        lag_01 = int(np.argmax(rho < 0.1)) if (rho < 0.1).any() else MAXLAG
        lag_005 = int(np.argmax(np.abs(rho) < 0.05)) if (np.abs(rho) < 0.05).any() else MAXLAG
        res["b_ac"][f"{s}_{key}"] = dict(tau=tau, window=M, ess=len(x) / tau, rho1=float(rho[1]), rho5=float(rho[5]),
                                         rho10=float(rho[10]), lag_rho_below_0p1=lag_01, lag_rho_below_0p05=lag_005,
                                         mean=float(x.mean()), sd=float(x.std()), n=len(x))
        ax[j].plot(np.arange(MAXLAG + 1), rho, "o-", ms=3.5, color=COL[s], label=f"{NAME[s]} (IACT τ = {tau:.1f})")
    ax[j].axhline(0, color="k", lw=0.6); ax[j].set_title(f"autocorrelation of the {lab} ({LONG - BURN_LONG:,} sweeps after burn-in)")
    ax[j].set_xlabel("lag (sweeps)"); ax[j].set_ylabel("autocorrelation"); ax[j].legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_toy_autocorr.png")); plt.close(fig)
res["b_long"] = dict(n_sweeps=LONG, burn=BURN_LONG, sec={s: long_runs[s]["sec"] for s in SAMPLERS})

# =============================================================================== (d) alpha, beta, K
# Q6(d): all 64 combinations of alpha, beta and K, collapsed sampler, 20,000 sweeps each
ALPHAS, BETAS, KS = [0.01, 0.1, 1.0, 10.0], [0.01, 0.1, 1.0, 10.0], [2, 3, 4, 6]
T_D, BURN_D = 20_000, 1000


class Stats(GibbsSamplerCollapsed):
    """collapsed sampler that also averages label-invariant summaries of each sample after burn-in"""
    def _accumulate(self):
        """Also average label-invariant summaries of each sample: entropy of the documents' topic proportions,
        number of topics in use, entropy of the topics' word distributions, and purity."""
        super()._accumulate()
        Nd = self.A_dk.sum(1, keepdims=True)
        pd_ = self.A_dk / Nd
        Hd = -np.sum(np.where(pd_ > 0, pd_ * np.log(np.where(pd_ > 0, pd_, 1)), 0), 1)
        Mk = self.B_kw.sum(1)
        used = Mk > 0.02 * Mk.sum()
        pk = self.B_kw[used] / Mk[used, None]
        Hk = -np.sum(np.where(pk > 0, pk * np.log(np.where(pk > 0, pk, 1)), 0), 1)
        # co-assignment: probability that two tokens of the same true topic share a topic, minus that of different ones
        self.acc = getattr(self, "acc", np.zeros(4))
        self.acc += [Hd.mean(), used.sum(), Hk.mean(), self._purity()]

    def _purity(self):
        """Fraction of tokens whose topic is dominated by their own true word pair ({1,2}, {3,4}, {5,6})."""
        true = self._word // 2
        C = np.zeros((self.n_topics, 3)); np.add.at(C, (self._z, true), 1)
        return C.max(1).sum() / C.sum()                     # fraction of tokens in the majority true topic of their topic


grid = []
t0 = time.time()
for Kd in KS:
    for a in ALPHAS:
        for b in BETAS:
            smp = Stats(D, Kd, W, a, b, random_seed=7)
            smp.run(X, Xt, n_iter=T_D, save_loglike=True, burn_in=BURN_D)
            L, P = smp.get_loglike()
            m = smp.acc / smp.n_avg
            grid.append(dict(K=Kd, alpha=a, beta=b, post_pred=smp.posterior_predictive(),
                             post_pred_per_tok=smp.posterior_predictive() / NT, mean_logpred=float(P[BURN_D + 1:].mean()),
                             H_doc=float(m[0]), topics_used=float(m[1]), H_topic=float(m[2]), purity=float(m[3]),
                             logjoint=float(L[BURN_D + 1:].mean()), iact_logjoint=iact(L[BURN_D + 1:])[0]))
res["d_grid"] = grid
res["d_seconds"] = time.time() - t0

# the figure of the grid (q6_toy_grid.png) is drawn by q6_figures.py from out/q6_toy.json

# word distributions of the topics for a few settings (final sample, aligned when K = 3)
# word distributions of the topics for a few settings (figure Q6(d)); final state after 5,000 sweeps
SHOW = [(3, 1.0, 1.0), (2, 1.0, 1.0), (6, 1.0, 1.0), (3, 0.01, 1.0), (3, 10.0, 1.0), (3, 1.0, 0.01), (3, 1.0, 10.0), (6, 0.1, 0.1)]
fig, ax = plt.subplots(2, 4, figsize=(12, 6.6))
res["d_examples"] = {}
for a_, (Kd, a, b) in zip(ax.ravel(), SHOW):
    smp = GibbsSamplerCollapsed(D, Kd, W, a, b, random_seed=7)
    smp.run(X, Xt, n_iter=5000)
    th, ph = smp.current_theta_phi()
    order = np.argsort(np.argmax(ph, 1) + 0.01 * np.arange(Kd))
    ph = ph[order]
    im = a_.imshow(ph, cmap="Greys", vmin=0, vmax=0.6, aspect="auto")
    a_.set_title(f"K={Kd}, α={a:g}, β={b:g}", fontsize=11)
    a_.set_xticks(range(6)); a_.set_xticklabels([str(w + 1) for w in range(6)], fontsize=9)
    a_.set_yticks(range(Kd)); a_.set_yticklabels([str(k + 1) for k in range(Kd)], fontsize=9); a_.grid(False)
    res["d_examples"][f"K{Kd}_a{a:g}_b{b:g}"] = dict(phi=ph.round(3).tolist(), theta=th.round(3).tolist())
for a_ in ax[1]:
    a_.set_xlabel("word")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_toy_phi_grid.png")); plt.close(fig)

json.dump(res, open(os.path.join(OUT, "q6_toy.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("d_grid", "d_examples")}, indent=1))
