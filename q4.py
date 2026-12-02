"""Q4 (bonus): LGSSM on ssm_spins.txt / ssm_spins_test.txt.
(a) Kalman filtering and smoothing with the course routine ssm_kalman.py,
(b) EM for A, Q, C, R from the true parameters, 10 random initialisations and SSID,
(c) test-set log-likelihoods.
"""
import os, json, time, pickle
import numpy as np
import matplotlib.pyplot as plt
from common import FIG, OUT, DATA
from ssm_kalman import run_ssm_kalman
from lgssm import kalman, em_lgssm, ssid

# ---------------------------------------------------------------- generating model (from the question)
def rot(theta):
    """2x2 rotation matrix by angle theta (radians)."""
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

A_true = 0.99 * np.block([[rot(2 * np.pi / 180), np.zeros((2, 2))], [np.zeros((2, 2)), rot(2 * np.pi / 90)]])
Q_true = np.eye(4) - A_true @ A_true.T
C_true = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]], float)
R_true = np.eye(5)
y0, Q0 = np.zeros(4), np.eye(4)            # y_1 ~ N(0, I), assumed known

Xtr = np.loadtxt(os.path.join(DATA, "ssm_spins.txt"))        # (T, d) = (1000, 5): one time step per row
Xte = np.loadtxt(os.path.join(DATA, "ssm_spins_test.txt"))
T, d = Xtr.shape


def loglik(X, A, Q, C, R):
    """log p(x_{1:T}) = sum_t log p(x_t | x_{1:t-1}), the fourth output of ssm_kalman."""
    return float(run_ssm_kalman(X.T, y0, Q0, A, Q, C, R, mode="filt")[3].sum())


def logdet(M):
    """log det of a symmetric positive-definite matrix via Cholesky (the logdet of the MATLAB hint)."""
    return 2.0 * np.sum(np.log(np.diag(np.linalg.cholesky(M))))


res = dict(T=T, d=d)

# ---------------------------------------------------------------- consistency of the stated parameters with the data
# Rotation direction of each 2x2 block of A (and which angle sits in which block) checked by the likelihood.
# 8 variants: which angle sits in which block (2) x rotation direction of each block (2 x 2)
import itertools
variants = []
for (a1, a2), (s1, s2) in itertools.product([(180, 90), (90, 180)], itertools.product([1, -1], [1, -1])):
    Av = 0.99 * np.block([[rot(s1 * 2 * np.pi / a1), np.zeros((2, 2))], [np.zeros((2, 2)), rot(s2 * 2 * np.pi / a2)]])
    Qv = np.eye(4) - Av @ Av.T
    variants.append(dict(block1=f"{'+' if s1 > 0 else '-'}2pi/{a1}", block2=f"{'+' if s2 > 0 else '-'}2pi/{a2}",
                         train=None, test=None, A=Av, Q=Qv))
# the variant that fits best: second block rotating in the opposite direction
A_corr = 0.99 * np.block([[rot(2 * np.pi / 180), np.zeros((2, 2))], [np.zeros((2, 2)), rot(-2 * np.pi / 90)]])
Q_corr = np.eye(4) - A_corr @ A_corr.T


def lagcov(Z, k):
    """Empirical lag-k cross-covariance (1/T) sum_t (z_{t+k} - mean)(z_t - mean)^T of the rows of Z."""
    Z = Z - Z.mean(0)
    return Z[k:].T @ Z[:-k] / len(Z)
# model-implied lag-10 covariance of x is C A^10 C^T (the state is stationary with covariance I);
# compare with the data to see which rotation direction the data support
res["lag10_emp"] = lagcov(Xtr, 10).round(3).tolist()
res["lag10_stated"] = (C_true @ np.linalg.matrix_power(A_true, 10) @ C_true.T).round(3).tolist()
res["lag10_corr"] = (C_true @ np.linalg.matrix_power(A_corr, 10) @ C_true.T).round(3).tolist()

# ---------------------------------------------------------------- check of our re-implementation
# our own kalman() must reproduce the course routine (it does, to ~1e-15)
yo, Vo, Jo, Lo = run_ssm_kalman(Xtr.T, y0, Q0, A_true, Q_true, C_true, R_true, mode="smooth")
ym, Vm, Jm, Lm = kalman(Xtr, y0, Q0, A_true, Q_true, C_true, R_true, mode="smooth")
res["check_vs_official"] = dict(max_abs_mean=float(np.abs(yo.T - ym).max()), max_abs_cov=float(np.abs(Vo - Vm).max()),
                                max_abs_joint=float(np.abs(Jo[:-1] - Jm).max()), max_abs_loglik=float(np.abs(Lo - Lm).max()))

for v in variants:
    v["train"] = None  # filled below once loglik() is defined
# ---------------------------------------------------------------- 4(a)
# the plots requested in 4(a): filtered and smoothed means and log det of the posterior covariances
Yf, Vf, _, Lf = run_ssm_kalman(Xtr.T, y0, Q0, A_true, Q_true, C_true, R_true, mode="filt")
Ys, Vs, Vj, Ls = run_ssm_kalman(Xtr.T, y0, Q0, A_true, Q_true, C_true, R_true, mode="smooth")
ld_f = np.array([logdet(v) for v in Vf]); ld_s = np.array([logdet(v) for v in Vs])

fig, ax = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True)
for j in range(4):
    ax[0, 0].plot(Yf[j], lw=0.8, label=f"$y_{{t,{j+1}}}$")
    ax[0, 1].plot(Ys[j], lw=0.8, label=f"$y_{{t,{j+1}}}$")
ax[0, 0].set_title(r"filtered means $\hat{\mathbf{y}}_t^{\,t}=\mathrm{E}[\mathbf{y}_t\mid\mathbf{x}_{1:t}]$")
ax[0, 1].set_title(r"smoothed means $\hat{\mathbf{y}}_t^{\,T}=\mathrm{E}[\mathbf{y}_t\mid\mathbf{x}_{1:T}]$")
ax[0, 0].legend(ncol=4, loc="upper right")
ax[1, 0].plot(ld_f, color="C0"); ax[1, 0].set_title(r"$\log\det V_t^{\,t}$ (filter)")
ax[1, 1].plot(ld_s, color="C1"); ax[1, 1].set_title(r"$\log\det V_t^{\,T}$ (smoother)")
for a in ax[1]:
    a.set_xlabel("time step $t$")
ax[0, 0].set_ylabel("posterior mean"); ax[1, 0].set_ylabel(r"$\log\det V_t$ (nats)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q4a_filter_smoother.png")); plt.close(fig)

# zoom: first 40 and last 40 steps of log det V, and filter vs smoother means for one coordinate
fig = plt.figure(figsize=(10, 7.6))
gs = fig.add_gridspec(2, 2)
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
ax[0].plot(np.arange(1, 41), ld_f[:40], ".-", label="filter"); ax[0].plot(np.arange(1, 41), ld_s[:40], ".-", label="smoother")
ax[0].set_title(r"$\log\det V_t$, first 40 steps"); ax[0].set_xlabel("time step $t$"); ax[0].set_ylabel(r"$\log\det V_t$"); ax[0].legend()
ax[1].plot(np.arange(T - 39, T + 1), ld_f[-40:], ".-", label="filter"); ax[1].plot(np.arange(T - 39, T + 1), ld_s[-40:], ".-", label="smoother")
ax[1].set_title(r"$\log\det V_t$, last 40 steps"); ax[1].set_xlabel("time step $t$"); ax[1].legend()
ax[2].plot(np.arange(300, 451), Yf[0, 299:450], label="filter"); ax[2].plot(np.arange(300, 451), Ys[0, 299:450], label="smoother")
sd_f = np.sqrt(Vf[299:450, 0, 0]); sd_s = np.sqrt(Vs[299:450, 0, 0])
ax[2].fill_between(np.arange(300, 451), Yf[0, 299:450] - 2 * sd_f, Yf[0, 299:450] + 2 * sd_f, alpha=0.15, color="C0")
ax[2].fill_between(np.arange(300, 451), Ys[0, 299:450] - 2 * sd_s, Ys[0, 299:450] + 2 * sd_s, alpha=0.25, color="C1")
ax[2].set_title(r"posterior mean of $y_{t,1}$ with $\pm2$ posterior s.d. ($t=300$–$450$)"); ax[2].set_xlabel("time step $t$"); ax[2].set_ylabel("$y_{t,1}$"); ax[2].legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q4a_zoom.png")); plt.close(fig)

# steady-state values and smoothness measure
# roughness = mean squared step-to-step change of the posterior mean (smaller = smoother trajectory)
res["a"] = dict(ld_filt_first=float(ld_f[0]), ld_filt_ss=float(ld_f[-1]), ld_smooth_mid=float(ld_s[T // 2]),
                ld_smooth_first=float(ld_s[0]), ld_smooth_last=float(ld_s[-1]),
                steps_to_ss=int(np.argmax(np.abs(ld_f - ld_f[-1]) < 1e-3)) + 1,
                rough_filt=float(np.mean(np.diff(Yf, axis=1) ** 2)), rough_smooth=float(np.mean(np.diff(Ys, axis=1) ** 2)),
                ll_true_train=float(Lf.sum()))

for v in variants:
    v["train"] = loglik(Xtr, v["A"], v["Q"], C_true, R_true); v["test"] = loglik(Xte, v["A"], v["Q"], C_true, R_true)
res["variants"] = sorted([dict(block1=v["block1"], block2=v["block2"], train=v["train"], test=v["test"]) for v in variants],
                         key=lambda z: -z["train"])

# ---------------------------------------------------------------- 4(b) EM
# 200 EM iterations from: the stated parameters, the corrected parameters, 10 random starts and SSID
NIT = 200
runs = {}
t0 = time.time()
runs["true"] = em_lgssm(Xtr, y0, Q0, A_true, Q_true, C_true, R_true, n_iter=NIT)
runs["corr"] = em_lgssm(Xtr, y0, Q0, A_corr, Q_corr, C_true, R_true, n_iter=NIT)
rng = np.random.default_rng(0)
for r in range(10):
    # random initial parameters
    M = rng.standard_normal((4, 4))
    A0 = 0.95 * M / np.max(np.abs(np.linalg.eigvals(M)))                 # random stable dynamics
    B = rng.standard_normal((4, 4)); Qr = B @ B.T / 4 + 0.1 * np.eye(4)   # random positive-definite Q
    Cr = rng.standard_normal((5, 4))
    Rr = np.diag(rng.uniform(0.5, 2.0, 5))
    runs[f"rand{r}"] = em_lgssm(Xtr, y0, Q0, A0, Qr, Cr, Rr, n_iter=NIT)
# subspace identification with past/future horizon L = 10, then EM from its estimate
S = ssid(Xtr, k=4, L=10)
runs["ssid"] = em_lgssm(Xtr, y0, Q0, S["A"], S["Q"], S["C"], S["R"], n_iter=NIT)
res["em_time_s"] = time.time() - t0
# smallest per-iteration change of the log-likelihood in each run (must be >= 0: EM is monotone)
mono = {k: float(np.min(np.diff(v["ll"]))) for k, v in runs.items()}

# ---------------------------------------------------------------- 4(c) test likelihoods
# human-readable run names used in the figures and tables
lab = lambda n: {"true": "EM from stated true", "corr": "EM from corrected true", "ssid": "EM from SSID"}.get(n, f"EM from random {n[4:]}")
ll_train = {"true params": loglik(Xtr, A_true, Q_true, C_true, R_true),
            "corrected true params": loglik(Xtr, A_corr, Q_corr, C_true, R_true),
            "SSID (no EM)": loglik(Xtr, S["A"], S["Q"], S["C"], S["R"])}
ll_test = {"true params": loglik(Xte, A_true, Q_true, C_true, R_true),
           "corrected true params": loglik(Xte, A_corr, Q_corr, C_true, R_true),
           "SSID (no EM)": loglik(Xte, S["A"], S["Q"], S["C"], S["R"])}
for name, r in runs.items():
    ll_train[lab(name)] = float(r["ll"][-1])
    ll_test[lab(name)] = loglik(Xte, r["A"], r["Q"], r["C"], r["R"])
pickle.dump(dict(runs=runs, S=S, ll_train=ll_train, ll_test=ll_test), open(os.path.join(OUT, "q4_runs.pkl"), "wb"))

# main EM figure: all runs on one set of axes, with test log-likelihoods written next to the curves
def plot_em(runs, ll_train, ll_test, NIT, fname):
    """Figure Q4(b,c): training log-likelihood of every EM run against iteration (full range and zoom),
    with the test log-likelihoods and the reference parameter sets in the legend."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.2), gridspec_kw=dict(width_ratios=[1.0, 1.3]))
    handles, labels = [], []
    for name, r in runs.items():
        st = dict(true=dict(color="k", lw=2.4, zorder=5), corr=dict(color="k", lw=2.4, ls="--", zorder=5),
                  ssid=dict(color="C3", lw=2.4, zorder=4)).get(name, dict(lw=1.3, alpha=0.9))
        ax[0].plot(np.arange(len(r["ll"])), r["ll"], **st)
        h, = ax[1].plot(np.arange(len(r["ll"])), r["ll"], **st)
        handles.append(h); labels.append(f"{lab(name)}  (test {ll_test[lab(name)]:.1f})")
    for a in ax:
        lt = a.axhline(ll_train["true params"], color="k", ls=":", lw=1.4)
        lc = a.axhline(ll_train["corrected true params"], color="0.35", ls="-.", lw=1.4)
        ls_ = a.axhline(ll_train["SSID (no EM)"], color="C3", ls=":", lw=1.4)
        a.set_xlabel("EM iteration"); a.set_xlim(0, NIT)
    ax[0].set_ylabel("training log-likelihood"); ax[0].set_title("all 13 EM runs (full range)")
    ymax = max(v["ll"].max() for v in runs.values())
    ax[1].set_ylim(ll_train["true params"] - 40, ymax + 15); ax[1].set_xscale("symlog", linthresh=1)
    ax[1].set_title("zoom near the optimum (log iteration axis)")
    ref = [f"stated true params, no EM  (train {ll_train['true params']:.1f}, test {ll_test['true params']:.1f})",
           f"corrected true params, no EM  (train {ll_train['corrected true params']:.1f}, test {ll_test['corrected true params']:.1f})",
           f"SSID, no EM  (train {ll_train['SSID (no EM)']:.1f}, test {ll_test['SSID (no EM)']:.1f})"]
    fig.tight_layout()
    fig.legend([lt, lc, ls_] + handles, ref + labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10.5,
               title="horizontal lines: reference parameters without EM;  curves: EM runs (test log-likelihood after 200 iterations)",
               title_fontsize=11, frameon=False)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)

plot_em(runs, ll_train, ll_test, NIT, "q4b_em_loglik.png")

# train vs test scatter
fig, ax = plt.subplots(figsize=(9, 6.4))
groups = [("stated true params (no EM)", ["true params"], "s", "k"), ("corrected true params (no EM)", ["corrected true params"], "D", "0.45"),
          ("SSID (no EM)", ["SSID (no EM)"], "^", "C3"), ("EM from stated true", ["EM from stated true"], "o", "k"),
          ("EM from corrected true", ["EM from corrected true"], "o", "0.45"), ("EM from SSID", ["EM from SSID"], "o", "C3"),
          ("EM from random starts 0–9", [n for n in ll_test if n.startswith("EM from random")], "o", "C0")]
for lab_, names, mk, c in groups:
    ax.plot([ll_train[n] for n in names], [ll_test[n] for n in names], mk, color=c, ms=9 if mk != "o" else 7,
            mfc=c if mk != "o" else "none", mew=1.6, label=lab_, alpha=0.9)
ax.annotate("random 3 and 5:\nstalled in a local optimum", (ll_train["EM from random 3"], ll_test["EM from random 3"]), xytext=(15, -35),
            textcoords="offset points", fontsize=10, arrowprops=dict(arrowstyle="-", color="0.4"))
ax.set_xlabel("training log-likelihood (nats)"); ax.set_ylabel("test log-likelihood (nats)")
ax.legend(loc="lower right", fontsize=10, title="filled: no EM; open circles: after 200 EM iterations", title_fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q4c_train_test.png")); plt.close(fig)

# long runs
# 2000 EM iterations in total for two runs (200 already done + 1800 more)
t1 = time.time()
long_true = em_lgssm(Xtr, y0, Q0, runs["true"]["A"], runs["true"]["Q"], runs["true"]["C"], runs["true"]["R"], n_iter=1800)
long_r = em_lgssm(Xtr, y0, Q0, runs["rand0"]["A"], runs["rand0"]["Q"], runs["rand0"]["C"], runs["rand0"]["R"], n_iter=1800)
res["long_time_s"] = time.time() - t1
ll_long = np.concatenate([runs["true"]["ll"][:-1], long_true["ll"]])
ll_long_r = np.concatenate([runs["rand0"]["ll"][:-1], long_r["ll"]])
fig, ax = plt.subplots(1, 2, figsize=(11, 7.2))
ax[0].plot(np.arange(1, len(ll_long) + 1), ll_long, "k", label="init: stated true params")
ax[0].plot(np.arange(1, len(ll_long_r) + 1), ll_long_r, "C0", label="init: random 0")
ax[0].set_xscale("log"); ax[0].set_xlabel("EM iteration"); ax[0].set_ylabel("training log-likelihood")
ax[0].set_ylim(ll_train["true params"] - 10, max(ll_long.max(), ll_long_r.max()) + 3); ax[0].legend()
ax[0].set_title("2000 EM iterations (log iteration axis)")
ax[1].plot(runs["corr"]["ll"] - ll_train["corrected true params"], "k")
ax[1].set_xlabel("EM iteration"); ax[1].set_ylabel("gain over starting point (nats)")
ax[1].set_title("run started at the corrected true parameters")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q4b_long.png")); plt.close(fig)


def eig_summary(A):
    """Eigenvalues of A as [modulus, rotation angle in degrees per step], largest angle first."""
    ev = np.linalg.eigvals(A)
    return sorted([[round(float(abs(e)), 4), round(float(np.degrees(abs(np.angle(e)))), 3)] for e in ev], key=lambda z: -z[1])

# iterations needed to come within 1 nat of each run's own final value
iters_within1 = {lab(n): int(np.argmax(r["ll"] > r["ll"][-1] - 1.0)) for n, r in runs.items()}
# ---------------- save every number used in the report ----------------
res["b"] = dict(min_ll_increment=mono, final_train=ll_train, test=ll_test, iters_within1=iters_within1,
                gain_true_200=float(runs["true"]["ll"][-1] - runs["true"]["ll"][0]),
                gain_corr_200=float(runs["corr"]["ll"][-1] - runs["corr"]["ll"][0]),
                eig_em_corr=eig_summary(runs["corr"]["A"]), eig_corr=eig_summary(A_corr),
                gain_true_2000=float(ll_long[-1] - ll_long[0]),
                ll_long_true_end=float(ll_long[-1]), ll_long_rand_end=float(ll_long_r[-1]),
                test_long_true=loglik(Xte, long_true["A"], long_true["Q"], long_true["C"], long_true["R"]),
                test_long_rand=loglik(Xte, long_r["A"], long_r["Q"], long_r["C"], long_r["R"]),
                start_ll={lab(n): float(r["ll"][0]) for n, r in runs.items()},
                eig_true=eig_summary(A_true), eig_em_true=eig_summary(runs["true"]["A"]),
                eig_ssid=eig_summary(S["A"]), eig_em_ssid=eig_summary(runs["ssid"]["A"]),
                eig_em_rand=[eig_summary(runs[f"rand{r}"]["A"]) for r in range(10)],
                eig_long_true=eig_summary(long_true["A"]),
                ssid_sv=[float(v) for v in S["sv"][:8]],
                R_em_true_diag=[float(v) for v in np.diag(runs["true"]["R"])])
json.dump(res, open(os.path.join(OUT, "q4.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
