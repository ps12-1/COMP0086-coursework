"""EM (ML or MAP) for a mixture of K multivariate Bernoulli distributions.

Model:   s_n ~ Cat(pi),   x_nd | s_n = k ~ Bernoulli(p_kd)   (pixels conditionally independent)
Priors (optional, MAP-EM):  pi ~ Dir(gamma,...,gamma),  p_kd ~ Beta(a, b)  independently.
With gamma = a = b = 1 the priors are flat and MAP-EM reduces to ML-EM.
All probabilistic computations are carried out in the log domain.
"""
import numpy as np
from scipy.special import gammaln, betaln


def _log_lik_matrix(X, logP, log1mP):
    """L[n,k] = log P(x_n | s_n = k, P) = sum_d x_nd log p_kd + (1 - x_nd) log(1 - p_kd)."""
    return X @ logP.T + (1.0 - X) @ log1mP.T


def _logsumexp_rows(A):
    """Row-wise log-sum-exp: log sum_k exp(A[n, k]) for every n, shifted by the row maximum."""
    m = A.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(A - m).sum(axis=1, keepdims=True))).ravel()


def log_prior(pi, P, a, b, gamma):
    """log Dir(pi; gamma) + sum_kd log Beta(p_kd; a, b)  (normalised densities)."""
    K = len(pi)
    lp = 0.0
    # Dirichlet log-density; omitted when gamma = 1 (flat prior, constant 0)
    if gamma != 1.0:
        lp += gammaln(K * gamma) - K * gammaln(gamma) + (gamma - 1.0) * np.sum(np.log(pi))
    # Beta log-density for every p_kd; omitted when a = b = 1 (flat prior)
    if a != 1.0 or b != 1.0:
        lp += np.sum((a - 1.0) * np.log(P) + (b - 1.0) * np.log1p(-P)) - P.size * betaln(a, b)
    return lp


def em_bernoulli_mixture(X, K, max_iter=1000, tol=1e-7, a=1.0, b=1.0, gamma=1.0,
                         rng=None, init=None, eps=1e-12):
    """Run (MAP-)EM for a K-component Bernoulli mixture.

    Parameters
    ----------
    X        : (N, D) array of 0/1 data.
    K        : number of mixture components.
    max_iter : maximum number of EM iterations.
    tol      : stop when the objective increases by less than tol * N * D (relative, per pixel).
    a, b     : Beta prior hyper-parameters on every p_kd (a = b = 1 -> flat).
    gamma    : symmetric Dirichlet hyper-parameter on pi   (gamma = 1 -> flat).
    rng      : numpy Generator used for random initialisation.
    init     : optional (pi, P) tuple to start from.

    Returns
    -------
    dict with pi (K,), P (K, D), R (N, K) responsibilities, loglik (final log-likelihood),
    trace_obj (objective = log-likelihood + log-prior at each iteration), trace_ll (log-likelihood).
    """
    rng = np.random.default_rng() if rng is None else rng
    X = np.asarray(X, dtype=float)
    N, D = X.shape

    # ---- initialisation: uniform mixing proportions, P drawn uniformly in [0.25, 0.75]
    if init is None:
        pi = np.full(K, 1.0 / K)
        P = rng.uniform(0.25, 0.75, size=(K, D))
    else:
        pi, P = (np.array(v, dtype=float) for v in init)

    trace_obj, trace_ll = [], []
    for it in range(max_iter):
        # log p_kd and log(1 - p_kd), clipped away from 0 so that log never returns -inf
        logP, log1mP = np.log(np.clip(P, eps, 1)), np.log(np.clip(1 - P, eps, 1))

        # ---------------- E-step ----------------
        # log [pi_k P(x_n | k)]; normalise with log-sum-exp (subtract the row maximum)
        A = np.log(pi)[None, :] + _log_lik_matrix(X, logP, log1mP)      # (N, K)
        log_px = _logsumexp_rows(A)                                     # log P(x_n | theta)
        R = np.exp(A - log_px[:, None])                                 # r_nk

        # objective evaluated at the *current* parameters (EM guarantees monotone increase)
        ll = float(log_px.sum())
        obj = ll + log_prior(pi, P, a, b, gamma)
        trace_ll.append(ll)
        trace_obj.append(obj)
        # convergence: stop when the objective no longer increases by more than the tolerance
        if it > 0 and obj - trace_obj[-2] < tol * N * D:
            break

        # ---------------- M-step ----------------
        # MAP updates (Q3(c)): pi_k = (N_k + gamma - 1) / (N + K(gamma - 1)),
        # p_kd = (sum_n r_nk x_nd + a - 1) / (N_k + a + b - 2); with a = b = gamma = 1 these are the ML updates
        Nk = R.sum(axis=0)                                              # effective counts
        pi = (Nk + gamma - 1.0) / (N + K * (gamma - 1.0))
        P = (R.T @ X + a - 1.0) / (Nk[:, None] + a + b - 2.0)
        # guard against an empty component under flat priors (0/0)
        bad = ~np.isfinite(P).all(axis=1)
        if bad.any():
            P[bad] = rng.uniform(0.25, 0.75, size=(bad.sum(), D))
        # keep the parameters strictly inside (0, 1) for the logarithms of the next E-step
        pi = np.clip(pi, eps, None); pi /= pi.sum()
        P = np.clip(P, eps, 1 - eps)

    # R are the responsibilities of the last E-step, i.e. for the parameters before the final M-step
    return dict(pi=pi, P=P, R=R, loglik=trace_ll[-1], obj=trace_obj[-1],
                trace_obj=np.array(trace_obj), trace_ll=np.array(trace_ll), n_iter=len(trace_obj))
