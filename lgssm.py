"""Linear-Gaussian state-space model: Kalman filter / RTS smoother, EM learning and subspace identification.

Model (latent y_t in R^k, observation x_t in R^d):
    y_1 ~ N(y0, Q0),   y_t | y_{t-1} ~ N(A y_{t-1}, Q),   x_t | y_t ~ N(C y_t, R).
This is a Python re-implementation of the course routine ssm_kalman (same inputs/outputs,
but data are stored as (T, d) arrays, i.e. one time-step per row).
"""
import numpy as np


def _logdet(S):
    """log det S of a symmetric positive-definite matrix via its Cholesky factor: 2 sum_i log L_ii."""
    return 2.0 * np.sum(np.log(np.diag(np.linalg.cholesky(S))))


def kalman(X, y0, Q0, A, Q, C, R, mode="smooth"):
    """Kalman filter (mode='filt') or filter + Rauch-Tung-Striebel smoother (mode='smooth').

    Returns
    -------
    Y   : (T, k) posterior means   E[y_t | x_{1:t}]   (filt)  or  E[y_t | x_{1:T}]  (smooth)
    V   : (T, k, k) posterior covariances
    Vj  : (T-1, k, k) smoothed lag-one cross-covariances Cov[y_{t+1}, y_t | x_{1:T}]  (smooth only)
    L   : (T,) log p(x_t | x_{1:t-1})   (so that sum(L) = log p(x_{1:T}))
    """
    T, d = X.shape
    k = A.shape[0]
    Yp = np.zeros((T, k)); Vp = np.zeros((T, k, k))      # one-step predictions  y_{t|t-1}, V_{t|t-1}
    Yf = np.zeros((T, k)); Vf = np.zeros((T, k, k))      # filtered               y_{t|t},   V_{t|t}
    L = np.zeros(T)
    I = np.eye(k)
    # ---------------- forward pass (Kalman filter) ----------------
    for t in range(T):
        if t == 0:
            Yp[t], Vp[t] = y0, Q0  # prior of the first state
        else:
            # predict: push the previous filtered estimate through the dynamics
            Yp[t] = A @ Yf[t - 1]
            Vp[t] = A @ Vf[t - 1] @ A.T + Q
        S = C @ Vp[t] @ C.T + R                          # innovation covariance
        S = 0.5 * (S + S.T)  # symmetrise to remove rounding asymmetry
        e = X[t] - C @ Yp[t]                             # innovation
        Sc = np.linalg.cholesky(S)
        z = np.linalg.solve(Sc, e)
        # log N(x_t; C y_{t|t-1}, S): the contribution of x_t to the log-likelihood (prediction-error decomposition)
        L[t] = -0.5 * (d * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(Sc))) + z @ z)
        K = np.linalg.solve(S, C @ Vp[t]).T              # Kalman gain  V C^T S^{-1}
        # update: correct the prediction by the gain-weighted innovation
        Yf[t] = Yp[t] + K @ e
        Vf[t] = (I - K @ C) @ Vp[t]
        Vf[t] = 0.5 * (Vf[t] + Vf[t].T)
    if mode in ("filt", "forw"):
        return Yf, Vf, None, L

    # ---------------- backward pass (Rauch-Tung-Striebel smoother) ----------------
    # starts from the last filtered estimate, which already conditions on all the data
    Ys = Yf.copy(); Vs = Vf.copy(); Vj = np.zeros((T - 1, k, k))
    for t in range(T - 2, -1, -1):
        J = np.linalg.solve(Vp[t + 1], A @ Vf[t]).T      # smoother gain  V_t A^T V_{t+1|t}^{-1}
        Ys[t] = Yf[t] + J @ (Ys[t + 1] - Yp[t + 1])
        Vs[t] = Vf[t] + J @ (Vs[t + 1] - Vp[t + 1]) @ J.T
        Vs[t] = 0.5 * (Vs[t] + Vs[t].T)
        Vj[t] = Vs[t + 1] @ J.T                          # Cov[y_{t+1}, y_t | X]
    return Ys, Vs, Vj, L


def loglik(X, y0, Q0, A, Q, C, R):
    """Total log-likelihood log p(x_{1:T}) = sum_t log p(x_t | x_{1:t-1}), from one forward pass."""
    return float(np.sum(kalman(X, y0, Q0, A, Q, C, R, mode="filt")[3]))


def estep_official(X, y0, Q0, A, Q, C, R):
    """E-step using the course routine ssm_kalman.run_ssm_kalman (expects data as [d, T]).
    Returns smoothed means (T,k), covariances (T,k,k), lag-one covariances (T-1,k,k), per-step log-likelihoods."""
    from ssm_kalman import run_ssm_kalman
    Y, V, Vj, L = run_ssm_kalman(X.T, y0, Q0, A, Q, C, R, mode="smooth")
    return Y.T, V, Vj[:-1], L


def em_lgssm(X, y0, Q0, A, Q, C, R, n_iter=50):
    """EM for (A, Q, C, R) with the initial-state distribution N(y0, Q0) held fixed.

    The log-likelihood stored at iteration i is that of the parameters *entering* iteration i,
    computed for free by the E-step (forward pass); EM guarantees it is non-decreasing.
    """
    T = X.shape[0]
    lls = []
    for _ in range(n_iter):
        Ys, Vs, Vj, L = estep_official(X, y0, Q0, A, Q, C, R)     # E-step with the course's ssm_kalman.py
        lls.append(float(L.sum()))
        # expected sufficient statistics
        Eyy = Vs + np.einsum("ti,tj->tij", Ys, Ys)                  # E[y_t y_t^T]
        Eyy1 = Vj + np.einsum("ti,tj->tij", Ys[1:], Ys[:-1])        # E[y_{t+1} y_t^T]
        Sxy = X.T @ Ys                                              # sum_t x_t E[y_t]^T
        Sxx = X.T @ X
        Syy = Eyy.sum(0)
        # M-step
        # C_new = (sum x_t E[y_t]^T)(sum E[y_t y_t^T])^{-1};  R_new = (1/T)(sum x_t x_t^T - (sum x_t E[y_t]^T) C_new^T)
        C = Sxy @ np.linalg.inv(Syy)
        R = (Sxx - C @ Sxy.T) / T
        # A_new = (sum_{t>=2} E[y_t y_{t-1}^T])(sum_{t<=T-1} E[y_t y_t^T])^{-1};
        # Q_new = (1/(T-1))(sum_{t>=2} E[y_t y_t^T] - (sum_{t>=2} E[y_t y_{t-1}^T]) A_new^T)   (derived in the report, Q4(b))
        A = Eyy1.sum(0) @ np.linalg.inv(Eyy[:-1].sum(0))
        Q = (Eyy[1:].sum(0) - A @ Eyy1.sum(0).T) / (T - 1)
        R, Q = 0.5 * (R + R.T), 0.5 * (Q + Q.T)
    # log-likelihood of the final parameters (after the last M-step)
    lls.append(loglik(X, y0, Q0, A, Q, C, R))
    return dict(A=A, Q=Q, C=C, R=R, ll=np.array(lls))


def ssid(X, k, L=10):
    """Subspace identification (a simple N4SID-style estimator).

    1. Build block-Hankel matrices of past  P_t = [x_{t-1};...;x_{t-L}] and future F_t = [x_t;...;x_{t+L-1}].
    2. Project the future onto the past:  F_hat = F P^T (P P^T)^{-1} P  ~  O_L * Y  (O_L = extended observability).
    3. Rank-k SVD of F_hat gives a state sequence estimate  Y_hat = S_k^{1/2} V_k^T  (up to a similarity transform).
    4. Least squares: A, Q from y_{t+1} ~ A y_t;  C, R from x_t ~ C y_t.
    """
    T, d = X.shape
    cols = T - 2 * L + 1
    # column j of P stacks the L observations before time L + j (most recent first); column j of F the L from it on
    P = np.vstack([X[L - 1 - i: L - 1 - i + cols].T for i in range(L)])      # (L d, cols)
    F = np.vstack([X[L + i: L + i + cols].T for i in range(L)])              # (L d, cols)
    # oblique projection of the future on the past: what the past can predict about the future
    Fh = F @ P.T @ np.linalg.solve(P @ P.T, P)
    U, s, Vt = np.linalg.svd(Fh, full_matrices=False)
    Yh = np.diag(np.sqrt(s[:k])) @ Vt[:k]                                    # (k, cols)
    # normalise the state so its empirical covariance is the identity (matches y_1 ~ N(0, I))
    W = np.linalg.cholesky(np.cov(Yh))
    Yh = np.linalg.solve(W, Yh)
    # least-squares estimates of the remaining parameters given the state estimates
    Xt = X[L: L + cols].T
    C = Xt @ np.linalg.pinv(Yh)
    R = np.cov(Xt - C @ Yh, bias=True)
    A = Yh[:, 1:] @ np.linalg.pinv(Yh[:, :-1])
    Q = np.cov(Yh[:, 1:] - A @ Yh[:, :-1], bias=True)
    return dict(A=A, Q=Q, C=C, R=R, sv=s)
