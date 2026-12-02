"""Q7 (constrained extrema, Newton's method for ln a) and Q8 (Rayleigh quotient): numerical checks."""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from common import FIG, OUT

res = {}
# ------------------------------------------------------------- 7(a)
# Stationary points of L(x,y,lam) = x + 2y - lam (y^2 + xy - 1): solve with sympy for an independent check
import sympy as sp
x, y, lam = sp.symbols("x y lambda", real=True)
L = x + 2 * y - lam * (y ** 2 + x * y - 1)
sols = sp.solve([sp.diff(L, v) for v in (x, y, lam)], [x, y, lam], dict=True)
res["7a_stationary"] = [{str(k): str(v) for k, v in s.items()} for s in sols]
# bordered Hessian determinant at each point: H = [[0, gx, gy],[gx, Lxx, Lxy],[gy, Lxy, Lyy]]
g = y ** 2 + x * y - 1
# second-order test: the sign of the bordered Hessian determinant classifies each point (> 0: max, < 0: min)
Hb = sp.Matrix([[0, sp.diff(g, x), sp.diff(g, y)],
                [sp.diff(g, x), sp.diff(L, x, x), sp.diff(L, x, y)],
                [sp.diff(g, y), sp.diff(L, x, y), sp.diff(L, y, y)]])
res["7a_bordered_det"] = [str(sp.simplify(Hb.det().subs(s))) for s in sols]
res["7a_f_values"] = [str((x + 2 * y).subs(s)) for s in sols]

# figure Q7(a): level sets of f = x + 2y, the constraint curve (two branches, x = (1 - y^2)/y) and the two extrema
fig, ax = plt.subplots(figsize=(7, 7))
xs = np.linspace(-3, 3, 400); X, Y = np.meshgrid(xs, xs)
cs = ax.contour(X, Y, X + 2 * Y, levels=np.arange(-8, 9, 1), cmap="coolwarm", linewidths=1.0)
ax.clabel(cs, fontsize=9)
# parametrise the constraint by y (y = 0 is infeasible); the NaN breaks the line between the two branches
yy = np.concatenate([np.linspace(-3, -0.33, 300), [np.nan], np.linspace(0.33, 3, 300)])
ax.plot((1 - yy ** 2) / yy, yy, "k", lw=2.2, label=r"$y^2+xy=1$")
ax.plot([0], [1], "o", color="C2", ms=10, label="local min (0, 1), f = 2")
ax.plot([0], [-1], "s", color="C3", ms=10, label="local max (0, −1), f = −2")
ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); ax.legend(loc="lower right")
ax.set_xlabel("x"); ax.set_ylabel("y")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q7_constraint.png")); plt.close(fig)

# ------------------------------------------------------------- 7(b)
def newton_log(a, x0=0.0, n=5000, tol=1e-15):
    """Newton's method for f(x) = e^x - a (root x = ln a), using only exp().

    Returns all iterates x_0, x_1, ...; stops when two successive iterates differ by less than tol."""
    xs = [x0]
    for _ in range(n):
        xn = xs[-1] - 1.0 + a * np.exp(-xs[-1])          # x_{n+1} = x_n - (e^{x_n} - a)/e^{x_n}
        xs.append(xn)
        if abs(xs[-1] - xs[-2]) < tol:
            break
    return np.array(xs)

tab = {}
# iterations needed from x0 = 0 and the accuracy reached, compared with numpy.log
for a in [0.01, 0.5, 2.0, 10.0, 1e3]:
    it = newton_log(a, x0=0.0)
    tab[a] = dict(iters=len(it) - 1, x_final=float(it[-1]), ln_a=float(np.log(a)), abs_err=float(abs(it[-1] - np.log(a))),
                  errors=[float(abs(v - np.log(a))) for v in it[:8]])
res["7b"] = tab
# initial guess from the binary exponent: a = m 2^e, m in [0.5,1)  =>  x0 = e ln 2  (within ln 2 of ln a)
res["7b_frexp_start"] = {a: len(newton_log(a, x0=np.frexp(a)[1] * np.log(2))) - 1 for a in [1e-6, 0.01, 10.0, 1e3, 1e8]}
# figure Q7(b): error |x_n - ln a| on a log scale; quadratic convergence appears as a steepening drop
fig, ax = plt.subplots(figsize=(9, 6.2))
for a in [0.5, 10.0, 1e3]:
    it = newton_log(a)
    err = np.abs(it - np.log(a)); err = err[err > 0]  # exact zeros (converged to machine precision) cannot be shown on a log axis
    ax.semilogy(err, "o-", ms=6, label=f"a = {a:g}")
ax.set_xlabel("iteration n"); ax.set_ylabel(r"$|x_n-\ln a|$"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q7_newton.png")); plt.close(fig)

# ------------------------------------------------------------- 8: Rayleigh quotient checks
# (b) no random vector exceeds lambda_1, and (a)/(c) the maximiser found numerically is the top eigenvector
rng = np.random.default_rng(0)
checks = []
for n in [3, 10, 50]:
    B = rng.standard_normal((n, n)); A = (B + B.T) / 2
    lam, Xi = np.linalg.eigh(A)
    Z = rng.standard_normal((200000 if n < 50 else 20000, n))
    # Rayleigh quotients R_A(z) = z^T A z / z^T z of many random directions z
    R = np.einsum("ij,jk,ik->i", Z, A, Z) / np.einsum("ij,ij->i", Z, Z)
    # projected gradient ascent on the sphere (power-iteration-like): converges to xi_1
    v = rng.standard_normal(n); v /= np.linalg.norm(v)
    # A + shift*I is positive semi-definite, so power iteration converges to the largest (not largest-magnitude) eigenvalue
    shift = abs(lam).max()
    for _ in range(5000):
        v = (A + shift * np.eye(n)) @ v; v /= np.linalg.norm(v)
    checks.append(dict(n=n, lambda_max=float(lam[-1]), max_random_R=float(R.max()),
                       all_le_lambda_max=bool(np.all(R <= lam[-1] + 1e-12)),
                       R_power=float(v @ A @ v), cos_with_xi1=float(abs(v @ Xi[:, -1]))))
# repeated top eigenvalue: R < lambda_1 off the eigenspace
# Q8(c) example: lambda_1 = 3 is repeated; inside span{e1, e2} R = 3, a small e3 component gives R < 3
A = np.diag([3.0, 3.0, 1.0, -2.0])
xin = np.array([1.0, 1.0, 0.1, 0.0]); xin /= np.linalg.norm(xin)
res["8_checks"] = checks
res["8_repeated"] = dict(R_in_span=float(np.array([1, 2, 0, 0]) @ A @ np.array([1, 2, 0, 0]) / 5),
                         R_off_span=float(xin @ A @ xin))
json.dump(res, open(os.path.join(OUT, "q7_q8.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
