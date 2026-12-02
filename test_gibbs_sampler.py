"""Correctness checks for the LDA Gibbs samplers in gibbs_sampler.py (Question 6).

1. Log joints: the standard log joint (Q1a) is compared with an independent computation using
   scipy.stats.dirichlet, and the collapsed log joint (Q1c) is checked through the identity
       log p(w, z) = log p(w, z, theta, phi) - log p(theta, phi | w, z)        (any theta, phi),
   where p(theta, phi | w, z) is a product of Dirichlet posteriors.
2. Log predictive: compared with the token loop of stdgibbs_logpred.m.
3. Log-domain Dirichlet sampler: E[theta] = a / sum(a) and E[log theta] = psi(a) - psi(sum a), also for a << 1.
4. Exact posterior: for a problem small enough to enumerate all 2^6 assignments, the distribution of
   A_00 (tokens of document 0 assigned to topic 0) under both samplers is compared with the exact one.
"""
import itertools
import numpy as np
from scipy.special import gammaln, digamma
from scipy.stats import dirichlet
from gibbs_sampler import (GibbsSampler, GibbsSamplerCollapsed, log_joint_standard, log_joint_collapsed,
                           _log_predictive, _log_dirichlet_sample)

rng = np.random.RandomState(1)
ok = True

# ---------------------------------------------------------------- 1. log joints
D, K, W, alpha, beta = 4, 3, 7, 0.3, 0.8
X = rng.poisson(2.0, size=(D, W))
s = GibbsSampler(D, K, W, alpha, beta, random_seed=3)
s.init_sampling(X)
theta, phi = s.theta, s.phi
ref = sum(dirichlet.logpdf(theta[d], alpha * np.ones(K)) for d in range(D)) \
    + sum(dirichlet.logpdf(phi[k], beta * np.ones(W)) for k in range(K)) \
    + np.sum(np.log(theta[s._doc, s._z]) + np.log(phi[s._z, s._word]))
mine = log_joint_standard(s.A_dk, s.B_kw, np.log(theta), np.log(phi), alpha, beta)
print(f"standard log joint: implementation {mine:.10f}   scipy {ref:.10f}")
ok &= abs(mine - ref) < 1e-8
post = sum(dirichlet.logpdf(theta[d], alpha + s.A_dk[d]) for d in range(D)) \
    + sum(dirichlet.logpdf(phi[k], beta + s.B_kw[k]) for k in range(K))
col = log_joint_collapsed(s.A_dk, s.B_kw, alpha, beta)
print(f"collapsed log joint: implementation {col:.10f}   identity {mine - post:.10f}")
ok &= abs(col - (mine - post)) < 1e-8

# ---------------------------------------------------------------- 2. log predictive
Xt = rng.poisson(1.0, size=(D, W))
loop = sum(Xt[d, w] * np.log(theta[d] @ phi[:, w]) for d in range(D) for w in range(W) if Xt[d, w] > 0)
lp = _log_predictive(Xt, theta, phi)
print(f"log predictive: implementation {lp:.10f}   loop {loop:.10f}")
ok &= abs(lp - loop) < 1e-9

# ---------------------------------------------------------------- 3. Dirichlet sampler
a = np.array([[0.05, 0.3, 2.0]]).repeat(200000, axis=0)
lt = _log_dirichlet_sample(np.random.RandomState(0), a)
print("Dirichlet(0.05, 0.3, 2): mean", np.round(np.exp(lt).mean(0), 4), "exact", np.round(a[0] / a[0].sum(), 4))
print("                         E log", np.round(lt.mean(0), 3), "exact", np.round(digamma(a[0]) - digamma(a[0].sum()), 3))
ok &= np.allclose(np.exp(lt).mean(0), a[0] / a[0].sum(), atol=3e-3)
ok &= np.allclose(lt.mean(0), digamma(a[0]) - digamma(a[0].sum()), atol=0.1)

# ---------------------------------------------------------------- 4. exact posterior by enumeration
alpha, beta, K, W = 0.7, 0.5, 2, 2
docs_words = np.array([[2, 1], [1, 2]])
tokens = [(d, w) for d in range(2) for w in range(W) for _ in range(docs_words[d, w])]
exact = np.zeros(4)
# enumerate all K^6 = 64 assignments; p(z | x) is proportional to exp(log p(x, z))
for z in itertools.product(range(K), repeat=len(tokens)):
    A = np.zeros((2, K)); B = np.zeros((K, W))
    for (d, w), k in zip(tokens, z):
        A[d, k] += 1; B[k, w] += 1
    exact[int(A[0, 0])] += np.exp(log_joint_collapsed(A, B, alpha, beta))
exact /= exact.sum()


class RecordStd(GibbsSampler):
    """Standard sampler that records A_00 after every sweep."""
    def update_params(self):
        """One standard sweep, then record A_00."""
        super().update_params(); self.rec.append(int(self.A_dk[0, 0]))


class RecordCol(GibbsSamplerCollapsed):
    """Collapsed sampler that records A_00 after every sweep."""
    def update_params(self):
        """One collapsed sweep, then record A_00."""
        super().update_params(); self.rec.append(int(self.A_dk[0, 0]))


# long runs of both samplers; the histogram of A_00 must match the exact distribution
n_iter, burn = 60000, 1000
for name, cls in [("standard", RecordStd), ("collapsed", RecordCol)]:
    smp = cls(n_docs=2, n_topics=K, n_words=W, alpha=alpha, beta=beta, random_seed=0)
    smp.rec = []
    smp.run(docs_words, None, n_iter=n_iter)
    emp = np.bincount(smp.rec[burn:], minlength=4) / (n_iter - burn)
    print(f"{name:9s} empirical P(A_00 = 0..3) {np.round(emp, 4)}")
    ok &= np.max(np.abs(emp - exact)) < 0.01
print(f"{'exact':9s}                          {np.round(exact, 4)}")
print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
