# -*- coding: utf-8 -*-

"""
    File name: gibbs_sampler.py
    Description: a re-implementation of the Gibbs sampler for http://www.gatsby.ucl.ac.uk/teaching/courses/ml1
    Author: python: Roman Pogodin, MATLAB (original): Yee Whye Teh and Maneesh Sahani
    Date created: October 2018
    Python version: 3.6

    Completed for the COMP0086 summative assignment, Question 6. The parts marked "todo" in the provided
    framework are implemented (standard and collapsed Gibbs updates, log joint probabilities, log predictive
    probabilities), following the MATLAB framework of the course:
        lda_randstate.m       -> GibbsSampler.init_sampling / init_params (uniform z, then theta, phi | z)
        stdgibbs_update.m     -> GibbsSampler.update_params
        stdgibbs_logjoint.m   -> log_joint_standard          (Question 1(a), with all constants)
        stdgibbs_logpred.m    -> _log_predictive with the current theta, phi
        colgibbs_update.m     -> GibbsSamplerCollapsed.update_params (_collapsed_sweep)
        colgibbs_logjoint.m   -> log_joint_collapsed         (Question 1(c), with all constants)
        colgibbs_logpred.m    -> _log_predictive with the posterior means of theta, phi given z
        stdgibbs_run.m / colgibbs_run.m -> run (log probabilities of the initial state and after every sweep)
        toyexample.m          -> main()

    Notation (as in the framework):
        A_dk[d, k]  number of words in document d assigned to topic k
        B_kw[k, w]  number of occurrences of word w assigned to topic k
        theta[d]    distribution over topics in document d          theta_d ~ Dir(alpha)
        phi[k]      distribution over words in topic k              phi_k   ~ Dir(beta)
"""

import numpy as np
import pandas as pd
from scipy.special import gammaln
import matplotlib.pyplot as plt

try:                                     # optional: JIT-compiled inner loop for the collapsed sampler
    from numba import njit
except ImportError:                      # fall back to plain Python if numba is not installed
    def njit(*args, **kwargs):
        """Stand-in for numba.njit when numba is unavailable: returns the function unchanged."""
        return (lambda f: f) if not (len(args) == 1 and callable(args[0])) else args[0]


@njit(cache=True)
def _collapsed_sweep(doc, word, z, A_dk, B_kw, B_k, alpha, beta, n_words, u):
    """One sweep of collapsed Gibbs over all training tokens (in place).
    p(z_i = k | z_-i, w) is proportional to (A_dk^-i + alpha) (B_kw^-i + beta) / (B_k^-i + W beta)."""
    n_topics = A_dk.shape[1]
    p = np.empty(n_topics)
    w_beta = n_words * beta
    for i in range(doc.shape[0]):
        d, w, k_old = doc[i], word[i], z[i]
        # counts without token i (the 'not id' counts of the conditional)
        A_dk[d, k_old] -= 1.0; B_kw[k_old, w] -= 1.0; B_k[k_old] -= 1.0      # remove token i
        total = 0.0
        for k in range(n_topics):
            p[k] = (A_dk[d, k] + alpha) * (B_kw[k, w] + beta) / (B_k[k] + w_beta)
            total += p[k]
        # draw the new topic by inverting the cumulative distribution with the uniform u[i]
        r = u[i] * total
        acc = 0.0
        k_new = n_topics - 1
        for k in range(n_topics):
            acc += p[k]
            if r <= acc:
                k_new = k
                break
        z[i] = k_new
        A_dk[d, k_new] += 1.0; B_kw[k_new, w] += 1.0; B_k[k_new] += 1.0      # add it back with its new topic


def _log_predictive(docs_words_test, theta, phi):
    """log p(test words | theta, phi) = sum_{d,w} n^test_dw log sum_k theta_dk phi_kw
    (stdgibbs_logpred.m / colgibbs_logpred.m)."""
    if docs_words_test is None:
        return None
    d, w = np.nonzero(docs_words_test)
    p = np.einsum("ik,ki->i", theta[d], phi[:, w])
    return float(np.sum(docs_words_test[d, w] * np.log(p)))


def _log_dirichlet_sample(rand_gen, a):
    """log of a Dirichlet(a) draw for every row of a, computed in the log domain.
    Uses Gamma(a) = Gamma(a + 1) * U^(1/a), so that tiny shape parameters (alpha, beta << 1) do not
    underflow to exact zeros (which would make the log joint infinite)."""
    g = np.log(rand_gen.gamma(a + 1.0)) + np.log(rand_gen.random_sample(a.shape)) / a
    m = g.max(axis=1, keepdims=True)
    return g - (m + np.log(np.exp(g - m).sum(axis=1, keepdims=True)))


def _tokens(docs_words):
    """Flat token arrays (doc, word) with one entry per occurrence, in (doc, word) order like zi in the
    MATLAB code."""
    docs, words = np.nonzero(docs_words)
    reps = docs_words[docs, words].astype(np.int64)
    return np.repeat(docs, reps).astype(np.int64), np.repeat(words, reps).astype(np.int64)


def log_joint_standard(A_dk, B_kw, log_theta, log_phi, alpha, beta):
    """Question 1(a): log p(w, z, theta, phi | alpha, beta), including all normalising constants.
      sum_d [lnG(K a) - K lnG(a) + sum_k (a - 1 + A_dk) log theta_dk]
    + sum_k [lnG(W b) - W lnG(b) + sum_w (b - 1 + B_kw) log phi_kw]"""
    D, K = A_dk.shape
    W = B_kw.shape[1]
    return float(D * (gammaln(K * alpha) - K * gammaln(alpha)) + np.sum((A_dk + alpha - 1.0) * log_theta)
                 + K * (gammaln(W * beta) - W * gammaln(beta)) + np.sum((B_kw + beta - 1.0) * log_phi))


def log_joint_collapsed(A_dk, B_kw, alpha, beta):
    """Question 1(c): log p(w, z | alpha, beta) with theta and phi integrated out, including constants.
      sum_d [lnG(K a) - lnG(N_d + K a) + sum_k (lnG(A_dk + a) - lnG(a))]
    + sum_k [lnG(W b) - lnG(M_k + W b) + sum_w (lnG(B_kw + b) - lnG(b))]"""
    D, K = A_dk.shape
    W = B_kw.shape[1]
    return float(D * gammaln(K * alpha) - np.sum(gammaln(A_dk.sum(1) + K * alpha))
                 + np.sum(gammaln(A_dk + alpha)) - D * K * gammaln(alpha)
                 + K * gammaln(W * beta) - np.sum(gammaln(B_kw.sum(1) + W * beta))
                 + np.sum(gammaln(B_kw + beta)) - K * W * gammaln(beta))


class GibbsSampler:
    """Standard (uncollapsed) Gibbs sampler for LDA: alternates z | theta, phi and theta, phi | z."""

    def __init__(self, n_docs, n_topics, n_words, alpha, beta, random_seed=None):
        """
        :param n_docs:          number of documents
        :param n_topics:        number of topics
        :param n_words:         number of words in vocabulary
        :param alpha:           dirichlet parameter on topic mixing proportions
        :param beta:            dirichlet parameter on topic word distributions
        :param random_seed:     random seed of the sampler
        """
        self.n_docs = n_docs
        self.n_topics = n_topics
        self.n_words = n_words
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rand_gen = np.random.RandomState(random_seed)

        self.docs_words = np.zeros((self.n_docs, self.n_words))
        self.docs_words_test = None
        self.loglike = None
        self.loglike_test = None
        self.do_test = False

        self.A_dk = np.zeros((self.n_docs, self.n_topics))  # number of words in document d assigned to topic k
        self.B_kw = np.zeros((self.n_topics, self.n_words))  # number of occurrences of word w assigned to topic k
        self.B_k = np.zeros(self.n_topics)                   # Mk: total number of words assigned to topic k

        self.theta = np.ones((self.n_docs, self.n_topics)) / self.n_topics  # theta[d]: topics in document d
        self.phi = np.ones((self.n_topics, self.n_words)) / self.n_words     # phi[k]: words in topic k
        self.log_theta = np.log(self.theta)
        self.log_phi = np.log(self.phi)

        self.topics_space = np.arange(self.n_topics)
        self.topic_doc_words_distr = None   # z_id | x_id, theta, phi  (computed on request, K x D x W)

        # flat token representation (zi in the MATLAB code): one entry per training word occurrence
        self._doc = self._word = self._z = None
        # optional running averages after burn-in (posterior means and posterior predictive)
        self.burn_in = None
        self.n_avg = 0
        self.theta_mean = self.phi_mean = self.pred_mean = None

    # ------------------------------------------------------------------ initialisation (lda_randstate.m)
    def init_sampling(self, docs_words, docs_words_test=None,
                      theta=None, phi=None, n_iter=0, save_loglike=False, z_init=None):
        """Store the data, allocate the trace arrays and draw the initial state (lda_randstate.m)."""
        assert np.all(docs_words.shape == (self.n_docs, self.n_words)), "docs_words shape=%s must be (%d, %d)" % (
            docs_words.shape, self.n_docs, self.n_words)
        self.docs_words = docs_words
        self.docs_words_test = docs_words_test
        self.do_test = (docs_words_test is not None) and (docs_words_test.sum() > 0)
        if save_loglike:
            # entry 0 is the initial state, entry t the state after t sweeps (as in stdgibbs_run.m)
            self.loglike = np.zeros(n_iter + 1)
            if self.do_test:
                self.loglike_test = np.zeros(n_iter + 1)
        self._doc, self._word = _tokens(docs_words)
        # every word occurrence is assigned to one of the K topics uniformly at random
        self._z = (self.rand_gen.randint(self.n_topics, size=self._doc.shape[0]).astype(np.int64)
                   if z_init is None else np.asarray(z_init, dtype=np.int64).copy())
        self._recount()
        self.init_params(theta, phi)
        self.n_avg = 0
        if self.do_test:
            self._test_d, self._test_w = np.nonzero(docs_words_test)
            self._test_n = docs_words_test[self._test_d, self._test_w]

    def _recount(self):
        """Counts A_dk, B_kw, Mk from the assignments (stdgibbs_counts.m / colgibbs_counts.m)."""
        self.A_dk = np.zeros((self.n_docs, self.n_topics))
        self.B_kw = np.zeros((self.n_topics, self.n_words))
        np.add.at(self.A_dk, (self._doc, self._z), 1.0)
        np.add.at(self.B_kw, (self._z, self._word), 1.0)
        self.B_k = self.B_kw.sum(axis=1)

    def init_params(self, theta=None, phi=None):
        """theta and phi are drawn from their conditional posterior given the initial assignments,
        unless given explicitly."""
        if theta is None or phi is None:
            self._sample_theta_phi()
        else:
            self.theta, self.phi = theta.copy(), phi.copy()
            self.log_theta, self.log_phi = np.log(self.theta), np.log(self.phi)

    def _sample_theta_phi(self):
        """Draw theta and phi from their Dirichlet conditionals given the current counts (log domain)."""
        # theta_d | z ~ Dir(alpha + A_d.)  and  phi_k | z, w ~ Dir(beta + B_k.)   (Dirichlet-multinomial conjugacy)
        self.log_theta = _log_dirichlet_sample(self.rand_gen, self.A_dk + self.alpha)
        self.log_phi = _log_dirichlet_sample(self.rand_gen, self.B_kw + self.beta)
        self.theta, self.phi = np.exp(self.log_theta), np.exp(self.log_phi)

    # ------------------------------------------------------------------ main loop (stdgibbs_run.m)
    def run(self, docs_words, docs_words_test=None,
            n_iter=100, theta=None, phi=None, save_loglike=False, z_init=None, burn_in=None):
        """
        docs_words is a matrix n_docs * n_words; each entry
        is a number of occurrences of a word in a document
        docs_words_test does not influence the updates and is used
        for validation.
        Returns the final state. With save_loglike, get_loglike() returns arrays of length n_iter + 1.
        With burn_in = b, posterior means of theta, phi and of the predictive probability of every held-out
        (doc, word) pair are averaged over sweeps b + 1, ..., n_iter.
        """
        self.burn_in = burn_in
        self.init_sampling(docs_words, docs_words_test, theta, phi, n_iter, save_loglike, z_init)
        if save_loglike:
            self.update_loglike(0)
        for iteration in range(1, n_iter + 1):
            self.update_params()
            if save_loglike:
                self.update_loglike(iteration)
            if burn_in is not None and iteration > burn_in:
                self._accumulate()
        return self.to_return_from_run()

    def to_return_from_run(self):
        """Final state as in the framework: p(z | x, theta, phi) for every (d, w), theta and phi."""
        self.update_topic_doc_words()
        # framework return values: p(z | x, theta, phi) for every (d, w), and the final theta, phi
        return self.topic_doc_words_distr, self.theta, self.phi

    def update_topic_doc_words(self):
        """
        Computes the distribution of z_id|x_id, theta, phi  (K x D x W)
        """
        self.topic_doc_words_distr = self.theta.T[:, :, None] * self.phi[:, None, :]
        self.topic_doc_words_distr /= self.topic_doc_words_distr.sum(axis=0, keepdims=True)

    # ------------------------------------------------------------------ one sweep (stdgibbs_update.m)
    def update_params(self):
        """
        One sweep: every z_id is drawn from p(z_id = k | x_id, theta, phi), proportional to
        theta_dk phi_kx, all in parallel (they are conditionally independent given theta and phi);
        then theta and phi are drawn from their Dirichlet conditionals given the new counts.
        """
        self.sample_counts()
        self._sample_theta_phi()

    def sample_counts(self):
        """
        Samples every z_id from z_id | x_id, theta, phi and recomputes the counts A_dk, B_kw.
        """
        # log p(z_i = k | x_i, theta, phi) up to a constant, for every token i and topic k
        logp = self.log_theta[self._doc] + self.log_phi[:, self._word].T          # N x K
        logp -= logp.max(axis=1, keepdims=True)
        cp = np.cumsum(np.exp(logp), axis=1)
        # inverse-CDF sampling of all tokens at once (they are independent given theta and phi)
        u = self.rand_gen.random_sample(self._doc.shape[0]) * cp[:, -1]
        self._z = np.minimum((cp < u[:, None]).sum(axis=1), self.n_topics - 1).astype(np.int64)
        self._recount()

    # ------------------------------------------------------------------ monitoring
    def current_log_joint(self):
        """Log joint of the current state, Eq. (1a): log p(x, z, theta, phi)."""
        return log_joint_standard(self.A_dk, self.B_kw, self.log_theta, self.log_phi, self.alpha, self.beta)  # Eq. (1a) of the report: log p(x, z, theta, phi)

    def current_theta_phi(self):
        """(theta, phi) used for prediction: the current sample."""
        return self.theta, self.phi

    def update_loglike(self, iteration):
        """
        Log joint probability (stdgibbs_logjoint.m) and log predictive probability of the held-out
        words (stdgibbs_logpred.m) of the current state.
        """
        self.loglike[iteration] = self.current_log_joint()
        if self.do_test:
            self.loglike_test[iteration] = _log_predictive(self.docs_words_test, *self.current_theta_phi())

    def _accumulate(self):
        """Running averages over post-burn-in samples: theta, phi and the predictive probability of each
        held-out (document, word) pair (used for the posterior predictive estimate)."""
        th, ph = self.current_theta_phi()
        if self.n_avg == 0:
            self.theta_mean, self.phi_mean = np.zeros_like(th), np.zeros_like(ph)
            self.pred_mean = np.zeros(len(self._test_d)) if self.do_test else None
        self.n_avg += 1
        self.theta_mean += (th - self.theta_mean) / self.n_avg
        self.phi_mean += (ph - self.phi_mean) / self.n_avg
        if self.do_test:
            p = np.einsum("ik,ki->i", th[self._test_d], ph[:, self._test_w])
            self.pred_mean += (p - self.pred_mean) / self.n_avg

    def posterior_predictive(self):
        """Monte Carlo estimate of log p(test | train) = sum n_dw log (1/S sum_s p_s(w | d))."""
        return float(np.sum(self._test_n * np.log(self.pred_mean)))

    def get_loglike(self):
        """Returns log-likelihood at each iteration."""
        if self.do_test:
            return self.loglike, self.loglike_test
        else:
            return self.loglike


class GibbsSamplerCollapsed(GibbsSampler):
    """Collapsed Gibbs sampler: theta and phi integrated out, z_id updated one at a time."""

    def __init__(self, n_docs, n_topics, n_words, alpha, beta, random_seed=None):
        """
        :param n_docs:          number of documents
        :param n_topics:        number of topics
        :param n_words:         number of words in vocabulary
        :param alpha:           dirichlet parameter on topic mixing proportions
        :param beta:            dirichlet parameter on topic word distributions
        :param random_seed:     random seed of the sampler
        """
        super().__init__(n_docs, n_topics, n_words, alpha, beta, random_seed)

        # topics assigned to each (doc, word)
        self.doc_word_samples = np.ndarray((self.n_docs, self.n_words), dtype=object)

    def init_params(self, theta=None, phi=None):
        """The collapsed sampler has no theta or phi: its state is the topic assignment z only (colgibbs_run.m)."""
        # the collapsed sampler has no theta, phi: the state is z only (colgibbs_run.m)
        pass

    def update_params(self):
        """
        One systematic sweep over all training tokens. Token i is removed from the counts and
        resampled from p(z_i = k | z_-i, w) proportional to (A_dk + alpha)(B_kw + beta)/(M_k + W beta);
        the counts are updated immediately, so later tokens see the new value (colgibbs_update.m).
        """
        u = self.rand_gen.random_sample(self._z.shape[0])
        _collapsed_sweep(self._doc, self._word, self._z, self.A_dk, self.B_kw, self.B_k,
                         self.alpha, self.beta, self.n_words, u)

    def current_log_joint(self):
        """Log joint of the current state, Eq. (1c): log p(x, z) with theta and phi integrated out."""
        return log_joint_collapsed(self.A_dk, self.B_kw, self.alpha, self.beta)  # log p(x, z) with theta and phi integrated out

    def current_theta_phi(self):
        """Posterior means of theta and phi given the current z (colgibbs_logpred.m)."""
        a, b = self.alpha, self.beta
        theta = (self.A_dk + a) / (self.A_dk.sum(1, keepdims=True) + self.n_topics * a)
        phi = (self.B_kw + b) / (self.B_kw.sum(1, keepdims=True) + self.n_words * b)
        return theta, phi

    def update_loglike(self, iteration):
        """
        Collapsed log joint probability log p(w, z) (colgibbs_logjoint.m) and log predictive
        probability of the held-out words (colgibbs_logpred.m).
        """
        # same bookkeeping as the standard sampler; the overridden methods supply the collapsed quantities
        super().update_loglike(iteration)

    def to_return_from_run(self):
        """Final topic assignments, stored per (document, word) cell as in the framework."""
        # the current assignments, stored per (doc, word) cell as in the framework
        for d in range(self.n_docs):
            for w in range(self.n_words):
                self.doc_word_samples[d, w] = np.zeros(0, dtype=np.int64)  # cells with no training words get an empty array
        docs, words = np.nonzero(self.docs_words)
        pos = 0
        for d, w in zip(docs, words):
            n = int(self.docs_words[d, w])
            self.doc_word_samples[d, w] = self._z[pos:pos + n].copy()
            pos += n
        return self.doc_word_samples


def read_data(filename):
    """
    Reads the text data and splits into train/test.
    Examples:
    docs_words_train, docs_words_test = read_data('./code/toyexample.data')
    nips_train, nips_test = read_data('./code/nips.data')
    :param filename:    path to the file
    :return:
    docs_words_train:   training data, [n_docs, n_words] numpy array
    docs_words_test:    test data, [n_docs, n_words] numpy array
    """
    data = pd.read_csv(filename, dtype=int, sep=' ', names=['doc', 'word', 'train', 'test'])

    n_docs = np.amax(data.loc[:, 'doc'])
    n_words = np.amax(data.loc[:, 'word'])

    docs_words_train = np.zeros((n_docs, n_words), dtype=int)
    docs_words_test = np.zeros((n_docs, n_words), dtype=int)

    docs_words_train[data.loc[:, 'doc'] - 1, data.loc[:, 'word'] - 1] = data.loc[:, 'train']
    docs_words_test[data.loc[:, 'doc'] - 1, data.loc[:, 'word'] - 1] = data.loc[:, 'test']

    return docs_words_train, docs_words_test


def main():
    """Python version of toyexample.m: both samplers from the same random initial assignment,
    K = 3, alpha = beta = 1, 200 iterations, and the four plots of toyexample.m."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    fname = next(f for f in [os.path.join(here, 'toyexample.data'), os.path.join(here, 'data', 'toyexample.data')]
                 if os.path.exists(f))
    docs_words_train, docs_words_test = read_data(fname)
    n_docs, n_words = docs_words_train.shape
    n_topics, alpha, beta, numiter, random_seed = 3, 1, 1, 200, 0

    # shared initial state, as lda_randstate.m is called once in toyexample.m
    rs = np.random.RandomState(random_seed)
    z0 = rs.randint(n_topics, size=int(docs_words_train.sum()))  # one uniform random topic per training word

    print('Running toyexample.data with the standard sampler')
    sampler = GibbsSampler(n_docs=n_docs, n_topics=n_topics, n_words=n_words,
                           alpha=alpha, beta=beta, random_seed=random_seed)
    _, theta, phi = sampler.run(docs_words_train, docs_words_test, n_iter=numiter, save_loglike=True, z_init=z0)
    L_std, P_std = sampler.get_loglike()
    print('phi (standard sampler, final sample):')
    print(np.round(phi, 3))

    print('Running toyexample.data with the collapsed sampler')
    sampler_collapsed = GibbsSamplerCollapsed(n_docs=n_docs, n_topics=n_topics, n_words=n_words,
                                              alpha=alpha, beta=beta, random_seed=random_seed)
    sampler_collapsed.run(docs_words_train, docs_words_test, n_iter=numiter, save_loglike=True, z_init=z0)
    L_col, P_col = sampler_collapsed.get_loglike()
    print('topic-word counts B_kw (collapsed sampler, final state):')
    print(sampler_collapsed.B_kw.astype(int))

    it = np.arange(1, numiter + 2)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for a, y, t in [(ax[0, 0], P_std, 'std gibbs log pred'), (ax[0, 1], L_std, 'std gibbs log joint'),
                    (ax[1, 0], P_col, 'col gibbs log pred'), (ax[1, 1], L_col, 'col gibbs log joint')]:
        a.plot(it, y)
        a.set_title(t)
        a.set_xlabel('iteration')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
