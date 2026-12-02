"""Q6(e)-(f): topic modelling of NeurIPS papers with the course data nips.data / nips.vocab.

(e) word-informativeness metrics computed from the TRAINING counts only, keyword ranks, pruning.
(f) LDA (collapsed Gibbs, gibbs_sampler.py) on the pruned data for a grid of K, alpha, beta;
    one standard-Gibbs run for comparison.
"""
import os, json, time, sys
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool
from common import FIG, OUT, DATA
from gibbs_sampler import GibbsSampler, GibbsSamplerCollapsed, read_data

KEYWORDS = ["bayesian", "graphical", "gaussian", "support", "vector", "kernel", "representation", "regression",
            "classification"]
N_KEEP, DF_MIN, RRF_K = 700, 50, 60

Xtr_full, Xte_full = read_data(os.path.join(DATA, "nips.data"))
VOCAB = np.array([l.rstrip("\n") for l in open(os.path.join(DATA, "nips.vocab"))])
D, W = Xtr_full.shape
assert len(VOCAB) == W
VL = list(VOCAB)


def ranks(score):
    """Rank of every word under a score (1 = highest score)."""
    o = np.argsort(-score, kind="stable")
    r = np.empty(len(score), int); r[o] = np.arange(1, len(score) + 1)
    return r


# =============================================================================== (e) metrics
def metrics():
    """All informativeness metrics of Q6(e), computed from the training counts only.

    Returns (dict of metric name -> score per word, the chosen fused score, auxiliary statistics)."""
    X = Xtr_full.astype(float)
    cf = X.sum(0)                                   # collection frequency
    df = (X > 0).sum(0).astype(float)               # document frequency
    idf = np.log(D / np.maximum(df, 1))
    Nd = X.sum(1, keepdims=True)
    logtf = np.where(X > 0, 1 + np.log(np.where(X > 0, X, 1)), 0)
    ridf = idf + np.log(1 - np.exp(-cf / D))        # residual IDF: observed idf minus Poisson-predicted idf
    p = np.where(X > 0, X / np.maximum(cf, 1), 0)
    ent = -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0), 0)
    M = {
        "collection frequency $\\mathrm{cf}_w$": cf,
        "document frequency $\\mathrm{df}_w$": df,
        "idf$_w=\\log(D/\\mathrm{df}_w)$": np.where(df > 0, idf, -1),
        "tf-idf $\\sum_d\\mathrm{tf}_{dw}\\,\\mathrm{idf}_w$": cf * idf,
        "sublinear tf-idf $\\sum_d(1+\\log\\mathrm{tf}_{dw})\\,\\mathrm{idf}_w$": logtf.sum(0) * idf,
        "length-normalised tf-idf $\\sum_d\\frac{\\mathrm{tf}_{dw}}{N_d}\\mathrm{idf}_w$": (X / Nd).sum(0) * idf,
        "log-entropy $\\sum_d\\log(1+\\mathrm{tf}_{dw})\\,(1-\\frac{H_w}{\\log D})$": np.log1p(X).sum(0) * (1 - ent / np.log(D)),
        "burstiness $\\mathrm{cf}_w/\\mathrm{df}_w$": cf / np.maximum(df, 1),
        "residual IDF (RIDF)": np.where(df > 0, ridf, -1),
        f"RIDF, $\\mathrm{{df}}_w\\ge{DF_MIN}$": np.where(df >= DF_MIN, ridf, -9),
    }
    r_tfidf = ranks(cf * idf)
    r_ridf = ranks(np.where(df >= DF_MIN, ridf, -9))
    # a word scores high if it ranks high under tf-idf (importance) OR under RIDF (topicality)
    final = 1.0 / (RRF_K + r_tfidf) + 1.0 / (RRF_K + r_ridf)          # reciprocal rank fusion
    M["\\textbf{chosen: fusion of tf-idf and RIDF ($\\mathrm{df}_w\\ge50$)}"] = final
    return M, final, dict(cf=cf, df=df, idf=idf, ridf=ridf, r_tfidf=r_tfidf, r_ridf=r_ridf)


def part_e():
    """Q6(e): keyword ranks under every metric, the chosen vocabulary of N_KEEP words and the pruned data."""
    M, final, aux = metrics()
    out = dict(metrics={})
    for name, s in M.items():
        r = ranks(s)
        top = np.argsort(-s, kind="stable")[:500]
        out["metrics"][name] = dict(keyword_ranks={k: int(r[VL.index(k)]) for k in KEYWORDS},
                                    top12=[str(VOCAB[i]) for i in top[:12]],
                                    n_rare_in_top500=int((aux["df"][top] < 20).sum()))
    # the N_KEEP highest-scoring words form the pruned vocabulary
    keep = np.sort(np.argsort(-final, kind="stable")[:N_KEEP])
    r = ranks(final)
    out["chosen"] = dict(n_keep=N_KEEP, df_min=DF_MIN, rrf_k=RRF_K, keyword_ranks={k: int(r[VL.index(k)]) for k in KEYWORDS},
                         top40=[str(VOCAB[i]) for i in np.argsort(-final, kind="stable")[:40]],
                         bottom_frequent=[str(VOCAB[i]) for i in np.argsort(-aux["cf"]) if r[i] > N_KEEP][:25],
                         n_keep_500_missing=[k for k in KEYWORDS if r[VL.index(k)] > 500])
    for k in KEYWORDS:
        i = VL.index(k)
        out.setdefault("keyword_stats", {})[k] = dict(cf=int(aux["cf"][i]), df=int(aux["df"][i]), idf=float(aux["idf"][i]),
                                                     ridf=float(aux["ridf"][i]), r_tfidf=int(aux["r_tfidf"][i]),
                                                     r_ridf=int(aux["r_ridf"][i]))
    Xtr, Xte = Xtr_full[:, keep], Xte_full[:, keep]
    out["pruned"] = dict(W=int(len(keep)), n_train=int(Xtr.sum()), n_test=int(Xte.sum()),
                         frac_train_tokens_kept=float(Xtr.sum() / Xtr_full.sum()),
                         docs_without_train=int((Xtr.sum(1) == 0).sum()), docs_without_test=int((Xte.sum(1) == 0).sum()),
                         median_doc_len=float(np.median(Xtr.sum(1))))
    np.save(os.path.join(OUT, "q6_nips_keep.npy"), keep)
    with open(os.path.join(OUT, "q6_nips_vocab_pruned.txt"), "w") as f:
        f.write("\n".join(VOCAB[keep]) + "\n")
    return out, keep


# =============================================================================== (f) LDA runs
N_ITER, BURN = 1000, 300


def topic_stats(B, A, Xtr, top=10):
    """label-invariant summaries of one sample (counts A_dk, B_kw)"""
    Mk = B.sum(1)
    used = Mk > 0.005 * Mk.sum()
    pk = B / np.maximum(Mk[:, None], 1)
    Hk = -np.sum(np.where(pk > 0, pk * np.log(np.where(pk > 0, pk, 1)), 0), 1)
    pd_ = A / np.maximum(A.sum(1, keepdims=True), 1)
    Hd = -np.sum(np.where(pd_ > 0, pd_ * np.log(np.where(pd_ > 0, pd_, 1)), 0), 1)
    topw = np.argsort(-B, 1)[:, :top]
    mass = np.take_along_axis(pk, topw, 1).sum(1)
    return dict(topics_used=int(used.sum()), H_topic=float(Hk[used].mean()), top10_mass=float(mass[used].mean()),
                H_doc=float(Hd.mean()), eff_topics_doc=float(np.exp(Hd).mean()))


def coherence(topw, Xtr):
    """UMass coherence (Mimno et al., 2011) of a list of top words, from training document co-occurrence"""
    Bn = (Xtr[:, topw] > 0).astype(float)
    Dw = Bn.sum(0); Dww = Bn.T @ Bn
    c = 0.0
    for i in range(1, len(topw)):
        for j in range(i):
            c += np.log((Dww[i, j] + 1) / Dw[j])
    return c


def run_one(args):
    """One LDA run on the pruned NeurIPS data: args = (K, alpha, beta, seed, 'col' or 'std').

    Records the log joint and log predictive after every sweep, the posterior predictive (averaged
    after burn-in), label-invariant topic summaries, and the top-10 words of every topic (topic-word
    counts averaged over the last 100 sweeps)."""
    K, alpha, beta, seed, sampler = args
    keep = np.load(os.path.join(OUT, "q6_nips_keep.npy"))
    Xtr, Xte = Xtr_full[:, keep], Xte_full[:, keep]
    cls = GibbsSamplerCollapsed if sampler == "col" else GibbsSampler
    n_iter = N_ITER if sampler == "col" else 300
    s = cls(D, K, len(keep), alpha, beta, random_seed=seed)
    t0 = time.time()
    s.burn_in = BURN if sampler == "col" else 100
    s.init_sampling(Xtr, Xte, None, None, n_iter, True)
    s.update_loglike(0)
    times = [0.0]
    Bavg = np.zeros((K, len(keep))); Aavg = np.zeros((D, K)); nav = 0; st_acc = []
    for it in range(1, n_iter + 1):
        s.update_params(); s.update_loglike(it); times.append(time.time() - t0)
        if it > s.burn_in:
            s._accumulate()
            if it > n_iter - 100:                                  # last 100 sweeps: topic summaries
                Bavg += s.B_kw; Aavg += s.A_dk; nav += 1
            if it % 10 == 0:
                st_acc.append(topic_stats(s.B_kw, s.A_dk, Xtr))
    L, P = s.get_loglike()
    Bavg /= nav; Aavg /= nav
    st = {k: float(np.mean([x[k] for x in st_acc])) for k in st_acc[0]}
    topw = np.argsort(-Bavg, 1)[:, :10]
    Mk = Bavg.sum(1)
    order = np.argsort(-Mk)
    vocab = VOCAB[keep]
    topics = [dict(share=float(Mk[k] / Mk.sum()), words=[str(vocab[i]) for i in topw[k]],
                   coherence=float(coherence(topw[k], Xtr))) for k in order]
    used = [t for t in topics if t["share"] > 0.005]
    jacc = [len(set(a["words"]) & set(b["words"])) / len(set(a["words"]) | set(b["words"]))
            for i, a in enumerate(used) for b in used[:i]]
    if n_iter > 1000:
        np.save(os.path.join(OUT, f"q6_nips_B_K{K}_a{alpha:g}_b{beta:g}_s{seed}_{n_iter}.npy"), Bavg)
    return dict(K=K, alpha=alpha, beta=beta, seed=seed, sampler=sampler, n_iter=n_iter, seconds=time.time() - t0,
                L=L.tolist(), P=P.tolist(), times=times, n_test=int(Xte.sum()),
                post_pred=s.posterior_predictive(), post_pred_per_tok=s.posterior_predictive() / Xte.sum(),
                stats=st, topics=topics, mean_coherence=float(np.mean([t["coherence"] for t in used])),
                mean_jaccard=float(np.mean(jacc)) if jacc else 0.0)


if __name__ == "__main__":
    t_start = time.time()
    res, keep = part_e()
    print(json.dumps(res["chosen"], indent=1), json.dumps(res["pruned"], indent=1))
    json.dump(res, open(os.path.join(OUT, "q6_nips_e.json"), "w"), indent=1)

    # reference setting with two seeds and with the standard sampler, then the full K x alpha x beta grid
    jobs = [(20, 0.1, 0.01, 0, "col"), (20, 0.1, 0.01, 0, "std"), (20, 0.1, 0.01, 1, "col")]
    for K in [10, 20, 50]:
        for a in [0.01, 0.1, 1.0]:
            for b in [0.01, 0.1, 1.0]:
                j = (K, a, b, 0, "col")
                if j not in jobs:
                    jobs.append(j)
    with Pool(2) as pool:
        out = pool.map(run_one, jobs, chunksize=1)
    json.dump(out, open(os.path.join(OUT, "q6_nips_runs.json"), "w"))
    print("total time", time.time() - t_start)
