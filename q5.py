"""Q5: decrypting a substitution cipher with Metropolis-Hastings over permutations."""
import os, re, csv, json, unicodedata
import numpy as np
import matplotlib.pyplot as plt
from common import FIG, OUT, DATA

# ------------------------------------------------------------------ symbols
# the 53 symbols of symbols.txt (line 2 is the space, which reads as an empty line)
symbols = [l.rstrip("\r\n") for l in open(os.path.join(DATA, "symbols.txt"), encoding="utf-8")]
symbols = [s if s != "" else " " for s in symbols]
assert len(symbols) == 53 and symbols[1] == " "
M = len(symbols)
idx = {s: i for i, s in enumerate(symbols)}

# ------------------------------------------------------------------ 5(a) corpus statistics
raw = open(os.path.join(DATA, "warandpeace.txt"), encoding="utf-8-sig").read()
# keep only the text of the book (drop the Project Gutenberg header and licence)
raw = raw[raw.find("*** START"):raw.find("*** END")]
raw = raw[raw.find("\n") + 1:]                                   # drop the START line itself


def normalise(text):
    """Lower-case; map typographic punctuation to ASCII; strip accents; anything else -> space;
    collapse whitespace runs to a single space."""
    text = text.lower()
    for a, b in {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-",
                 "æ": "ae", "œ": "oe"}.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = "".join(c if c in idx else " " for c in text)
    return re.sub(r" +", " ", text).strip()


# corpus as a sequence of symbol indices, and the unigram / bigram counts N(gamma), N(beta -> alpha)
corpus = normalise(raw)
s = np.fromiter((idx[c] for c in corpus), dtype=np.int64)
n_sym = len(s)
counts1 = np.bincount(s, minlength=M).astype(float)                        # N(gamma)
counts2 = np.zeros((M, M))                                                 # N(beta -> alpha), row = previous
np.add.at(counts2, (s[:-1], s[1:]), 1.0)

# ML estimates
# phi(gamma) = N(gamma) / n;  psi(alpha, beta) = N(beta -> alpha) / sum_alpha' N(beta -> alpha')  (Q5(a))
# rows of symbols that never occur (0/0) are left at zero: they are undefined under ML
phi_ml = counts1 / counts1.sum()
row = counts2.sum(axis=1, keepdims=True)
psi_ml = np.divide(counts2, row, out=np.zeros_like(counts2), where=row > 0)   # psi[beta, alpha] = p(alpha | beta)

# stationary distribution of the ML chain (left eigenvector) for comparison
w, V = np.linalg.eig(psi_ml[row.ravel() > 0][:, row.ravel() > 0].T)
pstat = np.real(V[:, np.argmin(np.abs(w - 1))]); pstat /= pstat.sum()

# smoothed estimates used by the sampler: add a pseudo-count of 1 to every bigram / unigram (Dirichlet(2) MAP)
PSEUDO = 1.0  # so that no transition has probability 0 (this also makes the MH chain ergodic, Q5(e))
psi = (counts2 + PSEUDO) / (counts2 + PSEUDO).sum(axis=1, keepdims=True)
phi = (counts1 + PSEUDO) / (counts1 + PSEUDO).sum()
logpsi, logphi = np.log(psi), np.log(phi)

n_zero = int(np.sum(counts2 == 0))
res = dict(corpus_symbols=int(n_sym), n_zero_bigrams=n_zero, n_bigrams=M * M,
           unseen_symbols=[symbols[i] for i in range(M) if counts1[i] == 0],
           max_abs_phi_minus_stationary=float(np.max(np.abs(phi_ml[row.ravel() > 0] - pstat))))

# full 53 x 53 ML transition matrix (row = previous symbol beta, column = next symbol alpha)
np.savetxt(os.path.join(OUT, "q5_psi_ml.csv"), psi_ml, delimiter=",", fmt="%.6f",
           header=",".join(repr(c) for c in symbols))
# ML stationary distribution phi with the counts N(gamma), symbols sorted by frequency
order_sym = np.argsort(-phi_ml)
with open(os.path.join(OUT, "q5_phi_ml.csv"), "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f)                                  # quotes symbols such as ',' and '"' correctly
    wr.writerow(["symbol", "count", "phi"])
    for k in order_sym:
        wr.writerow([symbols[k], int(counts1[k]), f"{phi_ml[k]:.6f}"])

fig, a0 = plt.subplots(figsize=(8.6, 7.6)); ax = [a0]
im = ax[0].imshow(np.log10(psi_ml + 1e-6), cmap="magma", vmin=-6, vmax=0)
lab = ["␣" if c == " " else c for c in symbols]
ax[0].set_xticks(range(M)); ax[0].set_xticklabels(lab, fontsize=7.5, family="monospace")
ax[0].set_yticks(range(M)); ax[0].set_yticklabels(lab, fontsize=7.5, family="monospace")
ax[0].set_xlabel(r"next symbol $\alpha$"); ax[0].set_ylabel(r"previous symbol $\beta$"); ax[0].grid(False)
ax[0].set_title(r"$\log_{10}\hat\psi(\alpha,\beta)$  (ML; bright = frequent, black = unseen)")
fig.colorbar(im, ax=ax[0], fraction=0.046).set_label(r"$\log_{10}\hat\psi(\alpha,\beta)$ (floored at $10^{-6}$)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q5_psi.png")); plt.close(fig)
fig, a1 = plt.subplots(figsize=(10, 3.6)); ax = [None, a1]
ax[1].bar(range(M), phi_ml[order_sym], color="C0")
ax[1].set_xticks(range(M)); ax[1].set_xticklabels([lab[i] for i in order_sym], fontsize=9, family="monospace"); ax[1].set_xlim(-0.7, M - 0.3)
ax[1].set_yscale("log"); ax[1].set_ylabel(r"$\hat\varphi(\gamma)$"); ax[1].set_xlabel(r"symbol $\gamma$"); ax[1].set_title(r"stationary distribution $\hat\varphi(\gamma)$ (symbols sorted by frequency)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q5_phi.png")); plt.close(fig)

# ------------------------------------------------------------------ the encrypted message
msg = open(os.path.join(DATA, "message.txt"), encoding="utf-8").read().rstrip("\r\n")
e = np.array([idx[c] for c in msg])
# the likelihood only needs the counts of encrypted bigrams, so each evaluation costs O(53^2), not O(n)
E2 = np.zeros((M, M)); np.add.at(E2, (e[:-1], e[1:]), 1.0)          # encrypted bigram counts
e_first = e[0]

# A state is the decryption map tau = sigma^{-1}: encrypted symbol -> plain symbol (a permutation of 0..M-1).
def log_lik(tau):
    """log p(e_1..e_n | sigma) = log phi(tau(e_1)) + sum_{a,b} E2[a,b] log psi(tau(b) | tau(a))."""
    return logphi[tau[e_first]] + np.sum(E2 * logpsi[np.ix_(tau, tau)])


def decode(tau, text=msg):
    """Apply the decryption map tau to a text (encrypted symbol -> plain symbol)."""
    return "".join(symbols[tau[idx[c]]] for c in text)


def freq_init(rng=None, jitter=0):
    """Match the rank of encrypted-symbol frequencies to the rank of English symbol frequencies."""
    enc_counts = np.bincount(e, minlength=M) + (rng.uniform(0, jitter, M) if rng is not None else 0)
    # the most frequent encrypted symbol is mapped to the most frequent English symbol, and so on;
    # a small random jitter breaks ties differently in each chain
    enc_order = np.argsort(-enc_counts, kind="stable")
    tau = np.empty(M, int)
    tau[enc_order] = order_sym
    return tau


def mh(tau0, n_iter, rng, report_every=100, temp=1.0):
    """Metropolis-Hastings with the symmetric 'swap two symbols' proposal."""
    tau = tau0.copy(); L = log_lik(tau)
    trace, reports, n_acc = [L], [], 0
    best_tau, best_L = tau.copy(), L
    for it in range(1, n_iter + 1):
        # proposal: swap the plain symbols assigned to two different encrypted symbols (symmetric, so the
        # Hastings correction cancels and the acceptance probability is min(1, p(e | sigma') / p(e | sigma)))
        i, j = rng.choice(M, 2, replace=False)
        prop = tau.copy(); prop[i], prop[j] = prop[j], prop[i]
        Lp = log_lik(prop)
        if np.log(rng.uniform()) < (Lp - L) / temp:                # accept with prob min(1, ratio)
            tau, L = prop, Lp; n_acc += 1
            if L > best_L:
                best_tau, best_L = tau.copy(), L
        trace.append(L)
        if it % report_every == 0:
            reports.append((it, L, decode(tau, msg[:60])))
    return dict(tau=tau, L=L, trace=np.array(trace), reports=reports, acc=n_acc / n_iter,
                best_tau=best_tau, best_L=best_L)


# 10 chains from (jittered) frequency-matched starts, 20,000 MH steps each
N_CHAINS, N_ITER = 10, 20000
chains = []
for c in range(N_CHAINS):
    rng = np.random.default_rng(100 + c)
    tau0 = freq_init(rng, jitter=0.9) if c > 0 else freq_init()       # chain 0: pure frequency matching
    chains.append(mh(tau0, N_ITER, rng))
# a few chains from uniformly random permutations for comparison
rand_chains = [mh(np.random.default_rng(900 + c).permutation(M), N_ITER, np.random.default_rng(900 + c))
               for c in range(5)]

# the decoding with the highest likelihood found by any chain
best = max(chains, key=lambda ch: ch["best_L"])
true_text = decode(best["best_tau"])
res.update(final_L=[float(ch["L"]) for ch in chains], best_L=[float(ch["best_L"]) for ch in chains],
           rand_final_L=[float(ch["L"]) for ch in rand_chains],
           acc=[float(ch["acc"]) for ch in chains], decoded=true_text,
           L_best=float(best["best_L"]))

# per-symbol agreement of every chain's final state with the best decoding (on the message text)
def agree(tau):
    """Fraction of message symbols decoded the same way as in the best decoding."""
    return float(np.mean([a == b for a, b in zip(decode(tau), true_text)]))
res["agreement_with_best"] = [agree(ch["tau"]) for ch in chains]
res["agreement_rand"] = [agree(ch["tau"]) for ch in rand_chains]

# The report trace: the chain with frequency initialisation (chain 0)
# Q5(d) report: the first 60 decrypted symbols of chain 0 after every 100 iterations
ch0 = chains[0]
with open(os.path.join(OUT, "q5_trace_chain0.txt"), "w") as f:
    for it, L, txt in ch0["reports"]:
        f.write(f"{it:6d}  {L:10.1f}  {txt}\n")
res["chain0_agreement"] = agree(ch0["tau"])
# iteration at which chain 0 first reaches the final decoding of the first 60 symbols
first_ok = next((it for it, L, txt in ch0["reports"] if txt == true_text[:60]), None)
res["chain0_first_correct60"] = first_ok

fig, ax = plt.subplots(2, 1, figsize=(9, 7.6))
for c, ch in enumerate(chains):
    ax[0].plot(ch["trace"], lw=0.7, label="freq. init" if c == 0 else None, color="k" if c == 0 else None)
for ch in rand_chains:
    ax[0].plot(ch["trace"], lw=0.7, ls="--", color="grey")
ax[0].set_xscale("symlog", linthresh=10); ax[0].set_xlabel("MH iteration"); ax[0].set_ylabel("log p(e | σ)")
ax[0].set_title("10 chains (freq.-matched init, solid) + 5 random-init chains (dashed)")
ax[0].set_ylim(best["best_L"] - 4000, best["best_L"] + 200)
ax[1].plot(ch0["trace"][-5000:], lw=0.6, color="k")
ax[1].set_xlabel("MH iteration (last 5000 iterations of chain 0)"); ax[1].set_ylabel("log p(e | σ)"); ax[1].set_title("stationary fluctuations")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "q5_mh_traces.png")); plt.close(fig)

# ------------------------------------------------------------------ 5(f) unigram-only decoding
# symbol frequencies alone: decode by frequency matching only, without any MH
tau_uni = freq_init()
res["unigram_only_agreement"] = agree(tau_uni)
res["unigram_only_text"] = decode(tau_uni)[:200]
# per-character entropy rates (nats) of the plaintext under the two models
plain = np.array([idx[c] for c in true_text])
res["unigram_nats_per_char"] = float(-np.mean(np.log(phi[plain])))
res["bigram_nats_per_char"] = float(-(logphi[plain[0]] + np.sum(logpsi[plain[:-1], plain[1:]])) / len(plain))
# how often does the true plaintext use a bigram never seen in War and Peace?
res["plain_unseen_bigrams"] = int(np.sum(counts2[plain[:-1], plain[1:]] == 0))
# trigram sparsity in the corpus
tri = s[:-2] * M * M + s[1:-1] * M + s[2:]
res["distinct_trigrams_seen"] = int(len(np.unique(tri)))
res["possible_trigrams"] = M ** 3
res["distinct_bigrams_seen"] = int(np.sum(counts2 > 0))

json.dump(res, open(os.path.join(OUT, "q5.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("decoded",)}, indent=1))
print(true_text)
print(open(os.path.join(OUT, "q5_trace_chain0.txt")).read()[:3000])
