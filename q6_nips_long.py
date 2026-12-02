"""Q6(f) convergence check: two 3000-sweep collapsed chains (K=20, alpha=0.1, beta=0.01) from different seeds."""
import json, os
from multiprocessing import Pool
import q6_nips as q
from common import OUT

def job(seed):
    """One 3000-sweep collapsed-Gibbs run of the reference setting (K = 20, alpha = 0.1, beta = 0.01).

    N_ITER is set inside the worker because each worker process imports q6_nips afresh."""
    q.N_ITER = 3000
    return q.run_one((20, 0.1, 0.01, seed, "col"))

if __name__ == "__main__":
    q.N_ITER = 3000
    # two chains from different seeds, in parallel: used to check burn-in and topic reproducibility (Q6(f))
    with Pool(2) as p:
        out = p.map(job, [0, 1])
    json.dump(out, open(os.path.join(OUT, "q6_nips_long.json"), "w"))
