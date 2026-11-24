"""
check_authors_chains.py - two read-only diagnostics for ONE patient where my fit and the authors' disagree.

    python3 check_authors_chains.py <authors_samples.csv> <p<ID>_chains.npy> <p<ID>.txt>

(1) Do the AUTHORS' own four chains agree with each other? Classic R-hat per parameter on the second half of
    each of their chains (the same rule the authors use, < 1.1), plus each chain's median for every parameter.
(2) Which parameter set do the DATA prefer? The best sample of each fit (authors': highest stored
    log-posterior; mine: highest log-posterior from my own chains) is scored with the SAME function,
    model_a.log_posterior at tight tolerances. Same function, same data, so the two scores are comparable.
Nothing is fitted or changed.
"""
import sys

import numpy as np

import model_a as A

auth_csv, chains_path, pfile = sys.argv[1:4]
day, psa, switch = A.load_patient(pfile)
TIGHT = dict(rtol=1e-10, atol=1e-13)

raw = np.genfromtxt(auth_csv, delimiter=",", names=True)
ch = raw["chain"].astype(int)
nch = int(ch.max()) + 1
th = np.column_stack([raw[k] for k in A.PARAM_NAMES])
lp_auth = raw["stored_logpost"]
per_chain = [th[ch == c] for c in range(nch)]
n = min(len(x) for x in per_chain)
half = np.stack([x[n // 2:n] for x in per_chain])          # (chains, n/2, 9)


def rhat(x):                                               # x: (m, n)
    m, nn = x.shape
    W = x.var(axis=1, ddof=1).mean()
    B = nn * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((nn - 1) / nn * W + B / nn) / W))


print(f"AUTHORS' own chains ({nch} chains, second half of each)")
print("  classic R-hat:", {k: round(rhat(half[:, :, j]), 3) for j, k in enumerate(A.PARAM_NAMES)})
print("  per-chain medians:")
for j, k in enumerate(A.PARAM_NAMES):
    print(f"    {k:7s}", [round(float(np.median(half[c, :, j])), 4) for c in range(nch)])

mine = np.load(chains_path).astype(float)
print("\nMY chains: per-chain medians (second half)")
mh = mine[:, mine.shape[1] // 2:, :]
for j, k in enumerate(A.PARAM_NAMES):
    print(f"    {k:7s}", [round(float(np.median(mh[c, :, j])), 4) for c in range(mh.shape[0])])

q_auth = th[int(np.argmax(lp_auth))]
# my best: score a thinned set of my draws and keep the best (cheap, tight solver)
flat = mine.reshape(-1, 9)
idx = np.random.default_rng(20261126).choice(len(flat), size=2000, replace=False)
scores = np.array([A.log_posterior(q, day, psa, switch, **TIGHT) for q in flat[idx]])
q_mine = flat[idx[int(np.argmax(scores))]]
print("\nSAME likelihood (model_a.log_posterior, tight solver) at each fit's best point:")
print(f"  authors' best sample (stored {lp_auth.max():.2f} under their solver): "
      f"{A.log_posterior(q_auth, day, psa, switch, **TIGHT):.2f}")
print(f"  my best of 2000 sampled draws: {scores.max():.2f}")
print("  authors' best sample:", dict(zip(A.PARAM_NAMES, [round(float(v), 4) for v in q_auth])))
print("  my best sampled draw:", dict(zip(A.PARAM_NAMES, [round(float(v), 4) for v in q_mine])))
