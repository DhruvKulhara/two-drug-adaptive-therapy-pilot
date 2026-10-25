"""
Gate 1 pipeline check (NOT one of Tiers 1-3): does my Python log-posterior reproduce
the log-posterior values stored in Browning et al.'s saved patient-99 fit?

Usage:
    python3 check_logposterior.py <fit99_samples.csv> <p99.txt>

The CSV comes from julia/export_fit99.jl (columns: chain, iter, the 9 parameters,
stored_logpost). Fixed seed; nothing is tuned. Output goes to results/check_logposterior.txt.
"""
import os
import sys
import numpy as np
import model_a as A

SEED = 20261009
N_RANDOM = 300

raw = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
Q = np.column_stack([raw[n] for n in A.PARAM_NAMES])
stored = raw["stored_logpost"]
chain, it = raw["chain"], raw["iter"]

day, psa, switch = A.load_patient(sys.argv[2])
out = []


def say(s):
    print(s)
    out.append(s)


say(f"seed={SEED}  n_PSA={len(day)}  switch_days={switch}  n_samples={len(stored)}")
say("ODE: LSODA, rtol=1e-10, atol=1e-13 (piecewise between treatment switches)")

k = int(np.argmax(stored))
mine = A.log_posterior(Q[k], day, psa, switch)
say(f"\nAt their MAP sample (chain {int(chain[k])}, iter {int(it[k])}):")
say(f"  their stored log-posterior = {stored[k]:.6f}")
say(f"  my Python log-posterior    = {mine:.6f}")
say(f"  difference (mine - theirs) = {mine - stored[k]:+.6f}")

rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(stored), N_RANDOM)
m = np.array([A.log_posterior(Q[i], day, psa, switch) for i in idx])
s = stored[idx]
d = m - s
say(f"\nAt {N_RANDOM} random saved samples:")
say(f"  mean difference     = {d.mean():+.6f}")
say(f"  median |diff|       = {np.median(np.abs(d)):.6f}")
say(f"  max |diff|          = {np.max(np.abs(d)):.6f}")
say(f"  within 1 log unit   = {np.mean(np.abs(d) < 1) * 100:.1f}%")
ok = np.isfinite(m)
say(f"  corr(mine, theirs)  = {np.corrcoef(m[ok], s[ok])[0, 1]:.4f}")

os.makedirs("results", exist_ok=True)
open("results/check_logposterior.txt", "w").write("\n".join(out) + "\n")
