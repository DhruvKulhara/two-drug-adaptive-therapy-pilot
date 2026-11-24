"""
fit_patient.py - fit ONE patient with Model A (the authors' model) by adaptive Metropolis.

    python3 fit_patient.py <p-file> <outdir> [--iters N] [--workers W]

Fixed settings (written here so nothing is tuned per patient; changing them is a recorded decision):
  * 4 chains, each started from an independent draw from the prior (as the authors do).
  * Adaptive Metropolis with global scale adaptation toward 23.4% acceptance (Andrieu & Thoms 2008, Alg. 4),
    adaptation weight gamma_t = (t+2)^-0.6, t counting iterations from 0 (so the first weight is not 1).  The authors use AdaptiveMCMC.jl; this is NOT their code.
  * ODE solved with LSODA, rtol 1e-10, atol 1e-13, piecewise between treatment switches (model_a.py).
  * Diagnostics on the second half of each chain: classic R-hat (what the authors report), split R-hat, bulk ESS.
  * No restarts and no tuning. Wall-clock time, acceptance rates and the seed are written to the summary.

Outputs (outdir): p<ID>_chains.npy (chains, iters, 9, float32), p<ID>_logpost.npy, p<ID>_summary.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import time

import numpy as np

import model_a as A

N_CHAINS = 4
BASE_SEED = 20261124
TIGHT = dict(rtol=1e-10, atol=1e-13)
TARGET_ACC = 0.234
D = 9
# prior standard deviations (stats.jl l. 83-93) used only to set the first proposal scale
PRIOR_SD = np.array([0.0135, 1 / np.sqrt(12), 1 / np.sqrt(12), 2 / np.sqrt(12), 0.9 / np.sqrt(12),
                     0.499 / np.sqrt(12), 2 / np.sqrt(12), 0.999 / np.sqrt(12), 10.0])


def draw_prior(rng):
    while True:
        rS = rng.normal(0.027, 0.0135)
        if rS > 0:
            break
    return np.array([rS, rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 2), rng.uniform(0.1, 1),
                     rng.uniform(0.001, 0.5), rng.uniform(0, 2), rng.uniform(0.001, 1), rng.exponential(10.0)])


def logpost(q, day, psa, switch):
    if q[8] <= 0:
        return -np.inf
    try:
        v = A.log_posterior(q, day, psa, switch, **TIGHT)
    except Exception:           # ODE failure or non-positive-definite covariance: treated as zero posterior
        return -np.inf
    return v if np.isfinite(v) else -np.inf


def run_chain(args):
    chain_id, seed, day, psa, switch, iters = args
    rng = np.random.default_rng(seed)
    # initial point: prior draw with finite posterior
    for _ in range(10000):
        x = draw_prior(rng)
        lp = logpost(x, day, psa, switch)
        if np.isfinite(lp):
            break
    else:
        raise RuntimeError("no finite initial point found")
    mu = x.copy()
    S0 = np.diag((0.1 * PRIOR_SD) ** 2)
    S = S0.copy()
    log_lam = 0.0
    out = np.empty((iters, D), dtype=np.float64)
    lps = np.empty(iters)
    accepted = 0
    for t in range(iters):
        prop_cov = np.exp(log_lam) * (2.38 ** 2 / D) * S + 1e-6 * S0
        try:
            L = np.linalg.cholesky(prop_cov)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(S0)
        y = x + L @ rng.standard_normal(D)
        lpy = logpost(y, day, psa, switch)
        alpha = 1.0 if lpy >= lp else float(np.exp(lpy - lp)) if np.isfinite(lpy) else 0.0
        if rng.random() < alpha:
            x, lp = y, lpy
            accepted += 1
        gamma = (t + 2.0) ** -0.6
        log_lam += gamma * (alpha - TARGET_ACC)
        dx = x - mu
        mu = mu + gamma * dx
        S = S + gamma * (np.outer(dx, dx) - S)
        out[t] = x
        lps[t] = lp
    return chain_id, out, lps, accepted / iters


# ---------------------------------------------------------------- diagnostics (BDA3 / Vehtari et al.)
def _rhat(x):          # x: (m, n)
    m, n = x.shape
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def _ess(x):           # x: (m, n)
    m, n = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1) if m > 1 else 0.0
    var_plus = (n - 1) / n * W + B / n
    rho = 1.0 - (W - acov.mean(axis=0)) / var_plus
    tau, prev = 0.0, np.inf
    for k in range(0, n - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        pair = min(pair, prev)
        tau += pair
        prev = pair
    tau = max(-1.0 + 2.0 * tau, 1.0 / np.log10(max(m * n, 10)))
    return float(m * n / tau)


def diagnostics(chains):
    n = chains.shape[1]
    half = chains[:, n // 2:, :]
    k = half.shape[1] // 2
    res = {}
    for j, name in enumerate(A.PARAM_NAMES):
        h = half[:, :, j]
        split = np.concatenate([h[:, :k], h[:, k:2 * k]], axis=0)
        res[name] = {"rhat_classic": _rhat(h), "rhat_split": _rhat(split), "ess": _ess(split)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pfile")
    ap.add_argument("outdir")
    ap.add_argument("--iters", type=int, default=80001)
    ap.add_argument("--workers", type=int, default=N_CHAINS)
    a = ap.parse_args()
    pid = int(re.fullmatch(r"p(\d+)\.txt", os.path.basename(a.pfile)).group(1))
    os.makedirs(a.outdir, exist_ok=True)
    day, psa, switch = A.load_patient(a.pfile)
    print(f"patient {pid}: {len(day)} PSA values, switch days {[float(s) for s in switch]}, "
          f"{N_CHAINS} chains x {a.iters} iterations, {a.workers} workers", flush=True)
    jobs = [(c, BASE_SEED + 1000 * pid + c, day, psa, switch, a.iters) for c in range(N_CHAINS)]
    t0 = time.perf_counter()
    if a.workers > 1:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            results = pool.map(run_chain, jobs)
    else:
        results = [run_chain(j) for j in jobs]
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: r[0])
    chains = np.stack([r[1] for r in results])          # (chains, iters, 9)
    lps = np.stack([r[2] for r in results])
    acc = [r[3] for r in results]
    diag = diagnostics(chains)
    half = chains[:, chains.shape[1] // 2:, :].reshape(-1, D)
    q = {n: [float(v) for v in np.percentile(half[:, j], [2.5, 50, 97.5])] for j, n in enumerate(A.PARAM_NAMES)}
    k = np.unravel_index(np.argmax(lps), lps.shape)
    summary = {"patient": pid, "n_psa": int(len(day)), "switch_days": [float(s) for s in switch],
               "chains": N_CHAINS, "iters": a.iters, "seed_base": BASE_SEED, "solver": "LSODA " + str(TIGHT),
               "wall_clock_seconds": wall, "workers": a.workers, "acceptance": acc,
               "max_logpost": float(lps.max()), "max_logpost_at": [int(k[0]), int(k[1])],
               "map": [float(v) for v in chains[k[0], k[1]]],
               "quantiles_2.5_50_97.5_second_half": q, "diagnostics_second_half": diag,
               "all_rhat_classic_below_1.1": bool(all(d["rhat_classic"] < 1.1 for d in diag.values()))}
    np.save(os.path.join(a.outdir, f"p{pid}_chains.npy"), chains.astype(np.float32))
    np.save(os.path.join(a.outdir, f"p{pid}_logpost.npy"), lps.astype(np.float32))
    json.dump(summary, open(os.path.join(a.outdir, f"p{pid}_summary.json"), "w"), indent=2)
    print(f"wall-clock {wall:.1f} s; acceptance {[round(x, 3) for x in acc]}; max log-posterior {lps.max():.2f}")
    print("classic R-hat:", {n: round(d['rhat_classic'], 3) for n, d in diag.items()})
    print("ESS:", {n: round(d['ess']) for n, d in diag.items()})


if __name__ == "__main__":
    main()
