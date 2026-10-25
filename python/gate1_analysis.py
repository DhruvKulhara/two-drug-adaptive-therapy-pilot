"""
gate1_analysis.py - regenerates every number, table and figure in the Gate 1 working draft.

Usage (from the python/ folder):
    python3 gate1_analysis.py <fit99_samples.csv> <p99.txt> [outdir]

Inputs
    fit99_samples.csv : written by julia/export_fit99.jl (the authors' SAVED fit, read only)
    p99.txt           : the authors' processed patient-99 file (Patient,Day,PSA,Ts,Cycle,Treatment)
Outputs (default outdir = results/)
    run_log.txt, data_audit.json, param_summary.csv, logpost_pairs.csv, summary.json,
    solver_sensitivity.csv, map_trajectory_at_data_days.csv, fig1..fig5 (.png)

Nothing here is tuned: seed, sample count, tolerances and solver list are fixed below.
The 300-sample draw is identical to check_logposterior.py (same seed, same call).
"""
import csv
import json
import os
import platform
import sys
import time

import numpy as np
import scipy
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model_a as A

SEED = 20261009
N_RANDOM = 300
TIGHT = dict(rtol=1e-10, atol=1e-13)

# prior ranges for the bounded parameters (stats.jl l. 83-93); used only for Fig. 2 / Table 6
BOUNDS = {"cR": (0, 1), "dT_hat": (0, 1), "dD": (0, 2), "n0": (0.1, 1.0),
          "fR": (0.001, 0.5), "p0": (0, 2), "sigma": (0.001, 1.0)}

fit_csv, data_path = sys.argv[1], sys.argv[2]
outdir = sys.argv[3] if len(sys.argv) > 3 else "results"
os.makedirs(outdir, exist_ok=True)
logf = open(os.path.join(outdir, "run_log.txt"), "w")


def say(s=""):
    print(s)
    logf.write(s + "\n")
    logf.flush()


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, name), dpi=160)
    plt.close()


say(f"Python {platform.python_version()}  NumPy {np.__version__}  SciPy {scipy.__version__}  "
    f"Matplotlib {matplotlib.__version__}  seed {SEED}")

# ---------------------------------------------------------------- load
raw = np.genfromtxt(fit_csv, delimiter=",", names=True)
Q = np.column_stack([raw[n] for n in A.PARAM_NAMES])
stored = raw["stored_logpost"]
chain = raw["chain"].astype(int)
it = raw["iter"].astype(int)
nch, nit = chain.max() + 1, it.max() + 1
day, psa, switch = A.load_patient(data_path)
say(f"saved fit: {len(stored)} samples = {nch} chains x {nit} iterations; "
    f"patient 99: {len(day)} PSA values, switch days {[float(s) for s in switch]}")

k = int(np.argmax(stored))
qbest = Q[k]
say(f"best sample: chain {chain[k]}, iter {it[k]}, stored log-posterior {stored[k]:.6f}")

# ---------------------------------------------------------------- Table 1 / Fig 1: data audit
rows = list(csv.DictReader(open(data_path)))
d_all = np.array([float(r["Day"]) for r in rows])
tx_all = np.array([int(float(r["Treatment"])) for r in rows])
p_all = np.array([float(r["PSA"]) if r["PSA"].strip() != "" else np.nan for r in rows])
has = ~np.isnan(p_all)
first = p_all[has][0]
audit = {
    "rows_in_file": len(rows),
    "rows_with_psa": int(has.sum()),
    "rows_blank_psa": int((~has).sum()),
    "psa_on_treatment": int((has & (tx_all == 1)).sum()),
    "psa_off_treatment": int((has & (tx_all == 0)).sum()),
    "first_psa_raw": float(first),
    "smallest_psa_raw": float(np.nanmin(p_all)),
    "n_at_smallest": int((p_all[has] == np.nanmin(p_all)).sum()),
    "last_visit_day": float(d_all[-1]),
    "last_visit_treatment_flag": int(tx_all[-1]),
    "last_psa_normalised": float(p_all[has][-1] / first),
    "switch_days": [float(s) for s in switch],
    "note": "Treatment flag: 1 = ADT on, 0 = off, as read from the Treatment column.",
}
json.dump(audit, open(os.path.join(outdir, "data_audit.json"), "w"), indent=2)
say("data audit: " + json.dumps(audit))

on_in_fit = np.array([A.drug_on(t, switch) for t in day])
plt.figure(figsize=(7, 3.6))
edges = [0.0] + list(switch) + [float(day.max())]
for a, b in zip(edges[:-1], edges[1:]):
    if A.drug_on(0.5 * (a + b), switch):
        plt.axvspan(a, b, color="0.9")
plt.semilogy(day[on_in_fit], psa[on_in_fit], "ko", label=f"PSA, ADT on (n={on_in_fit.sum()})")
plt.semilogy(day[~on_in_fit], psa[~on_in_fit], "ko", mfc="none",
             label=f"PSA, ADT off (n={(~on_in_fit).sum()})")
plt.xlabel("Day since first visit")
plt.ylabel(f"PSA / first PSA ({first:g})")
plt.legend(fontsize=8)
save("fig1_data.png")

# ---------------------------------------------------------------- Table 6 / Fig 2: saved fit
S = np.full((nch, nit, 9), np.nan)
S[chain, it, :] = Q
L = np.full((nch, nit), np.nan)
L[chain, it] = stored


def classic_rhat(x):  # x: (chains, iters); classic non-split statistic
    n = x.shape[1]
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


with open(os.path.join(outdir, "param_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["param", "q2.5", "median", "q97.5", "best_sample", "rhat_classic"])
    for j, name in enumerate(A.PARAM_NAMES):
        v = Q[:, j]
        lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
        w.writerow([name, f"{lo:.6g}", f"{med:.6g}", f"{hi:.6g}", f"{qbest[j]:.6g}",
                    f"{classic_rhat(S[:, :, j]):.4f}"])
        say(f"  {name:7s} 2.5%={lo:.4g} median={med:.4g} 97.5%={hi:.4g} best={qbest[j]:.4g} "
            f"rhat={classic_rhat(S[:, :, j]):.4f}")
say(f"stored log-posterior: min {stored.min():.2f}, median {np.median(stored):.2f}, max {stored.max():.2f}")

plt.figure(figsize=(7, 3.4))
names = list(BOUNDS)
for y, name in enumerate(names):
    lo_b, hi_b = BOUNDS[name]
    j = A.PARAM_NAMES.index(name)
    lo, hi = np.percentile(Q[:, j], [2.5, 97.5])
    f_lo, f_hi = (lo - lo_b) / (hi_b - lo_b), (hi - lo_b) / (hi_b - lo_b)
    plt.plot([f_lo, f_hi], [y, y], "k-", lw=4, solid_capstyle="butt")
    plt.plot((qbest[j] - lo_b) / (hi_b - lo_b), y, "o", color="tab:orange")
    say(f"  {name}: 95% interval ends {f_lo:.4%} / {1 - f_hi:.4%} of the prior range from the lower / upper bound")
plt.yticks(range(len(names)), names)
plt.xlabel("Position within prior range (0 = lower bound, 1 = upper bound)")
plt.xlim(0, 1)
save("fig2_prior_bounds.png")

# ---------------------------------------------------------------- Table 9 / Fig 5: solver sensitivity at best sample
TOL = {"1e-10": (1e-10, 1e-13), "1e-6": (1e-6, 1e-9), "1e-3": (1e-3, 1e-6)}


def loglik_from_mean(q, mean):
    sigma, tau = q[7], q[8]
    dt = np.abs(day[:, None] - day[None, :])
    cov = sigma ** 2 * np.exp(-dt * np.log(2.0) / tau)
    Lc = np.linalg.cholesky(cov)
    z = np.linalg.solve(Lc, psa - q[6] * mean)
    return -0.5 * (z @ z) - np.sum(np.log(np.diag(Lc))) - 0.5 * len(day) * np.log(2 * np.pi)


def mean_onesolve(q, method, rtol, atol):
    """Tx(t) evaluated inside the right-hand side and ONE solve over the whole span,
    the structure of the authors' code (model.jl l. 20-30)."""
    rS, cR, dT_hat, dD, n0, fR, p0, sigma, tau = q
    rR, dT = rS * cR, dT_hat * rS

    def rhs(t, u):
        s, r = u
        crowd = 1.0 - (s + r)
        tx = 1.0 if A.drug_on(t, switch) else 0.0
        return [rS * s * crowd * (1.0 - dD * tx) - dT * s, rR * r * crowd - dT * r]

    sol = solve_ivp(rhs, (0.0, float(day.max())), [(1 - fR) * n0, fR * n0], method=method,
                    t_eval=day, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.sum(axis=0) / n0


sens = []
for tag, (rt, at) in TOL.items():
    m = A.tumour_burden(qbest, day, switch, rtol=rt, atol=at)
    sens.append((f"piecewise, LSODA, rtol {tag}", loglik_from_mean(qbest, m),
                 float(m[list(day).index(748.0)]) if 748.0 in day else float("nan")))
for tag in ["1e-6", "1e-3"]:
    rt, at = TOL[tag]
    for method in ["Radau", "LSODA", "RK45"]:
        try:
            m = mean_onesolve(qbest, method, rt, at)
            ll = loglik_from_mean(qbest, m)
            n748 = float(m[list(day).index(748.0)]) if 748.0 in day else float("nan")
        except Exception as e:
            ll, n748 = float("nan"), float("nan")
            say(f"  solver failure: one solve, {method}, rtol {tag}: {e}")
        sens.append((f"one solve, {method}, rtol {tag}", ll, n748))
# self-check: helper equals model_a.log_likelihood at the best sample
chk = A.log_likelihood(qbest, day, psa, switch, **TIGHT)
assert abs(chk - sens[0][1]) < 1e-9, (chk, sens[0][1])
lp_best = A.log_prior(qbest)
implied = stored[k] - lp_best
sens.append(("implied by stored value (stored log-posterior - Python log-prior)", implied, float("nan")))
with open(os.path.join(outdir, "solver_sensitivity.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "log_likelihood", "n_at_day_748_over_n0_(model_mean_scale)"])
    for r in sens:
        w.writerow([r[0], f"{r[1]:.4f}", f"{r[2]:.4f}"])
        say(f"  {r[0]:62s} loglik {r[1]:10.4f}")
say(f"log-prior at best sample {lp_best:.4f}; log-likelihood implied by stored value {implied:.4f}")

plt.figure(figsize=(7, 3.8))
ys = [r[0] for r in sens[:-1]]
plt.barh(range(len(ys)), [r[1] for r in sens[:-1]], color="tab:blue")
plt.axvline(implied, color="tab:orange", label=f"implied by stored file ({implied:+.1f})")
plt.yticks(range(len(ys)), ys, fontsize=7)
plt.gca().invert_yaxis()
plt.xlabel("Log-likelihood of patient 99 at the authors' best sample")
plt.legend(fontsize=8)
save("fig5_solver_sensitivity.png")

# ---------------------------------------------------------------- Fig 3: trajectory at best sample
m_tight = A.tumour_burden(qbest, day, switch, **TIGHT)
try:
    m_loose = mean_onesolve(qbest, "RK45", 1e-3, 1e-6)
except Exception:
    m_loose = np.full(len(day), np.nan)
with open(os.path.join(outdir, "map_trajectory_at_data_days.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["day", "psa_normalised", "model_mean_tight", "model_mean_loose_RK45_onesolve"])
    for t, y, a, b in zip(day, psa, qbest[6] * m_tight, qbest[6] * m_loose):
        w.writerow([t, y, f"{a:.6f}", f"{b:.6f}"])
say(f"sum of squared residuals at best sample: tight {np.sum((psa - qbest[6] * m_tight) ** 2):.3f}, "
    f"loose {np.sum((psa - qbest[6] * m_loose) ** 2):.3f}")
tt = np.linspace(0, day.max(), 600)
fine = A.tumour_burden(qbest, tt, switch, **TIGHT)
plt.figure(figsize=(7, 3.6))
for a, b in zip(edges[:-1], edges[1:]):
    if A.drug_on(0.5 * (a + b), switch):
        plt.axvspan(a, b, color="0.92")
plt.semilogy(tt, qbest[6] * fine, label="my Python, tight tolerances")
plt.semilogy(day, qbest[6] * m_loose, "--", label="my Python, loose (one solve, RK45)")
plt.semilogy(day, psa, "ko", label="data")
plt.xlabel("Day since first visit")
plt.ylabel("Model mean of normalised PSA")
plt.legend(fontsize=8)
save("fig3_trajectory.png")

# ---------------------------------------------------------------- Table 8 / Fig 4: 300 random samples
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(stored), N_RANDOM)   # identical call to check_logposterior.py
tight_lp = np.array([A.log_posterior(Q[i], day, psa, switch, **TIGHT) for i in idx])
loose_lp = np.full(N_RANDOM, np.nan)
for n, i in enumerate(idx):
    lp = A.log_prior(Q[i])
    if not np.isfinite(lp):
        continue
    try:
        loose_lp[n] = lp + loglik_from_mean(Q[i], mean_onesolve(Q[i], "RK45", 1e-3, 1e-6))
    except Exception:
        pass
st = stored[idx]


def stats(mine):
    ok = np.isfinite(mine)
    d = mine[ok] - st[ok]
    from scipy.stats import pearsonr, spearmanr
    return {"n_compared": int(ok.sum()), "n_failed": int((~ok).sum()),
            "median_diff": float(np.median(d)), "mean_diff": float(d.mean()),
            "max_abs_diff": float(np.abs(d).max()),
            "within_1": float(np.mean(np.abs(d) < 1)), "within_0.1": float(np.mean(np.abs(d) < 0.1)),
            "frac_below_stored": float(np.mean(d < 0)),
            "pearson": float(pearsonr(mine[ok], st[ok])[0]), "spearman": float(spearmanr(mine[ok], st[ok])[0]),
            "recomputed_min_median_max": [float(mine[ok].min()), float(np.median(mine[ok])), float(mine[ok].max())],
            "n_below_minus60": int((mine[ok] < -60).sum())}


summary = {"seed": SEED, "n_random": N_RANDOM,
           "stored_min_median_max": [float(st.min()), float(np.median(st)), float(st.max())],
           "best_sample": {"chain": int(chain[k]), "iter": int(it[k]), "stored": float(stored[k]),
                           "python": float(A.log_posterior(qbest, day, psa, switch, **TIGHT)),
                           "log_prior": float(lp_best)},
           "tight": stats(tight_lp), "loose": stats(loose_lp)}
# index-shift check inside each chain
shift = {}
for s in range(-3, 4):
    dd = []
    for n, i in enumerate(idx):
        j = it[i] + s
        if 0 <= j < nit and np.isfinite(tight_lp[n]):
            dd.append(abs(tight_lp[n] - L[chain[i], j]))
    shift[str(s)] = float(np.median(dd))
summary["index_shift_median_abs_diff"] = shift
json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=2)
with open(os.path.join(outdir, "logpost_pairs.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["row", "chain", "iter", "stored", "python_tight", "python_loose_RK45_onesolve"])
    for n, i in enumerate(idx):
        w.writerow([i, chain[i], it[i], f"{st[n]:.6f}", f"{tight_lp[n]:.6f}", f"{loose_lp[n]:.6f}"])
say(json.dumps(summary, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for a, mine, ttl in [(ax[0], tight_lp, "tight tolerances"), (ax[1], loose_lp, "loose (one solve, RK45)")]:
    a.plot(st, mine, "k.", ms=4)
    a.plot([20, 40], [20, 40], ":", color="0.5")
    a.set_ylim(-60, 45)
    a.set_title(ttl, fontsize=9)
    a.set_xlabel("Log-posterior stored by the authors")
ax[0].set_ylabel("Log-posterior recomputed by my code")
save("fig4_logpost_scatter.png")

# ---------------------------------------------------------------- timing
t0 = time.perf_counter()
for i in idx[:100]:
    A.log_posterior(Q[i], day, psa, switch, **TIGHT)
say(f"timing: {1000 * (time.perf_counter() - t0) / 100:.1f} ms per tight log-posterior evaluation "
    f"(this machine, 100 evaluations)")
say("done")
