"""
gate1_compare.py - compare MY Python posterior for one patient with the authors' SAVED posterior.
This is the Gate 1 comparison (their saved fit is used for this purpose only).

    python3 gate1_compare.py <p<ID>_chains.npy> <authors_samples.csv> <p<ID>.txt> <outdir>

authors_samples.csv comes from julia/export_fit99.jl (columns chain, iter, 9 parameters, stored_logpost).

Tier 2 (parameter intervals): 2.5/50/97.5% of both, side by side; a parameter whose 95% intervals are
completely separated is flagged. No overlap percentage is fixed.
Tier 1 (trajectory band, both directions): pointwise 95% band of the posterior MEAN trajectory at the data
days. My median must lie inside theirs at every day, and theirs inside mine. Computed two ways for the
authors' draws, because their published band came from loose solver settings:
   (a) their draws scored with my tight solver,  (b) their draws scored with a loose one-solve RK45.
Tier 3 (diagnostic): R-hat / ESS from the fit summary, and posterior-predictive coverage (fraction of the
observed PSA values inside the 95% predictive interval, noise included).
Fixed seed and draw count; nothing is tuned.
"""
import csv
import json
import os
import re
import sys

import numpy as np
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model_a as A

SEED = 20261125
N_DRAWS = 1000
TIGHT = dict(rtol=1e-10, atol=1e-13)

chains_path, auth_csv, pfile, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
pid = int(re.fullmatch(r"p(\d+)_chains\.npy", os.path.basename(chains_path)).group(1))
day, psa, switch = A.load_patient(pfile)
logf = open(os.path.join(outdir, f"p{pid}_compare_log.txt"), "w")


def say(s=""):
    print(s)
    logf.write(s + "\n")
    logf.flush()


mine_all = np.load(chains_path).astype(float)                   # (chains, iters, 9)
n = mine_all.shape[1]
mine = mine_all[:, n // 2:, :].reshape(-1, 9)                    # second half, pooled
raw = np.genfromtxt(auth_csv, delimiter=",", names=True)
theirs = np.column_stack([raw[k] for k in A.PARAM_NAMES])        # all saved samples, pooled
say(f"patient {pid}: mine {mine.shape[0]} draws (second half of {mine_all.shape[0]} chains), "
    f"theirs {theirs.shape[0]} draws (all saved); seed {SEED}")

# ------------------------------------------------------------------ Tier 2
say("\nTIER 2: 95% intervals (2.5 / 50 / 97.5)")
rows, flagged = [], []
for j, name in enumerate(A.PARAM_NAMES):
    a = np.percentile(mine[:, j], [2.5, 50, 97.5])
    b = np.percentile(theirs[:, j], [2.5, 50, 97.5])
    disjoint = bool(a[2] < b[0] or b[2] < a[0])
    if disjoint:
        flagged.append(name)
    rows.append((name, *a, *b, int(disjoint)))
    say(f"  {name:7s} mine {a[0]:.4g} / {a[1]:.4g} / {a[2]:.4g}   theirs {b[0]:.4g} / {b[1]:.4g} / {b[2]:.4g}"
        f"   {'DISJOINT' if disjoint else 'overlap'}")
with open(os.path.join(outdir, f"p{pid}_tier2_intervals.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["param", "mine_2.5", "mine_50", "mine_97.5", "theirs_2.5", "theirs_50", "theirs_97.5", "disjoint"])
    w.writerows(rows)
say(f"  completely separated parameters: {flagged if flagged else 'none'}")

fig, axes = plt.subplots(3, 3, figsize=(8, 6))
for ax, (j, name) in zip(axes.ravel(), enumerate(A.PARAM_NAMES)):
    ax.hist(theirs[:, j], bins=60, density=True, alpha=0.5, label="authors' saved fit")
    ax.hist(mine[:, j], bins=60, density=True, alpha=0.5, label="my Python fit")
    ax.set_title(name, fontsize=9)
    ax.tick_params(labelsize=7)
axes[0, 0].legend(fontsize=6)
plt.tight_layout()
plt.savefig(os.path.join(outdir, f"p{pid}_fig_posteriors.png"), dpi=150)
plt.close()


# ------------------------------------------------------------------ Tier 1
def mean_onesolve(q, method="RK45", rtol=1e-3, atol=1e-6):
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
    return q[6] * sol.y.sum(axis=0) / n0


rng = np.random.default_rng(SEED)
im = rng.integers(0, mine.shape[0], N_DRAWS)
it = rng.integers(0, theirs.shape[0], N_DRAWS)
traj_mine = np.array([q[6] * A.tumour_burden(q, day, switch, **TIGHT) for q in mine[im]])
traj_th_tight = np.array([q[6] * A.tumour_burden(q, day, switch, **TIGHT) for q in theirs[it]])
traj_th_loose, nfail = [], 0
for q in theirs[it]:
    try:
        traj_th_loose.append(mean_onesolve(q))
    except Exception:
        nfail += 1
traj_th_loose = np.array(traj_th_loose)


def band(t):
    return np.percentile(t, [2.5, 50, 97.5], axis=0)


bm, bt, bl = band(traj_mine), band(traj_th_tight), band(traj_th_loose)


def tier1(b_mine, b_th, label):
    mine_in = np.sum((b_mine[1] >= b_th[0]) & (b_mine[1] <= b_th[2]))
    th_in = np.sum((b_th[1] >= b_mine[0]) & (b_th[1] <= b_mine[2]))
    ok = (mine_in == len(day)) and (th_in == len(day))
    say(f"  {label}: my median inside their band at {mine_in}/{len(day)} days; "
        f"their median inside my band at {th_in}/{len(day)} days -> {'both directions hold' if ok else 'NOT both directions'}")
    return int(mine_in), int(th_in), bool(ok)


say("\nTIER 1: trajectory agreement (pointwise 95% band of the mean trajectory), "
    f"{N_DRAWS} draws each")
t1a = tier1(bm, bt, "(a) their draws, tight solver")
t1b = tier1(bm, bl, f"(b) their draws, loose RK45 solver ({nfail} solver failures dropped)")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (b2, ttl) in zip(axes, [(bt, "authors' draws, tight solver"), (bl, "authors' draws, loose RK45")]):
    ax.fill_between(day, b2[0], b2[2], alpha=0.35, label="authors 95% band")
    ax.plot(day, b2[1], lw=1)
    ax.fill_between(day, bm[0], bm[2], alpha=0.35, label="my Python 95% band")
    ax.plot(day, bm[1], lw=1)
    ax.semilogy(day, psa, "ko", ms=3, label="data")
    ax.set_title(ttl, fontsize=9)
    ax.set_xlabel("Day")
axes[0].set_ylabel("Mean of normalised PSA")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(outdir, f"p{pid}_fig_tier1_bands.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------ Tier 3
say("\nTIER 3 (diagnostic, not pass/fail)")
sp = os.path.join(os.path.dirname(os.path.abspath(chains_path)), f"p{pid}_summary.json")
if os.path.exists(sp):
    sj = json.load(open(sp))
    d = sj["diagnostics_second_half"]
    say("  my fit: classic R-hat " + ", ".join(f"{k} {v['rhat_classic']:.3f}" for k, v in d.items()))
    say("  my fit: split R-hat   " + ", ".join(f"{k} {v['rhat_split']:.3f}" for k, v in d.items()))
    say("  my fit: ESS           " + ", ".join(f"{k} {v['ess']:.0f}" for k, v in d.items()))
    say(f"  wall-clock for the fit: {sj['wall_clock_seconds']:.1f} s ({sj['chains']} chains x {sj['iters']} iterations)")
pred = []
for q in mine[im]:
    mean = q[6] * A.tumour_burden(q, day, switch, **TIGHT)
    cov = q[7] ** 2 * np.exp(-np.abs(day[:, None] - day[None, :]) * np.log(2.0) / q[8])
    pred.append(mean + np.linalg.cholesky(cov) @ rng.standard_normal(len(day)))
pred = np.array(pred)
lo, hi = np.percentile(pred, [2.5, 97.5], axis=0)
cov_frac = float(np.mean((psa >= lo) & (psa <= hi)))
say(f"  posterior-predictive coverage: {cov_frac * 100:.1f}% of the {len(day)} observed PSA values lie inside my "
    f"95% predictive interval (should be near 95%)")

json.dump({"patient": pid, "seed": SEED, "n_draws": N_DRAWS, "tier2_disjoint": flagged,
           "tier1_tight_mine_in_theirs_theirs_in_mine_ok": t1a, "tier1_loose_mine_in_theirs_theirs_in_mine_ok": t1b,
           "loose_solver_failures": nfail, "predictive_coverage": cov_frac},
          open(os.path.join(outdir, f"p{pid}_compare_summary.json"), "w"), indent=2)
say("\ndone")
