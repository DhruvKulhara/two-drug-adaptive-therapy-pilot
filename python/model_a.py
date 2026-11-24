"""
Model A: Python implementation of the Browning et al. (arXiv:2608.18387) model
used ONLY for Gate 1 (patient 99). Frozen after Gate 1 as a regression test.

Everything below is taken from the paper (Sec. 2.2, Table 1) and from the
authors' public Julia code (RobustAdaptiveTherapy/model.jl, stats.jl, data.jl).
Source line references are given so every choice can be checked by a human.

Parameter vector q (same order as their par_names, stats.jl line 95):
    q = [rS, cR, dT_hat, dD, n0, fR, p0, sigma, tau]
"""
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm

PARAM_NAMES = ["rS", "cR", "dT_hat", "dD", "n0", "fR", "p0", "sigma", "tau"]


# --------------------------------------------------------------------------
# Data (data.jl lines 49-80)
# --------------------------------------------------------------------------
def load_patient(path):
    """Load a processed Browning/Brady-Nicholls file (header: Patient,Day,PSA,Ts,Cycle,Treatment).

    Returns (day, psa_normalised, switch_days)
      - rows with missing PSA are dropped (data.jl line 67)
      - PSA is divided by the FIRST non-missing PSA (data.jl line 72)
      - rows with PSA <= 0 would be dropped (data.jl line 76); none for patient 99
      - treatment switch days: the Day of the last visit BEFORE the Treatment flag
        changes (data.jl line 63). This is a judgment call by the authors and is
        recorded in ambiguities.md.
    """
    rows = list(csv.DictReader(open(path)))
    # Drop rows with a blank Day or Treatment (all-blank filler rows exist in some files),
    # as the authors do with dropmissing on [Day, Treatment] (data.jl l. 61).
    rows = [r for r in rows if r["Day"].strip() != "" and r["Treatment"].strip() != ""]
    day_all = np.array([float(r["Day"]) for r in rows])
    tx_all = np.array([int(float(r["Treatment"])) for r in rows])
    psa_all = np.array([float(r["PSA"]) if r["PSA"].strip() != "" else np.nan for r in rows])

    switch_days = [day_all[i] for i in range(len(rows) - 1) if tx_all[i] != tx_all[i + 1]]

    keep = ~np.isnan(psa_all)
    day, psa = day_all[keep], psa_all[keep]
    psa = psa / psa[0]
    keep2 = psa > 0.0
    return day[keep2], psa[keep2], switch_days


def drug_on(t, switch_days):
    """Tx(t) = isodd(findlast(t .> [-Inf; switch_days]))  (data.jl line 64).

    Treatment starts ON; it flips after each switch day (strictly t > switch).
    """
    n_passed = sum(1 for s in switch_days if t > s)
    return (n_passed % 2) == 0


# --------------------------------------------------------------------------
# ODE model (model.jl lines 5-30; paper Eq. 1 with K = 1)
# --------------------------------------------------------------------------
def tumour_burden(q, day_eval, switch_days, rtol=1e-10, atol=1e-13):
    """Return n(t)/n0 at day_eval (sorted), solving piecewise between switch days.

    Integrating piecewise (treatment is constant inside each piece) avoids relying
    on the solver to step over a discontinuity. The authors' code evaluates Tx(t)
    inside the right-hand side instead; any difference is a solver-level effect
    and is checked numerically in check_logposterior.py.
    """
    rS, cR, dT_hat, dD, n0, fR, p0, sigma, tau = q
    rR = rS * cR
    dT = dT_hat * rS
    s0 = (1.0 - fR) * n0
    r0 = fR * n0

    tmax = float(np.max(day_eval))
    edges = [0.0] + [s for s in switch_days if 0.0 < s < tmax] + [tmax]
    y = np.array([s0, r0])
    out = {}
    t_all = np.asarray(day_eval, dtype=float)

    def rhs_factory(drug):
        def rhs(t, u):
            s, r = u
            crowd = 1.0 - (s + r)
            return [rS * s * crowd * (1.0 - dD * (1.0 if drug else 0.0)) - dT * s,
                    rR * r * crowd - dT * r]
        return rhs

    result = np.empty(len(t_all))
    for a, b in zip(edges[:-1], edges[1:]):
        # treatment on (a, b]: evaluate at midpoint of the interval
        drug = drug_on(0.5 * (a + b), switch_days)
        sel = (t_all >= a) & (t_all <= b) if a == 0.0 else (t_all > a) & (t_all <= b)
        te = t_all[sel]
        sol = solve_ivp(rhs_factory(drug), (a, b), y, method="LSODA",
                        t_eval=np.unique(np.concatenate([te, [b]])), rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError("ODE solve failed: " + sol.message)
        lookup = {tt: yy for tt, yy in zip(sol.t, sol.y.T)}
        for idx in np.where(sel)[0]:
            result[idx] = lookup[t_all[idx]].sum()
        y = sol.y[:, -1]
    return result / n0


# --------------------------------------------------------------------------
# Prior (stats.jl lines 83-93) with the exact normalising constants
# --------------------------------------------------------------------------
def log_prior(q):
    rS, cR, dT_hat, dD, n0, fR, p0, sigma, tau = q
    inside = (rS > 0 and 0 <= cR <= 1 and 0 <= dT_hat <= 1 and 0 <= dD <= 2
              and 0.1 <= n0 <= 1 and 0.001 <= fR <= 0.5 and 0 <= p0 <= 2
              and 0.001 <= sigma <= 1 and tau >= 0)
    if not inside:
        return -np.inf
    mu, sd = 0.027, 0.027 * 0.5
    lp = norm.logpdf(rS, mu, sd) - np.log(1.0 - norm.cdf(0.0, mu, sd))  # Truncated(Normal,0,Inf)
    lp += 0.0                      # cR ~ U(0,1)
    lp += 0.0                      # dT_hat ~ U(0,1)
    lp += -np.log(2.0)             # dD ~ U(0,2)
    lp += -np.log(0.9)             # n0 ~ U(0.1,1)
    lp += -np.log(0.499)           # fR ~ U(0.001,0.5)
    lp += -np.log(2.0)             # p0 ~ U(0,2)
    lp += -np.log(0.999)           # sigma ~ U(0.001,1)
    lp += -np.log(10.0) - tau / 10.0   # tau ~ Exponential(mean 10)
    return lp


# --------------------------------------------------------------------------
# Likelihood (stats.jl lines 115-122; model.jl lines 144-148; paper Eqs 3-5)
# --------------------------------------------------------------------------
def log_likelihood(q, day, psa, switch_days, **ode_kw):
    rS, cR, dT_hat, dD, n0, fR, p0, sigma, tau = q
    mean = p0 * tumour_burden(q, day, switch_days, **ode_kw)
    dt = np.abs(day[:, None] - day[None, :])
    cov = sigma ** 2 * np.exp(-dt * np.log(2.0) / tau)
    resid = psa - mean
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, resid)
    return -0.5 * (z @ z) - np.sum(np.log(np.diag(L))) - 0.5 * len(day) * np.log(2 * np.pi)


def log_posterior(q, day, psa, switch_days, **ode_kw):
    lp = log_prior(q)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(q, day, psa, switch_days, **ode_kw)
