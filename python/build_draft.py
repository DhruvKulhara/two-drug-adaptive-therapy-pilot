"""
build_draft.py - builds the Gate 1 working draft (HTML + PDF) from the committed results.

Every number in the tables and in the data-dependent sentences is read from:
    results/summary.json, param_summary.csv, solver_sensitivity.csv,
    map_trajectory_at_data_days.csv, data_audit.json, run_log.txt, fig1..fig5 (.png)
    julia/julia_check_output.txt  (output of the authors' own Julia code, run as is)
Nothing is typed in by hand except prose, which states no result that is not also read from a file.

Usage (from the python/ folder):
    python3 build_draft.py results ../julia/julia_check_output.txt ../draft/gate1_working_draft.pdf
Needs:  pip install playwright && python3 -m playwright install chromium
"""
import csv
import json
import os
import re
import sys

res_dir, julia_txt, out_pdf = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
R = lambda n: os.path.join(res_dir, n)

summary = json.load(open(R("summary.json")))
audit = json.load(open(R("data_audit.json")))
params = list(csv.DictReader(open(R("param_summary.csv"))))
sens = list(csv.DictReader(open(R("solver_sensitivity.csv"))))
traj = list(csv.DictReader(open(R("map_trajectory_at_data_days.csv"))))
runlog = open(R("run_log.txt")).read()
jtxt = open(julia_txt).read()


def jnum(pattern):
    m = re.search(pattern + r"\s*=\s*(-?\d+\.\d+)", jtxt)
    if not m:
        raise SystemExit(f"could not find '{pattern}' in {julia_txt}")
    return float(m.group(1))


J_STORED = jnum(r"stored max log-posterior")
J_PRIOR = jnum(r"log prior at q")
J_DEF = jnum(r"log-lik, DEFAULT tolerances")
J_TIGHT = jnum(r"log-lik, tight \(abstol=1e-12, reltol=1e-10\)")

sw = audit["switch_days"]
b = summary["best_sample"]
T, Lo = summary["tight"], summary["loose"]
ver = re.search(r"Python (\S+)\s+NumPy (\S+)\s+SciPy (\S+)\s+Matplotlib (\S+)", runlog)
PYV, NPV, SPV, MPV = ver.groups()
timing = re.search(r"timing: ([\d.]+) ms", runlog).group(1)
SR = re.search(r"stored log-posterior: min ([\d.]+), median ([\d.]+), max ([\d.]+)", runlog)
SSR = re.search(r"sum of squared residuals at best sample: tight ([\d.]+), loose ([\d.]+)", runlog)
NIT = re.search(r"= (\d+) chains x (\d+) iterations", runlog)
NCH, NITER = int(NIT.group(1)), int(NIT.group(2))

SENS = {r["setting"]: float(r["log_likelihood"]) for r in sens}
PY_TIGHT_LL = SENS["piecewise, LSODA, rtol 1e-10"]
IMPLIED = [v for k, v in SENS.items() if k.startswith("implied")][0]

# decomposition of the best-sample gap (all differences of numbers printed elsewhere)
gap_total = b["python"] - b["stored"]
gap_tol = J_DEF - J_TIGHT                     # authors' own code: default minus tight tolerance
gap_rest = IMPLIED - J_DEF                    # stored-implied minus default Julia (this install)
gap_pyjl = PY_TIGHT_LL - J_TIGHT              # Python tight minus Julia tight

# Guards: the prose below states these as facts. If the numbers do not support them, stop
# instead of printing a sentence that is false.
_problems = []
if abs(gap_pyjl) > 0.05:
    _problems.append(f"Python and Julia tight log-likelihoods differ by {gap_pyjl:.4f}, prose says they agree")
if gap_tol < 10:
    _problems.append(f"Julia default-minus-tight is only {gap_tol:.2f}; prose says tolerance matters by tens of log units")
if abs(b["python"] - (-35.22)) > 0.01 or abs(b["stored"] - 38.72) > 0.01:
    _problems.append("best-sample values differ from the 18 October draft (-35.22 / +38.72); fix Section 6.3 wording")
if abs(J_PRIOR - b["log_prior"]) > 0.01:
    _problems.append("Julia and Python log-priors differ; prose says they agree")
if _problems:
    raise SystemExit("build_draft.py: prose assumptions violated -> " + "; ".join(_problems))

LABEL = {"rS": "&lambda;<sub>S</sub> (1/day)", "cR": "c<sub>R</sub>", "dT_hat": "&gamma;&#770;<sub>T</sub>",
         "dD": "&gamma;<sub>D</sub>", "n0": "n<sub>0</sub>", "fR": "f<sub>0</sub>", "p0": "p<sub>0</sub>",
         "sigma": "&sigma;", "tau": "&tau; (days)"}


def f(x, n=2):
    return f"{float(x):.{n}f}".replace("-", "&minus;")


def sg(x, n=2):
    return (f"+{float(x):.{n}f}" if float(x) >= 0 else f(x, n))


def g(x):
    return f"{float(x):.3g}"


# ------------------------------------------------------------------ tables
t_params = "".join(
    f"<tr><td>{LABEL[r['param']]}</td><td>{g(r['q2.5'])}</td><td>{g(r['median'])}</td><td>{g(r['q97.5'])}</td>"
    f"<td>{g(r['best_sample'])}</td><td>{float(r['rhat_classic']):.3f}</td></tr>" for r in params)

pick = [748, 770, 915, 1070, 1104]
rows7 = [r for r in traj if int(float(r["day"])) in pick]
t_traj = "".join(
    f"<tr><td>{int(float(r['day']))}</td><td>{float(r['psa_normalised']):.3f}</td>"
    f"<td>{float(r['model_mean_tight']):.3f}</td><td>{float(r['model_mean_loose_RK45_onesolve']):.3f}</td></tr>"
    for r in rows7)
by_day = {int(float(r["day"])): r for r in traj}
d748 = by_day.get(748)
overshoot = (float(d748["model_mean_tight"]) / float(d748["psa_normalised"])) if d748 else float("nan")
d915, d1070 = by_day.get(915), by_day.get(1070)


def pct(x):
    return f"{100 * float(x):.1f}%"


t_cmp = f"""
<tr><td>Samples compared (of {summary['n_random']})</td><td>{T['n_compared']}</td><td>{Lo['n_compared']} ({Lo['n_failed']} solver failures)</td></tr>
<tr><td>Stored values: min / median / max</td><td colspan="2">{' / '.join(f(x, 1) for x in summary['stored_min_median_max'])}</td></tr>
<tr><td>Recomputed: min / median / max</td><td>{' / '.join(f(x, 1) for x in T['recomputed_min_median_max'])}</td><td>{' / '.join(f(x, 1) for x in Lo['recomputed_min_median_max'])}</td></tr>
<tr><td>Median difference (recomputed &minus; stored)</td><td>{f(T['median_diff'])}</td><td>{f(Lo['median_diff'])}</td></tr>
<tr><td>Mean difference</td><td>{f(T['mean_diff'])}</td><td>{f(Lo['mean_diff'])}</td></tr>
<tr><td>Largest absolute difference</td><td>{f(T['max_abs_diff'], 1)}</td><td>{f(Lo['max_abs_diff'], 1)}</td></tr>
<tr><td>Within 1 log unit of stored</td><td>{pct(T['within_1'])}</td><td>{pct(Lo['within_1'])}</td></tr>
<tr><td>Within 0.1 log units of stored</td><td>{pct(T['within_0.1'])}</td><td>{pct(Lo['within_0.1'])}</td></tr>
<tr><td>Recomputed below stored</td><td>{pct(T['frac_below_stored'])}</td><td>{pct(Lo['frac_below_stored'])}</td></tr>
<tr><td>Pearson / Spearman correlation</td><td>{f(T['pearson'], 3)} / {f(T['spearman'], 3)}</td><td>{f(Lo['pearson'], 3)} / {f(Lo['spearman'], 3)}</td></tr>
<tr><td>Recomputed below &minus;60 (off the plotted range)</td><td>{T['n_below_minus60']}</td><td>{Lo['n_below_minus60']}</td></tr>"""

shift = summary["index_shift_median_abs_diff"]
best_shift = min(shift, key=lambda k: shift[k])
shift_txt = ", ".join(f"{k}: {shift[k]:.2f}" for k in sorted(shift, key=int))

t_sens = "".join(f"<tr><td>{r['setting']}</td><td>{sg(r['log_likelihood'])}</td></tr>" for r in sens)

# ------------------------------------------------------------------ HTML
css = """
@page { size: A4; margin: 17mm 17mm 17mm 17mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 9.6pt; line-height: 1.32; color: #111; }
h1 { font-size: 15pt; text-align: center; margin: 0 0 2pt; }
h2 { font-size: 11.2pt; margin: 11pt 0 3pt; break-after: avoid; }
h3 { font-size: 9.8pt; margin: 7pt 0 2pt; break-after: avoid; }
p { margin: 3pt 0; text-align: justify; }
.sub { text-align: center; font-size: 9pt; margin: 0; }
.status { border: 1.2px solid #a00; padding: 5pt 7pt; margin: 8pt 0; background: #fff6f6; }
table { border-collapse: collapse; margin: 4pt auto; font-size: 8.6pt; break-inside: avoid; }
th, td { border-top: 0.6px solid #888; border-bottom: 0.6px solid #888; padding: 1.5pt 6pt; text-align: left; vertical-align: top; }
th { background: #eee; }
.cap { font-size: 8.4pt; margin: 1pt 10pt 6pt; text-align: left; }
figure { margin: 4pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 78%; }
.two img { max-width: 100%; }
.two { display: flex; gap: 8pt; }
.two figure { flex: 1; }
ol, ul { margin: 2pt 0 2pt 15pt; padding: 0; } li { margin: 1.5pt 0; text-align: justify; }
.flag { color: #a00; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.4pt; }
"""

html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Gate 1 pilot working draft</title><style>{css}</style></head><body>
<h1>Gate 1 pilot: reproducing the patient 99 fit of Browning et al.</h1>
<p class="sub">Internal working draft. All numbers provisional. Not for circulation outside the project.</p>
<p class="sub">Dhruv Kulhara (student lead) &mdash; Reviewer: Dr. M. Aledhari &mdash; 25 October 2026</p>
<p class="sub">Every number comes from <code>python/gate1_analysis.py</code>, <code>python/check_logposterior.py</code> and <code>julia/julia_check_p99.jl</code> (logs in <code>python/results/</code> and <code>julia/</code>); this PDF is built by <code>python/build_draft.py</code>.</p>

<div class="status"><b>Status of Gate 1: NOT PASSED.</b> No Python posterior sample exists yet, so Tiers 1&ndash;3 of the pass criterion have no results; nothing below is a pass or a fail on them.
What this draft reports: (i) an audit of the patient 99 data; (ii) the authors&rsquo; model implemented in Python (&ldquo;Model A&rdquo;); (iii) a check of that implementation against the log-posterior values stored in the authors&rsquo; saved fit, which <b>disagree</b>; (iv) a check that calls the authors&rsquo; own Julia functions (their ODE right-hand side, parameter mapping and noise model) from a short harness written for this purpose, not their full pipeline, which shows that the likelihood at the best-fit point depends on ODE solver tolerance by about {f(gap_tol, 0)} log units; and (v) a residual disagreement of {f(gap_rest, 1)} log units that is not explained. Following the instruction to write about Gate 1 alone if it does not pass, nothing from later stages (Model B, schedules, decision maps, EVPPI) is included.</div>

<h2>1&nbsp;&nbsp;Purpose and scope</h2>
<p><b>What Gate 1 is.</b> Gate 1 tests the project&rsquo;s pipeline, not the science. The authors&rsquo; model, priors, noise model and data handling are held fixed, so that a difference from their output is in the implementation and can be found now rather than three stages later [6]. The model reproduced here is therefore the authors&rsquo; (&ldquo;Model A&rdquo;, frozen after Gate 1 as a regression test), not the blueprint&rsquo;s Eqs. 1&ndash;3 (&ldquo;Model B&rdquo;).</p>
<p><b>What was attempted.</b> Reproduce the patient 99 fit of Browning et al. [1] from the Bruchovsky Phase II trial data [3] in Python, and judge it against the three-tier criterion fixed on 5 October 2026 (Section 4), without tuning anything to force agreement.</p>
<p><b>Findings in one place</b> (facts from runs in this repository; interpretation is in Section 7):</p>
<ol>
<li>The authors&rsquo; saved fit looks well converged (four chains, classic R&#770; &le; {max(float(r['rhat_classic']) for r in params):.3f}), but three parameters (&gamma;<sub>D</sub>, n<sub>0</sub>, f<sub>0</sub>) have 95% intervals within 0.3% of their prior range from a prior bound (Section 6.1).</li>
<li>The Python log-posterior at the authors&rsquo; best sample is {f(b['python'])}; the value stored in their file is {sg(b['stored'])}; the difference is {f(gap_total)} (Section 6.3). Over {summary['n_random']} random saved samples with a tight solver, {pct(T['within_1'])} agree to within 1 log unit.</li>
<li>The authors&rsquo; own Julia functions, called from a short harness on the student&rsquo;s Mac (Section 6.5), give a log-likelihood of {sg(J_TIGHT)} at tight tolerances (Python: {f(PY_TIGHT_LL, 3)}), so the Python and Julia implementations agree with each other at that point. At the code&rsquo;s default tolerances Julia gives {sg(J_DEF)}, about {f(gap_tol, 0)} log units higher (Section 6.5).</li>
<li>Even at default tolerances the Julia result on this installation ({sg(J_DEF)}) is {f(gap_rest, 1)} below the value implied by the stored file ({sg(IMPLIED)}). The cause is not established.</li>
</ol>

<h2>2&nbsp;&nbsp;Data</h2>
<p><b>Source.</b> The Bruchovsky Phase II trial enrolled 109 men on intermittent androgen suppression [1, Sec. 2.1]. The file used here, <code>p99.txt</code>, was downloaded by the authors&rsquo; own code (<code>data.jl</code>) from a public GitHub repository [3] and has the header Patient, Day, PSA, Ts, Cycle, Treatment. <b class="flag">Licence.</b> That repository has no licence file and states no reuse terms; written confirmation from the data stewards and the trial papers&rsquo; corresponding authors has not been obtained. This draft is internal and shares no data outside the project; nothing is to be posted or submitted until terms are confirmed in writing. (The 18 October draft also compared a separate working copy of the file with the authors&rsquo; file; that comparison is not repeated here because no committed code produced it.)</p>
<table><tr><th>Item</th><th>Value</th></tr>
<tr><td>Rows in the file</td><td>{audit['rows_in_file']}</td></tr>
<tr><td>Rows with a PSA value (used in the fit)</td><td>{audit['rows_with_psa']} ({audit['rows_blank_psa']} rows blank)</td></tr>
<tr><td>PSA values on / off treatment (flag as in file)</td><td>{audit['psa_on_treatment']} / {audit['psa_off_treatment']}</td></tr>
<tr><td>First PSA (used to normalise all values)</td><td>{audit['first_psa_raw']:g} (raw units not stated in the file)</td></tr>
<tr><td>Smallest PSA</td><td>{audit['smallest_psa_raw']:g}, occurring {audit['n_at_smallest']} times</td></tr>
<tr><td>Last visit</td><td>day {audit['last_visit_day']:g}, treatment flag {audit['last_visit_treatment_flag']} (on), normalised PSA {audit['last_psa_normalised']:.2f}</td></tr></table>
<p class="cap">Table 1: Patient 99 data audit. Source: <code>results/data_audit.json</code>.</p>
<p>The treatment flag changes four times, always between two visits, so the true start or stop date is unknown. Model A places each switch at the day of the last visit before the flag changes (authors&rsquo; <code>data.jl</code> l. 63): days {', '.join(f"{s:g}" for s in sw)}. Treatment is on for t &le; {sw[0]:g}, off for {sw[0]:g} &lt; t &le; {sw[1]:g}, on for {sw[1]:g} &lt; t &le; {sw[2]:g}, off for {sw[2]:g} &lt; t &le; {sw[3]:g}, and on thereafter; the record ends while the patient is on treatment.</p>
<figure><img src="fig1_data.png"><div class="cap">Figure 1: Patient 99 normalised PSA (log scale), on-treatment periods shaded as encoded by Model A. Filled markers: on; open: off.</div></figure>
<table><tr><th>Choice</th><th>Authors&rsquo; code</th><th>Blueprint [6]</th><th>Gate 1</th></tr>
<tr><td>PSA scale</td><td>divide by first PSA; natural scale (<code>data.jl</code> l. 72)</td><td>&ldquo;Put PSA on a log scale&rdquo;</td><td>authors&rsquo;</td></tr>
<tr><td>Blank PSA</td><td>row dropped (l. 67)</td><td>not specified</td><td>authors&rsquo;</td></tr>
<tr><td>Values at the 0.1 floor</td><td>used as ordinary values; only values &le; 0 removed (l. 76)</td><td>&ldquo;Treat values below the detection limit as censored&rdquo;</td><td>authors&rsquo;</td></tr>
<tr><td>Switch timing</td><td>day of last visit before the flag changes</td><td>rebuild indicators from the records and unit-test them</td><td>authors&rsquo;</td></tr></table>
<p class="cap">Table 2: Data-handling choices. Line numbers are from the reading of the authors&rsquo; code in the earlier session and must be re-checked by a person.</p>

<h2>3&nbsp;&nbsp;Model A: the authors&rsquo; model, as implemented</h2>
<p>With carrying capacity scaled to K = 1 and n = s + r, the authors&rsquo; Lotka&ndash;Volterra model with sensitive volume s and resistant volume r is [1, Eq. 1; <code>model.jl</code> l. 20&ndash;30]:
ds/dt = &lambda;<sub>S</sub> s (1 &minus; n)(1 &minus; &gamma;<sub>D</sub> Tx(t)) &minus; &gamma;<sub>T</sub> s, &nbsp; dr/dt = &lambda;<sub>R</sub> r (1 &minus; n) &minus; &gamma;<sub>T</sub> r, with &lambda;<sub>R</sub> = c<sub>R</sub>&lambda;<sub>S</sub>, &gamma;<sub>T</sub> = &gamma;&#770;<sub>T</sub>&lambda;<sub>S</sub>, s(0) = (1 &minus; f<sub>0</sub>)n<sub>0</sub>, r(0) = f<sub>0</sub>n<sub>0</sub>, Tx(t) &isin; {{0,1}}.
Normalised PSA at day t<sub>i</sub> is y<sub>i</sub> = p<sub>0</sub> n(t<sub>i</sub>)/n<sub>0</sub> + &epsilon;<sub>i</sub> with Cov(&epsilon;<sub>i</sub>,&epsilon;<sub>j</sub>) = &sigma;<sup>2</sup> exp(&minus;|t<sub>i</sub> &minus; t<sub>j</sub>| ln 2/&tau;), a Gaussian error with exponentially decaying autocorrelation [1, Eqs. 3&ndash;5; <code>model.jl</code> l. 144&ndash;148; <code>stats.jl</code> l. 115&ndash;122]. Parameters: (&lambda;<sub>S</sub>, c<sub>R</sub>, &gamma;&#770;<sub>T</sub>, &gamma;<sub>D</sub>, n<sub>0</sub>, f<sub>0</sub>, p<sub>0</sub>, &sigma;, &tau;).</p>
<p><b>Priors</b> (<code>stats.jl</code> l. 83&ndash;93; checked by a grep of the authors&rsquo; code and by a Julia evaluation of the log prior, Section 6.5): &lambda;<sub>S</sub> ~ Normal(0.027, 0.0135<sup>2</sup>) truncated to &gt;0; c<sub>R</sub>, &gamma;&#770;<sub>T</sub> ~ U(0,1); &gamma;<sub>D</sub> ~ U(0,2); n<sub>0</sub> ~ U(0.1,1); f<sub>0</sub> ~ U(0.001,0.5); p<sub>0</sub> ~ U(0,2); &sigma; ~ U(0.001,1); &tau; ~ Exponential(mean 10). The Python log-prior includes the exact normalising constants.</p>
<p><b>Inference as the authors ran it.</b> Adaptive Metropolis (AdaptiveMCMC.jl), four chains from independent prior draws, convergence judged by classic R&#770; &lt; 1.1 with restarts [1, Sec. 2.3; <code>stats.jl</code> l. 8&ndash;45]. The saved patient 99 file contains four chains of 80,001 iterations; the paper states 10<sup>5</sup> samples across four chains. Whether the difference is burn-in removal or a different setting is not established.</p>
<p><b>The Python implementation</b> (<code>python/model_a.py</code>, each choice annotated with the authors&rsquo; line) solves the ODE with SciPy <code>solve_ivp</code> (LSODA, rtol 10<sup>&minus;10</sup>, atol 10<sup>&minus;13</sup>) separately on each interval of constant treatment. The likelihood uses a Cholesky factorisation of the autocorrelation matrix. The authors&rsquo; code instead evaluates Tx(t) inside the right-hand side and solves once over the whole time span, passing no tolerances. <code>gate1_analysis.py</code> contains that &ldquo;one solve&rdquo; variant as a diagnostic.</p>
<p><b>Model A vs Model B.</b> Model A has one carrying capacity shared by both populations, additive autocorrelated Gaussian noise on the natural PSA scale, ignores the detection floor, samples by adaptive Metropolis with R&#770; &lt; 1.1, and uses the Julia default solver settings. The blueprint&rsquo;s Model B has competition coefficients, independent log-normal noise, censoring at the detection limit, PyMC or emcee with R&#770; &le; 1.01 and bulk ESS &ge; 400, and asks to &ldquo;confirm results don&rsquo;t change with tighter tolerances&rdquo; [6].</p>

<h2>4&nbsp;&nbsp;Pass criterion, fixed in advance</h2>
<p>Recorded in <code>pass_criterion.md</code> on 5 October 2026, before any result existed, following Dr. Aledhari&rsquo;s tiered suggestion; condensed here. <b>Tier 1 (necessary):</b> the Python posterior median trajectory must lie inside the authors&rsquo; published 95% credible band at every patient 99 measurement time, and the authors&rsquo; median must lie inside the Python 95% band. <b>Tier 2 (the real test):</b> for every parameter the authors report, the Python 95% interval is put next to theirs and any completely separated parameter is flagged; no overlap percentage is fixed in advance. <b>Tier 3 (diagnostic):</b> R&#770; and effective sample size of the Python chains and posterior-predictive coverage (should be near 95%). <b>Rule against tuning:</b> settings are fixed before the run; a failure must be diagnosed as a specific bug or ambiguity, fixed, and documented. Priors, tolerances and noise models are not adjusted until numbers agree. The paper gives patient 99&rsquo;s band and intervals only as figures [1, Fig. 2], so numerical reference values must be regenerated from the saved fit with the authors&rsquo; Julia code; no numeric Tier 1 band exists yet.</p>

<h2>5&nbsp;&nbsp;Checks that were run</h2>
<p>The authors&rsquo; saved fit stores, for every MCMC sample, the value of their log-posterior at that sample (field <code>logevidence</code>). If the Python likelihood and prior match theirs, recomputing the log-posterior at saved samples should reproduce the stored values up to ODE-solver error. This check was devised after seeing the saved fit; it is a pipeline diagnostic, is not part of the 5 October criterion, and does not replace Tiers 1&ndash;3.</p>
<p><b>Procedure.</b> (1) <code>julia/export_fit99.jl</code> writes the authors&rsquo; saved fit (read only) to CSV using their Julia code. (2) <code>python/check_logposterior.py</code> and <code>python/gate1_analysis.py</code> (seed {summary['seed']}) recompute the log-posterior at the best sample and at {summary['n_random']} random saved samples with (a) the tight setting (piecewise LSODA, rtol 10<sup>&minus;10</sup>) and (b) a loose setting chosen to resemble the authors&rsquo; structure (one RK45 solve, rtol 10<sup>&minus;3</sup>, atol 10<sup>&minus;6</sup>); solver failures are counted, not dropped. (3) The log-likelihood at the best sample is evaluated under nine solver settings. (4) <code>julia/julia_check_p99.jl</code>, a short harness, calls the authors&rsquo; functions to evaluate their likelihood at their best sample at default and tight tolerances; it is not their unmodified script, and their MCMC was not re-run. <b>Environment:</b> student&rsquo;s Mac; Python {PYV}, NumPy {NPV}, SciPy {SPV}, Matplotlib {MPV}; Julia and package versions in <code>julia/versions.txt</code> (DifferentialEquations v8.1.1; the solver stack is OrdinaryDiffEq v7).</p>

<h2>6&nbsp;&nbsp;Results</h2>
<p>All results in this section are facts from the runs above. Interpretation is separate, in Section 7.</p>
<h3>6.1&nbsp;&nbsp;The authors&rsquo; saved fit</h3>
<table><tr><th>Parameter</th><th>2.5%</th><th>Median</th><th>97.5%</th><th>Best sample</th><th>R&#770;</th></tr>{t_params}</table>
<p class="cap">Table 3: Marginal posteriors in the authors&rsquo; saved patient 99 fit (pooled {NCH} chains; classic non-split R&#770; on all {NITER:,} iterations). Source: <code>results/param_summary.csv</code>. These are the authors&rsquo; results, used only as the Tier 2 reference, never as input to our own analysis.</p>
<p>The stored log-posterior ranges from {SR.group(1)} to {SR.group(3)} (median {SR.group(2)}). The best sample is at chain {b['chain']}, iteration {b['iter']} (counted from zero). The 95% intervals of &gamma;<sub>D</sub>, n<sub>0</sub> and f<sub>0</sub> end within {re.search(r'dD: 95% interval ends [\d.]+% / ([\d.]+)%', runlog).group(1)}%, {re.search(r'n0: 95% interval ends ([\d.]+)%', runlog).group(1)}% and {re.search(r'fR: 95% interval ends ([\d.]+)%', runlog).group(1)}% of the prior range from the upper, lower and lower prior bound respectively (Figure 2).</p>
<figure><img src="fig2_prior_bounds.png"><div class="cap">Figure 2: The authors&rsquo; 95% intervals (bars) and best sample (dots) for the seven bounded parameters as a fraction of each prior&rsquo;s range. &lambda;<sub>S</sub> and &tau; have unbounded priors and are omitted.</div></figure>

<h3>6.2&nbsp;&nbsp;Model trajectory at the authors&rsquo; best sample</h3>
<p>Figure 3 shows the Python model mean at the authors&rsquo; best sample under two solver settings against the data.</p>
<table><tr><th>Day</th><th>Data</th><th>Model, tight</th><th>Model, loose (one solve, RK45)</th></tr>{t_traj}</table>
<p class="cap">Table 4: Data and model mean (p<sub>0</sub> n/n<sub>0</sub>) at the authors&rsquo; best sample at selected visits. Source: <code>results/map_trajectory_at_data_days.csv</code> (all {len(traj)} visits).</p>
<figure><img src="fig3_trajectory.png"><div class="cap">Figure 3: Model mean at the authors&rsquo; best sample from the Python code under two solver settings, against the data. Shaded: on treatment.</div></figure>
<p>The sum of squared residuals over the visits is {SSR.group(1)} (tight) and {SSR.group(2)} (loose). At day 748 the tight-tolerance model mean is {overshoot:.1f} times the data value. Between day 915 and day 1070 the data go from {float(d915['psa_normalised']):.3f} to {float(d1070['psa_normalised']):.3f} while the tight model mean goes from {float(d915['model_mean_tight']):.3f} to {float(d1070['model_mean_tight']):.3f}.</p>

<h3>6.3&nbsp;&nbsp;Recomputed versus stored log-posterior</h3>
<table><tr><th></th><th>Tight solver</th><th>Loose (one solve, RK45)</th></tr>{t_cmp}</table>
<p class="cap">Table 5: Recomputed log-posterior against the values stored in the authors&rsquo; file, {summary['n_random']} random saved samples (seed {summary['seed']}). Source: <code>results/summary.json</code>, <code>results/logpost_pairs.csv</code>; the tight-solver row was reproduced independently by <code>check_logposterior.py</code>.</p>
<p>At the authors&rsquo; best sample the stored value is {sg(b['stored'])} and the Python value is {f(b['python'])}, a difference of {f(gap_total)} (log-prior {f(b['log_prior'], 2)}, log-likelihood {f(PY_TIGHT_LL)}). This best-sample result was identical to the figures given in the 18 October draft, which were computed in a different environment. To look for an index offset in how the file was written, the Python values were compared with stored values shifted by &minus;3 to +3 iterations within each chain; the median absolute differences are {shift_txt} (smallest at shift {best_shift}). The medians differ little between shifts (range {min(shift.values()):.2f}&ndash;{max(shift.values()):.2f}), so this check does not single out an offset.</p>
<figure><img src="fig4_logpost_scatter.png" style="max-width:88%"><div class="cap">Figure 4: Log-posterior stored in the authors&rsquo; file (horizontal) against the value recomputed by the Python code (vertical) for {summary['n_random']} random saved samples; dotted line: equality. Left: tight; right: loose. Points below &minus;60 lie off the range.</div></figure>

<h3>6.4&nbsp;&nbsp;Sensitivity of the likelihood to ODE solver settings</h3>
<table><tr><th>Solver setting (at the authors&rsquo; best sample)</th><th>Log-likelihood</th></tr>{t_sens}</table>
<p class="cap">Table 6: Log-likelihood of patient 99 at the authors&rsquo; best sample for nine solver settings (atol = 10<sup>&minus;13</sup>, 10<sup>&minus;9</sup>, 10<sup>&minus;6</sup> for rtol = 10<sup>&minus;10</sup>, 10<sup>&minus;6</sup>, 10<sup>&minus;3</sup>). The last row is the stored log-posterior minus the Python log-prior at that point. Source: <code>results/solver_sensitivity.csv</code>.</p>
<figure><img src="fig5_solver_sensitivity.png" style="max-width:80%"><div class="cap">Figure 5: Log-likelihood at the authors&rsquo; best sample under nine solver settings (blue) and the value implied by the stored file (orange line).</div></figure>
<p>One log-posterior evaluation took {timing} ms (tight, piecewise) on the student&rsquo;s Mac (100 evaluations, one run; timings vary between runs). A full fit has not been run, so the wall-clock time per fit is unknown.</p>

<h3>6.5&nbsp;&nbsp;The authors&rsquo; Julia functions at their best sample</h3>
<table><tr><th>Quantity at the authors&rsquo; best sample</th><th>Value</th></tr>
<tr><td>Stored log-posterior (read by Julia from their file)</td><td>{sg(J_STORED, 4)}</td></tr>
<tr><td>Log-prior (their prior, Julia)</td><td>{f(J_PRIOR, 4)} (Python: {f(b['log_prior'], 4)})</td></tr>
<tr><td>Log-likelihood, their functions, <b>default</b> tolerances</td><td>{sg(J_DEF, 3)}</td></tr>
<tr><td>Log-likelihood, their functions, tight (abstol 10<sup>&minus;12</sup>, reltol 10<sup>&minus;10</sup>)</td><td>{sg(J_TIGHT, 3)}</td></tr>
<tr><td>Log-likelihood, Python, tight</td><td>{sg(PY_TIGHT_LL, 3)}</td></tr>
<tr><td>Log-likelihood implied by the stored value (stored &minus; log-prior)</td><td>{sg(J_STORED - J_PRIOR, 3)}</td></tr></table>
<p class="cap">Table 7: Output of <code>julia/julia_check_p99.jl</code> (<code>julia/julia_check_output.txt</code>). The harness loads the authors&rsquo; package, takes their saved best sample (<code>patient_fit</code>, <code>get_map</code>), and calls their <code>get_pars</code>, <code>f!_strobl</code> and <code>psa_noise_model</code>; the likelihood expression restates the corresponding line of their <code>stats.jl</code> (l. 121). It is therefore a partial restatement of their code, not their script run as is. The keyword <code>verbose = false</code> that their own solve call carries was left out because OrdinaryDiffEq v7 no longer accepts a Boolean there.</p>
<p>The gap of {f(gap_total)} between the Python log-posterior and the stored value is the sum of three parts: Python minus Julia at tight tolerances ({sg(gap_pyjl, 4)}); the effect of solver tolerance in the authors&rsquo; code, tight minus default ({sg(-gap_tol, 1)}); and the remainder, Julia at default tolerances minus the stored-implied value ({sg(-gap_rest, 1)}). The three parts sum to {f(gap_pyjl - gap_tol - gap_rest, 2)}.</p>

<h2>7&nbsp;&nbsp;Interpretation</h2>
<p>This section separates inference from fact; none of it is established.</p>
<p><b>What the evidence supports.</b> At the best sample, the Python and Julia implementations agree at tight tolerances to {abs(gap_pyjl):.3f} log units in the likelihood and to the displayed digits in the prior, so a transcription error in the model, prior or noise model is unlikely <i>at that point</i>. The per-sample disagreement over the {summary['n_random']} random samples ({pct(T['within_1'])} within 1 log unit) cannot yet be assigned the same way, because Julia was evaluated only at the best sample. It does not show that the authors&rsquo; fit is wrong or that the Python code is right.</p>
<p><b>Solver tolerance.</b> The authors&rsquo; functions give a log-likelihood about {f(gap_tol, 0)} units higher at default tolerances than at tight ones, from a change in solver settings whose effect on the model mean is small on the log scale of Figure 3 (compare the two Python curves and Table 4). A likely mechanism (inference, not tested) is that the noise scale &sigma; &asymp; {float([r for r in params if r['param']=='sigma'][0]['median']):.2f} is small compared with the model&ndash;data gap near the day-748 peak, so small differences in n(748)/n<sub>0</sub> (Table 6 and Figure 5) change the fit by several &sigma;, and the strong autocorrelation spreads this to neighbouring visits. This is consistent with the authors&rsquo; remark that for patient 99 the PSA decrease after treatment withdrawal &ldquo;cannot be captured by the tumour dynamics model&rdquo; and is absorbed by the noise [1, Sec. 3]. It suggests the saved fit depends on the solver&rsquo;s loose behaviour; the 300-sample Julia run at default tolerances that would test this has not been done.</p>
<p><b>Unexplained remainder.</b> Julia at default tolerances on this installation gives {sg(J_DEF)}, not the {sg(J_STORED - J_PRIOR)} implied by the stored file. Possible causes (none tested): a different solver or package version when the fit was made (the installed stack is DifferentialEquations v8.1.1 / OrdinaryDiffEq v7), a different default algorithm path, or a different parameter or data version. This must be located before the saved fit is treated as a numerical reference.</p>
<p><b>Consequence for Tier 2.</b> Three parameters sit at prior bounds; a Tier 2 comparison is meaningful only if the Python priors equal the authors&rsquo;, which agree here at the best sample (log-prior {f(b['log_prior'], 4)} vs {f(J_PRIOR, 4)}) but must still be checked line by line by a person. <b>Consequence for later stages (recommendation).</b> The blueprint already requires confirming that results do not change under tighter tolerances; Table 6 argues for making that the first diagnostic for Model B as well, before any sampler is run.</p>

<h2>8&nbsp;&nbsp;What did not work, and what is not done</h2>
<ol>
<li>No MCMC has been run, so Tiers 1, 2 and 3 have no results and wall-clock time per fit is unmeasured.</li>
<li>The pipeline check failed to reproduce the stored log-posterior (Section 6.3); only the best sample was cross-checked against Julia.</li>
<li>The loose-solver proxy did not help and failed on {Lo['n_failed']} of {summary['n_random']} evaluations.</li>
<li>The Julia check is a harness around the authors&rsquo; functions, not their unmodified script, and omits <code>verbose = false</code> from the solve call; the first attempts failed on package loading (no <code>Project.toml</code> in the package folder; a missing <code>data/</code> directory). Julia&rsquo;s default tolerances are believed to be reltol = 10<sup>&minus;3</sup>, abstol = 10<sup>&minus;6</sup> (from memory); this must be confirmed in the DifferentialEquations.jl documentation.</li>
<li>The 18 October draft&rsquo;s analysis scripts were not preserved, so this draft&rsquo;s tables and figures were regenerated by new code (<code>gate1_analysis.py</code>); where they overlap, the best-sample figures, parameter table, solver table and prior-bound distances agree with the earlier draft, but the 300-sample statistics differ because the random draw differs.</li>
<li>The paper was read from a text copy supplied by the student; the paper&rsquo;s Table 1, Eqs. 1&ndash;5 and Section 2.3 must be checked against the arXiv PDF by a person.</li>
<li>No numeric Tier 1 band exists. Unresolved ambiguities: why the saved file has 80,001 iterations per chain against the paper&rsquo;s 10<sup>5</sup> samples; &ldquo;10 MCMC restarts&rdquo; in the paper against the code default of 5; whether the 0.1 values are a detection floor; the units of PSA.</li>
<li>Data licence unconfirmed; licence emails not yet confirmed sent; nothing has left the project. Only patient 99 was examined; one patient is a single test case.</li>
</ol>

<h2>9&nbsp;&nbsp;Decisions needed from the supervisor</h2>
<ol>
<li>Given Section 6.5, what does &ldquo;reproduce within published intervals&rdquo; mean? Option (i): mimic their solver so our intervals match theirs (matches the letter of the gate and builds a numerical artefact into the pipeline). Option (ii): refit with tight tolerances and report the difference as a finding (the AI tool&rsquo;s recommendation; the decision is the supervisor&rsquo;s).</li>
<li>Gate 1 follows the authors&rsquo; noise model, priors, floor handling and R&#770; &lt; 1.1, not the blueprint&rsquo;s. Please confirm.</li>
<li>Your instruction was to run their Julia code as is and not reimplement it. The check in Section 6.5 is a harness that calls their functions and restates one likelihood line. Is that acceptable for Gate 1, or should the comparison go through their <code>patient_fit</code> with solver settings passed through?</li>
<li>Is it acceptable to run the same harness at default and tight tolerances on a sample of saved draws as the next test, before any Python sampling?</li>
</ol>

<h2>10&nbsp;&nbsp;Next steps, in order</h2>
<ol>
<li>Run the Julia harness at default and tight tolerances on the same {summary['n_random']} saved samples (script to be written and reviewed by a person) to test the solver-tolerance explanation sample by sample.</li>
<li>A person re-checks priors, likelihood and data handling in <code>model_a.py</code> against <code>stats.jl</code>, <code>model.jl</code> and <code>data.jl</code>.</li>
<li>Only then run the Python sampler with fixed settings, record wall-clock time per fit, and apply Tiers 1&ndash;3 as written.</li>
<li>Send the licence emails and keep the replies in the repository.</li>
<li>If and only if Gate 1 passes: further patients, then Model B on patient 99 and the comparison memo.</li>
</ol>

<h2>11&nbsp;&nbsp;Declarations</h2>
<p><b>AI-use disclosure</b> (draft; the student completes it after checking each statement). Claude (Anthropic; configured as <code>claude-sonnet-5-5</code> in Claude Code; the serving model may have differed; [version to be confirmed by the student]) was used for code assistance (<code>model_a.py</code>, <code>check_logposterior.py</code>, <code>export_fit99.jl</code>, <code>gate1_analysis.py</code>, <code>build_draft.py</code>, edits to <code>julia_check_p99.jl</code>), for reading the authors&rsquo; paper text and public repositories, for guiding the analyses reported here, and for drafting and language editing of this document. Prompts and outputs are logged in <code>ai_log.md</code> [student to confirm entries made]. [Student to confirm, only if true: the code was reviewed and re-run by the author on his own machine.] [Student to confirm, only if true: all references were manually verified against original sources.] [Student to confirm, only if true: no AI-generated text, data, figures or citations were used without human verification.] The scripts were run on the student&rsquo;s Mac, but the text of this document and the reference list have not yet been verified by a person; the author takes responsibility for the content only after that verification.</p>
<p><b>Data and code availability.</b> Code and figure scripts are in this repository on branch <code>pilot-draft</code>. Raw trial data are not redistributed (reuse terms unconfirmed). All results are in silico and make no clinical-benefit or treatment claim.</p>

<h2>12&nbsp;&nbsp;References and verification log</h2>
<p>Per the blueprint&rsquo;s protocol [6], a person must open each source, confirm its metadata and that it supports the claim, and check for retractions. What the AI tool did with each source is noted below and is not verification.</p>
<ol>
<li>Browning AP, Crossley RM, Murphy RJ, Byrne H, Hamis S. Adaptive therapy under parametric, structural, and measurement uncertainty. arXiv:2608.18387v1 [q-bio.TO], 18 Aug 2026. AI tool: read a text copy supplied by the student; the arXiv page itself was not opened.</li>
<li>Authors&rsquo; code: ap-browning/robust-adaptive-therapy, commit c60bda1 (16 Aug 2026); MIT licence. AI tool: read data.jl, model.jl, stats.jl via the student&rsquo;s greps and file listings; the student ran the code.</li>
<li>Data: reneebrady/IADT_PCaSC, commit 8152ebe (10 Feb 2020); no licence file. AI tool: not opened in this session; metadata carried over from the 18 October draft and must be re-checked.</li>
<li>Bruchovsky trial paper, doi:10.1002/cncr.21989 (identifier from the student&rsquo;s notes). AI tool: not opened; citation to be completed from the DOI page.</li>
<li>Bruchovsky trial paper, doi:10.1002/cncr.22464 (identifier from the student&rsquo;s notes). AI tool: not opened; citation to be completed from the DOI page.</li>
<li>Research Blueprint: Two-Drug Adaptive Therapy Decision Robustness (internal project document). AI tool: read.</li>
<li>Software: Python, NumPy, SciPy, Matplotlib, Julia, DifferentialEquations.jl (versions in Section 5). Formal citations not yet prepared.</li>
</ol>
<table><tr><th>Ref</th><th>Opened (Y/N)</th><th>Metadata exact (Y/N)</th><th>Supports claim; where</th><th>Retraction / version (Y/N)</th></tr>
<tr><td>1</td><td></td><td></td><td></td><td></td></tr><tr><td>2</td><td></td><td></td><td></td><td></td></tr><tr><td>3</td><td></td><td></td><td></td><td></td></tr>
<tr><td>4&ndash;5</td><td></td><td></td><td></td><td></td></tr><tr><td>6</td><td></td><td></td><td></td><td></td></tr><tr><td>7</td><td></td><td></td><td></td><td></td></tr></table>
</body></html>"""

html_path = os.path.splitext(out_pdf)[0] + ".html"
# the HTML is written next to the figures so relative <img> links resolve
import shutil
for n in ["fig1_data.png", "fig2_prior_bounds.png", "fig3_trajectory.png", "fig4_logpost_scatter.png",
          "fig5_solver_sensitivity.png"]:
    shutil.copy(R(n), os.path.join(os.path.dirname(os.path.abspath(out_pdf)), n))
open(html_path, "w", encoding="utf-8").write(html)

from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    br = p.chromium.launch()
    pg = br.new_page()
    pg.goto("file://" + os.path.abspath(html_path))
    pg.pdf(path=out_pdf, format="A4", print_background=True, margin=dict(top="17mm", bottom="17mm", left="17mm", right="17mm"),
           display_header_footer=True, header_template="<span></span>",
           footer_template='<div style="font-size:8px;width:100%;text-align:center;">Internal working draft &mdash; provisional &mdash; <span class="pageNumber"></span>/<span class="totalPages"></span></div>')
    br.close()
print("wrote", out_pdf, "and", html_path)
