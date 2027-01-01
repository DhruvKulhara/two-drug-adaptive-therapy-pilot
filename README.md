# Two-drug adaptive therapy: pilot

This is the pilot code for a student research project on **two-drug adaptive therapy for prostate cancer**, supervised by Dr. Mohammed Aledhari.

**Status (January 2027):** in progress. The first checkpoint, Gate 1, is under way and **has not yet passed**. No two-drug results exist yet.

## The project in brief

Adaptive therapy pauses a cancer drug when the tumour shrinks and restarts it when the tumour grows back. This keeps drug-sensitive cells around to out-compete drug-resistant ones. In prostate cancer the tumour is tracked through the PSA blood test.

The project builds on Browning, Crossley, Murphy, Byrne and Hamis, *Adaptive therapy under parametric, structural, and measurement uncertainty* (arXiv:2608.18387, 2026). That paper fits a single-drug model of sensitive and resistant tumour cells to each patient in the public Bruchovsky Phase II trial data using Bayesian inference. Their code is at [ap-browning/robust-adaptive-therapy](https://github.com/ap-browning/robust-adaptive-therapy).

The planned extension adds a second drug. It will ask whether routine PSA data can identify the best two-drug schedule and, if not, which unknown quantity would be most valuable to measure. The tool for that is value-of-information analysis (EVPI and EVPPI).

The project runs in stages, each with a go/no-go gate:

| Gate | What it checks | Status |
|---|---|---|
| **Gate 1** | An independent Python version of the authors' single-drug model and fitting reproduces their patient fits | **In progress, not passed** |
| Later gates | Prediction of later treatment cycles, the two-drug model, schedule comparison, value-of-information analysis | Not started |

## Gate 1: what has been done

**1. An independent re-implementation of the authors' model** (`python/model_a.py`). It includes the tumour model (ODEs), the PSA noise model with autocorrelated error, the priors, and the log-posterior. Every choice is traced to the paper and to line numbers in the authors' Julia code.

**2. Checking the log-posterior against the authors' saved fit for patient 99** (`python/check_logposterior.py`, `python/gate1_analysis.py`, `julia/julia_check_p99.jl`).
- At the authors' best sample, the Python log-posterior was about 74 log units below the value stored in their fit.
- Evaluating the **authors' own Julia likelihood** at the same sample gave 35.70 with the solver's default tolerances, and −31.54 with tight tolerances (see `julia/julia_check_output.txt`).
- The Python likelihood at tight tolerances is −31.54 (see `python/results/solver_sensitivity.csv`), which matches the authors' own code at the same tolerances.
- So the gap seems to come from the loose ODE solver tolerances used when the original fit was made, not from a bug in the Python code. This still needs to be confirmed on more patients.

**3. A patient inventory** (`python/patient_inventory.py`, `python/results/patient_inventory.csv`). This file lists the 101 patient files. Of these, 85 meet the authors' minimum-data rule (at least 5 PSA readings on treatment and 5 off), and 73 have a saved fit from the authors. These counts match the 85 and 73 reported in the paper.

**4. An independent MCMC sampler** (`python/fit_patient.py`, `python/batch_fit.py`). It uses adaptive Metropolis with 4 chains of 80,001 iterations, a tight LSODA solver, and fixed seeds. There is no tuning per patient.

**5. Comparison with the authors' fits for patients 1, 2, 3 and 99** (`python/gate1_compare.py`, `python/results/compare_p*/`):

| Patient | Trajectory bands agree both ways | Parameter intervals | Worst R-hat | 95% predictive coverage |
|---|---|---|---|---|
| 1 | No (80 of 82 days) | p0 fully separated | 1.002 | 91.5% |
| 2 | Yes | All overlap | 1.005 | 96.4% |
| 3 | Yes | All overlap | 1.012 | 94.1% |
| 99 | Yes | All overlap | 1.010 | 89.2% |

Three of the four patients agree. Patient 1 does not: its initial PSA scale parameter (p0) has no overlap with the authors' interval. `python/check_authors_chains.py` is a diagnostic for looking into this.

### Still open for Gate 1
- Explain the patient 1 disagreement.
- Run the comparison on more of the 73 patients that have saved fits.

## Repository layout

```
python/
  model_a.py               the authors' model, re-implemented in Python
  check_logposterior.py    log-posterior check against the saved patient 99 fit
  gate1_analysis.py        regenerates every Gate 1 number, table and figure for patient 99
  fit_patient.py           MCMC fit for one patient
  batch_fit.py             runs fit_patient.py over many patients
  gate1_compare.py         compares one patient's fit with the authors' fit (tiers 1 to 3)
  check_authors_chains.py  diagnostic for a patient where the two fits disagree
  patient_inventory.py     what each patient file contains
  build_draft.py           builds the Gate 1 working-draft PDF from the results
  results/                 committed outputs (logs, CSV, JSON, figures)
julia/
  julia_check_p99.jl       authors' likelihood at default vs tight solver tolerances
  export_fit99.jl          exports the authors' saved patient 99 fit to CSV
  export_fits.jl           the same for several patients
  versions.txt             Julia and package versions used
```

## Running it

**Data.** The trial data and the authors' saved fits are **not** in this repository, and `.gitignore` keeps them out. Get them from the authors' repository, cloned to `~/robust-adaptive-therapy`.

**Python** (tested with 3.13, NumPy 2.3, SciPy 1.18, Matplotlib 3.11):

```
pip install numpy scipy matplotlib
cd python
python3 patient_inventory.py <data folder> [fits folder]
python3 fit_patient.py <p-file> <outdir>
python3 gate1_compare.py <p<ID>_chains.npy> <authors_samples.csv> <p<ID>.txt> <outdir>
```

`build_draft.py` also needs `playwright`.

**Julia** (1.13; package versions are in `julia/versions.txt`). Run from `~/robust-adaptive-therapy`:

```
julia --project=. ~/two-drug-adaptive-therapy-pilot/julia/export_fits.jl ~/fit_samples 1 2 3 99
```

## Credit

The model, data processing and saved fits are the work of Browning et al. This repository re-implements and checks their single-drug model as the foundation for the two-drug extension. It does not claim their results.
