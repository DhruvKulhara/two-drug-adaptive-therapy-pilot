"""
batch_fit.py - run the validated single-patient sampler (fit_patient.py) over many patients, one after another.

    python3 batch_fit.py <data folder> <fits out folder> [--set mindata|saved] [--patients 99 12 ...]
                         [--limit N] [--iters N] [--inventory results/patient_inventory.csv]

Nothing about the fit is changed here: every patient is run by calling fit_patient.py exactly as you ran
patient 99 (same chains, iterations, seeds, tight solver). This script only chooses the patients, skips ones
that already have a summary file (so it can be stopped and restarted), and keeps a log.

  --set mindata  (default) patients meeting the authors' rule (>=5 readings on and >=5 off treatment)
  --set saved    only those that ALSO have an authors' saved fit, so each can be compared
  --patients     an explicit list (overrides --set)
  --limit N      stop after N patients (use 3 or 4 for a test)

Log: <fits out folder>/batch_log.csv (patient, status, wall-clock seconds, worst R-hat, smallest ESS, notes).
A failed patient is logged and skipped, never hidden, and never stops the rest.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("outdir")
ap.add_argument("--set", choices=["mindata", "saved"], default="mindata")
ap.add_argument("--patients", type=int, nargs="*")
ap.add_argument("--limit", type=int)
ap.add_argument("--iters", type=int, default=80001)
ap.add_argument("--inventory", default=os.path.join(HERE, "results", "patient_inventory.csv"))
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

if a.patients:
    todo = list(a.patients)
else:
    with open(a.inventory) as f:
        rows = list(csv.DictReader(f))
    todo = [int(r["patient"]) for r in rows
            if int(r["mindata"]) == 1 and (a.set == "mindata" or int(r["has_saved_fit"]) == 1)]
todo.sort()
if a.limit:
    todo = todo[:a.limit]

log_path = os.path.join(a.outdir, "batch_log.csv")
new_log = not os.path.exists(log_path)
log = open(log_path, "a", newline="")
w = csv.writer(log)
if new_log:
    w.writerow(["patient", "status", "wall_clock_s", "worst_rhat_classic", "min_ess", "iters", "notes"])
    log.flush()

print(f"{len(todo)} patients to consider ({'explicit list' if a.patients else a.set}); iterations {a.iters}", flush=True)
t_all = time.perf_counter()
done = failed = skipped = 0
for i, pid in enumerate(todo, 1):
    summ = os.path.join(a.outdir, f"p{pid}_summary.json")
    if os.path.exists(summ):
        skipped += 1
        print(f"[{i}/{len(todo)}] p{pid}: already done, skipping", flush=True)
        continue
    pfile = os.path.join(a.data, f"p{pid}.txt")
    cmd = [sys.executable, os.path.join(HERE, "fit_patient.py"), pfile, a.outdir, "--iters", str(a.iters)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    el = time.perf_counter() - t0
    if r.returncode != 0 or not os.path.exists(summ):
        failed += 1
        note = (r.stderr.strip().splitlines() or ["no error text"])[-1][:200]
        w.writerow([pid, "FAILED", f"{el:.1f}", "", "", a.iters, note])
        print(f"[{i}/{len(todo)}] p{pid}: FAILED ({note})", flush=True)
    else:
        s = json.load(open(summ))
        d = s["diagnostics_second_half"]
        worst = max(v["rhat_classic"] for v in d.values())
        mess = min(v["ess"] for v in d.values())
        status = "ok" if worst < 1.1 else "NOT_CONVERGED"
        w.writerow([pid, status, f"{s['wall_clock_seconds']:.1f}", f"{worst:.3f}", f"{mess:.0f}", a.iters, ""])
        done += 1
        print(f"[{i}/{len(todo)}] p{pid}: {status}, {s['wall_clock_seconds']:.0f} s, worst R-hat {worst:.3f}, "
              f"min ESS {mess:.0f}", flush=True)
    log.flush()

print(f"finished: {done} fitted, {failed} failed, {skipped} skipped; total {time.perf_counter() - t_all:.0f} s")
print("log:", log_path)
