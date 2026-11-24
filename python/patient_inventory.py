"""
patient_inventory.py - what each patient file contains, using the authors' own definitions.
Read-only: it fits nothing and changes no data.

Usage (from python/):
    python3 patient_inventory.py <data folder> [fits folder] [out.csv]

For each patient it applies the same steps as the authors' patient_data (data.jl): drop rows with a
blank Day/Treatment, drop blank PSA, normalise by the first PSA, drop PSA <= 0, then count the
remaining readings on and off treatment. "mindata" = at least 5 on AND at least 5 off
(data.jl l. 86-93). If a fits folder is given (e.g. .../RobustAdaptiveTherapy/fits/strobl),
it also marks which patients have a saved fit (files named fit<N>.jld2).
"""
import csv
import glob
import os
import re
import sys

import model_a as A

folder = sys.argv[1]
fits = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].endswith(".csv") else None
out = [a for a in sys.argv[2:] if a.endswith(".csv")]
out = out[0] if out else "results/patient_inventory.csv"
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

saved = set()
if fits:
    for p in glob.glob(os.path.join(fits, "fit*.jld2")):
        m = re.fullmatch(r"fit(\d+)\.jld2", os.path.basename(p))
        if m:
            saved.add(int(m.group(1)))

rows_out = []
for path in glob.glob(os.path.join(folder, "p*.txt")):
    m = re.fullmatch(r"p(\d+)\.txt", os.path.basename(path))
    if not m:
        continue
    pid = int(m.group(1))
    try:
        day, psa, switch = A.load_patient(path)
        n_on = sum(1 for t in day if A.drug_on(t, switch))
        n_off = len(day) - n_on
        rows_out.append((pid, len(day), len(switch), float(day.max()), n_on, n_off,
                         int(n_on >= 5 and n_off >= 5), int(pid in saved)))
    except Exception as e:  # unreadable files are reported, never hidden
        rows_out.append((pid, -1, -1, float("nan"), -1, -1, 0, int(pid in saved)))
        print(f"could not read p{pid}.txt: {e}")

rows_out.sort()
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["patient", "psa_values", "treatment_switches", "last_day", "n_on", "n_off",
                "mindata", "has_saved_fit"])
    w.writerows(rows_out)

ok = [r for r in rows_out if r[1] >= 0]
print(f"{len(rows_out)} patient files read ({len(rows_out) - len(ok)} unreadable)")
print("usable PSA readings per patient: min %d, median %d, max %d" % (
    min(r[1] for r in ok), sorted(r[1] for r in ok)[len(ok) // 2], max(r[1] for r in ok)))
mind = [r for r in ok if r[6]]
print(f"patients meeting the authors' 'mindata' rule (>=5 on and >=5 off): {len(mind)}")
if fits:
    print(f"saved fits found in {fits}: {len(saved)}")
    print(f"  mindata AND saved fit: {sum(1 for r in mind if r[7])}")
    print(f"  saved fit but NOT mindata: {sum(1 for r in ok if r[7] and not r[6])}")
    print(f"  saved fit, patient file missing: {len(saved - {r[0] for r in rows_out})}")
print("wrote", out)
