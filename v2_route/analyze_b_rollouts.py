"""Reproduce B's 64 behind-dock outcomes with per-step contact telemetry."""
import csv
from pathlib import Path
import audit_failures as audit

if __name__=="__main__":
    audit.OUT=Path("runs/v2/b_diagnostics")
    audit.OUT.mkdir(exist_ok=True)
    with open("runs/v2/replays/results.csv") as f:
        rows=list(csv.DictReader(f))
    audit.diagnose([(r["split"],int(r["seed"])) for r in rows], ["rgb_B"], "episodes.csv")
