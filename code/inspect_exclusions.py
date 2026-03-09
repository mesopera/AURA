# inspect_exclusions.py
from pathlib import Path
import pandas as pd

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
MREP = ROOT / "data" / "features" / "missing_labels_report.csv"
mr = pd.read_csv(MREP)
# default max_missing_labels used earlier = 5; adapt if you changed it
excluded = mr[mr['n_missing_labels'] > 5]
kept = mr[mr['n_missing_labels'] <= 5]
print("Total processed:", len(mr))
print("Kept (<=5 missing):", len(kept))
print("Excluded (>5 missing):", len(excluded))
# save lists
excluded.to_csv(ROOT / "data" / "features" / "excluded_subjects.csv", index=False)
kept.to_csv(ROOT / "data" / "features" / "kept_subjects.csv", index=False)
print("Wrote excluded_subjects.csv and kept_subjects.csv")
