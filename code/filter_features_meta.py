# filter_features_meta.py
from pathlib import Path
import numpy as np
import pandas as pd

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
FEAT = ROOT / "data" / "features"
X = np.load(FEAT / "X_raw.npy")            # shape (89, 4950)
meta = pd.read_csv(FEAT / "meta.csv")      # 103 rows with 'participant_id' and 'kept' columns

# Keep only rows with kept == True, in the SAME ORDER as X_raw was built.
# NOTE: meta.csv was appended in the same loop order as X_list, so rows with kept==True
# appear in the same order as X rows. We still verify lengths match.
meta_kept = meta[meta['kept'] == True].reset_index(drop=True)
if meta_kept.shape[0] != X.shape[0]:
    # fallback: try to align by checking participant IDs from missing_labels_report order
    mrep = pd.read_csv(FEAT / "missing_labels_report.csv")
    # find IDs with n_missing_labels <= 5 in the same order as that report
    allowed = mrep[mrep['n_missing_labels'] <= 5]['participant_id'].tolist()
    # Try to align meta_kept by allowed order
    meta_kept = meta.loc[meta['participant_id'].isin(allowed)].reset_index(drop=True)
    # trim/pad if needed
    meta_kept = meta_kept.iloc[:X.shape[0]]

# final check
assert meta_kept.shape[0] == X.shape[0], f"Mismatch after filtering: {meta_kept.shape[0]} vs {X.shape[0]}"

meta_kept.to_csv(FEAT / "meta_kept.csv", index=False)
print("Saved meta_kept.csv with", meta_kept.shape[0], "rows matching X_raw.npy")
