"""
extract_connectivity_fixed.py

Robust connectivity extraction that enforces a fixed feature dimension across subjects.

Saves:
- data/features/X_raw.npy        (subjects x features)
- data/features/meta.csv         (participant_id, dataset, kept_flag, n_missing_labels)
- data/features/missing_labels_report.csv
- data/features/example_connectivity.png
- data/features/feature_index_to_pair.csv  (maps flattened index -> (labA, labB))

Behavior:
- resamples atlas -> subject with interpolation='nearest'
- for labels with zero voxels, counts as missing
- subjects with missing_labels > max_missing_labels are EXCLUDED (default 5)
- missing label time-series for kept subjects are filled with zeros
"""

from pathlib import Path
import numpy as np
import pandas as pd
from nilearn import datasets
from nilearn.image import resample_to_img, load_img
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "features"
OUT.mkdir(parents=True, exist_ok=True)

# Parameters
n_rois = 100                 # Schaefer resolution chosen earlier
max_missing_labels = 5       # if > this, drop subject (tunable)
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=7)
atlas_img = load_img(atlas['maps'])
# Try to get label names if available
labels_names = atlas.get('labels', None)

# Compute expected labels from atlas file (integer labels excluding 0)
atlas_data = nib.load(atlas['maps']).get_fdata()
unique_labels = np.unique(atlas_data)
expected_labels = [int(l) for l in unique_labels if int(l) != 0]
expected_labels = sorted(expected_labels)
if len(expected_labels) != n_rois:
    warnings.warn(f"Expected {n_rois} labels from Schaefer but found {len(expected_labels)} when loading atlas. Proceeding with found labels.")

# Helper to get list of processed subjects
subjects = []
for ds in ["abide1","abide2"]:
    ds_dir = PROC / ds
    if not ds_dir.exists():
        continue
    for sub in sorted([p for p in ds_dir.iterdir() if p.is_dir()]):
        subjects.append( (ds, sub.name, sub) )  # (dataset, subj_id, path)

print(f"Found {len(subjects)} processed subjects across datasets.")

X_list = []
meta_rows = []
missing_report_rows = []

# iterate
for ds, subj_id, subj_path in subjects:
    func_glob = list((subj_path / "func").glob("*_clean_bold.nii*"))
    if len(func_glob) == 0:
        print(f"[WARN] No cleaned func found for {subj_id}, skipping.")
        meta_rows.append({"participant_id": subj_id, "dataset": ds, "kept": False, "n_missing_labels": None})
        continue
    func_file = func_glob[0]
    print(f"Extracting {subj_id} from {func_file}")
    func_img = load_img(str(func_file))
    func_data = func_img.get_fdata()  # x,y,z,t
    n_time = func_data.shape[3]

    # resample atlas to this subject (nearest -> preserve integer labels)
    atlas_res = resample_to_img(atlas_img, func_img, interpolation='nearest')
    atlas_res_data = atlas_res.get_fdata().astype(int)

    # for each expected label, compute mean timeseries if voxels available
    roi_ts = np.zeros((len(expected_labels), n_time), dtype=float)
    missing_labels = []
    for i, lab in enumerate(expected_labels):
        mask = atlas_res_data == lab
        nvox = int(mask.sum())
        if nvox == 0:
            missing_labels.append(lab)
            # leave the time series as zeros
            roi_ts[i, :] = 0.0
        else:
            # compute mean across voxels
            vals = func_data[mask, :]  # shape (nvox, n_time)
            if vals.ndim == 1:
                # single voxel -> shape (n_time,)
                roi_ts[i, :] = vals
            else:
                roi_ts[i, :] = vals.mean(axis=0)

    n_missing = len(missing_labels)
    missing_report_rows.append({"participant_id": subj_id, "dataset": ds, "n_missing_labels": n_missing, "missing_labels": ",".join(map(str, missing_labels))})

    # Decide whether to keep subject
    if n_missing > max_missing_labels:
        print(f"[DROP] {subj_id} has {n_missing} missing labels > {max_missing_labels}. Excluding.")
        meta_rows.append({"participant_id": subj_id, "dataset": ds, "kept": False, "n_missing_labels": n_missing})
        continue

    # Now compute correlation matrix.
    # If a region has constant timeseries (e.g., all zeros), correlation will be NaN.
    # We'll compute correlations with np.corrcoef; then replace NaNs with 0.
    with np.errstate(invalid='ignore'):
        corr = np.corrcoef(roi_ts)
    # corr shape (n_rois, n_rois)
    # Replace nan with 0 (no information)
    corr = np.nan_to_num(corr, nan=0.0)

    # Fisher z transform (clip)
    corr = np.clip(corr, -0.9999, 0.9999)
    z = np.arctanh(corr)

    # flatten upper triangle
    iu = np.triu_indices_from(z, k=1)
    feat = z[iu]

    X_list.append(feat)
    meta_rows.append({"participant_id": subj_id, "dataset": ds, "kept": True, "n_missing_labels": n_missing})

# convert to arrays, save
if len(X_list) == 0:
    raise RuntimeError("No subjects left after filtering — decrease max_missing_labels or check data.")

X = np.vstack(X_list)
meta_df = pd.DataFrame(meta_rows)
missing_df = pd.DataFrame(missing_report_rows)

# Save artifacts
np.save(OUT / "X_raw.npy", X)
meta_df.to_csv(OUT / "meta.csv", index=False)
missing_df.to_csv(OUT / "missing_labels_report.csv", index=False)
print(f"[SAVED] X_raw.npy shape: {X.shape}")
print(f"[SAVED] meta.csv rows: {len(meta_df)}")
print(f"[SAVED] missing_labels_report.csv rows: {len(missing_df)}")

# Save feature index -> (labelA,labelB) mapping
n_labels = len(expected_labels)
pairs = []
iu = np.triu_indices(n_labels, k=1)
for idx, (a,b) in enumerate(zip(iu[0], iu[1])):
    labA = expected_labels[a]
    labB = expected_labels[b]
    pairs.append({"feature_index": idx, "labelA": int(labA), "labelB": int(labB)})
pairs_df = pd.DataFrame(pairs)
pairs_df.to_csv(OUT / "feature_index_to_pair.csv", index=False)
print("[SAVED] feature_index_to_pair.csv")

# Save an example connectivity heatmap for the first subject (if present)
example = X[0]
n = n_labels
mat = np.zeros((n,n))
iu = np.triu_indices(n, k=1)
mat[iu] = example
mat = mat + mat.T
plt.figure(figsize=(6,5))
sns.heatmap(mat, center=0, square=True, cmap="RdBu_r", cbar_kws={"shrink":0.5})
plt.title("Example connectivity (subject 0)")
plt.tight_layout()
plt.savefig(OUT / "example_connectivity.png", dpi=150)
print("[SAVED] example_connectivity.png")
