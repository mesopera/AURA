"""
motion_qc.py
Computes motion-like QC metrics from cleaned BOLD:
- DVARS (root mean square of diff across volumes)
- tSNR (mean / std over time per voxel -> median over brain)
Saves data/qc/motion_summary.csv and motion_hist.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn.masking import compute_brain_mask
import matplotlib.pyplot as plt
import seaborn as sns

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
PROC = ROOT / "data" / "processed"
QC = ROOT / "data" / "qc"
QC.mkdir(parents=True, exist_ok=True)

rows = []
for ds in ["abide1","abide2"]:
    ds_dir = PROC / ds
    if not ds_dir.exists(): continue
    for sub in sorted([p for p in ds_dir.iterdir() if p.is_dir()]):
        func = (sub / "func").glob("*_clean_bold.nii.gz")
        func = next(func, None)
        if func is None: continue
        img = nib.load(str(func))
        data = img.get_fdata()  # x,y,z,t
        # brain mask
        mask = compute_brain_mask(img)
        mask_data = mask.get_fdata().astype(bool)
        # compute DVARS
        diffs = np.diff(data, axis=3)
        squared = diffs**2
        # mean over voxels in mask per timepoint
        ms = squared[mask_data].mean(axis=0)
        dvars = np.sqrt(ms)
        mean_dvars = float(np.mean(dvars))
        max_dvars = float(np.max(dvars))
        # tSNR = mean / std over time per voxel, then median across voxels
        mean_vox = data.mean(axis=3)
        std_vox = data.std(axis=3)
        tsnr_vox = np.divide(mean_vox, std_vox, out=np.zeros_like(mean_vox), where=std_vox!=0)
        median_tsnr = float(np.median(tsnr_vox[mask_data]))

        rows.append({
            "dataset": ds,
            "participant_id": sub.name,
            "mean_dvars": mean_dvars,
            "max_dvars": max_dvars,
            "median_tsnr": median_tsnr,
            "n_volumes": data.shape[3]
        })

df = pd.DataFrame(rows)
df.to_csv(QC / "motion_summary.csv", index=False)
print("Saved", QC / "motion_summary.csv")

# plot histogram of mean_dvars
plt.figure(figsize=(6,4))
sns.histplot(df["mean_dvars"], bins=40, kde=True)
plt.xlabel("Mean DVARS")
plt.title("Distribution of mean DVARS across subjects")
plt.tight_layout()
plt.savefig(QC / "motion_hist.png", dpi=150)
print("Saved", QC / "motion_hist.png")
