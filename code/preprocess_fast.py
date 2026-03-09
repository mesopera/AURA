"""
preprocess_fast.py
Fast, minimal preprocessing for connectivity:
- loads BIDS func *_task-rest_bold.nii.gz
- basic cleanup (detrend, band-pass 0.01-0.1 Hz, standardize)
- saves cleaned NIfTI to data/processed/<dataset>/sub-*/func/
- writes per-subject metadata csv (TR, n_volumes) for reporting
"""

import os
import sys
from pathlib import Path
import json
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import clean_img, load_img

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
BIDS = ROOT / "data" / "bids"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# Datasets to process
DATASETS = ["abide1", "abide2"]

# helper: find func file for subject
def find_func_file(subj_dir: Path):
    func_dir = subj_dir / "func"
    if not func_dir.exists():
        # try to find any func-like folder
        for p in subj_dir.iterdir():
            if p.is_dir() and "func" in p.name.lower():
                func_dir = p
                break
    if not func_dir.exists():
        return None
    # Pick *_task-rest*bold*.nii* first
    for f in func_dir.glob("*task-rest*bold*.nii*"):
        return f
    # fallback: any nifti in func dir
    nifti = list(func_dir.rglob("*.nii*"))
    return nifti[0] if nifti else None

rows = []
for ds in DATASETS:
    bids_root = BIDS / ds
    if not bids_root.exists():
        print(f"[INFO] Skipping missing BIDS root: {bids_root}")
        continue
    for sub in sorted([p for p in bids_root.iterdir() if p.is_dir()]):
        subj = sub.name  # e.g. sub-50952
        func_file = find_func_file(sub)
        if func_file is None:
            print(f"[WARN] No func for {subj} in {bids_root}")
            continue
        try:
            print(f"[INFO] Processing {subj} -> {func_file}")
            img = load_img(str(func_file))
            hdr = nib.load(str(func_file)).header
            # TR inference (fallback to 2.0s)
            try:
                zooms = hdr.get_zooms()
                if len(zooms) >= 4 and zooms[3] > 0:
                    tr = float(zooms[3])
                else:
                    tr = 2.0
            except Exception:
                tr = 2.0
            n_vol = img.shape[3]

            # Clean: detrend + bandpass + zscore
            cleaned = clean_img(img, detrend=True, standardize='zscore',
                                low_pass=0.1, high_pass=0.01, t_r=tr)

            # Save
            out_sub = OUT / ds / subj / "func"
            out_sub.mkdir(parents=True, exist_ok=True)
            out_file = out_sub / f"{subj}_task-rest_clean_bold.nii.gz"
            cleaned.to_filename(str(out_file))

            rows.append({
                "dataset": ds,
                "participant_id": subj,
                "func_in": str(func_file),
                "func_clean": str(out_file),
                "TR": tr,
                "n_volumes": n_vol
            })
        except Exception as e:
            print(f"[ERROR] Failed processing {subj}: {e}")
            continue

# Save metadata for reporting
meta_df = pd.DataFrame(rows)
meta_out = ROOT / "data" / "processed" / "preproc_summary.csv"
meta_df.to_csv(meta_out, index=False)
print(f"[DONE] Saved preproc_summary.csv at: {meta_out}")
