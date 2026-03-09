"""
preprocess_fast_sampled.py
Same minimal preprocessing as preprocess_fast.py, but only for subjects
listed in data/selected/subset_abide1.txt and subset_abide2.txt
"""

import os
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import clean_img, load_img

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
BIDS = ROOT / "data" / "bids"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
SEL = ROOT / "data" / "selected"

DATASETS = ["abide1", "abide2"]

def load_selection(ds):
    path = SEL / f"subset_{ds}.txt"
    if not path.exists():
        return None
    txt = path.read_text().strip().splitlines()
    # The file contains numeric SUB_IDs (e.g., 50952) — convert to sub-xxxxx format
    return set([f"sub-{x.strip()}" for x in txt if x.strip()])

def find_func_file(subj_dir):
    func_dir = subj_dir / "func"
    if not func_dir.exists():
        for p in subj_dir.iterdir():
            if p.is_dir() and "func" in p.name.lower():
                func_dir = p; break
    if not func_dir.exists():
        return None
    for f in func_dir.glob("*task-rest*bold*.nii*"):
        return f
    nifti = list(func_dir.rglob("*.nii*"))
    return nifti[0] if nifti else None

rows = []
for ds in DATASETS:
    sel = load_selection(ds)
    if sel is None:
        print(f"[WARN] No selection file for {ds}, skipping. Create data/selected/subset_{ds}.txt first.")
        continue
    bids_root = BIDS / ds
    if not bids_root.exists():
        print(f"[WARN] Missing BIDS root {bids_root}, skipping")
        continue
    subjects = [p for p in bids_root.iterdir() if p.is_dir() and p.name in sel]
    print(f"[INFO] For {ds} will process {len(subjects)} subjects")
    for sub in sorted(subjects):
        subj = sub.name
        func_file = find_func_file(sub)
        if func_file is None:
            print(f"[WARN] No func for {subj}")
            continue
        try:
            print(f"[INFO] Processing {subj} -> {func_file}")
            img = load_img(str(func_file))
            hdr = nib.load(str(func_file)).header
            try:
                zooms = hdr.get_zooms()
                if len(zooms) >= 4 and zooms[3] > 0:
                    tr = float(zooms[3])
                else:
                    tr = 2.0
            except Exception:
                tr = 2.0
            n_vol = img.shape[3]

            cleaned = clean_img(img, detrend=True, standardize='zscore_sample',
                                low_pass=0.1, high_pass=0.01, t_r=tr)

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
            print(f"[ERROR] Failed {subj}: {e}")
            continue

meta_df = pd.DataFrame(rows)
meta_df.to_csv(ROOT / "data" / "processed" / "preproc_summary_sampled.csv", index=False)
print("[DONE] Saved preproc_summary_sampled.csv")
