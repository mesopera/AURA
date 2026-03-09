"""
sample_subjects.py
Stratified sampling from your selected phenotype CSVs.

Outputs:
- data/selected/subset_abide1.txt  (one SUB_ID per line, numeric)
- data/selected/subset_abide2.txt

Default: sample_n_per_dataset = 50 (changeable)
Sampling: stratify by SITE_ID and DX_GROUP (ASD/control) proportional to site counts.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import math

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
RAW = ROOT / "data" / "raw"
OUTDIR = ROOT / "data" / "selected"
OUTDIR.mkdir(parents=True, exist_ok=True)

# PARAMETERS: change these if you want different sizes
sample_n_per_dataset = 50   # default: 50 from ABIDE1 and 50 from ABIDE2

def stratified_sample(ph_df: pd.DataFrame, n_target: int, seed=42):
    rng = np.random.default_rng(seed)
    ph_df = ph_df.copy()
    ph_df['SUB_ID'] = ph_df['SUB_ID'].astype(str)
    # group by SITE_ID and DX_GROUP
    groups = ph_df.groupby(['SITE_ID','DX_GROUP'])
    # calculate proportional allocation per group
    total = len(ph_df)
    alloc = {}
    for (site,dx), g in groups:
        prop = len(g) / total
        alloc[(site,dx)] = max(1, int(round(prop * n_target)))
    # adjust to match n_target exactly
    sum_alloc = sum(alloc.values())
    # if sum_alloc != n_target, adjust largest groups
    if sum_alloc != n_target:
        diff = n_target - sum_alloc
        # sort groups by size descending
        sorted_groups = sorted(alloc.items(), key=lambda x: -len(ph_df[(ph_df['SITE_ID']==x[0][0]) & (ph_df['DX_GROUP']==x[0][1])]))
        i = 0
        while diff != 0:
            key = sorted_groups[i % len(sorted_groups)][0]
            alloc[key] += 1 if diff>0 else -1
            diff = n_target - sum(alloc.values())
            i += 1

    # now sample per group
    sampled = []
    for (site,dx), count in alloc.items():
        candidates = ph_df[(ph_df['SITE_ID']==site) & (ph_df['DX_GROUP']==dx)]
        if len(candidates) == 0:
            continue
        if len(candidates) <= count:
            chosen = candidates['SUB_ID'].tolist()
        else:
            chosen = rng.choice(candidates['SUB_ID'].to_numpy(), size=count, replace=False).tolist()
        sampled.extend(chosen)

    # final safety: if oversampled/undersampled, adjust
    sampled = list(dict.fromkeys(sampled))  # preserve order & unique
    if len(sampled) > n_target:
        sampled = sampled[:n_target]
    elif len(sampled) < n_target:
        # pad from available pool
        remaining = ph_df[~ph_df['SUB_ID'].isin(sampled)]['SUB_ID'].tolist()
        add_n = n_target - len(sampled)
        extra = rng.choice(remaining, size=min(add_n,len(remaining)), replace=False).tolist()
        sampled.extend(extra)
    return sampled

def main():
    ph1_path = RAW / "abide1_selected.csv"
    ph2_path = RAW / "abide2_selected.csv"
    if not ph1_path.exists() or not ph2_path.exists():
        raise SystemExit("Phenotype CSVs not found in data/raw. Run phenotype_cleanup step first.")

    ph1 = pd.read_csv(ph1_path)
    ph2 = pd.read_csv(ph2_path)

    n1 = sample_n_per_dataset
    n2 = sample_n_per_dataset

    sampled1 = stratified_sample(ph1, n1, seed=2025)
    sampled2 = stratified_sample(ph2, n2, seed=2026)

    out1 = OUTDIR / "subset_abide1.txt"
    out2 = OUTDIR / "subset_abide2.txt"
    out1.write_text("\n".join(map(str, sampled1)))
    out2.write_text("\n".join(map(str, sampled2)))

    print(f"Sampled {len(sampled1)} subjects for ABIDE1 -> {out1}")
    print(f"Sampled {len(sampled2)} subjects for ABIDE2 -> {out2}")
    print("If you want a different count, change 'sample_n_per_dataset' at top of this script.")

if __name__ == "__main__":
    main()
