# run_harmonize_neurocombat.py
from pathlib import Path
import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
FEAT = ROOT / "data" / "features"
RAW = ROOT / "data" / "raw"

# load features and meta_kept
X = np.load(FEAT / "X_raw.npy")           # shape: (n_subjects, n_features)
meta_kept = pd.read_csv(FEAT / "meta_kept.csv")

# Merge with phenotypes to get SITE_ID, AGE_AT_SCAN, SEX
ph1 = pd.read_csv(RAW / "abide1_selected.csv")
ph2 = pd.read_csv(RAW / "abide2_selected.csv")
ph = pd.concat([ph1, ph2], ignore_index=True)
ph["SUB_ID"] = ph["SUB_ID"].astype(str)

meta_kept["SUB_ID"] = meta_kept["participant_id"].str.replace("sub-","")
meta_full = meta_kept.merge(ph, on="SUB_ID", how="left")

# Prepare neuroCombat inputs
# neuroCombat expects data as features x samples
data = X.T  # now shape (features, subjects)

# covars DataFrame (index must match subjects order)
covars = pd.DataFrame({
    "batch": meta_full["SITE_ID"].astype(str).values,
    "age": pd.to_numeric(meta_full["AGE_AT_SCAN"], errors="coerce").fillna(meta_full["AGE_AT_SCAN"].median()).values,
    "sex": meta_full["SEX"].fillna("unknown").astype(str).values
}, index=meta_full.index)

# specify categorical columns
categorical_cols = ["sex"]
continuous_cols = ["age"]

print("[INFO] Running neuroCombat... this may take a minute.")
combat_out = neuroCombat(dat=data,
                         covars=covars,
                         batch_col="batch",
                         categorical_cols=categorical_cols,
                         continuous_cols=continuous_cols)

# result is features x subjects
data_combat = combat_out['data']
X_combat = data_combat.T  # back to subjects x features

# Save
np.save(FEAT / "X_combat.npy", X_combat)
meta_full.to_csv(FEAT / "meta_full_kept.csv", index=False)
print("[DONE] Saved X_combat.npy and meta_full_kept.csv")
print("X_combat shape:", X_combat.shape)
