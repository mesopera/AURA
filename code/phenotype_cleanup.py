import pandas as pd
from pathlib import Path

# -------------------------------------------------
# Locate project root (one level above this script)
# -------------------------------------------------
THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]  # project_autism/
print(f"Project root: {ROOT}")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# ABIDE I
# -------------------------------------------------
ph1_path = RAW_DIR / "pabide_1_phenotypic.csv"  # <-- make sure this filename matches exactly
print(f"\n[ABIDE I] Reading phenotype file: {ph1_path}")

ph1 = pd.read_csv(ph1_path, encoding="latin1")
print("[ABIDE I] Columns:", list(ph1.columns))

chosen1 = ["NYU", "UCLA_1"]
print("[ABIDE I] Chosen sites:", chosen1)

subs1 = ph1[ph1["SITE_ID"].isin(chosen1)].copy()
print(f"[ABIDE I] Number of selected subjects: {len(subs1)}")

# sanity check: site counts and first few rows
print("\n[ABIDE I] Selected site counts:")
print(subs1["SITE_ID"].value_counts())

print("\n[ABIDE I] Head of selected rows:")
print(subs1.head())

# Save minimal info (you can add more columns if you want)
out1_path = RAW_DIR / "abide1_selected.csv"
subs1.to_csv(out1_path, index=False)
print(f"\n[ABIDE I] Saved selected subjects to: {out1_path}")

# -------------------------------------------------
# ABIDE II
# -------------------------------------------------
ph2_path = RAW_DIR / "pabide_2_phenotypic.csv"  # <-- make sure this filename matches exactly
print(f"\n[ABIDE II] Reading phenotype file: {ph2_path}")

ph2 = pd.read_csv(ph2_path, encoding="latin1")
print("[ABIDE II] Columns:", list(ph2.columns))

# Actual site names from your rough.py:
# ['ABIDEII-BNI_1', 'ABIDEII-EMC_1', 'ABIDEII-ETH_1', 'ABIDEII-GU_1',
#  'ABIDEII-IP_1', 'ABIDEII-IU_1', 'ABIDEII-KKI_1', 'ABIDEII-KUL_3',
#  'ABIDEII-NYU_1', 'ABIDEII-NYU_2', 'ABIDEII-OHSU_1', 'ABIDEII-OILH_2',
#  'ABIDEII-SDSU_1', 'ABIDEII-SU_2', 'ABIDEII-TCD_1', 'ABIDEII-UCD_1',
#  'ABIDEII-UCLA_1', 'ABIDEII-USM_1', 'ABIDEII-U_MIA_1']

# We choose EMC and OHSU to keep it light for your 300GB limit:
chosen2 = ["ABIDEII-BNI_1", "ABIDEII-GU_1"]
print("[ABIDE II] Chosen sites:", chosen2)

subs2 = ph2[ph2["SITE_ID"].isin(chosen2)].copy()
print(f"[ABIDE II] Number of selected subjects: {len(subs2)}")

print("\n[ABIDE II] Selected site counts:")
print(subs2["SITE_ID"].value_counts())

print("\n[ABIDE II] Head of selected rows:")
print(subs2.head())

out2_path = RAW_DIR / "abide2_selected.csv"
subs2.to_csv(out2_path, index=False)
print(f"\n[ABIDE II] Saved selected subjects to: {out2_path}")

# -------------------------------------------------
# Final sanity summary
# -------------------------------------------------
print("\n================ FINAL SUMMARY ================")
print(f"ABIDE I: {len(subs1)} subjects from sites: {subs1['SITE_ID'].unique().tolist()}")
print(f"ABIDE II: {len(subs2)} subjects from sites: {subs2['SITE_ID'].unique().tolist()}")
print("===============================================\n")
