import re
import shutil
from pathlib import Path
import json
import pandas as pd

# ----------------- CONFIG -----------------
THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]

# Raw folders as you described
RAW_ABIDE1 = ROOT / "data" / "raw" / "sites_abide1"
RAW_ABIDE2 = ROOT / "data" / "raw" / "sites_abide2"

# Output BIDS folders
BIDS_ABIDE1 = ROOT / "data" / "bids" / "abide1"
BIDS_ABIDE2 = ROOT / "data" / "bids" / "abide2"
BIDS_ABIDE1.mkdir(parents=True, exist_ok=True)
BIDS_ABIDE2.mkdir(parents=True, exist_ok=True)

# Phenotype selections (must exist)
PHENO1 = ROOT / "data" / "raw" / "abide1_selected.csv"
PHENO2 = ROOT / "data" / "raw" / "abide2_selected.csv"

# Sites we are actually using
ABIDE1_SITES = ["NYU", "UCLA"]
ABIDE2_SITES = ["BNI", "GU"]
# ------------------------------------------


def extract_numeric_id(name: str) -> str:
    """Extract numeric subject ID from folder name, e.g. NYU_50952 -> 50952, BNI_29006_1 -> 29006."""
    m = re.search(r"(\d+)", name)
    if not m:
        raise ValueError(f"Could not find digits in subject folder name: {name}")
    return m.group(1)


def convert_abide1():
    print("\n=== Converting ABIDE I (NYU + UCLA) ===")
    ph1 = pd.read_csv(PHENO1)
    ph1["SUB_ID"] = ph1["SUB_ID"].astype(str)
    ph1_index = ph1.set_index("SUB_ID")

    participants_rows = []
    missing_t1, missing_rest = [], []

    for site in ABIDE1_SITES:
        site_dir = RAW_ABIDE1 / site
        if not site_dir.exists():
            print(f"[WARN] Site folder not found for ABIDE1: {site_dir}")
            continue

        print(f"\n[Site] {site}")
        for subj_dir in sorted(site_dir.iterdir()):
            if not subj_dir.is_dir():
                continue

            subj_folder_name = subj_dir.name  # e.g. NYU_50952
            sub_id = extract_numeric_id(subj_folder_name)

            if sub_id not in ph1_index.index:
                print(f"  .. {subj_folder_name} (SUB_ID={sub_id}) not in phenotype, skipping.")
                continue

            # Exact paths for ABIDE1: anat/NIfTI/mprage.nii.gz and rest/NIfTI/rest.nii.gz
            t1_path = subj_dir / "anat" / "NIfTI" / "mprage.nii.gz"
            rest_path = subj_dir / "rest" / "NIfTI" / "rest.nii.gz"

            if not t1_path.exists():
                print(f"  !! Missing T1 for {subj_folder_name}: {t1_path}")
                missing_t1.append(subj_folder_name)
                continue
            if not rest_path.exists():
                print(f"  !! Missing REST for {subj_folder_name}: {rest_path}")
                missing_rest.append(subj_folder_name)
                continue

            bids_sub = f"sub-{sub_id}"
            anat_out_dir = BIDS_ABIDE1 / bids_sub / "anat"
            func_out_dir = BIDS_ABIDE1 / bids_sub / "func"
            anat_out_dir.mkdir(parents=True, exist_ok=True)
            func_out_dir.mkdir(parents=True, exist_ok=True)

            anat_dest = anat_out_dir / f"{bids_sub}_T1w.nii.gz"
            func_dest = func_out_dir / f"{bids_sub}_task-rest_bold.nii.gz"

            print(f"  -> {subj_folder_name}  SUB_ID={sub_id}")
            print(f"     T1:   {t1_path}  -> {anat_dest}")
            print(f"     REST: {rest_path} -> {func_dest}")

            shutil.copy2(t1_path, anat_dest)
            shutil.copy2(rest_path, func_dest)

            row = {
                "participant_id": bids_sub,
                "dataset": "ABIDE1",
                "site_id": ph1_index.loc[sub_id]["SITE_ID"],
                "dx_group": ph1_index.loc[sub_id]["DX_GROUP"],
            }
            for col in ["AGE_AT_SCAN", "AGE_AT_MPRAGE", "SEX"]:
                if col in ph1_index.columns:
                    safe_name = col.strip().lower()
                    row[safe_name] = ph1_index.loc[sub_id][col]
            participants_rows.append(row)

    # Save participants.tsv
    if participants_rows:
        df = pd.DataFrame(participants_rows).drop_duplicates("participant_id")
        out_tsv = BIDS_ABIDE1 / "participants.tsv"
        df.to_csv(out_tsv, sep="\t", index=False)
        print(f"\n[ABIDE1] Saved participants.tsv with {len(df)} rows at {out_tsv}")

    if missing_t1:
        print("\n[ABIDE1] Subjects missing T1:", missing_t1)
    if missing_rest:
        print("[ABIDE1] Subjects missing REST:", missing_rest)


def convert_abide2():
    print("\n=== Converting ABIDE II (BNI + GU) ===")
    ph2 = pd.read_csv(PHENO2)
    ph2["SUB_ID"] = ph2["SUB_ID"].astype(str)
    ph2_index = ph2.set_index("SUB_ID")

    participants_rows = []
    missing_t1, missing_rest = [], []

    for site in ABIDE2_SITES:
        site_dir = RAW_ABIDE2 / site
        if not site_dir.exists():
            print(f"[WARN] Site folder not found for ABIDE2: {site_dir}")
            continue

        print(f"\n[Site] {site}")
        for subj_dir in sorted(site_dir.iterdir()):
            if not subj_dir.is_dir():
                continue

            subj_folder_name = subj_dir.name  # e.g. BNI_29006_1
            sub_id = extract_numeric_id(subj_folder_name)

            if sub_id not in ph2_index.index:
                print(f"  .. {subj_folder_name} (SUB_ID={sub_id}) not in phenotype, skipping.")
                continue

            # Exact paths for ABIDE2: anat_1/NIfTI-1/anat.nii.gz and rest_1/NIfTI-1/rest.nii.gz
            t1_path = subj_dir / "anat_1" / "NIfTI-1" / "anat.nii.gz"
            rest_path = subj_dir / "rest_1" / "NIfTI-1" / "rest.nii.gz"

            if not t1_path.exists():
                print(f"  !! Missing T1 for {subj_folder_name}: {t1_path}")
                missing_t1.append(subj_folder_name)
                continue
            if not rest_path.exists():
                print(f"  !! Missing REST for {subj_folder_name}: {rest_path}")
                missing_rest.append(subj_folder_name)
                continue

            bids_sub = f"sub-{sub_id}"
            anat_out_dir = BIDS_ABIDE2 / bids_sub / "anat"
            func_out_dir = BIDS_ABIDE2 / bids_sub / "func"
            anat_out_dir.mkdir(parents=True, exist_ok=True)
            func_out_dir.mkdir(parents=True, exist_ok=True)

            anat_dest = anat_out_dir / f"{bids_sub}_T1w.nii.gz"
            func_dest = func_out_dir / f"{bids_sub}_task-rest_bold.nii.gz"

            print(f"  -> {subj_folder_name}  SUB_ID={sub_id}")
            print(f"     T1:   {t1_path}  -> {anat_dest}")
            print(f"     REST: {rest_path} -> {func_dest}")

            shutil.copy2(t1_path, anat_dest)
            shutil.copy2(rest_path, func_dest)

            row = {
                "participant_id": bids_sub,
                "dataset": "ABIDE2",
                "site_id": ph2_index.loc[sub_id]["SITE_ID"],
                "dx_group": ph2_index.loc[sub_id]["DX_GROUP"],
            }
            # ABIDE2 has 'AGE_AT_SCAN ' (with a space) in some versions
            for col in ["AGE_AT_SCAN ", "AGE_AT_SCAN", "AGE_AT_MPRAGE", "SEX"]:
                if col in ph2_index.columns:
                    safe_name = col.strip().lower()
                    row[safe_name] = ph2_index.loc[sub_id][col]
            participants_rows.append(row)

    if participants_rows:
        df = pd.DataFrame(participants_rows).drop_duplicates("participant_id")
        out_tsv = BIDS_ABIDE2 / "participants.tsv"
        df.to_csv(out_tsv, sep="\t", index=False)
        print(f"\n[ABIDE2] Saved participants.tsv with {len(df)} rows at {out_tsv}")

    if missing_t1:
        print("\n[ABIDE2] Subjects missing T1:", missing_t1)
    if missing_rest:
        print("[ABIDE2] Subjects missing REST:", missing_rest)


def write_dataset_description(bids_root: Path, name: str):
    dd = {
        "Name": name,
        "BIDSVersion": "1.8.0",
        "DatasetType": "raw",
        "Authors": ["Your Name"],
    }
    out_path = bids_root / "dataset_description.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dd, f, indent=2)
    print(f"[INFO] Wrote dataset_description.json at {out_path}")


if __name__ == "__main__":
    convert_abide1()
    write_dataset_description(BIDS_ABIDE1, "ABIDE1 2-site subset (NYU + UCLA)")

    convert_abide2()
    write_dataset_description(BIDS_ABIDE2, "ABIDE2 2-site subset (BNI + GU)")

    print("\n=== DONE BIDS CONVERSION ===\n")
