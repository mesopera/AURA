import json
from pathlib import Path

import nibabel as nib

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]

BIDS_ROOTS = [
    ROOT / "data" / "bids" / "abide1",
    ROOT / "data" / "bids" / "abide2",
]

def make_json_for_bold(nii_path: Path):
    """
    Given ..._task-rest_bold.nii.gz, create sidecar JSON with RepetitionTime.
    """
    # Handle .nii.gz → .json
    json_path = nii_path.with_suffix("")  # remove .gz
    json_path = json_path.with_suffix(".json")

    # If it already exists, skip
    if json_path.exists():
        print(f"[skip] JSON already exists: {json_path}")
        return

    print(f"[make] {json_path}")

    img = nib.load(str(nii_path))
    zooms = img.header.get_zooms()
    if len(zooms) < 4:
        raise RuntimeError(f"Cannot read TR from header (zooms={zooms}) for {nii_path}")

    tr = float(zooms[3])  # seconds

    meta = {
        "RepetitionTime": tr,
        "TaskName": "rest",
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    for bids_root in BIDS_ROOTS:
        print(f"\n=== Processing {bids_root} ===")
        func_files = sorted(bids_root.rglob("*_task-rest_bold.nii.gz"))
        print(f"Found {len(func_files)} bold files")

        for nii in func_files:
            make_json_for_bold(nii)


if __name__ == "__main__":
    main()
