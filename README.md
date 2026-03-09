# AURA

**AURA (Autism Understanding via Responsive AI)**  
Interpretable, generalized machine-learning framework for cross-site classification of ASD (Autism) using resting-state fMRI data.

Lightweight research pipeline for:
- ABIDE I/II site filtering and BIDS conversion
- basic fMRI preprocessing
- connectivity feature extraction
- ComBat harmonization
- leave-one-site-out (LOSO) ASD vs control classification

## What this repo includes
- Python scripts in `code/`
- config scaffolding in `config/`
- dependency list in `requirements.txt`

## What this repo does not include
This repository intentionally excludes:
- raw neuroimaging datasets
- intermediate processed data
- trained models and result artifacts
- local secrets/licenses

All of those are generated locally under `data/` after you run the pipeline.

## Setup
1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your local FreeSurfer license:
- copy `config/freesurfer_license.example.txt` to `config/freesurfer_license.txt`
- replace placeholder values with your own license contents

## Expected local data layout
Place ABIDE phenotype and site folders under:
- `data/raw/`

The scripts will create the rest of the structure (`data/bids`, `data/processed`, `data/features`, `data/results`, etc.).

## Pipeline order
Run scripts from the project root:

1. `python code/phenotype_cleanup.py`
2. `python code/sample_subjects.py`
3. `python code/make_bids.py`
4. `python code/make_func_json.py`
5. `python code/preprocess_fast_sampled.py` (or `preprocess_fast.py`)
6. `python code/motion_qc.py`
7. `python code/extract_connectivity.py`
8. `python code/filter_features_meta.py`
9. `python code/run_harmonize_on_kept.py`
10. `python code/run_loso_ml.py`

## One-command run
Instead of running each step manually:

```bash
python code/run_all.py
```

Use full preprocessing (all subjects in BIDS folders) with:

```bash
python code/run_all.py --full-preprocess
```

## Notes
- Scripts now resolve project root dynamically from script location, so they are portable across machines.
- If you publish, keep `data/` ignored unless you intentionally share a tiny synthetic example dataset.
