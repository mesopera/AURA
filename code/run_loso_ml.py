"""
run_loso_ml.py

Performs Leave-One-Site-Out (LOSO) classification using:
 - LogisticRegression (L2, pipeline with StandardScaler)
 - XGBoost (tree-based)

Inputs (expected):
 - data/features/X_combat.npy        (subjects x features)
 - data/features/meta_full_kept.csv  (subject metadata including SITE_ID and DX_GROUP)
 - data/features/feature_index_to_pair.csv (optional; for mapping feature_idx -> parcel pairs)

Outputs (all saved under data/results/):
 - loso_results.csv               : per-site metrics for each model
 - predictions_{model}.csv        : subject-level predictions (prob, pred, true, site)
 - roc_{model}.png                : ROC curves (one per held-out site plotted together)
 - confmat_{site}_{model}.png     : confusion matrix per fold
 - lr_coeffs_top.csv              : top positive/negative LR coefficients (feature_idx -> pair)
 - shap_topN_{site}.csv           : top-10 shap features per fold (for XGBoost)
 - shap_agg_top20.csv             : aggregated top-20 SHAP feature indices and scores
 - models/{model}_fold_{site}.joblib : saved trained models (optional)

Note: script auto-creates results directory and is defensive about label encodings.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                             recall_score, f1_score, roc_curve, confusion_matrix)
import joblib
import shap
from xgboost import XGBClassifier

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
FEAT = ROOT / "data" / "features"
OUT = ROOT / "data" / "results"
MODELS_DIR = OUT / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ------------- LOAD DATA -------------
X = np.load(FEAT / "X_combat.npy")             # subjects x features
meta = pd.read_csv(FEAT / "meta_full_kept.csv")  # must include participant_id, SITE_ID, DX_GROUP
feat_map_path = FEAT / "feature_index_to_pair.csv"
feat_map = pd.read_csv(feat_map_path) if feat_map_path.exists() else None

print("[INFO] X shape:", X.shape)
print("[INFO] meta shape:", meta.shape)

# ------------- LABEL PREPARATION -------------
# figure out labels (binary)
if "DX_GROUP" in meta.columns:
    y_raw = meta["DX_GROUP"].values
elif "dx_group" in meta.columns:
    y_raw = meta["dx_group"].values
elif "Diagnosis" in meta.columns:
    y_raw = meta["Diagnosis"].values
else:
    raise SystemExit("No DX_GROUP-like column found in meta_full_kept.csv. Please add DX_GROUP with ASD/control labels.")

# Map labels to 0/1 robustly
def map_labels(y):
    # numeric mapping: assume 1=ASD, 2=control (common in ABIDE)
    if np.issubdtype(y.dtype, np.number):
        y = y.astype(int)
        # map 1 -> 1 (ASD), 2 -> 0 (control), else map >1 to 0
        mapped = np.where(y == 1, 1, 0)
        return mapped
    # string mapping: common labels
    y = np.array([str(v).strip().lower() for v in y])
    mapped = []
    for v in y:
        if v in ("1", "1.0", "asd", "autism", "autistic", "autism spectrum disorder", "a"):
            mapped.append(1)
        elif v in ("0", "0.0", "ctl", "control", "healthy", "h", "typical"):
            mapped.append(0)
        elif v.isdigit():
            # fallback numeric
            mapped.append(1 if int(v) == 1 else 0)
        else:
            # fallback: treat 'asd' anywhere as 1
            mapped.append(1 if "asd" in v or "aut" in v else 0)
    return np.array(mapped, dtype=int)

y = map_labels(y_raw)
print(f"[INFO] Label distribution: {np.bincount(y)} (0=control, 1=ASD)")

# ------------- SITES (LOSO) -------------
if "SITE_ID" in meta.columns:
    sites = meta["SITE_ID"].astype(str).values
elif "site" in meta.columns:
    sites = meta["site"].astype(str).values
else:
    # fallback to dataset column or dataset in meta_kept
    if "dataset" in meta.columns:
        sites = meta["dataset"].astype(str).values
    else:
        raise SystemExit("No SITE_ID or dataset column in metadata to define LOSO folds.")

unique_sites = np.unique(sites)
print("[INFO] Sites found for LOSO:", unique_sites.tolist())

# We will iterate over these unique sites, but only keep those present in X (meta rows align with X)
# Ensure meta ordering matches X rows; meta should be aligned earlier in pipeline
if meta.shape[0] != X.shape[0]:
    raise SystemExit("Mismatch between meta rows and X rows. Ensure meta_full_kept.csv was created to match X_combat.npy order.")

# ------------- Prepare results containers -------------
results_rows = []
predictions_all = []

# Helper: save confusion matrix plot
def plot_confusion(y_true, y_pred, labels, outpath, title=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

# ------------- LOSO loop -------------
for held_out in unique_sites:
    print(f"\n--- LOSO fold: held-out site = {held_out} ---")
    test_idx = (sites == held_out)
    train_idx = ~test_idx

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    meta_train, meta_test = meta.iloc[train_idx].reset_index(drop=True), meta.iloc[test_idx].reset_index(drop=True)

    print(f"Train subjects: {X_train.shape[0]}, Test subjects: {X_test.shape[0]}")

    if X_test.shape[0] == 0 or X_train.shape[0] == 0:
        print(f"[WARN] No data for held-out site {held_out}, skipping.")
        continue

    # ---------- Model 1: Logistic Regression (L2) ----------
    lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=1000))
    lr_pipe.fit(X_train, y_train)
    prob_lr = lr_pipe.predict_proba(X_test)[:,1]
    pred_lr = (prob_lr >= 0.5).astype(int)

    # Metrics
    try:
        auc_lr = roc_auc_score(y_test, prob_lr)
    except Exception:
        auc_lr = float("nan")
    acc_lr = accuracy_score(y_test, pred_lr)
    prec_lr = precision_score(y_test, pred_lr, zero_division=0)
    rec_lr = recall_score(y_test, pred_lr, zero_division=0)
    f1_lr = f1_score(y_test, pred_lr, zero_division=0)

    # Save LR model
    joblib.dump(lr_pipe, MODELS_DIR / f"lr_fold_{held_out}.joblib")

    # Save confusion matrix
    plot_confusion(y_test, pred_lr, labels=[0,1], outpath=OUT / f"confmat_{held_out}_lr.png",
                   title=f"LR ConfMat held-out {held_out}")

    # Save predictions
    df_pred_lr = pd.DataFrame({
        "participant_id": meta_test["participant_id"].values,
        "site": held_out,
        "model": "LR",
        "y_true": y_test,
        "y_prob": prob_lr,
        "y_pred": pred_lr
    })
    df_pred_lr.to_csv(OUT / f"predictions_{held_out}_lr.csv", index=False)

    # ---------- Model 2: XGBoost ----------
    xgb = XGBClassifier(n_estimators=200, max_depth=3, use_label_encoder=False, eval_metric="logloss")
    xgb.fit(X_train, y_train)

    prob_xgb = xgb.predict_proba(X_test)[:,1]
    pred_xgb = (prob_xgb >= 0.5).astype(int)
    try:
        auc_xgb = roc_auc_score(y_test, prob_xgb)
    except Exception:
        auc_xgb = float("nan")
    acc_xgb = accuracy_score(y_test, pred_xgb)
    prec_xgb = precision_score(y_test, pred_xgb, zero_division=0)
    rec_xgb = recall_score(y_test, pred_xgb, zero_division=0)
    f1_xgb = f1_score(y_test, pred_xgb, zero_division=0)

    joblib.dump(xgb, MODELS_DIR / f"xgb_fold_{held_out}.joblib")
    plot_confusion(y_test, pred_xgb, labels=[0,1], outpath=OUT / f"confmat_{held_out}_xgb.png",
                   title=f"XGB ConfMat held-out {held_out}")

    df_pred_xgb = pd.DataFrame({
        "participant_id": meta_test["participant_id"].values,
        "site": held_out,
        "model": "XGB",
        "y_true": y_test,
        "y_prob": prob_xgb,
        "y_pred": pred_xgb
    })
    df_pred_xgb.to_csv(OUT / f"predictions_{held_out}_xgb.csv", index=False)

    # ---------- Save fold-level results ----------
    results_rows.append({
        "held_out_site": held_out,
        "model": "LR",
        "n_test": int(X_test.shape[0]),
        "auc": float(auc_lr),
        "accuracy": float(acc_lr),
        "precision": float(prec_lr),
        "recall": float(rec_lr),
        "f1": float(f1_lr)
    })
    results_rows.append({
        "held_out_site": held_out,
        "model": "XGB",
        "n_test": int(X_test.shape[0]),
        "auc": float(auc_xgb),
        "accuracy": float(acc_xgb),
        "precision": float(prec_xgb),
        "recall": float(rec_xgb),
        "f1": float(f1_xgb)
    })

    # ---------- SHAP for XGBoost on this fold ----------
    # compute shap values for test set (tree explainer)
    explainer = shap.TreeExplainer(xgb)
    shap_vals = explainer.shap_values(X_test)
    # mean absolute shap per feature for this fold
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[-20:][::-1]  # top 20
    top_df = pd.DataFrame({
        "feature_idx": top_idx,
        "mean_abs_shap": mean_abs[top_idx]
    })
    top_df.to_csv(OUT / f"shap_top20_{held_out}.csv", index=False)

    # ---------- LR coefficients: save top coefficients for this fold (trained on train set) ----------
    # Get coefficients from pipeline (after scaler)
    lr_coef = lr_pipe.named_steps["logisticregression"].coef_.ravel()
    # map back via scaler: since scaler applied, coefficients correspond to scaled space; for ranking that's fine
    coef_abs_idx = np.argsort(np.abs(lr_coef))[-20:][::-1]
    coef_df = pd.DataFrame({
        "feature_idx": coef_abs_idx,
        "coef": lr_coef[coef_abs_idx]
    })
    coef_df.to_csv(OUT / f"lr_top20_coef_{held_out}.csv", index=False)

    # ---------- collect predictions for master file ----------
    predictions_all.append(df_pred_lr)
    predictions_all.append(df_pred_xgb)

# ------------- After LOSO: aggregate and save -------------
results_df = pd.DataFrame(results_rows)
results_df.to_csv(OUT / "loso_results.csv", index=False)
print("[SAVED] loso_results.csv")

# Combine all prediction CSVs into a single file per model
preds = pd.concat(predictions_all, ignore_index=True)
preds.to_csv(OUT / "predictions_all_models.csv", index=False)
print("[SAVED] predictions_all_models.csv")

# ------------- ROC plots (per model) -------------
for model in ["LR", "XGB"]:
    plt.figure(figsize=(7,5))
    for held_out in np.unique(results_df["held_out_site"]):
        predf = preds[(preds["model"] == model) & (preds["site"] == held_out)]
        if predf.shape[0] == 0:
            continue
        try:
            fpr, tpr, _ = roc_curve(predf["y_true"], predf["y_prob"])
            aucv = roc_auc_score(predf["y_true"], predf["y_prob"])
            plt.plot(fpr, tpr, label=f"{held_out} (AUC={aucv:.2f})")
        except Exception:
            continue
    plt.plot([0,1],[0,1],"k--", alpha=0.3)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"LOSO ROC curves — {model}")
    plt.legend(bbox_to_anchor=(1.02,1), loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT / f"roc_{model}.png", dpi=200)
    plt.close()
    print(f"[SAVED] roc_{model}.png")

# ------------- Aggregate SHAP top features across folds -------------
# read all shap_top20 files and aggregate mean_abs_shap by feature_idx
shap_files = sorted(list(OUT.glob("shap_top20_*.csv")))
agg = {}
for f in shap_files:
    df = pd.read_csv(f)
    for _, r in df.iterrows():
        idx = int(r["feature_idx"])
        agg[idx] = agg.get(idx, 0.0) + float(r["mean_abs_shap"])
agg_df = pd.DataFrame([{"feature_idx": k, "score": v} for k, v in agg.items()])
if not agg_df.empty:
    agg_df = agg_df.sort_values("score", ascending=False).head(50).reset_index(drop=True)
    agg_df.to_csv(OUT / "shap_agg_top50.csv", index=False)
    print("[SAVED] shap_agg_top50.csv")

    # map feature_idx -> parcel pairs if mapping available
    if feat_map is not None:
        feat_map_dict = feat_map.set_index("feature_index")[["labelA", "labelB"]].to_dict(orient="index")
        def map_pair(i):
            if i in feat_map_dict:
                return f"{int(feat_map_dict[i]['labelA'])}-{int(feat_map_dict[i]['labelB'])}"
            else:
                return str(i)
        agg_df["pair"] = agg_df["feature_idx"].apply(map_pair)
        agg_df.to_csv(OUT / "shap_agg_top50_with_pairs.csv", index=False)
        print("[SAVED] shap_agg_top50_with_pairs.csv")

# ------------- LR coefficients aggregated across folds -------------
# gather lr_top20 files
coef_files = sorted(list(OUT.glob("lr_top20_coef_*.csv")))
coef_agg = {}
for f in coef_files:
    df = pd.read_csv(f)
    for _, r in df.iterrows():
        idx = int(r["feature_idx"])
        coef_agg[idx] = coef_agg.get(idx, 0.0) + abs(float(r["coef"]))
coef_df = pd.DataFrame([{"feature_idx": k, "score": v} for k, v in coef_agg.items()])
if not coef_df.empty:
    coef_df = coef_df.sort_values("score", ascending=False).head(50).reset_index(drop=True)
    coef_df.to_csv(OUT / "lr_coef_agg_top50.csv", index=False)
    if feat_map is not None:
        coef_df["pair"] = coef_df["feature_idx"].apply(lambda i: f"{int(feat_map.set_index('feature_index').loc[i,'labelA'])}-{int(feat_map.set_index('feature_index').loc[i,'labelB'])}" if i in feat_map["feature_index"].values else str(i))
        coef_df.to_csv(OUT / "lr_coef_agg_top50_with_pairs.csv", index=False)
    print("[SAVED] lr_coef_agg_top50.csv and variant with pairs (if mapping present)")

print("\nAll done. Results saved under:", OUT)
