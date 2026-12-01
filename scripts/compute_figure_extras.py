"""
Compute exact empirical data for publication figures:
1. Real Bray-Curtis PCoA coordinates on the 7 international cohorts (N = 1,408)
2. Exact Multi-Cohort Stability Selection frequencies (Pi_j) for core invariant taxa
3. Exact IBD mean predicted probability and full-CRC mean predicted probability
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loader import load_all_cohorts, load_ibd_cohort
from src.transforms import clr_transform
from src.stability_selection import multi_cohort_stability_selection
from src.models_baselines import train_l1_logistic
from src.clinical_eval import evaluate_ibd_specificity


def compute_bray_curtis_pcoa(X_rel):
    """
    Computes classical PCoA (Principal Coordinates Analysis) on Bray-Curtis dissimilarity.
    Returns (coords_2d, var_explained_pct_2d).
    """
    # Filter to taxa with non-zero sum to avoid degenerate rows, ensure row sums > 0
    row_sums = X_rel.sum(axis=1)
    valid = row_sums > 0
    X_v = X_rel[valid]

    D = squareform(pdist(X_v, metric="braycurtis"))
    D = np.nan_to_num(D, nan=0.0)
    n = D.shape[0]
    D2 = D ** 2
    # Double centering: B = -0.5 * J * D^2 * J
    row_mean = D2.mean(axis=1, keepdims=True)
    col_mean = D2.mean(axis=0, keepdims=True)
    grand_mean = D2.mean()
    B = -0.5 * (D2 - row_mean - col_mean + grand_mean)

    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    pos_vals = np.maximum(eigvals, 0.0)
    total_var = np.sum(pos_vals)
    var_pct = (pos_vals[:2] / total_var) * 100.0 if total_var > 0 else np.array([0.0, 0.0])

    coords = eigvecs[:, :2] * np.sqrt(pos_vals[:2])
    return coords, var_pct, valid


def main():
    data_dir = os.path.join(project_root, "data")
    results_dir = os.path.join(project_root, "results")

    profiles_df, meta_df = load_all_cohorts(data_dir)
    ibd_profiles_df, _ = load_ibd_cohort(data_dir)

    # 1. Real Bray-Curtis PCoA across all 1,408 international CRC/CTR/ADA samples
    print("Computing Bray-Curtis PCoA on all 1,408 samples...")
    coords, var_pct, valid_mask = compute_bray_curtis_pcoa(profiles_df.values)
    pcoa_df = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Country_Code": meta_df["Country_Code"].values[valid_mask],
        "Standard_Group": meta_df["Standard_Group"].values[valid_mask],
    })
    pcoa_df.to_csv(os.path.join(results_dir, "pcoa_coordinates.csv"), index=False)
    print(f"PCoA complete: PC1={var_pct[0]:.2f}%, PC2={var_pct[1]:.2f}%")

    # 2. Exact Stability Selection frequencies & IBD / CRC mean probabilities
    primary_mask = meta_df["Standard_Group"].isin(["CRC", "CTR"])
    X_raw_all = profiles_df[primary_mask].values
    y_all = (meta_df[primary_mask]["Standard_Group"] == "CRC").astype(int).values
    countries_all = meta_df[primary_mask]["Country_Code"].values
    taxa_names = profiles_df.columns.values

    print("Computing exact multi-cohort stability selection frequencies...")
    X_clr_all = clr_transform(X_raw_all)
    stab_mask, pi_global = multi_cohort_stability_selection(
        X_clr_all, y_all, countries_all, n_bootstraps=50, threshold=0.70
    )

    top_stab_idx = np.where(stab_global_mask := stab_mask)[0]
    if len(top_stab_idx) > 20:
        top_stab_idx = top_stab_idx[np.argsort(pi_global[top_stab_idx])[::-1][:20]]
    else:
        top_stab_idx = top_stab_idx[np.argsort(pi_global[top_stab_idx])[::-1]]

    top_10_idx = top_stab_idx[:10]
    core_taxa_list = [str(taxa_names[i]) for i in top_10_idx]
    core_freqs_list = [float(pi_global[i]) for i in top_10_idx]

    clf_final = train_l1_logistic(X_clr_all[:, top_stab_idx], y_all, C=1.0)
    p_crc_all = clf_final.predict_proba(X_clr_all[y_all == 1][:, top_stab_idx])[:, 1]
    mean_risk_crc_all = float(np.mean(p_crc_all))

    ibd_aligned = ibd_profiles_df.reindex(columns=taxa_names, fill_value=0.0).values
    X_ibd_clr = clr_transform(ibd_aligned)[:, top_stab_idx]
    ibd_fpr, ibd_mean_p = evaluate_ibd_specificity(clf_final, X_ibd_clr)

    extras = {
        "pcoa_var_pct": [float(var_pct[0]), float(var_pct[1])],
        "core_taxa_top10": core_taxa_list,
        "core_taxa_pi_top10": core_freqs_list,
        "mean_risk_ibd": float(ibd_mean_p),
        "ibd_fpr": float(ibd_fpr),
        "mean_risk_crc_all": mean_risk_crc_all,
    }
    with open(os.path.join(results_dir, "figure_extras.json"), "w") as f:
        json.dump(extras, f, indent=2)

    print("Saved results/pcoa_coordinates.csv and results/figure_extras.json")
    print(json.dumps(extras, indent=2))


if __name__ == "__main__":
    main()
