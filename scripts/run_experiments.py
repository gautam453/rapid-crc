"""
Master End-to-End Experiment Pipeline for RAPID-CRC:
- Strict Leave-One-Dataset-Out (LODO) Cross-Validation across 7 international cohorts
  (FRA, AUT, DEU, ITA, CHN, JPN, USA: N=1,225 primary subjects)
- Zero-Leakage Preprocessing (train-only prevalence filter & train-only log_pseudo standardization)
- Benchmarking Compositional Transforms (Log-pseudo, CLR, Within-Sample Rank)
- Benchmarking 9 Model Variants:
    * L1-Logistic Regression
    * Random Forest (Uncalibrated)
    * Post-Hoc Calibrated Random Forest (Platt Sigmoid Scaling & Isotonic Regression)
    * XGBoost Classifier
    * Multi-Cohort Stability Selection (Pi >= 0.70)
    * GroupDRO-MLP (LayerNorm, 50 epochs)
    * IRMv1-MLP (LayerNorm, 50 epochs, full features)
    * RAPID-CRC (CLR + Nested Stability Selection + IRMv1-MLP)
- Bidirectional Continent-Level Zero-Shot Domain Shift (Europe <-> East Asia)
- Confounder Negative-Control Leakage Audit (Country Predictability)
- Strict Zero-Leakage Nested Targeted qPCR Panel Ablation (3 to 20 species using IRMv1-MLP)
- Clinical Validation (OOF Stage Sensitivity, OOF Risk Progression, External Adenoma & IBD Specificity)
- Clinical Covariate Sensitivity Check (Microbiome-only vs Microbiome + Age/Sex/BMI)
- Selective Classification (Uncertainty-Aware Triage) and Decision Curve Analysis
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loader import load_all_cohorts, load_ibd_cohort, filter_prevalence_train_only
from src.transforms import log_pseudo_transform, clr_transform, within_sample_rank_transform
from src.models_baselines import (
    train_l1_logistic, train_random_forest, train_xgboost, train_calibrated_classifier
)
from src.stability_selection import multi_cohort_stability_selection
from src.invariant_risk import InvariantModel
from src.metrics import compute_auroc_auprc, compute_brier_score, compute_ece, decision_curve_analysis
from src.clinical_eval import (
    audit_country_confounder, evaluate_stage_stratification,
    evaluate_ibd_specificity, evaluate_selective_abstention
)


def compute_permanova(X_rel, groups, n_perms=199, seed=42):
    """
    Computes exact PERMANOVA R^2 and permutation p-value on Bray-Curtis dissimilarity.
    """
    rng = np.random.default_rng(seed)
    D = squareform(pdist(X_rel, metric="braycurtis"))
    D = np.nan_to_num(D, nan=0.0)
    D2 = D ** 2
    n = len(groups)
    ss_total = np.sum(D2) / (2.0 * n)

    unique_g = np.unique(groups)

    def calc_r2(g_arr):
        ss_within = 0.0
        for g in unique_g:
            idx = np.where(g_arr == g)[0]
            if len(idx) > 1:
                ss_within += np.sum(D2[np.ix_(idx, idx)]) / (2.0 * len(idx))
        ss_between = ss_total - ss_within
        return ss_between / ss_total if ss_total > 0 else 0.0

    r2_obs = calc_r2(groups)
    k = len(unique_g)
    f_obs = (r2_obs / (k - 1)) / ((1.0 - r2_obs) / (n - k))

    ge_count = 1
    for _ in range(n_perms):
        perm_g = rng.permutation(groups)
        r2_p = calc_r2(perm_g)
        f_p = (r2_p / (k - 1)) / ((1.0 - r2_p) / (n - k))
        if f_p >= f_obs:
            ge_count += 1
    p_val = ge_count / (n_perms + 1.0)
    return float(r2_obs), float(p_val)


def run_pipeline():
    start_time = time.time()
    data_dir = os.path.join(project_root, "data")
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 90)
    print("RAPID-CRC: UNIFIED RIGOROUS BENCHMARK PIPELINE")
    print("=" * 90)

    # ---------------------------------------------------------
    # Phase 1: Dataset Assembly & PERMANOVA Audit
    # ---------------------------------------------------------
    print("\n[Phase 1/5] Loading Harmonized International Cohorts & Audit...")
    profiles_df, meta_df = load_all_cohorts(data_dir)
    ibd_profiles_df, ibd_meta_df = load_ibd_cohort(data_dir)

    primary_mask = meta_df["Standard_Group"].isin(["CRC", "CTR"])
    ada_mask = meta_df["Standard_Group"] == "ADA"

    primary_meta = meta_df[primary_mask].copy()
    primary_profiles = profiles_df[primary_mask].copy()

    X_raw_all = primary_profiles.values
    y_all = (primary_meta["Standard_Group"] == "CRC").astype(int).values
    countries_all = primary_meta["Country_Code"].values
    continents_all = primary_meta["Continent"].values
    stages_all = primary_meta["AJCC_Clean"].values
    taxa_names = profiles_df.columns.values
    unique_countries = np.unique(countries_all)

    sparsity_median = float(np.median(np.mean(profiles_df.values == 0, axis=1)) * 100.0)
    perm_r2, perm_p = compute_permanova(profiles_df.values, meta_df["Country_Code"].values, n_perms=199)

    print(f"\nPrimary Cohort Assembly:")
    print(f"  Total Samples:    {len(y_all)} ({np.sum(y_all == 1)} CRC, {np.sum(y_all == 0)} Healthy CTR)")
    print(f"  Adenoma Holdout:  {np.sum(ada_mask)} Pre-cancerous adenomas")
    if ibd_profiles_df is not None:
        print(f"  IBD Controls:     {len(ibd_profiles_df)} External IBD inflammatory profiles")
    print(f"  Median Sparsity:  {sparsity_median:.1f}%")
    print(f"  PERMANOVA (Country): R^2 = {perm_r2:.4f}, p = {perm_p:.4f}")

    # ---------------------------------------------------------
    # Phase 2: Strict Leave-One-Dataset-Out (LODO) Validation
    # ---------------------------------------------------------
    print("\n[Phase 2/5] Running Strict Leave-One-Dataset-Out (LODO) Validation across 7 nations...")
    print("-" * 108)
    print(f"{'Test Country':<12} | {'Transform':<12} | {'Model':<22} | {'AUROC':<7} | {'AUPRC':<7} | {'Brier':<7} | {'ECE':<6}")
    print("-" * 108)

    transforms_to_test = ["log_pseudo", "clr", "rank"]
    lodo_results = []
    oof_predictions_rapid = np.zeros(len(y_all))
    nested_panel_records = []
    fold_selected_taxa = []

    for country in unique_countries:
        test_idx = np.where(countries_all == country)[0]
        train_idx = np.where(countries_all != country)[0]

        y_train, y_test = y_all[train_idx], y_all[test_idx]
        envs_train = countries_all[train_idx]

        # Zero-leakage prevalence filter computed STRICTLY on training fold
        feat_mask = filter_prevalence_train_only(
            X_raw_all[train_idx], X_raw_all[test_idx], min_rel_abund=1e-4, min_prevalence=0.05
        )
        fold_taxa = taxa_names[feat_mask]
        X_tr_f = X_raw_all[train_idx][:, feat_mask]
        X_te_f = X_raw_all[test_idx][:, feat_mask]

        # Nested stability selection on CLR strictly inside this LODO fold
        X_tr_clr_fold = clr_transform(X_tr_f, delta=1e-5)
        X_te_clr_fold = clr_transform(X_te_f, delta=1e-5)
        stab_mask_fold, pi_fold = multi_cohort_stability_selection(
            X_tr_clr_fold, y_train, envs_train, n_bootstraps=50, threshold=0.70
        )
        fold_selected_taxa.append(set(fold_taxa[stab_mask_fold]))

        # Nested panel ablation strictly inside this LODO fold using IRMv1-MLP
        sorted_taxa_idx = np.argsort(pi_fold)[::-1]
        for p_k in [3, 5, 8, 10, 12, 15, 20]:
            top_k_idx = sorted_taxa_idx[:p_k]
            clf_pk = InvariantModel(p_k, method="irm", lambda_irm=10.0, epochs=50)
            clf_pk.fit(X_tr_clr_fold[:, top_k_idx], y_train, envs_train)
            p_pk = clf_pk.predict_proba(X_te_clr_fold[:, top_k_idx])[:, 1]
            auc_pk, pr_pk = compute_auroc_auprc(y_test, p_pk)
            brier_pk = compute_brier_score(y_test, p_pk)
            ece_pk = compute_ece(y_test, p_pk)
            nested_panel_records.append({
                "test_country": country, "panel_size": p_k,
                "auroc": auc_pk, "auprc": pr_pk, "brier": brier_pk, "ece": ece_pk
            })

        for t_name in transforms_to_test:
            if t_name == "log_pseudo":
                X_tr, tr_mean, tr_std = log_pseudo_transform(X_tr_f, eps=1e-5, return_stats=True)
                X_te = log_pseudo_transform(X_te_f, eps=1e-5, mean=tr_mean, std=tr_std)
            elif t_name == "clr":
                X_tr = X_tr_clr_fold
                X_te = X_te_clr_fold
            elif t_name == "rank":
                X_tr = within_sample_rank_transform(X_tr_f)
                X_te = within_sample_rank_transform(X_te_f)

            def eval_and_log(model_name, p_pred, extra=None):
                auc, pr = compute_auroc_auprc(y_test, p_pred)
                brier = compute_brier_score(y_test, p_pred)
                ece = compute_ece(y_test, p_pred)
                rec = {
                    "test_country": country, "transform": t_name, "model": model_name,
                    "auroc": auc, "auprc": pr, "brier": brier, "ece": ece
                }
                if extra:
                    rec.update(extra)
                lodo_results.append(rec)
                print(f"{country:<12} | {t_name:<12} | {model_name:<22} | {auc:.4f}  | {pr:.4f}  | {brier:.4f} | {ece:.4f}")

            # 1. L1-Logistic
            clf_l1 = train_l1_logistic(X_tr, y_train, C=0.5)
            eval_and_log("L1-Logistic", clf_l1.predict_proba(X_te)[:, 1])

            # 2. Random Forest (Uncalibrated)
            clf_rf = train_random_forest(X_tr, y_train)
            eval_and_log("RandomForest", clf_rf.predict_proba(X_te)[:, 1])

            # 3. RF-PlattCalibrated
            clf_platt = train_calibrated_classifier(train_random_forest(X_tr, y_train), X_tr, y_train, method="sigmoid", cv=5)
            eval_and_log("RF-PlattCalibrated", clf_platt.predict_proba(X_te)[:, 1])

            # 4. RF-IsotonicCalibrated
            clf_iso = train_calibrated_classifier(train_random_forest(X_tr, y_train), X_tr, y_train, method="isotonic", cv=5)
            eval_and_log("RF-IsotonicCalibrated", clf_iso.predict_proba(X_te)[:, 1])

            # 5. XGBoost
            clf_xgb = train_xgboost(X_tr, y_train)
            eval_and_log("XGBoost", clf_xgb.predict_proba(X_te)[:, 1])

            # 6. StabilitySelect (L1-Logistic on invariant subset)
            clf_stab = train_l1_logistic(X_tr[:, stab_mask_fold], y_train, C=1.0)
            eval_and_log("StabilitySelect", clf_stab.predict_proba(X_te[:, stab_mask_fold])[:, 1],
                         {"n_selected_taxa": int(np.sum(stab_mask_fold))})

            # 7. GroupDRO-MLP (Full filtered features)
            clf_dro = InvariantModel(X_tr.shape[1], method="groupdro", epochs=50)
            clf_dro.fit(X_tr, y_train, envs_train)
            eval_and_log("GroupDRO-MLP", clf_dro.predict_proba(X_te)[:, 1])

            # 8. IRM-MLP (Full filtered features)
            clf_irm = InvariantModel(X_tr.shape[1], method="irm", lambda_irm=10.0, epochs=50)
            clf_irm.fit(X_tr, y_train, envs_train)
            eval_and_log("IRM-MLP", clf_irm.predict_proba(X_te)[:, 1])

            # 9. Unified RAPID-CRC (Stability Selection + IRMv1-MLP)
            clf_rapid = InvariantModel(int(np.sum(stab_mask_fold)), method="irm", lambda_irm=10.0, epochs=50)
            clf_rapid.fit(X_tr[:, stab_mask_fold], y_train, envs_train)
            p_rapid = clf_rapid.predict_proba(X_te[:, stab_mask_fold])[:, 1]
            eval_and_log("RAPID-CRC", p_rapid, {"n_selected_taxa": int(np.sum(stab_mask_fold))})

            if t_name == "clr":
                oof_predictions_rapid[test_idx] = p_rapid

    df_lodo = pd.DataFrame(lodo_results)
    df_lodo.to_csv(os.path.join(results_dir, "lodo_benchmarks.csv"), index=False)

    # Save macro-averaged LODO summary with 95% CIs across the 7 folds
    summary_rows = []
    for (t_name, m_name), grp in df_lodo.groupby(["transform", "model"]):
        row = {"transform": t_name, "model": m_name}
        for metric in ["auroc", "auprc", "brier", "ece"]:
            vals = grp[metric].values
            mean_v = float(np.mean(vals))
            ci_v = float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)))
            row[f"{metric}_mean"] = mean_v
            row[f"{metric}_ci95"] = ci_v
        summary_rows.append(row)
    df_lodo_ci = pd.DataFrame(summary_rows)
    df_lodo_ci.to_csv(os.path.join(results_dir, "lodo_summary_ci.csv"), index=False)

    df_nested_panel = pd.DataFrame(nested_panel_records)
    df_panel_summary = df_nested_panel.groupby("panel_size")[["auroc", "auprc", "brier", "ece"]].mean().reset_index()
    df_panel_summary.to_csv(os.path.join(results_dir, "panel_ablation.csv"), index=False)

    print("\n" + "=" * 90)
    print("MEAN LODO BENCHMARKS ACROSS ALL 7 COUNTRIES (WITH 95% CI):")
    print("=" * 90)
    print(df_lodo_ci[["transform", "model", "auroc_mean", "auroc_ci95", "auprc_mean", "brier_mean", "ece_mean", "ece_ci95"]].to_string(index=False))

    # ---------------------------------------------------------
    # Phase 3: Bidirectional Continent Domain Shift (Europe <-> East Asia)
    # ---------------------------------------------------------
    print("\n[Phase 3/5] Evaluating Bidirectional Continent-Level Zero-Shot Transfer...")
    eur_idx = np.where(continents_all == "Europe")[0]
    asia_idx = np.where(continents_all == "East_Asia")[0]

    def run_continent_transfer(tr_idx, te_idx, label):
        f_mask = filter_prevalence_train_only(X_raw_all[tr_idx], X_raw_all[te_idx])
        X_tr_c = clr_transform(X_raw_all[tr_idx][:, f_mask])
        X_te_c = clr_transform(X_raw_all[te_idx][:, f_mask])

        c_rf = train_random_forest(X_tr_c, y_all[tr_idx])
        p_rf = c_rf.predict_proba(X_te_c)[:, 1]

        c_xgb = train_xgboost(X_tr_c, y_all[tr_idx])
        p_xgb = c_xgb.predict_proba(X_te_c)[:, 1]

        s_mask, _ = multi_cohort_stability_selection(X_tr_c, y_all[tr_idx], countries_all[tr_idx], n_bootstraps=50)
        c_rap = InvariantModel(int(np.sum(s_mask)), method="irm", lambda_irm=10.0, epochs=50)
        c_rap.fit(X_tr_c[:, s_mask], y_all[tr_idx], countries_all[tr_idx])
        p_rap = c_rap.predict_proba(X_te_c[:, s_mask])[:, 1]

        out = {}
        for name, p in [("RF", p_rf), ("XGBoost", p_xgb), ("RAPID-CRC", p_rap)]:
            auc, _ = compute_auroc_auprc(y_all[te_idx], p)
            ece = compute_ece(y_all[te_idx], p)
            out[name] = {"auroc": float(auc), "ece": float(ece)}
            print(f"  {label} | {name:<10}: AUROC = {auc:.4f}, ECE = {ece:.4f}")
        return out

    eur_to_asia = run_continent_transfer(eur_idx, asia_idx, "Europe -> East Asia")
    asia_to_eur = run_continent_transfer(asia_idx, eur_idx, "East Asia -> Europe")

    # ---------------------------------------------------------
    # Phase 4: Country Confounder Leakage Audit
    # ---------------------------------------------------------
    print("\n[Phase 4/5] Running Country Confounder Leakage Audit...")
    X_clr_all = clr_transform(X_raw_all)
    clf_rf_all = train_random_forest(X_clr_all, y_all)
    top_rf_idx = np.argsort(clf_rf_all.feature_importances_)[::-1][:20]
    acc_rf_country, std_rf = audit_country_confounder(X_clr_all[:, top_rf_idx], countries_all)

    stab_global_mask, pi_global = multi_cohort_stability_selection(
        X_clr_all, y_all, countries_all, n_bootstraps=50
    )
    top_stab_idx = np.where(stab_global_mask)[0]
    if len(top_stab_idx) > 20:
        top_stab_idx = top_stab_idx[np.argsort(pi_global[top_stab_idx])[::-1][:20]]
    else:
        top_stab_idx = top_stab_idx[np.argsort(pi_global[top_stab_idx])[::-1]]

    acc_stab_country, std_stab = audit_country_confounder(X_clr_all[:, top_stab_idx], countries_all)
    core_taxa = taxa_names[top_stab_idx]
    core_pis = pi_global[top_stab_idx]

    print(f"  Random Forest Top-20 Features:       {acc_rf_country*100:.2f}% +/- {std_rf*100:.2f}%")
    print(f"  Stability-Selected Core Features:    {acc_stab_country*100:.2f}% +/- {std_stab*100:.2f}%")

    # ---------------------------------------------------------
    # Phase 5: Clinical Optimizations (Strict OOF + External Sets)
    # ---------------------------------------------------------
    print("\n[Phase 5/5] Clinical Validations (OOF Stage, External Adenoma & IBD, Covariates, Triage)...")

    # 1. Stage Stratification (strictly OOF)
    stage_results = evaluate_stage_stratification(oof_predictions_rapid, y_all, stages_all)
    early_mask = np.array([s in ["I", "II", "STAGE I", "STAGE II", "1", "2"] for s in stages_all]) & (y_all == 1)
    late_mask = np.array([s in ["III", "IV", "STAGE III", "STAGE IV", "3", "4"] for s in stages_all]) & (y_all == 1)
    ctr_mask_prim = (y_all == 0)

    p_ctr_oof = oof_predictions_rapid[ctr_mask_prim]
    p_early_oof = oof_predictions_rapid[early_mask]
    p_late_oof = oof_predictions_rapid[late_mask]
    p_crc_oof = oof_predictions_rapid[y_all == 1]

    # 2. Global RAPID-CRC model (Stability + IRMv1-MLP) for external Adenoma & IBD cohorts
    clf_final_rapid = InvariantModel(len(top_stab_idx), method="irm", lambda_irm=10.0, epochs=50)
    clf_final_rapid.fit(X_clr_all[:, top_stab_idx], y_all, countries_all)

    X_ada_clr = clr_transform(profiles_df[ada_mask].values)
    p_ada_ext = clf_final_rapid.predict_proba(X_ada_clr[:, top_stab_idx])[:, 1]
    u_stat, mw_p = mannwhitneyu(p_ada_ext, p_ctr_oof, alternative="greater")

    print(f"  Stage I/II Sensitivity (OOF, N={stage_results['early_stage_n']}):  {stage_results['early_stage_sensitivity']*100:.2f}% (Mean OOF risk: {np.mean(p_early_oof):.4f})")
    print(f"  Stage III/IV Sensitivity (OOF, N={stage_results['late_stage_n']}): {stage_results['late_stage_sensitivity']*100:.2f}% (Mean OOF risk: {np.mean(p_late_oof):.4f})")
    print(f"  Monotonic Risk Progression (OOF CTR/CRC + External ADA):")
    print(f"    CTR (N={len(p_ctr_oof)}): {np.mean(p_ctr_oof):.4f} -> ADA (N={len(p_ada_ext)}): {np.mean(p_ada_ext):.4f} (MWU p={mw_p:.2e}) -> Early CRC: {np.mean(p_early_oof):.4f} -> Late CRC: {np.mean(p_late_oof):.4f}")

    # 3. External IBD Negative Control (RAPID-CRC vs RF baselines)
    ibd_metrics = {}
    if ibd_profiles_df is not None:
        ibd_aligned = ibd_profiles_df.reindex(columns=taxa_names, fill_value=0.0).values
        X_ibd_clr = clr_transform(ibd_aligned)

        ibd_fpr_rapid, ibd_mean_rapid = evaluate_ibd_specificity(clf_final_rapid, X_ibd_clr[:, top_stab_idx])

        clf_rf_ibd = train_random_forest(X_clr_all, y_all)
        ibd_fpr_rf, ibd_mean_rf = evaluate_ibd_specificity(clf_rf_ibd, X_ibd_clr)

        clf_iso_ibd = train_calibrated_classifier(train_random_forest(X_clr_all, y_all), X_clr_all, y_all, method="isotonic", cv=5)
        ibd_fpr_iso, ibd_mean_iso = evaluate_ibd_specificity(clf_iso_ibd, X_ibd_clr)

        clf_platt_ibd = train_calibrated_classifier(train_random_forest(X_clr_all, y_all), X_clr_all, y_all, method="sigmoid", cv=5)
        ibd_fpr_platt, ibd_mean_platt = evaluate_ibd_specificity(clf_platt_ibd, X_ibd_clr)

        ibd_metrics = {
            "rapid_fpr": float(ibd_fpr_rapid), "rapid_mean": float(ibd_mean_rapid),
            "rf_fpr": float(ibd_fpr_rf), "rf_mean": float(ibd_mean_rf),
            "rf_iso_fpr": float(ibd_fpr_iso), "rf_iso_mean": float(ibd_mean_iso),
            "rf_platt_fpr": float(ibd_fpr_platt), "rf_platt_mean": float(ibd_mean_platt),
        }
        print(f"  IBD Specificity (Franzosa, N={len(ibd_aligned)}):")
        print(f"    RAPID-CRC:    FPR = {ibd_fpr_rapid*100:.2f}% (Mean prob = {ibd_mean_rapid:.4f})")
        print(f"    RF-Uncal:     FPR = {ibd_fpr_rf*100:.2f}% (Mean prob = {ibd_mean_rf:.4f})")
        print(f"    RF-Isotonic:  FPR = {ibd_fpr_iso*100:.2f}% (Mean prob = {ibd_mean_iso:.4f})")
        print(f"    RF-Platt:     FPR = {ibd_fpr_platt*100:.2f}% (Mean prob = {ibd_mean_platt:.4f})")

    # 4. Clinical Covariates Sensitivity Check (Microbiome-only vs Microbiome + Age/Sex/BMI)
    cov_cols = [c for c in ["Age", "Gender", "BMI"] if c in primary_meta.columns]
    cov_results = {}
    if len(cov_cols) == 3:
        meta_cov = primary_meta[cov_cols].copy()
        meta_cov["Age"] = pd.to_numeric(meta_cov["Age"], errors="coerce")
        meta_cov["BMI"] = pd.to_numeric(meta_cov["BMI"], errors="coerce")
        meta_cov["Sex_num"] = meta_cov["Gender"].astype(str).str.upper().map(lambda s: 1.0 if isinstance(s, str) and s.startswith("M") else (0.0 if isinstance(s, str) and s.startswith("F") else np.nan))
        valid_cov = meta_cov[["Age", "BMI", "Sex_num"]].notna().all(axis=1).values
        if np.sum(valid_cov) > 200:
            X_cov = meta_cov.loc[valid_cov, ["Age", "BMI", "Sex_num"]].values
            X_cov_std = (X_cov - X_cov.mean(axis=0)) / np.where(X_cov.std(axis=0) == 0, 1.0, X_cov.std(axis=0))
            X_sub_clr = X_clr_all[valid_cov][:, top_stab_idx]
            y_sub = y_all[valid_cov]
            c_sub = countries_all[valid_cov]

            aucs_mic, aucs_both = [], []
            for c_val in np.unique(c_sub):
                te_m = c_sub == c_val
                tr_m = ~te_m
                if np.sum(te_m) < 20 or len(np.unique(y_sub[te_m])) < 2:
                    continue
                m1 = train_l1_logistic(X_sub_clr[tr_m], y_sub[tr_m], C=1.0)
                a1, _ = compute_auroc_auprc(y_sub[te_m], m1.predict_proba(X_sub_clr[te_m])[:, 1])
                aucs_mic.append(a1)

                X_both_tr = np.hstack([X_sub_clr[tr_m], X_cov_std[tr_m]])
                X_both_te = np.hstack([X_sub_clr[te_m], X_cov_std[te_m]])
                m2 = train_l1_logistic(X_both_tr, y_sub[tr_m], C=1.0)
                a2, _ = compute_auroc_auprc(y_sub[te_m], m2.predict_proba(X_both_te)[:, 1])
                aucs_both.append(a2)
            cov_results = {
                "n_complete_covariates": int(np.sum(valid_cov)),
                "lodo_auroc_microbiome_only": float(np.mean(aucs_mic)),
                "lodo_auroc_microbiome_plus_demographics": float(np.mean(aucs_both))
            }
            print(f"  Covariate Sensitivity (N={cov_results['n_complete_covariates']}): Microbiome-only AUROC={cov_results['lodo_auroc_microbiome_only']:.4f}, +Age/Sex/BMI AUROC={cov_results['lodo_auroc_microbiome_plus_demographics']:.4f}")

    # 5. Selective Classification & Adenoma Triage (OOF RAPID-CRC)
    df_abstain = evaluate_selective_abstention(y_all, oof_predictions_rapid)
    df_abstain.to_csv(os.path.join(results_dir, "risk_coverage.csv"), index=False)

    theta_50 = float(np.median(np.abs(oof_predictions_rapid - 0.5)))
    ada_abstained = int(np.sum(np.abs(p_ada_ext - 0.5) < theta_50))
    ada_abstained_pct = float(ada_abstained / len(p_ada_ext) * 100.0)
    print(f"  Selective Triage (50% coverage): Adenomas referred = {ada_abstained}/{len(p_ada_ext)} ({ada_abstained_pct:.2f}%)")

    # 6. Decision Curve Analysis
    threshs, nb_model, nb_all = decision_curve_analysis(y_all, oof_predictions_rapid)
    df_dca = pd.DataFrame({"threshold": threshs, "net_benefit_model": nb_model, "net_benefit_all": nb_all})
    df_dca.to_csv(os.path.join(results_dir, "decision_curve.csv"), index=False)

    # Save pooled OOF metrics + summary
    pooled_auroc, _ = compute_auroc_auprc(y_all, oof_predictions_rapid)
    pooled_err_100 = float(df_abstain.loc[df_abstain["coverage"] == 1.0, "error_rate"].values[0])
    cov_50_row = df_abstain.iloc[(df_abstain["coverage"] - 0.5).abs().argsort()[:1]].iloc[0]

    final_summary = {
        "n_samples": int(len(y_all)),
        "n_crc": int(np.sum(y_all == 1)),
        "n_ctr": int(np.sum(y_all == 0)),
        "n_ada": int(np.sum(ada_mask)),
        "n_ibd": int(len(ibd_profiles_df)) if ibd_profiles_df is not None else 0,
        "n_countries": len(unique_countries),
        "median_sparsity_pct": sparsity_median,
        "permanova_r2": perm_r2,
        "permanova_p": perm_p,
        "pooled_rapid_auroc": float(pooled_auroc),
        "pooled_rapid_error_100": pooled_err_100,
        "cov50_error": float(cov_50_row["error_rate"]),
        "cov50_auroc": float(cov_50_row["auroc"]),
        "cov50_abstained": int(cov_50_row["k_abstained"]),
        "ada_abstained_n": ada_abstained,
        "ada_abstained_pct": ada_abstained_pct,
        "eur_to_asia": eur_to_asia,
        "asia_to_eur": asia_to_eur,
        "country_leakage_rf": float(acc_rf_country),
        "country_leakage_stab": float(acc_stab_country),
        "core_taxa": [str(t) for t in core_taxa[:15]],
        "core_taxa_pi": [float(p) for p in core_pis[:15]],
        "early_stage_n": int(stage_results["early_stage_n"]),
        "late_stage_n": int(stage_results["late_stage_n"]),
        "early_stage_sensitivity": float(stage_results["early_stage_sensitivity"]),
        "late_stage_sensitivity": float(stage_results["late_stage_sensitivity"]),
        "mean_risk_ctr": float(np.mean(p_ctr_oof)),
        "mean_risk_ada": float(np.mean(p_ada_ext)),
        "mean_risk_early": float(np.mean(p_early_oof)),
        "mean_risk_late": float(np.mean(p_late_oof)),
        "mean_risk_crc_all": float(np.mean(p_crc_oof)),
        "mann_whitney_ada_vs_ctr_p": float(mw_p),
        "ibd_metrics": ibd_metrics,
        "covariate_sensitivity": cov_results,
        "execution_time_seconds": round(time.time() - start_time, 2)
    }
    with open(os.path.join(results_dir, "summary.json"), "w") as f:
        json.dump(final_summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {final_summary['execution_time_seconds']} SECONDS!")
    print("=" * 90)


if __name__ == "__main__":
    run_pipeline()
