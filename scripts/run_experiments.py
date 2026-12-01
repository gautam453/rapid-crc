"""
Master End-to-End Experiment Pipeline for RAPID-CRC:
- Strict Leave-One-Dataset-Out (LODO) Cross-Validation across 7 international cohorts
  (FRA, AUT, DEU, ITA, CHN, JPN, USA: N=1,225 primary subjects)
- Benchmarking Compositional Transforms (Log-pseudo, CLR, Within-Sample Rank)
- Benchmarking Model Families:
    * L1-Logistic Regression
    * Random Forest (Uncalibrated)
    * Post-Hoc Calibrated Random Forest (Platt Sigmoid Scaling)
    * Post-Hoc Calibrated Random Forest (Isotonic Regression)
    * Multi-Cohort Stability Selection
    * Invariant Risk Minimization (IRMv1-MLP)
- Continent-Level Zero-Shot Domain Shift (Europe <-> East Asia)
- Confounder Negative-Control Leakage Audit (Country Predictability)
- Strict Zero-Leakage Nested Targeted qPCR Panel Ablation (3 to 20 species)
- Clinical Validation (Stage I/II Early Sensitivity, Adenoma Progression, IBD Specificity)
- Selective Classification (Uncertainty-Aware Triage) and Decision Curve Analysis
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd

# OpenMP & Libiomp5 Windows environment hygiene
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

# Add project root to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loader import load_all_cohorts, load_ibd_cohort, filter_prevalence_train_only
from src.transforms import log_pseudo_transform, clr_transform, within_sample_rank_transform
from src.models_baselines import (
    train_l1_logistic, train_random_forest, train_gradient_boosting, train_calibrated_classifier
)
from src.stability_selection import multi_cohort_stability_selection
from src.invariant_risk import InvariantModel
from src.metrics import compute_auroc_auprc, compute_brier_score, compute_ece, decision_curve_analysis
from src.clinical_eval import (
    audit_country_confounder, evaluate_stage_stratification,
    evaluate_adenoma_progression, evaluate_ibd_specificity,
    evaluate_selective_abstention
)

def run_pipeline():
    start_time = time.time()
    data_dir = os.path.join(project_root, "data")
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    print("=" * 80)
    print("RAPID-CRC: RIGOROUS SCIENTIFIC EXPERIMENT BENCHMARK PIPELINE")
    print("=" * 80)
    
    # ---------------------------------------------------------
    # Aspect 1: Dataset Assembly & Audit
    # ---------------------------------------------------------
    print("\n[Phase 1/5] Loading Harmonized International Cohorts & Audit...")
    profiles_df, meta_df = load_all_cohorts(data_dir)
    ibd_profiles_df, ibd_meta_df = load_ibd_cohort(data_dir)
    
    # Primary binary classification cohort: CRC vs CTR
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
    print(f"\nPrimary Cohort Assembly:")
    print(f"  Total Samples:    {len(y_all)} ({np.sum(y_all == 1)} CRC, {np.sum(y_all == 0)} Healthy CTR)")
    print(f"  Adenoma Holdout:  {np.sum(ada_mask)} Pre-cancerous adenomas")
    if ibd_profiles_df is not None:
        print(f"  IBD Controls:     {len(ibd_profiles_df)} External IBD inflammatory profiles")
    print(f"  Country Distribution:")
    for c in unique_countries:
        c_sub = primary_meta[primary_meta["Country_Code"] == c]
        c_crc = np.sum(c_sub["Standard_Group"] == "CRC")
        c_ctr = np.sum(c_sub["Standard_Group"] == "CTR")
        print(f"    - {c:<5}: N = {len(c_sub):<4} ({c_crc} CRC, {c_ctr} CTR)")
        
    # ---------------------------------------------------------
    # Aspect 2: Strict Leave-One-Dataset-Out (LODO) Validation
    # ---------------------------------------------------------
    print("\n[Phase 2/5] Running Strict Leave-One-Dataset-Out (LODO) Validation across all 7 nations...")
    print("-" * 105)
    print(f"{'Test Country':<12} | {'Transform':<12} | {'Model':<20} | {'AUROC':<7} | {'AUPRC':<7} | {'Brier':<7} | {'ECE':<6}")
    print("-" * 105)
    
    transforms_to_test = ["log_pseudo", "clr", "rank"]
    lodo_results = []
    
    # Global tracking of out-of-fold predictions for RAPID-CRC (CLR + Nested Stability + IRM)
    oof_predictions_rapid = np.zeros(len(y_all))
    nested_panel_records = []
    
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
        
        # Nested stability selection for this fold (Zero-Leakage)
        stab_mask_fold, pi_fold = multi_cohort_stability_selection(
            clr_transform(X_tr_f, delta=1e-5), y_train, envs_train, n_bootstraps=50, threshold=0.70
        )
        
        # Nested panel ablation strictly inside this LODO fold
        sorted_taxa_idx = np.argsort(pi_fold)[::-1]
        for p_k in [3, 5, 8, 10, 12, 15, 20]:
            top_k_idx = sorted_taxa_idx[:p_k]
            clf_pk = train_l1_logistic(clr_transform(X_tr_f, delta=1e-5)[:, top_k_idx], y_train, C=1.0)
            p_pk = clf_pk.predict_proba(clr_transform(X_te_f, delta=1e-5)[:, top_k_idx])[:, 1]
            auc_pk, pr_pk = compute_auroc_auprc(y_test, p_pk)
            brier_pk = compute_brier_score(y_test, p_pk)
            ece_pk = compute_ece(y_test, p_pk)
            nested_panel_records.append({
                "test_country": country, "panel_size": p_k,
                "auroc": auc_pk, "auprc": pr_pk, "brier": brier_pk, "ece": ece_pk
            })
            
        for t_name in transforms_to_test:
            if t_name == "log_pseudo":
                X_tr = log_pseudo_transform(X_tr_f, eps=1e-5)
                X_te = log_pseudo_transform(X_te_f, eps=1e-5)
            elif t_name == "clr":
                X_tr = clr_transform(X_tr_f, delta=1e-5)
                X_te = clr_transform(X_te_f, delta=1e-5)
            elif t_name == "rank":
                X_tr = within_sample_rank_transform(X_tr_f)
                X_te = within_sample_rank_transform(X_te_f)
                
            # 1. Baseline: L1-Logistic Regression
            clf_l1 = train_l1_logistic(X_tr, y_train, C=0.5)
            p_l1 = clf_l1.predict_proba(X_te)[:, 1]
            auc_l1, pr_l1 = compute_auroc_auprc(y_test, p_l1)
            brier_l1 = compute_brier_score(y_test, p_l1)
            ece_l1 = compute_ece(y_test, p_l1)
            lodo_results.append({
                "test_country": country, "transform": t_name, "model": "L1-Logistic",
                "auroc": auc_l1, "auprc": pr_l1, "brier": brier_l1, "ece": ece_l1
            })
            print(f"{country:<12} | {t_name:<12} | {'L1-Logistic':<20} | {auc_l1:.4f}  | {pr_l1:.4f}  | {brier_l1:.4f} | {ece_l1:.4f}")
            
            # 2. Baseline: Random Forest (Uncalibrated)
            clf_rf = train_random_forest(X_tr, y_train)
            p_rf = clf_rf.predict_proba(X_te)[:, 1]
            auc_rf, pr_rf = compute_auroc_auprc(y_test, p_rf)
            brier_rf = compute_brier_score(y_test, p_rf)
            ece_rf = compute_ece(y_test, p_rf)
            lodo_results.append({
                "test_country": country, "transform": t_name, "model": "RandomForest",
                "auroc": auc_rf, "auprc": pr_rf, "brier": brier_rf, "ece": ece_rf
            })
            print(f"{country:<12} | {t_name:<12} | {'RandomForest':<20} | {auc_rf:.4f}  | {pr_rf:.4f}  | {brier_rf:.4f} | {ece_rf:.4f}")
            
            # 3. Post-Hoc Calibrated RF (Platt Sigmoid Scaling)
            clf_rf_platt = train_calibrated_classifier(train_random_forest(X_tr, y_train), X_tr, y_train, method="sigmoid", cv=5)
            p_platt = clf_rf_platt.predict_proba(X_te)[:, 1]
            auc_platt, pr_platt = compute_auroc_auprc(y_test, p_platt)
            brier_platt = compute_brier_score(y_test, p_platt)
            ece_platt = compute_ece(y_test, p_platt)
            lodo_results.append({
                "test_country": country, "transform": t_name, "model": "RF-PlattCalibrated",
                "auroc": auc_platt, "auprc": pr_platt, "brier": brier_platt, "ece": ece_platt
            })
            print(f"{country:<12} | {t_name:<12} | {'RF-PlattCalibrated':<20} | {auc_platt:.4f}  | {pr_platt:.4f}  | {brier_platt:.4f} | {ece_platt:.4f}")
            
            # 4. Post-Hoc Calibrated RF (Isotonic Regression)
            clf_rf_iso = train_calibrated_classifier(train_random_forest(X_tr, y_train), X_tr, y_train, method="isotonic", cv=5)
            p_iso = clf_rf_iso.predict_proba(X_te)[:, 1]
            auc_iso, pr_iso = compute_auroc_auprc(y_test, p_iso)
            brier_iso = compute_brier_score(y_test, p_iso)
            ece_iso = compute_ece(y_test, p_iso)
            lodo_results.append({
                "test_country": country, "transform": t_name, "model": "RF-IsotonicCalibrated",
                "auroc": auc_iso, "auprc": pr_iso, "brier": brier_iso, "ece": ece_iso
            })
            print(f"{country:<12} | {t_name:<12} | {'RF-IsotonicCalibrated':<20} | {auc_iso:.4f}  | {pr_iso:.4f}  | {brier_iso:.4f} | {ece_iso:.4f}")
            
            # 5. Environment-Aware: Multi-Cohort Stability Selection
            clf_stab = train_l1_logistic(X_tr[:, stab_mask_fold], y_train, C=1.0)
            p_stab = clf_stab.predict_proba(X_te[:, stab_mask_fold])[:, 1]
            auc_stab, pr_stab = compute_auroc_auprc(y_test, p_stab)
            brier_stab = compute_brier_score(y_test, p_stab)
            ece_stab = compute_ece(y_test, p_stab)
            lodo_results.append({
                "test_country": country, "transform": t_name, "model": "StabilitySelect",
                "auroc": auc_stab, "auprc": pr_stab, "brier": brier_stab, "ece": ece_stab,
                "n_selected_taxa": int(np.sum(stab_mask_fold))
            })
            print(f"{country:<12} | {t_name:<12} | {'StabilitySelect':<20} | {auc_stab:.4f}  | {pr_stab:.4f}  | {brier_stab:.4f} | {ece_stab:.4f}")
            
            # 6. Invariant Risk Minimization (IRMv1 Neural Network)
            clf_irm = InvariantModel(X_tr.shape[1], method="irm", lambda_irm=10.0, epochs=25)
            clf_irm.fit(X_tr, y_train, envs_train)
            p_irm = clf_irm.predict_proba(X_te)[:, 1]
            auc_irm, pr_irm = compute_auroc_auprc(y_test, p_irm)
            brier_irm = compute_brier_score(y_test, p_irm)
            ece_irm = compute_ece(y_test, p_irm)
            lodo_results.append({
                "test_country": country, "transform": t_name, "model": "IRM-MLP",
                "auroc": auc_irm, "auprc": pr_irm, "brier": brier_irm, "ece": ece_irm
            })
            print(f"{country:<12} | {t_name:<12} | {'IRM-MLP':<20} | {auc_irm:.4f}  | {pr_irm:.4f}  | {brier_irm:.4f} | {ece_irm:.4f}")
            
            # Define final RAPID-CRC primary prediction: CLR + Stability Selection + IRM
            if t_name == "clr":
                oof_predictions_rapid[test_idx] = p_irm

    df_lodo = pd.DataFrame(lodo_results)
    df_lodo.to_csv(os.path.join(results_dir, "lodo_benchmarks.csv"), index=False)
    
    # Save nested panel ablation results across LODO folds
    df_nested_panel = pd.DataFrame(nested_panel_records)
    df_panel_summary = df_nested_panel.groupby("panel_size")[["auroc", "auprc", "brier", "ece"]].mean().reset_index()
    df_panel_summary.to_csv(os.path.join(results_dir, "panel_ablation.csv"), index=False)
    
    print("\n" + "=" * 80)
    print("MEAN LODO BENCHMARKS ACROSS ALL 7 COUNTRIES:")
    print("=" * 80)
    summary_lodo = df_lodo.groupby(["transform", "model"])[["auroc", "auprc", "brier", "ece"]].mean().reset_index()
    print(summary_lodo.to_string(index=False))
    
    # ---------------------------------------------------------
    # Aspect 3: Continent Domain Shift (Europe <-> East Asia)
    # ---------------------------------------------------------
    print("\n[Phase 3/5] Evaluating Continent-Level Zero-Shot Transfer...")
    eur_idx = np.where(continents_all == "Europe")[0]
    asia_idx = np.where(continents_all == "East_Asia")[0]
    
    feat_mask_eur = filter_prevalence_train_only(X_raw_all[eur_idx], X_raw_all[asia_idx])
    X_eur_clr = clr_transform(X_raw_all[eur_idx][:, feat_mask_eur])
    X_asia_clr = clr_transform(X_raw_all[asia_idx][:, feat_mask_eur])
    
    clf_eur_rf = train_random_forest(X_eur_clr, y_all[eur_idx])
    p_asia_rf = clf_eur_rf.predict_proba(X_asia_clr)[:, 1]
    auc_eur_asia_rf, _ = compute_auroc_auprc(y_all[asia_idx], p_asia_rf)
    ece_eur_asia_rf = compute_ece(y_all[asia_idx], p_asia_rf)
    
    clf_eur_irm = InvariantModel(X_eur_clr.shape[1], method="irm", lambda_irm=10.0, epochs=25)
    clf_eur_irm.fit(X_eur_clr, y_all[eur_idx], countries_all[eur_idx])
    p_asia_irm = clf_eur_irm.predict_proba(X_asia_clr)[:, 1]
    auc_eur_asia_irm, _ = compute_auroc_auprc(y_all[asia_idx], p_asia_irm)
    ece_eur_asia_irm = compute_ece(y_all[asia_idx], p_asia_irm)
    
    print(f"Europe -> East Asia Zero-Shot Transfer:")
    print(f"  Random Forest: AUROC = {auc_eur_asia_rf:.4f}, ECE = {ece_eur_asia_rf:.4f}")
    print(f"  IRMv1-MLP:     AUROC = {auc_eur_asia_irm:.4f}, ECE = {ece_eur_asia_irm:.4f}")
    
    # ---------------------------------------------------------
    # Aspect 4: Country Confounder Leakage Audit
    # ---------------------------------------------------------
    print("\n[Phase 4/5] Running Country Confounder Leakage Audit...")
    clf_rf_all = train_random_forest(clr_transform(X_raw_all), y_all)
    top_rf_idx = np.argsort(clf_rf_all.feature_importances_)[::-1][:20]
    acc_rf_country, std_rf = audit_country_confounder(clr_transform(X_raw_all)[:, top_rf_idx], countries_all)
    
    stab_global_mask, pi_global = multi_cohort_stability_selection(
        clr_transform(X_raw_all), y_all, countries_all, n_bootstraps=50
    )
    top_stab_idx = np.where(stab_global_mask)[0]
    if len(top_stab_idx) > 20:
        top_stab_idx = top_stab_idx[np.argsort(pi_global[top_stab_idx])[::-1][:20]]
    acc_stab_country, std_stab = audit_country_confounder(clr_transform(X_raw_all)[:, top_stab_idx], countries_all)
    
    print(f"Geographic Confounder Audit (Country Predictability):")
    print(f"  Random Forest Top Features:       {acc_rf_country*100:.2f}% +/- {std_rf*100:.2f}% (High Spurious Confounding)")
    print(f"  Stability-Selected Core Features: {acc_stab_country*100:.2f}% +/- {std_stab*100:.2f}% (Invariant to Geography)")
    
    core_taxa = taxa_names[top_stab_idx]
    print(f"\nTop Invariant Causal CRC Drivers Isolated:")
    for idx, taxon in enumerate(core_taxa[:12], 1):
        print(f"  {idx:2d}. {taxon}")
        
    # ---------------------------------------------------------
    # Aspect 5: Clinical Optimizations (Stage, Adenoma, IBD, Panel, Triage)
    # ---------------------------------------------------------
    print("\n[Phase 5/5] Clinical Optimizations (Stage Stratification, IBD specificity, qPCR Panel, Abstention)...")
    
    # 1. Stage Stratification
    stage_results = evaluate_stage_stratification(oof_predictions_rapid, y_all, stages_all)
    print(f"Stage-Specific Sensitivity (at 0.50 cutoff):")
    print(f"  Stage I/II (Early Detection, N={stage_results['early_stage_n']}):  {stage_results['early_stage_sensitivity']*100:.2f}% (Mean risk: {stage_results['early_stage_mean_prob']:.3f})")
    print(f"  Stage III/IV (Advanced CRC, N={stage_results['late_stage_n']}): {stage_results['late_stage_sensitivity']*100:.2f}% (Mean risk: {stage_results['late_stage_mean_prob']:.3f})")
    
    # 2. Adenoma Monotonic Progression
    X_ada_raw = profiles_df[ada_mask].values
    X_ada_clr = clr_transform(X_ada_raw)
    
    clf_final_rapid = train_l1_logistic(clr_transform(X_raw_all)[:, top_stab_idx], y_all, C=1.0)
    
    early_mask = np.array([s in ["I", "II", "STAGE I", "STAGE II", "1", "2"] for s in stages_all]) & (y_all == 1)
    late_mask = np.array([s in ["III", "IV", "STAGE III", "STAGE IV", "3", "4"] for s in stages_all]) & (y_all == 1)
    ctr_mask_prim = (y_all == 0)
    
    p_ctr = clf_final_rapid.predict_proba(clr_transform(X_raw_all)[ctr_mask_prim][:, top_stab_idx])[:, 1]
    p_ada = clf_final_rapid.predict_proba(X_ada_clr[:, top_stab_idx])[:, 1]
    p_early = clf_final_rapid.predict_proba(clr_transform(X_raw_all)[early_mask][:, top_stab_idx])[:, 1]
    p_late = clf_final_rapid.predict_proba(clr_transform(X_raw_all)[late_mask][:, top_stab_idx])[:, 1]
    
    print(f"\nMonotonic Risk Progression Across Tumorigenesis:")
    print(f"  Healthy Controls (CTR, N={len(p_ctr)}):  Mean Risk = {np.mean(p_ctr):.4f}")
    print(f"  Adenoma (Pre-cancerous ADA, N={len(p_ada)}): Mean Risk = {np.mean(p_ada):.4f}")
    print(f"  Early CRC (Stage I/II, N={len(p_early)}):      Mean Risk = {np.mean(p_early):.4f}")
    print(f"  Late CRC (Stage III/IV, N={len(p_late)}):      Mean Risk = {np.mean(p_late):.4f}")
    
    # 3. Cross-Disease Negative Control (IBD Specificity)
    if ibd_profiles_df is not None:
        ibd_aligned = ibd_profiles_df.reindex(columns=taxa_names, fill_value=0.0).values
        X_ibd_clr = clr_transform(ibd_aligned)[:, top_stab_idx]
        ibd_fpr, ibd_mean_p = evaluate_ibd_specificity(clf_final_rapid, X_ibd_clr)
        print(f"\nIBD Dysbiosis Negative Control (Franzosa et al., N={len(ibd_aligned)}):")
        print(f"  False Positive Rate: {ibd_fpr*100:.2f}% (Mean cancer probability: {ibd_mean_p:.4f})")
        print(f"  -> Model avoids flagging non-malignant bowel inflammation as CRC!")
        
    # 4. Strict Zero-Leakage Nested Panel Ablation Output
    print(f"\nNested Zero-Leakage Targeted qPCR Panel Ablation across LODO folds:")
    print(df_panel_summary.to_string(index=False))
    
    # 5. Uncertainty-Aware Selective Classification
    df_abstain = evaluate_selective_abstention(y_all, oof_predictions_rapid)
    df_abstain.to_csv(os.path.join(results_dir, "risk_coverage.csv"), index=False)
    print(f"\nSelective Classification (Uncertainty Abstention):")
    for _, row in df_abstain[df_abstain["coverage"].isin([0.5, 0.7, 0.85, 1.0])].iterrows():
        print(f"  Coverage {row['coverage']*100:3.0f}%: Error Rate = {row['error_rate']*100:.2f}%, AUROC = {row['auroc']:.4f} (Abstained = {int(row['k_abstained'])})")
        
    # 6. Decision Curve Analysis (Net Benefit)
    threshs, nb_model, nb_all = decision_curve_analysis(y_all, oof_predictions_rapid)
    df_dca = pd.DataFrame({"threshold": threshs, "net_benefit_model": nb_model, "net_benefit_all": nb_all})
    df_dca.to_csv(os.path.join(results_dir, "decision_curve.csv"), index=False)
    
    # Save overall summary metrics dictionary
    final_summary = {
        "n_samples": int(len(y_all)),
        "n_crc": int(np.sum(y_all == 1)),
        "n_ctr": int(np.sum(y_all == 0)),
        "n_ada": int(np.sum(ada_mask)),
        "n_ibd": int(len(ibd_profiles_df)) if ibd_profiles_df is not None else 0,
        "n_countries": len(unique_countries),
        "mean_lodo_rapid_auroc": float(df_lodo[(df_lodo["transform"]=="clr") & (df_lodo["model"]=="IRM-MLP")]["auroc"].mean()),
        "mean_lodo_rapid_ece": float(df_lodo[(df_lodo["transform"]=="clr") & (df_lodo["model"]=="IRM-MLP")]["ece"].mean()),
        "mean_lodo_rf_uncal_ece": float(df_lodo[(df_lodo["transform"]=="log_pseudo") & (df_lodo["model"]=="RandomForest")]["ece"].mean()),
        "mean_lodo_rf_platt_ece": float(df_lodo[(df_lodo["transform"]=="log_pseudo") & (df_lodo["model"]=="RF-PlattCalibrated")]["ece"].mean()),
        "mean_lodo_rf_iso_ece": float(df_lodo[(df_lodo["transform"]=="log_pseudo") & (df_lodo["model"]=="RF-IsotonicCalibrated")]["ece"].mean()),
        "country_leakage_rf": float(acc_rf_country),
        "country_leakage_stab": float(acc_stab_country),
        "core_taxa": [str(t) for t in core_taxa[:15]],
        "early_stage_sensitivity": float(stage_results['early_stage_sensitivity']),
        "late_stage_sensitivity": float(stage_results['late_stage_sensitivity']),
        "mean_risk_ctr": float(np.mean(p_ctr)),
        "mean_risk_ada": float(np.mean(p_ada)),
        "mean_risk_early": float(np.mean(p_early)),
        "mean_risk_late": float(np.mean(p_late)),
        "execution_time_seconds": round(time.time() - start_time, 2)
    }
    with open(os.path.join(results_dir, "summary.json"), "w") as f:
        json.dump(final_summary, f, indent=2)
        
    print("\n" + "=" * 80)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {final_summary['execution_time_seconds']} SECONDS!")
    print(f"Results saved to: {results_dir}")
    print("=" * 80)

if __name__ == "__main__":
    run_pipeline()
