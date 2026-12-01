"""
Clinical Evaluation Suite for Colorectal Cancer Microbiome Biomarkers:
1. Confounder Negative-Control Audit: Country Classifier Leakage Test
2. Clinical Stage Stratification: Stage I/II early sensitivity & Healthy -> Adenoma -> Early CRC -> Late CRC progression
3. Cross-Disease Negative Control: Specificity on IBD dysbiosis
4. Minimalist qPCR / Targeted Assay Panel Ablation (10-15 species core)
5. Uncertainty-Aware Selective Classification (Risk-Coverage & Clinical Triage)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from src.metrics import compute_auroc_auprc, compute_brier_score, compute_ece

def audit_country_confounder(X_features, country_labels, random_state=42):
    """
    Trains a multi-class Random Forest to predict country origin from selected features.
    If features predict country with 85-95% accuracy, they capture regional diet/geography.
    Invariant features should drastically reduce country predictability.
    """
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=random_state)
    scores = cross_val_score(clf, X_features, country_labels, cv=5, scoring="accuracy")
    return float(np.mean(scores)), float(np.std(scores))

def evaluate_stage_stratification(y_prob, y_true, ajcc_stages, threshold=0.5):
    """
    Computes sensitivity stratified by AJCC Stage (Stage I/II vs Stage III/IV).
    Returns dictionary of stage-specific detection rates and mean risk probabilities.
    """
    y_pred = (y_prob >= threshold).astype(int)
    results = {}
    
    stages_clean = [str(s).strip().upper() for s in ajcc_stages]
    
    # Early Stage: I, II, A, B, 1, 2
    early_mask = [(s in ["I", "II", "STAGE I", "STAGE II", "1", "2"]) and (yt == 1) 
                  for s, yt in zip(stages_clean, y_true)]
    # Late Stage: III, IV, C, D, 3, 4
    late_mask = [(s in ["III", "IV", "STAGE III", "STAGE IV", "3", "4"]) and (yt == 1) 
                 for s, yt in zip(stages_clean, y_true)]
                 
    if np.sum(early_mask) > 0:
        results["early_stage_sensitivity"] = float(np.mean(y_pred[early_mask] == 1))
        results["early_stage_mean_prob"] = float(np.mean(y_prob[early_mask]))
        results["early_stage_n"] = int(np.sum(early_mask))
    else:
        results["early_stage_sensitivity"] = np.nan
        results["early_stage_mean_prob"] = np.nan
        results["early_stage_n"] = 0
        
    if np.sum(late_mask) > 0:
        results["late_stage_sensitivity"] = float(np.mean(y_pred[late_mask] == 1))
        results["late_stage_mean_prob"] = float(np.mean(y_prob[late_mask]))
        results["late_stage_n"] = int(np.sum(late_mask))
    else:
        results["late_stage_sensitivity"] = np.nan
        results["late_stage_mean_prob"] = np.nan
        results["late_stage_n"] = 0
        
    return results

def evaluate_adenoma_progression(model, X_control, X_adenoma, X_early_crc, X_late_crc):
    """
    Tests whether predicted CRC probability follows monotonic progression:
    Healthy Control < Adenoma < Early CRC (Stage I/II) < Late CRC (Stage III/IV)
    """
    p_ctr = model.predict_proba(X_control)[:, 1] if len(X_control) > 0 else np.array([])
    p_ada = model.predict_proba(X_adenoma)[:, 1] if len(X_adenoma) > 0 else np.array([])
    p_early = model.predict_proba(X_early_crc)[:, 1] if len(X_early_crc) > 0 else np.array([])
    p_late = model.predict_proba(X_late_crc)[:, 1] if len(X_late_crc) > 0 else np.array([])
    
    return {
        "mean_prob_control": float(np.mean(p_ctr)) if len(p_ctr) > 0 else np.nan,
        "mean_prob_adenoma": float(np.mean(p_ada)) if len(p_ada) > 0 else np.nan,
        "mean_prob_early_crc": float(np.mean(p_early)) if len(p_early) > 0 else np.nan,
        "mean_prob_late_crc": float(np.mean(p_late)) if len(p_late) > 0 else np.nan,
    }

def evaluate_ibd_specificity(model, X_ibd, threshold=0.5):
    """
    Evaluates false-positive rate on non-CRC gastrointestinal inflammation (IBD).
    High false positive rate indicates model relies on general gut dysbiosis rather than CRC oncogenesis.
    """
    if len(X_ibd) == 0:
        return np.nan, np.nan
    p_ibd = model.predict_proba(X_ibd)[:, 1]
    fpr = float(np.mean(p_ibd >= threshold))
    mean_prob = float(np.mean(p_ibd))
    return fpr, mean_prob

def run_targeted_panel_ablation(X_train, y_train, X_test, y_test, ranked_feature_indices, panel_sizes=None):
    """
    Assesses performance degradation as feature space is compressed to targeted qPCR panel sizes:
    e.g., [5, 8, 10, 12, 15, 20] microbial species.
    """
    if panel_sizes is None:
        panel_sizes = [3, 5, 8, 10, 12, 15, 20, 30]
        
    ablation_results = []
    from sklearn.linear_model import LogisticRegression
    
    for k in panel_sizes:
        if k > len(ranked_feature_indices):
            continue
        top_k = ranked_feature_indices[:k]
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=500, solver="liblinear", random_state=42)
        clf.fit(X_train[:, top_k], y_train)
        
        p_test = clf.predict_proba(X_test[:, top_k])[:, 1]
        auroc, auprc = compute_auroc_auprc(y_test, p_test)
        brier = compute_brier_score(y_test, p_test)
        ece = compute_ece(y_test, p_test)
        
        ablation_results.append({
            "panel_size": k,
            "auroc": auroc,
            "auprc": auprc,
            "brier": brier,
            "ece": ece
        })
        
    return pd.DataFrame(ablation_results)

def evaluate_selective_abstention(y_true, y_prob, coverages=None):
    """
    Uncertainty-aware triage (RAPID-CRC):
    Abstains on ambiguous cases where confidence |p - 0.5| is lowest.
    Evaluates empirical error rate as a function of coverage (fraction classified).
    """
    if coverages is None:
        coverages = np.linspace(0.5, 1.0, 20)
        
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    confidence = np.abs(y_prob - 0.5)
    
    # Sort descending by confidence
    sorted_order = np.argsort(confidence)[::-1]
    y_true_sorted = y_true[sorted_order]
    y_prob_sorted = y_prob[sorted_order]
    
    risk_coverage = []
    N = len(y_true)
    
    for cov in coverages:
        k = max(5, int(np.round(cov * N)))
        sub_true = y_true_sorted[:k]
        sub_prob = y_prob_sorted[:k]
        sub_pred = (sub_prob >= 0.5).astype(int)
        
        error_rate = float(np.mean(sub_pred != sub_true))
        auroc, _ = compute_auroc_auprc(sub_true, sub_prob)
        
        risk_coverage.append({
            "coverage": cov,
            "k_classified": k,
            "k_abstained": N - k,
            "error_rate": error_rate,
            "accuracy": 1.0 - error_rate,
            "auroc": auroc
        })
        
    return pd.DataFrame(risk_coverage)
