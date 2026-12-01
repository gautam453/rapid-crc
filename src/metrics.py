"""
Evaluation & Calibration Metrics for Cross-Cohort Clinical ML:
- Discrimination: AUROC, AUPRC
- Probability Calibration: Brier Score, Expected Calibration Error (ECE), Calibration Slope & Intercept
- Clinical Utility: Decision Curve Analysis (Net Benefit vs. FIT/colonoscopy threshold)
- Cross-Disease Specificity: False Positive Rate (FPR)
"""

import numpy as np

def compute_auroc_auprc(y_true, y_prob):
    """
    Computes AUROC and AUPRC using trapezoidal rule without external dependencies.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    
    # Sort descending by predicted probability
    desc_score_indices = np.argsort(y_prob)[::-1]
    y_true_sorted = y_true[desc_score_indices]
    y_prob_sorted = y_prob[desc_score_indices]
    
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0
    
    # Distinct threshold points
    distinct_indices = np.where(np.diff(y_prob_sorted))[0]
    threshold_idxs = np.r_[distinct_indices, y_true.size - 1]
    
    tps = np.cumsum(y_true_sorted == 1)[threshold_idxs]
    fps = np.cumsum(y_true_sorted == 0)[threshold_idxs]
    
    tpr = np.r_[0, tps / n_pos]
    fpr = np.r_[0, fps / n_neg]
    auroc = np.trapezoid(tpr, fpr)
    
    # Precision-Recall
    precision = tps / (tps + fps)
    recall = tps / n_pos
    # Add start point
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    auprc = np.trapezoid(precision, recall)
    
    return float(auroc), float(auprc)

def compute_brier_score(y_true, y_prob):
    """Brier score = mean squared error between probabilities and binary labels."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))

def compute_ece(y_true, y_prob, n_bins=10):
    """
    Expected Calibration Error (ECE) with equal-width bins.
    Measures the gap between model confidence and empirical accuracy.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    N = len(y_true)
    if N == 0:
        return 0.0
    
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        
        if i == n_bins - 1:
            in_bin = (y_prob >= bin_lower) & (y_prob <= bin_upper)
        else:
            in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)
            
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            ece += (bin_size / N) * np.abs(bin_acc - bin_conf)
            
    return float(ece)

def compute_calibration_curve(y_true, y_prob, n_bins=10):
    """Returns bin centers, empirical accuracies, and mean confidences."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    
    confidences = []
    accuracies = []
    counts = []
    
    for i in range(n_bins):
        b_low, b_high = bin_edges[i], bin_edges[i + 1]
        in_bin = (y_prob >= b_low) & (y_prob <= b_high if i == n_bins - 1 else y_prob < b_high)
        cnt = np.sum(in_bin)
        counts.append(cnt)
        if cnt > 0:
            confidences.append(float(np.mean(y_prob[in_bin])))
            accuracies.append(float(np.mean(y_true[in_bin])))
        else:
            confidences.append(float((b_low + b_high) / 2))
            accuracies.append(np.nan)
            
    return np.array(confidences), np.array(accuracies), np.array(counts)

def decision_curve_analysis(y_true, y_prob, thresholds=None):
    """
    Decision Curve Analysis: Net Benefit across clinical threshold probabilities.
    Net Benefit = (TP / N) - (FP / N) * (p_t / (1 - p_t))
    Treat All = Prevalence - (1 - Prevalence) * (p_t / (1 - p_t))
    Treat None = 0
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    N = len(y_true)
    n_pos = np.sum(y_true == 1)
    prevalence = n_pos / N
    
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.80, 50)
        
    net_benefits = []
    treat_all_benefits = []
    
    for pt in thresholds:
        weight = pt / (1.0 - pt)
        y_pred = (y_prob >= pt).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        
        nb = (tp / N) - (fp / N) * weight
        net_benefits.append(nb)
        
        # Treat all
        nb_all = prevalence - (1.0 - prevalence) * weight
        treat_all_benefits.append(nb_all)
        
    return np.array(thresholds), np.array(net_benefits), np.array(treat_all_benefits)
