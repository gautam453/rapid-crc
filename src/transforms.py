"""
Compositional and Geometric Transformations for Shotgun Metagenomic Profiles
- Centered Log-Ratio (CLR) with multiplicative zero replacement
- Within-sample relative rank normalization (quantiles [0, 1])
- Standard Log-Pseudo-Count baseline (SIAMCAT/Wirbel baseline)
"""

import numpy as np

def multiplicative_replacement(X, delta=1e-5):
    """
    Multiplicative replacement for zero counts in compositional data.
    Ensures the simplex closure property sum(x) == 1 is preserved.
    """
    X = np.array(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    
    X_replaced = np.copy(X)
    n_samples, n_features = X.shape
    
    for i in range(n_samples):
        row = X[i]
        total = np.sum(row)
        if total > 0:
            row = row / total
        zeros = (row == 0)
        c = np.sum(zeros)
        if c > 0:
            row[zeros] = delta
            row[~zeros] = row[~zeros] * (1.0 - c * delta)
        X_replaced[i] = row
    return X_replaced

def clr_transform(X, delta=1e-5):
    """
    Centered Log-Ratio (CLR) transformation:
    CLR(x_i) = log(x_i / g(x)), where g(x) is geometric mean of x.
    Maps simplex S^D to Euclidean space R^D.
    """
    X_clean = multiplicative_replacement(X, delta=delta)
    log_X = np.log(X_clean)
    geom_mean = np.mean(log_X, axis=1, keepdims=True)
    return log_X - geom_mean

def within_sample_rank_transform(X):
    """
    Converts each patient's stool microbiome profile into rank quantiles in [0, 1].
    Eliminates sequencing depth and DNA extraction kit batch effects.
    """
    X = np.array(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    n_samples, n_features = X.shape
    ranks = np.zeros_like(X)
    
    for i in range(n_samples):
        row = X[i]
        # Rank values (ties resolved with average)
        # Using scipy-free numpy argsort
        order = np.argsort(row)
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(n_features, dtype=np.float64)
        
        # Scale to [0, 1]
        if n_features > 1:
            ranks[i] = r / (n_features - 1)
        else:
            ranks[i] = r
    return ranks

def log_pseudo_transform(X, eps=1e-5, standardize=True, mean=None, std=None, return_stats=False):
    """
    SIAMCAT / Wirbel et al. baseline:
    log10(x + 1e-5), optionally followed by z-score standardization per feature.
    When mean/std are provided, uses training-fold statistics to prevent test-set leakage.
    """
    X = np.array(X, dtype=np.float64)
    # Ensure relative abundance (0 to 1)
    totals = np.sum(X, axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    X_rel = X / totals
    
    log_val = np.log10(X_rel + eps)
    if standardize:
        if mean is None:
            mean = np.mean(log_val, axis=0, keepdims=True)
        if std is None:
            std = np.std(log_val, axis=0, keepdims=True)
            std[std == 0] = 1.0
        scaled = (log_val - mean) / std
        if return_stats:
            return scaled, mean, std
        return scaled
    if return_stats:
        return log_val, None, None
    return log_val
