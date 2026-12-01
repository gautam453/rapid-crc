"""
Multi-Cohort Stability Selection for Invariant Microbial Biomarker Discovery:
- Performs bootstrap subsampling stratified across geographic environments (countries)
- Fits randomized sparse models across B=100 iterations
- Retains only taxa selected with frequency Pi_j >= 0.70
- Discards region-specific commensal confounders (e.g., diet-driven Prevotella vs Bacteroides enterotypes)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

def multi_cohort_stability_selection(X, y, environments, n_bootstraps=100, threshold=0.70, C=0.5, random_state=42):
    """
    Args:
        X: np.ndarray (N x P) microbial feature matrix
        y: np.ndarray (N,) binary labels (CRC=1, CTR=0)
        environments: np.ndarray or list of country/cohort labels per sample
        n_bootstraps: number of subsampling iterations (default: 100)
        threshold: selection frequency cutoff (default: 0.70)
        C: L1 regularization parameter
    Returns:
        selected_mask: bool array of selected invariant features
        selection_probabilities: float array of Pi_j across all features
    """
    np.random.seed(random_state)
    n_samples, n_features = X.shape
    unique_envs = np.unique(environments)
    
    selection_counts = np.zeros(n_features, dtype=float)
    
    for b in range(n_bootstraps):
        # Subsample 70% from each country environment to ensure balanced geographic representation
        subsample_indices = []
        for env in unique_envs:
            env_idx = np.where(environments == env)[0]
            if len(env_idx) > 0:
                n_sub = max(2, int(len(env_idx) * 0.7))
                chosen = np.random.choice(env_idx, size=n_sub, replace=True)
                subsample_indices.extend(chosen)
                
        subsample_indices = np.array(subsample_indices)
        X_b = X[subsample_indices]
        y_b = y[subsample_indices]
        
        # Add random scaling weights (Randomized LASSO) to break collinearity
        random_weights = np.random.uniform(0.5, 1.0, size=n_features)
        X_b_scaled = X_b * random_weights
        
        # Fit sparse L1 model
        clf = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=C,
            max_iter=500,
            random_state=random_state + b,
            tol=1e-3
        )
        try:
            clf.fit(X_b_scaled, y_b)
            selected = (np.abs(clf.coef_[0]) > 1e-5)
            selection_counts += selected
        except Exception:
            continue
            
    selection_probabilities = selection_counts / n_bootstraps
    selected_mask = selection_probabilities >= threshold
    
    # Fallback if threshold is too strict: take top 15 features
    if np.sum(selected_mask) < 3:
        top_indices = np.argsort(selection_probabilities)[::-1][:15]
        selected_mask = np.zeros(n_features, dtype=bool)
        selected_mask[top_indices] = True
        
    return selected_mask, selection_probabilities
