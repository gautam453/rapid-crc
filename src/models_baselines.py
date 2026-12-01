"""
Baseline Microbiome Machine Learning Models (SIAMCAT / Wirbel / Thomas Baselines):
- L1-Regularized Logistic Regression (LASSO)
- Random Forest Classifier
- XGBoost Classifier
- Gradient Boosting Classifier
- Post-Hoc Calibrated Classifiers (Platt Scaling & Isotonic Regression)
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

def train_l1_logistic(X_train, y_train, C=1.0, random_state=42):
    """
    L1-penalized Logistic Regression (SIAMCAT baseline).
    Enforces sparsity and selects discriminative microbial biomarkers.
    """
    model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=C,
        max_iter=1000,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, n_estimators=100, max_depth=10, random_state=42):
    """
    Random Forest Classifier (standard literature benchmark).
    Captures non-linear taxa-taxa interactions.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=1
    )
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train, n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42):
    """
    XGBoost Classifier (gradient boosted trees benchmark).
    """
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1
    )
    model.fit(X_train, y_train)
    return model

def train_gradient_boosting(X_train, y_train, n_estimators=100, learning_rate=0.1, random_state=42):
    """
    Gradient Boosting Classifier.
    """
    model = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=4,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model

def train_calibrated_classifier(base_estimator, X_train, y_train, method="sigmoid", cv=5):
    """
    Post-Hoc Probability Calibration via CalibratedClassifierCV:
    - method="sigmoid": Platt scaling
    - method="isotonic": Non-parametric isotonic regression
    Fits calibrator strictly via internal cross-validation on training data.
    """
    calibrated = CalibratedClassifierCV(estimator=base_estimator, method=method, cv=cv)
    calibrated.fit(X_train, y_train)
    return calibrated
