"""models.py - deployable wrapper for the recommended ML model."""
import numpy as np
import pandas as pd


class LogTargetModel:
    """Wraps a scikit-learn regressor trained on log(U5MR).

    predict() returns U5MR on the original scale (deaths per 1,000 live births).
    predict_interval() gives split-conformal intervals from out-of-fold residuals
    on the log scale (coverage target 1 - alpha), back-transformed.
    """

    def __init__(self, estimator, features, oof_log_residuals, alpha=0.05, name="model"):
        self.estimator = estimator
        self.features = list(features)
        self.alpha = alpha
        self.q = float(np.quantile(np.abs(oof_log_residuals), 1 - alpha))
        self.name = name

    def predict(self, df: pd.DataFrame):
        return np.exp(self.estimator.predict(df[self.features]))

    def predict_interval(self, df: pd.DataFrame):
        log_p = self.estimator.predict(df[self.features])
        return np.exp(log_p), np.exp(log_p - self.q), np.exp(log_p + self.q)
