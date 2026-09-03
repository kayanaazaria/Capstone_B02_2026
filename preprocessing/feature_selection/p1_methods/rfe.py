"""
rfe.py — Recursive Feature Elimination, selection family, supervised.

Uses a lightweight Random Forest to iteratively drop the least important
subcarriers. Supervised method, meaning it aligns the target labels (y)
with the flattened time-steps (T) of the window.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from ..base import FeatureSelector
from ..config import K

class RFESelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.selected_indices = None
        self.estimator = RandomForestClassifier(n_estimators=20, random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        N, T, C = X.shape
        # Flatten time steps to match 2D requirement of sklearn
        X_flat = X.reshape(N * T, C)
        
        # Repeat labels y for each time step in the window
        y_flat = np.repeat(y, T)

        selector = RFE(self.estimator, n_features_to_select=self.k, step=1)
        selector.fit(X_flat, y_flat)
        
        # Simpan indeks subcarrier yang terpilih
        self.selected_indices = np.where(selector.support_)[0]

    def transform(self, window: np.ndarray) -> np.ndarray:
        # Ellipsis (...) memastikan slicing berjalan aman baik untuk 
        # input 3D (batch window) maupun 2D (single window [150, 56])
        return window[..., self.selected_indices]