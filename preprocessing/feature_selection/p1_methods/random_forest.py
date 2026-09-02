"""
random_forest.py — Random Forest Feature Importance, selection family, supervised.

Measures the Gini impurity reduction of each subcarrier directly using
a Random Forest classifier.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from ..base import FeatureSelector
from ..config import K

class RandomForestSelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.selected_indices = None
        self.rf = RandomForestClassifier(n_estimators=50, random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        N, T, C = X.shape
        X_flat = X.reshape(N * T, C)
        y_flat = np.repeat(y, T)

        self.rf.fit(X_flat, y_flat)
        
        importances = self.rf.feature_importances_
        self.selected_indices = np.argsort(importances)[::-1][:self.k]

    def transform(self, window: np.ndarray) -> np.ndarray:
        return window[..., self.selected_indices]