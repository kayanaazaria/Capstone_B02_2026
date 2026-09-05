"""
random_forest.py — Random Forest feature importance, selection family,
supervised. Another interaction-aware ranking (trees split on subcarrier
combinations), cheaper to fit than RFE's iterative elimination.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from ..base import FeatureSelector
from ..config import K


class RandomForestSelector(FeatureSelector):
    def __init__(self, k=K):
        self.k = k
        self.selected_idx = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        energy_per_sc = np.sum(X ** 2, axis=1)  # [N, 56], same collapse as MI/RFE
        rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        rf.fit(energy_per_sc, y)
        self.selected_idx = np.argsort(rf.feature_importances_)[::-1][:self.k]

    def transform(self, window: np.ndarray) -> np.ndarray:
        return window[:, self.selected_idx]
